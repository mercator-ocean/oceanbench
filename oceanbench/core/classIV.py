# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import contextlib
import itertools
import logging
from collections.abc import Callable, Iterable, Iterator
from typing import NamedTuple

import numpy
import pandas
import xarray

from oceanbench.core.anomaly_statistics import (
    PointClimatologyUnavailableError,
    class4_anomaly_sums,
    merged_sufficient_statistics,
)
from oceanbench.core.classIV_support import (
    Class4PopulationLayers,
    class4_observations_in_shared_population,
    class4_population_layers,
    compute_class4_rmsd_table,
    create_class4_observations_dataframe,
    format_class4_results,
    interpolate_class4_model_to_observations,
    prepare_class4_model_variable,
    read_ahead,
    reset_class4_observations_cache,
)
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension, Variable

CLASS4_SUM_COLUMNS = ["variable", "first_day", "depth_bin", "lead_day", "sum_of_squares", "scored", "count", "missing"]
_CLASS4_OBSERVATION_TABLES_PREPARED_AHEAD = 1
_LOGGER = logging.getLogger(__name__)

ModelVariable = Callable[[], xarray.DataArray]
PointClimatology = Callable[[str, pandas.DataFrame], numpy.ndarray]


class Class4RmsdAndSums(NamedTuple):
    table: pandas.DataFrame
    sums: pandas.DataFrame | None
    anomaly_statistics: dict[str, pandas.DataFrame] | None


def _create_observations_dataframe(
    observations_dataset: xarray.Dataset,
    observation_variable_key: str,
    standard_variable_key: str,
    lead_days_count: int,
) -> pandas.DataFrame:
    return create_class4_observations_dataframe(
        observations_dataset,
        observation_variable_key,
        standard_variable_key,
        lead_days_count,
    )


def _interpolate_model_to_observations(
    model_data: xarray.DataArray,
    observations_dataframe: pandas.DataFrame,
) -> numpy.ndarray:
    return interpolate_class4_model_to_observations(model_data, observations_dataframe)


def _compute_rmsd_table(
    dataframe: pandas.DataFrame,
    variable_key: str,
) -> pandas.DataFrame:
    return compute_class4_rmsd_table(dataframe, variable_key)


def _convert_forecast_ssh_to_sla(
    model_variable: xarray.DataArray,
    variable_key: str,
) -> xarray.DataArray:
    return prepare_class4_model_variable(model_variable, variable_key)


def _observations_in_shared_population(
    observations: xarray.Dataset,
    standard_variable_key: str,
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
) -> pandas.DataFrame | None:
    observations_dataframe = _create_observations_dataframe(
        observations,
        standard_variable_key,
        standard_variable_key,
        lead_days_count,
    )
    if observations_dataframe.empty:
        return None
    observations_dataframe = class4_observations_in_shared_population(
        observations_dataframe.dropna(subset=["observation_value"]),
        population_layers,
    )
    if observations_dataframe.empty:
        return None
    return observations_dataframe


def _with_model_values(
    observations_dataframe: pandas.DataFrame | None, model_variable: ModelVariable
) -> pandas.DataFrame | None:
    if observations_dataframe is None:
        return None
    return observations_dataframe.assign(
        model_value=_interpolate_model_to_observations(model_variable(), observations_dataframe)
    )


def _matched_observations(
    observations: xarray.Dataset,
    standard_variable_key: str,
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
    model_variable: ModelVariable,
) -> pandas.DataFrame | None:
    return _with_model_values(
        _observations_in_shared_population(observations, standard_variable_key, lead_days_count, population_layers),
        model_variable,
    )


def _observations_by_start_and_variable(
    start_observations_datasets: Iterable[xarray.Dataset],
    variable_keys: list[str],
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
) -> Iterator[tuple[str, pandas.DataFrame | None]]:
    for start_observations in start_observations_datasets:
        reset_class4_observations_cache()
        for variable_key in variable_keys:
            yield variable_key, _observations_in_shared_population(
                start_observations, variable_key, lead_days_count, population_layers
            )


def _prepared_ahead(
    observation_tables: Iterator[tuple[str, pandas.DataFrame | None]],
) -> Iterator[tuple[str, pandas.DataFrame | None]]:
    end_of_tables = object()
    tables_read_ahead = read_ahead(
        lambda tables: next(tables, end_of_tables),
        itertools.repeat(observation_tables),
        _CLASS4_OBSERVATION_TABLES_PREPARED_AHEAD,
    )
    with contextlib.closing(tables_read_ahead):
        yield from itertools.takewhile(lambda table: table is not end_of_tables, tables_read_ahead)


def _model_variables(challenger_dataset: xarray.Dataset, variable_keys: list[str]) -> dict[str, ModelVariable]:
    challenger = rename_dataset_with_standard_names(challenger_dataset)
    prepared: dict[str, xarray.DataArray] = {}

    def model_variable(variable_key: str) -> xarray.DataArray:
        if variable_key not in prepared:
            prepared[variable_key] = _convert_forecast_ssh_to_sla(
                challenger[variable_key],
                variable_key,
            )
        return prepared[variable_key]

    return {variable_key: (lambda key=variable_key: model_variable(key)) for variable_key in variable_keys}


def _start_observation_slices(observations: xarray.Dataset) -> list[slice] | None:
    first_days = observations[Dimension.FIRST_DAY_DATETIME.key()].values
    if len(first_days) == 0 or numpy.isnat(first_days).any() or (first_days[1:] < first_days[:-1]).any():
        return None
    edges = [0, *(numpy.flatnonzero(first_days[1:] != first_days[:-1]) + 1).tolist(), len(first_days)]
    return [slice(begin, end) for begin, end in zip(edges[:-1], edges[1:])]


def _class4_start_sums(observations_dataframe: pandas.DataFrame, variable_key: str) -> pandas.DataFrame:
    eligible = observations_dataframe.dropna(subset=["observation_value"])
    sums = (
        eligible.assign(
            sum_of_squares=(eligible["model_value"] - eligible["observation_value"]) ** 2,
            scored=eligible["model_value"].notna(),
            missing=eligible["model_value"].isna(),
        )
        .groupby(["first_day", "depth_bin", "lead_day"], as_index=False)
        .agg(
            sum_of_squares=("sum_of_squares", "sum"),
            scored=("scored", "sum"),
            count=("sum_of_squares", "size"),
            missing=("missing", "sum"),
        )
        .assign(variable=variable_key)
    )
    return sums[CLASS4_SUM_COLUMNS]


def class4_table_from_sums(sums: pandas.DataFrame, lead_days_count: int) -> pandas.DataFrame:
    if sums.empty:
        return pandas.DataFrame()
    sums_in_start_date_order = sums.sort_values("first_day", kind="stable")
    totals = sums_in_start_date_order.groupby(["variable", "depth_bin", "lead_day"], as_index=False, sort=True)[
        ["sum_of_squares", "scored", "count", "missing"]
    ].sum()
    scored = totals["scored"].to_numpy(dtype=float)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        rmsd = numpy.where(scored > 0, numpy.sqrt(totals["sum_of_squares"].to_numpy() / scored), numpy.nan)
    scores = totals.assign(rmsd=rmsd, count=totals["count"].astype(int), missing=totals["missing"].astype(int))
    return format_class4_results(
        scores[["variable", "depth_bin", "lead_day", "rmsd", "count", "missing"]], lead_days_count
    )


class _Class4Sums(NamedTuple):
    sums: pandas.DataFrame
    anomaly_statistics: dict[str, pandas.DataFrame] | None


class _Class4Tables(NamedTuple):
    tables: list[pandas.DataFrame]
    anomaly_statistics: dict[str, pandas.DataFrame] | None


def _variable_anomaly_sums(
    observations_dataframe: pandas.DataFrame,
    variable_key: str,
    point_climatology: PointClimatology,
) -> dict[str, pandas.DataFrame] | None:
    try:
        climatology = point_climatology(variable_key, observations_dataframe)
    except PointClimatologyUnavailableError as error:
        _LOGGER.warning(
            "%s The captured and drawn shares of the Taylor diagram are left out of this evaluation, "
            "the other scores are computed as usual.",
            error,
        )
        return None
    return {variable_key: class4_anomaly_sums(observations_dataframe, climatology)}


def _needs_anomaly_sums(
    anomaly_sums: list[dict[str, pandas.DataFrame] | None],
    point_climatology: PointClimatology | None,
) -> bool:
    return point_climatology is not None and None not in anomaly_sums


def _merged_anomaly_sums(
    anomaly_sums: list[dict[str, pandas.DataFrame] | None],
    point_climatology: PointClimatology | None,
) -> dict[str, pandas.DataFrame] | None:
    return merged_sufficient_statistics(anomaly_sums) if _needs_anomaly_sums(anomaly_sums, point_climatology) else None


def _class4_sums_by_start(
    start_observations_datasets: Iterable[xarray.Dataset],
    variable_keys: list[str],
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
    model_variables: dict[str, ModelVariable],
    point_climatology: PointClimatology | None,
) -> _Class4Sums:
    sums = []
    anomaly_sums = []
    prepared_observations = _observations_by_start_and_variable(
        start_observations_datasets, variable_keys, lead_days_count, population_layers
    )
    for variable_key, observations_dataframe in _prepared_ahead(prepared_observations):
        observations_dataframe = _with_model_values(observations_dataframe, model_variables[variable_key])
        if observations_dataframe is not None:
            sums.append(_class4_start_sums(observations_dataframe, variable_key))
            if _needs_anomaly_sums(anomaly_sums, point_climatology):
                anomaly_sums.append(_variable_anomaly_sums(observations_dataframe, variable_key, point_climatology))
        del observations_dataframe
    reset_class4_observations_cache()
    return _Class4Sums(
        sums=pandas.concat(sums, ignore_index=True) if sums else pandas.DataFrame(columns=CLASS4_SUM_COLUMNS),
        anomaly_statistics=_merged_anomaly_sums(anomaly_sums, point_climatology),
    )


def _start_slices_observations(observations: xarray.Dataset, start_slices: list[slice]) -> Iterator[xarray.Dataset]:
    observation_dimension = observations[Dimension.TIME.key()].dims[0]
    return (observations.isel({observation_dimension: start_slice}) for start_slice in start_slices)


def _class4_by_variable(
    observations: xarray.Dataset,
    variable_keys: list[str],
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
    model_variables: dict[str, ModelVariable],
    point_climatology: PointClimatology | None,
) -> _Class4Tables:
    tables = []
    anomaly_sums = []
    for variable_key in variable_keys:
        observations_dataframe = _matched_observations(
            observations, variable_key, lead_days_count, population_layers, model_variables[variable_key]
        )
        if observations_dataframe is None:
            continue
        variable_results = _compute_rmsd_table(observations_dataframe, variable_key)
        if not variable_results.empty:
            tables.append(variable_results)
        if _needs_anomaly_sums(anomaly_sums, point_climatology):
            anomaly_sums.append(_variable_anomaly_sums(observations_dataframe, variable_key, point_climatology))
    return _Class4Tables(tables=tables, anomaly_statistics=_merged_anomaly_sums(anomaly_sums, point_climatology))


def class4_rmsd_and_sums(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
    keep_sums: bool,
    point_climatology: PointClimatology | None = None,
) -> Class4RmsdAndSums:
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[Dimension.LEAD_DAY_INDEX.key()]
    population_layers = class4_population_layers(ocean_mask)
    variable_keys = [variable.key() for variable in variables]
    model_variables = _model_variables(challenger_dataset, variable_keys)
    if keep_sums:
        start_slices = _start_observation_slices(reference_dataset)
        class4_sums = _class4_sums_by_start(
            _start_slices_observations(reference_dataset, start_slices) if start_slices else [reference_dataset],
            variable_keys,
            lead_days_count,
            population_layers,
            model_variables,
            point_climatology,
        )
        return Class4RmsdAndSums(
            class4_table_from_sums(class4_sums.sums, lead_days_count),
            class4_sums.sums,
            class4_sums.anomaly_statistics,
        )
    class4_tables = _class4_by_variable(
        reference_dataset, variable_keys, lead_days_count, population_layers, model_variables, point_climatology
    )
    return Class4RmsdAndSums(
        (
            format_class4_results(pandas.concat(class4_tables.tables, ignore_index=True), lead_days_count)
            if class4_tables.tables
            else pandas.DataFrame()
        ),
        None,
        class4_tables.anomaly_statistics,
    )


def class4_rmsd_and_sums_by_start(
    challenger_dataset: xarray.Dataset,
    start_reference_datasets: Iterable[xarray.Dataset],
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
    keep_sums: bool,
    point_climatology: PointClimatology | None = None,
) -> Class4RmsdAndSums:
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[Dimension.LEAD_DAY_INDEX.key()]
    variable_keys = [variable.key() for variable in variables]
    class4_sums = _class4_sums_by_start(
        start_reference_datasets,
        variable_keys,
        lead_days_count,
        class4_population_layers(ocean_mask),
        _model_variables(challenger_dataset, variable_keys),
        point_climatology,
    )
    return Class4RmsdAndSums(
        class4_table_from_sums(class4_sums.sums, lead_days_count),
        class4_sums.sums if keep_sums else None,
        class4_sums.anomaly_statistics,
    )
