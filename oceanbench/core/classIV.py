# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import contextlib
import itertools
from collections.abc import Callable, Iterable, Iterator

import numpy
import pandas
import xarray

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

ModelVariable = Callable[[], xarray.DataArray]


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


def _class4_table_from_sums(sums: pandas.DataFrame, lead_days_count: int) -> pandas.DataFrame:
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


def _class4_sums_by_start(
    start_observations_datasets: Iterable[xarray.Dataset],
    variable_keys: list[str],
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
    model_variables: dict[str, ModelVariable],
) -> pandas.DataFrame:
    sums = []
    prepared_observations = _observations_by_start_and_variable(
        start_observations_datasets, variable_keys, lead_days_count, population_layers
    )
    for variable_key, observations_dataframe in _prepared_ahead(prepared_observations):
        observations_dataframe = _with_model_values(observations_dataframe, model_variables[variable_key])
        if observations_dataframe is not None:
            sums.append(_class4_start_sums(observations_dataframe, variable_key))
        del observations_dataframe
    reset_class4_observations_cache()
    return pandas.concat(sums, ignore_index=True) if sums else pandas.DataFrame(columns=CLASS4_SUM_COLUMNS)


def _class4_by_variable(
    observations: xarray.Dataset,
    variable_keys: list[str],
    lead_days_count: int,
    population_layers: Class4PopulationLayers,
    model_variables: dict[str, ModelVariable],
) -> list[pandas.DataFrame]:
    tables = []
    for variable_key in variable_keys:
        observations_dataframe = _matched_observations(
            observations, variable_key, lead_days_count, population_layers, model_variables[variable_key]
        )
        if observations_dataframe is None:
            continue
        variable_results = _compute_rmsd_table(observations_dataframe, variable_key)
        if not variable_results.empty:
            tables.append(variable_results)
    return tables


def rmsd_class4_validation(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
) -> pandas.DataFrame:
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[Dimension.LEAD_DAY_INDEX.key()]
    variable_keys = [variable.key() for variable in variables]
    all_results = _class4_by_variable(
        reference_dataset,
        variable_keys,
        lead_days_count,
        class4_population_layers(ocean_mask),
        _model_variables(challenger_dataset, variable_keys),
    )
    if not all_results:
        return pandas.DataFrame()
    return format_class4_results(pandas.concat(all_results, ignore_index=True), lead_days_count)


def rmsd_class4_validation_by_start(
    challenger_dataset: xarray.Dataset,
    start_reference_datasets: Iterable[xarray.Dataset],
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
) -> pandas.DataFrame:
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[Dimension.LEAD_DAY_INDEX.key()]
    variable_keys = [variable.key() for variable in variables]
    sums = _class4_sums_by_start(
        start_reference_datasets,
        variable_keys,
        lead_days_count,
        class4_population_layers(ocean_mask),
        _model_variables(challenger_dataset, variable_keys),
    )
    return _class4_table_from_sums(sums, lead_days_count)
