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
    CLIMATOLOGY_VALUE_COLUMN,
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

ANOMALY_SUM_COLUMNS = [
    "anomaly_count",
    "model_anomaly",
    "observed_anomaly",
    "model_anomaly_square",
    "observed_anomaly_square",
    "anomaly_product",
]
CLASS4_SUM_COLUMNS = [
    "variable",
    "first_day",
    "depth_bin",
    "lead_day",
    "sum_of_squares",
    "scored",
    "count",
    "missing",
    *ANOMALY_SUM_COLUMNS,
]
MEMBER_SUMS_COLUMN = "member_anomaly_sums"
_MEMBER_VALUE_COLUMN_PREFIX = "model_value_of_member_"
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


def _with_member_values(observations_dataframe: pandas.DataFrame, model_data: xarray.DataArray) -> pandas.DataFrame:
    member_key = Dimension.ENSEMBLE_MEMBER.key()
    member_values = numpy.stack(
        [
            _interpolate_model_to_observations(model_data.isel({member_key: member}), observations_dataframe)
            for member in range(model_data.sizes[member_key])
        ],
        axis=1,
    )
    mean_values = member_values.mean(axis=1)
    return observations_dataframe.assign(model_value=mean_values).join(
        pandas.DataFrame(
            numpy.where(numpy.isnan(mean_values)[:, None], numpy.nan, member_values),
            index=observations_dataframe.index,
        ).add_prefix(_MEMBER_VALUE_COLUMN_PREFIX)
    )


def _with_model_values(
    observations_dataframe: pandas.DataFrame | None, model_variable: ModelVariable
) -> pandas.DataFrame | None:
    if observations_dataframe is None:
        return None
    model_data = model_variable()
    if Dimension.ENSEMBLE_MEMBER.key() in model_data.dims:
        return _with_member_values(observations_dataframe, model_data)
    return observations_dataframe.assign(
        model_value=_interpolate_model_to_observations(model_data, observations_dataframe)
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


def _anomaly_terms(observations_dataframe: pandas.DataFrame) -> dict[str, pandas.Series]:
    if CLIMATOLOGY_VALUE_COLUMN not in observations_dataframe:
        return {}
    climatology = observations_dataframe[CLIMATOLOGY_VALUE_COLUMN].astype(float)
    model_anomaly = observations_dataframe["model_value"] - climatology
    observed_anomaly = (observations_dataframe["observation_value"] - climatology).where(model_anomaly.notna())
    return {
        "anomaly_count": model_anomaly.notna(),
        "model_anomaly": model_anomaly,
        "observed_anomaly": observed_anomaly,
        "model_anomaly_square": model_anomaly**2,
        "observed_anomaly_square": observed_anomaly**2,
        "anomaly_product": model_anomaly * observed_anomaly,
    }


def _class4_forecast_sums(observations_dataframe: pandas.DataFrame, variable_key: str) -> pandas.DataFrame:
    eligible = observations_dataframe.dropna(subset=["observation_value"])
    anomaly_terms = _anomaly_terms(eligible)
    sums = (
        eligible.assign(
            sum_of_squares=(eligible["model_value"] - eligible["observation_value"]) ** 2,
            scored=eligible["model_value"].notna(),
            missing=eligible["model_value"].isna(),
            **anomaly_terms,
        )
        .groupby(["first_day", "depth_bin", "lead_day"], as_index=False)
        .agg(
            sum_of_squares=("sum_of_squares", "sum"),
            scored=("scored", "sum"),
            count=("sum_of_squares", "size"),
            missing=("missing", "sum"),
            **{column: (column, "sum") for column in anomaly_terms},
        )
        .assign(variable=variable_key)
    )
    return sums.reindex(columns=CLASS4_SUM_COLUMNS)


def _class4_start_sums(observations_dataframe: pandas.DataFrame, variable_key: str) -> pandas.DataFrame:
    member_columns = [
        column for column in observations_dataframe.columns if column.startswith(_MEMBER_VALUE_COLUMN_PREFIX)
    ]
    if not member_columns:
        return _class4_forecast_sums(observations_dataframe, variable_key)
    mean_dataframe = observations_dataframe.drop(columns=member_columns)
    member_sums = [
        _class4_forecast_sums(mean_dataframe.assign(model_value=observations_dataframe[column]), variable_key)
        for column in member_columns
    ]
    return _class4_forecast_sums(mean_dataframe, variable_key).assign(
        **{
            MEMBER_SUMS_COLUMN: numpy.stack(
                [sums[ANOMALY_SUM_COLUMNS].to_numpy(dtype=float) for sums in member_sums], axis=1
            ).tolist()
        }
    )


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


def _start_slices_observations(observations: xarray.Dataset, start_slices: list[slice]) -> Iterator[xarray.Dataset]:
    observation_dimension = observations[Dimension.TIME.key()].dims[0]
    return (observations.isel({observation_dimension: start_slice}) for start_slice in start_slices)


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


def class4_rmsd_and_sums(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
    keep_sums: bool,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[Dimension.LEAD_DAY_INDEX.key()]
    population_layers = class4_population_layers(ocean_mask)
    variable_keys = [variable.key() for variable in variables]
    model_variables = _model_variables(challenger_dataset, variable_keys)
    if keep_sums:
        start_slices = _start_observation_slices(reference_dataset)
        sums = _class4_sums_by_start(
            _start_slices_observations(reference_dataset, start_slices) if start_slices else [reference_dataset],
            variable_keys,
            lead_days_count,
            population_layers,
            model_variables,
        )
        return class4_table_from_sums(sums, lead_days_count), sums
    all_results = _class4_by_variable(
        reference_dataset, variable_keys, lead_days_count, population_layers, model_variables
    )
    if not all_results:
        return pandas.DataFrame(), None
    return format_class4_results(pandas.concat(all_results, ignore_index=True), lead_days_count), None


def class4_rmsd_and_sums_by_start(
    challenger_dataset: xarray.Dataset,
    start_reference_datasets: Iterable[xarray.Dataset],
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
    keep_sums: bool,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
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
    return class4_table_from_sums(sums, lead_days_count), (sums if keep_sums else None)
