# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy
import pandas
import xarray

from oceanbench.core import runtime_configuration
from oceanbench.core.classIV_support import (
    class4_observations_in_shared_population,
    class4_population_layers,
    compute_class4_rmsd_table,
    create_class4_observations_dataframe,
    format_class4_results,
    interpolate_class4_model_to_observations,
    prepare_class4_model_variable,
    reset_class4_observations_cache,
)
from oceanbench.core.climate_forecast_standard_names import (
    rename_dataset_with_standard_names,
)
from oceanbench.core.dataset_utils import Dimension, Variable

CLASS4_SUM_COLUMNS = [
    "variable",
    "first_day",
    "depth_bin",
    "lead_day",
    "sum_of_squares",
    "scored",
    "count",
    "missing",
]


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
    population_layers,
) -> pandas.DataFrame | None:
    """The observations of the shared population, ``None`` without any."""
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
    observations_dataframe: pandas.DataFrame | None, model_variable
) -> pandas.DataFrame | None:
    if observations_dataframe is None:
        return None
    observations_dataframe["model_value"] = _interpolate_model_to_observations(
        model_variable(),
        observations_dataframe,
    )
    return observations_dataframe


def _matched_observations(
    observations: xarray.Dataset,
    standard_variable_key: str,
    lead_days_count: int,
    population_layers,
    model_variable,
) -> pandas.DataFrame | None:
    """The observations of the shared population with the challenger value at them, ``None`` without any."""
    return _with_model_values(
        _observations_in_shared_population(
            observations, standard_variable_key, lead_days_count, population_layers
        ),
        model_variable,
    )


def _class4_observations_ahead() -> int:
    """
    Number of observation tables prepared ahead of the interpolation
    (OCEANBENCH_CLASS4_OBSERVATIONS_AHEAD, default 1).
    """
    return runtime_configuration.class4_observations_ahead()


def _observations_by_start_and_variable(
    start_observations_datasets: Iterable[xarray.Dataset],
    variable_keys: list[str],
    lead_days_count: int,
    population_layers,
) -> Iterator[tuple[str, pandas.DataFrame | None]]:
    for start_observations in start_observations_datasets:
        # Without this, the prepared observations of every start date would stay in the cache.
        reset_class4_observations_cache()
        for variable_key in variable_keys:
            yield variable_key, _observations_in_shared_population(
                start_observations, variable_key, lead_days_count, population_layers
            )


def _read_ahead(items: Iterator, ahead_count: int) -> Iterator:
    """The items in order, the next ``ahead_count`` ones produced by one background thread meanwhile."""
    if ahead_count == 0:
        yield from items
        return
    end_of_items = object()
    producer = ThreadPoolExecutor(max_workers=1)
    try:
        pending = [
            producer.submit(next, items, end_of_items) for _ in range(ahead_count)
        ]
        while True:
            item = pending.pop(0).result()
            if item is end_of_items:
                return
            pending.append(producer.submit(next, items, end_of_items))
            yield item
    finally:
        # On an error or an early stop, the queued reads are dropped instead of run.
        producer.shutdown(wait=True, cancel_futures=True)


def _model_variables(
    challenger_dataset: xarray.Dataset, variable_keys: list[str]
) -> dict:
    challenger = rename_dataset_with_standard_names(challenger_dataset)
    prepared: dict[str, xarray.DataArray] = {}

    def model_variable(variable_key: str):
        if variable_key not in prepared:
            prepared[variable_key] = _convert_forecast_ssh_to_sla(
                challenger[variable_key],
                variable_key,
            )
        return prepared[variable_key]

    return {
        variable_key: (lambda key=variable_key: model_variable(key))
        for variable_key in variable_keys
    }


def _start_observation_slices(observations: xarray.Dataset) -> list[slice] | None:
    """The contiguous observation range of each start date, ``None`` when they are not sorted by start date."""
    first_days = observations[Dimension.FIRST_DAY_DATETIME.key()].values
    if (
        len(first_days) == 0
        or numpy.isnat(first_days).any()
        or (first_days[1:] < first_days[:-1]).any()
    ):
        return None
    edges = [
        0,
        *(numpy.flatnonzero(first_days[1:] != first_days[:-1]) + 1).tolist(),
        len(first_days),
    ]
    return [slice(begin, end) for begin, end in zip(edges[:-1], edges[1:])]


def class4_start_sums(
    observations_dataframe: pandas.DataFrame, variable_key: str
) -> pandas.DataFrame:
    """
    The sums the Class IV RMSD of ``variable_key`` is computed from, by start date, depth bin and lead day: the
    sum of the squared differences, the number of observations with a challenger value (``scored``), the number
    of observations (``count``) and the number of them without a challenger value (``missing``).
    """
    eligible = observations_dataframe.dropna(subset=["observation_value"])
    sums = (
        eligible.assign(
            sum_of_squares=(eligible["model_value"] - eligible["observation_value"])
            ** 2,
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
    )
    sums["variable"] = variable_key
    return sums[CLASS4_SUM_COLUMNS]


def class4_table_from_sums(
    sums: pandas.DataFrame, lead_days_count: int
) -> pandas.DataFrame:
    """
    The Class IV RMSD table of the start dates of ``sums``, summed in start date order, so that the sums of the
    start dates give the same table whether they come from one evaluation or from several, each on some of them.
    """
    if sums.empty:
        return pandas.DataFrame()
    totals = (
        sums.sort_values("first_day", kind="stable")
        .groupby(["variable", "depth_bin", "lead_day"], as_index=False, sort=True)[
            ["sum_of_squares", "scored", "count", "missing"]
        ]
        .sum()
    )
    scored = totals["scored"].to_numpy(dtype=float)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        totals["rmsd"] = numpy.where(
            scored > 0,
            numpy.sqrt(totals["sum_of_squares"].to_numpy() / scored),
            numpy.nan,
        )
    totals["count"] = totals["count"].astype(int)
    totals["missing"] = totals["missing"].astype(int)
    return format_class4_results(
        totals[["variable", "depth_bin", "lead_day", "rmsd", "count", "missing"]],
        lead_days_count,
    )


def _class4_sums_by_start(
    start_observations_datasets: Iterable[xarray.Dataset],
    variable_keys: list[str],
    lead_days_count: int,
    population_layers,
    model_variables: dict,
) -> pandas.DataFrame:
    sums = []
    # The observation table of the next variable (or start date) is prepared while the challenger is
    # interpolated at the current one.
    prepared_observations = _observations_by_start_and_variable(
        start_observations_datasets, variable_keys, lead_days_count, population_layers
    )
    for variable_key, observations_dataframe in _read_ahead(
        prepared_observations, _class4_observations_ahead()
    ):
        observations_dataframe = _with_model_values(
            observations_dataframe, model_variables[variable_key]
        )
        if observations_dataframe is not None:
            sums.append(class4_start_sums(observations_dataframe, variable_key))
        del observations_dataframe
    reset_class4_observations_cache()
    return (
        pandas.concat(sums, ignore_index=True)
        if sums
        else pandas.DataFrame(columns=CLASS4_SUM_COLUMNS)
    )


def _start_slices_observations(
    observations: xarray.Dataset, start_slices: list[slice]
) -> Iterator[xarray.Dataset]:
    observation_dimension = observations[Dimension.TIME.key()].dims[0]
    return (
        observations.isel({observation_dimension: start_slice})
        for start_slice in start_slices
    )


def _class4_by_variable(
    observations: xarray.Dataset,
    variable_keys: list[str],
    lead_days_count: int,
    population_layers,
    model_variables: dict,
) -> list[pandas.DataFrame]:
    tables = []
    for variable_key in variable_keys:
        observations_dataframe = _matched_observations(
            observations,
            variable_key,
            lead_days_count,
            population_layers,
            model_variables[variable_key],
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
    """
    The Class IV RMSD table and, when ``keep_sums`` is set, the sums by start date it is computed from
    (``class4_start_sums``).

    The table is reduced one variable at a time, so only one variable's observations are held. Kept sums are
    computed one start date at a time when the observations are sorted by start date, so that the memory does not
    grow with the number of start dates; the table is then computed from them (``class4_table_from_sums``).
    """
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[
        Dimension.LEAD_DAY_INDEX.key()
    ]
    population_layers = class4_population_layers(ocean_mask)
    variable_keys = [variable.key() for variable in variables]
    model_variables = _model_variables(challenger_dataset, variable_keys)
    if keep_sums:
        start_slices = _start_observation_slices(reference_dataset)
        sums = _class4_sums_by_start(
            (
                _start_slices_observations(reference_dataset, start_slices)
                if start_slices
                else [reference_dataset]
            ),
            variable_keys,
            lead_days_count,
            population_layers,
            model_variables,
        )
        return class4_table_from_sums(sums, lead_days_count), sums
    all_results = _class4_by_variable(
        reference_dataset,
        variable_keys,
        lead_days_count,
        population_layers,
        model_variables,
    )
    if not all_results:
        return pandas.DataFrame(), None
    return (
        format_class4_results(
            pandas.concat(all_results, ignore_index=True), lead_days_count
        ),
        None,
    )


def class4_rmsd_and_sums_by_start(
    challenger_dataset: xarray.Dataset,
    start_reference_datasets: Iterable[xarray.Dataset],
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
    keep_sums: bool,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
    """
    ``class4_rmsd_and_sums`` with the observations given one start date at a time, in increasing start date
    order, each opened only when it is used, so that the observations of every start date are never held at once.
    The table is computed from the sums by start date, which are returned when ``keep_sums`` is set.
    """
    reset_class4_observations_cache()
    lead_days_count = rename_dataset_with_standard_names(challenger_dataset).sizes[
        Dimension.LEAD_DAY_INDEX.key()
    ]
    variable_keys = [variable.key() for variable in variables]
    sums = _class4_sums_by_start(
        start_reference_datasets,
        variable_keys,
        lead_days_count,
        class4_population_layers(ocean_mask),
        _model_variables(challenger_dataset, variable_keys),
    )
    return class4_table_from_sums(sums, lead_days_count), (sums if keep_sums else None)


def rmsd_class4_validation(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
) -> pandas.DataFrame:
    table, _ = class4_rmsd_and_sums(
        challenger_dataset, reference_dataset, ocean_mask, variables, keep_sums=False
    )
    return table
