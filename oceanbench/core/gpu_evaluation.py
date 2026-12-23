# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
All the score tables with the fields on the GPU.

The metrics are the ones of the evaluation without a GPU, cut into tasks: the Class IV scores of a start, its drift
against a reference, and the gridded scores of the lead days that are stored together, for the variables that are
needed together. Each process does one task after the other. Threads would not do: Python runs one of them at a time
in a process.
"""

import multiprocessing
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from functools import lru_cache, partial
from itertools import chain
from math import ceil
from types import ModuleType
from typing import NamedTuple

import cloudpickle
import dask
import numpy
import pandas
import xarray

from oceanbench.core import metrics, rmsd
from oceanbench.core.arrays import gpu_memory, limit_gpu_memory, on_cpu, on_gpu, read_on_gpu
from oceanbench.core.classIV import class4_table_from_sums
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import DepthLevel, Dimension, Variable
from oceanbench.core.derived_quantities import compute_geostrophic_currents, compute_mixed_layer_depth
from oceanbench.core.gpu_reading import reading_on_gpu
from oceanbench.core.lagrangian_support import mean_weekly_lagrangian_deviations
from oceanbench.core.lagrangian_trajectory import lagrangian_score_table, seeding_surface_ocean_mask
from oceanbench.core.mixed_layer_depth import MAXIMUM_MIXED_LAYER_DEPTH
from oceanbench.core.regions import RegionLike, subset_dataset_to_region
from oceanbench.core.runtime_configuration import (
    RuntimeConfiguration,
    current_runtime_configuration,
    set_runtime_configuration,
)
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
)

_LARGEST_NUMBER_OF_PROCESSES = 8
_LARGEST_NUMBER_OF_DASK_THREADS = 32
# Shares of the memory of one process on the GPU. The calculations take the rest.
_MEMORY_OF_THE_FIELDS = 0.55
_MEMORY_OF_THE_DASK_THREADS = 0.2
# A density takes about five times the memory of its temperature and salinity while it is computed.
_MEMORY_OF_THE_FIELDS_OF_A_DENSITY = 0.05
# What CUDA and nvCOMP take in each process, beside the memory of the arrays.
_BYTES_OF_THE_LIBRARIES = 600 * 10**6

_CHALLENGER = "challenger"
_REFERENCES = {
    "glorys_reanalysis": metrics._glorys_reanalysis_reference,
    "glo12_analysis": metrics._glo12_analysis_reference,
}
_SCORED_VARIABLES = {
    "variables": metrics._SCORED_OCEAN_VARIABLES,
    "mixed_layer_depth": [Variable.MIXED_LAYER_DEPTH],
    "geostrophic_currents": [
        Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY,
        Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY,
    ],
}
# The variables that a task reads, and the quantities that it scores with them.
_GRIDDED_TASKS = [
    ([Variable.SEA_WATER_POTENTIAL_TEMPERATURE, Variable.SEA_WATER_SALINITY], ["variables", "mixed_layer_depth"]),
    ([Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID], ["variables", "geostrophic_currents"]),
    ([Variable.NORTHWARD_SEA_WATER_VELOCITY], ["variables"]),
    ([Variable.EASTWARD_SEA_WATER_VELOCITY], ["variables"]),
]


class _Evaluation(NamedTuple):
    region: RegionLike
    last_start_date: date
    runtime_configuration: RuntimeConfiguration
    process_memory: int


@lru_cache(maxsize=2)
def _datasets(start: bytes) -> dict[str, xarray.Dataset]:
    return cloudpickle.loads(start)


def _at_depths(dataset: xarray.Dataset, depths: list[float]) -> xarray.Dataset:
    depth_key = Dimension.DEPTH.key()
    levels = numpy.unique(dataset.indexes[depth_key].get_indexer(depths, method="nearest"))
    return dataset.isel({depth_key: levels})


def _fields_to_read(dataset: xarray.Dataset, variables: list[Variable], depths: list[float]) -> xarray.Dataset:
    dataset, depth_key = rename_dataset_with_standard_names(dataset), Dimension.DEPTH.key()
    return _at_depths(rmsd._select_variables(dataset, variables).assign_coords({depth_key: dataset[depth_key]}), depths)


def _depths_of_the_mixed_layer(dataset: xarray.Dataset) -> numpy.ndarray:
    depths = dataset[Dimension.DEPTH.key()].values
    return depths[depths <= MAXIMUM_MIXED_LAYER_DEPTH]


def _lead_days_stored_together(datasets: Iterable[xarray.Dataset]) -> int:
    chunks = (rmsd._chunks_by_dimension(array) for dataset in datasets for array in dataset.values())
    return max(max(sizes[Dimension.LEAD_DAY_INDEX.key()]) for sizes in chunks)


def _tasks(challenger_dataset: xarray.Dataset, region: RegionLike) -> Iterator[tuple]:
    """The function and the arguments of each task, in the same order for each start: the longest tasks come first."""
    first_day_key, lead_day_key = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    first_start = None
    for position in range(challenger_dataset.sizes[first_day_key]):
        start_dataset = challenger_dataset.isel({first_day_key: slice(position, position + 1)})
        datasets = {_CHALLENGER: dask.optimize(start_dataset)[0]} | {
            name: subset_dataset_to_region(reference_of(subset_dataset_to_region(start_dataset, region)), region)
            for name, reference_of in _REFERENCES.items()
        }
        start = cloudpickle.dumps(datasets)
        first_start = first_start or start
        yield _class4_sums, start
        for metric_name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
            yield _drift, start, first_start, metric_name
        days_together = _lead_days_stored_together(datasets.values())
        for lead_day in range(0, challenger_dataset.sizes[lead_day_key], days_together):
            for variables, quantities in _GRIDDED_TASKS:
                yield _gridded_scores, start, slice(lead_day, lead_day + days_together), variables, quantities


def _class4_sums(evaluation: _Evaluation, start: bytes) -> tuple[pandas.DataFrame, metrics.Class4StartSums | None]:
    return metrics.class4_rmsd_and_sums_compared_to_observations(
        on_gpu(_datasets(start)[_CHALLENGER]), evaluation.region, evaluation.last_start_date
    )


def _drift(evaluation: _Evaluation, start: bytes, first_start: bytes, metric_name: str) -> tuple[numpy.ndarray, ...]:
    surface_ocean_mask = seeding_surface_ocean_mask(on_gpu(_datasets(first_start)[_CHALLENGER]))
    return metrics.lagrangian_metric_with_start_deviations(
        metric_name, on_gpu(_datasets(start)[_CHALLENGER]), evaluation.region, surface_ocean_mask
    )[1].by_start


def _latitude_bands(dataset: xarray.Dataset, largest_bytes: float) -> list[xarray.Dataset]:
    latitude_key = Dimension.LATITUDE.key()
    rows = ceil(dataset.sizes[latitude_key] / ceil(dataset.nbytes / largest_bytes))
    return [dataset.isel({latitude_key: slice(row, row + rows)}) for row in range(0, dataset.sizes[latitude_key], rows)]


def _scored_quantity(quantity: str, fields: xarray.Dataset, process_memory: int) -> xarray.Dataset:
    if quantity == "mixed_layer_depth":
        bands = _latitude_bands(fields, _MEMORY_OF_THE_FIELDS_OF_A_DENSITY * process_memory)
        return xarray.concat(map(compute_mixed_layer_depth, bands), Dimension.LATITUDE.key())
    if quantity == "geostrophic_currents":
        return compute_geostrophic_currents(fields).compute()
    return _at_depths(fields, [level.value for level in DepthLevel])


def _scored_quantities(
    lazy_fields: xarray.Dataset, quantities: list[str], process_memory: int
) -> dict[str, xarray.Dataset]:
    """The chunks of a field are read again for each band. There is one band, except for the finest grids."""

    def quantities_of_band(lazy_band: xarray.Dataset) -> list[xarray.Dataset]:
        fields = read_on_gpu(lazy_band)
        return [_scored_quantity(quantity, fields, process_memory) for quantity in quantities]

    bands = map(quantities_of_band, _latitude_bands(lazy_fields, _MEMORY_OF_THE_FIELDS * process_memory))
    return {
        quantity: xarray.concat(datasets, Dimension.LATITUDE.key())
        for quantity, datasets in zip(quantities, zip(*bands))
    }


def _scores(
    challenger_dataset: xarray.Dataset, reference_dataset: xarray.Dataset, variables: list[Variable]
) -> tuple[xarray.Dataset, xarray.Dataset]:
    inputs = rmsd._prepared_rmsd_inputs(challenger_dataset, reference_dataset, variables, metrics.ocean_mask())
    depth_key = Dimension.DEPTH.key()

    def scores_of_depths(function: Callable) -> xarray.Dataset:
        """One depth after the other, because the calculation takes several times the memory of its fields."""
        has_depths = rmsd._has_depths(inputs.challenger_dataset, variables[0].key())
        depths = range(inputs.challenger_dataset.sizes[depth_key]) if has_depths else []
        selections = [{depth_key: slice(depth, depth + 1)} for depth in depths] or [{}]
        scores = [
            on_cpu(
                function(
                    inputs.challenger_dataset.isel(selection),
                    inputs.reference_dataset.isel(selection),
                    inputs.challenger_ocean_mask.isel(selection, missing_dims="ignore"),
                )
            )
            for selection in selections
        ]
        return xarray.concat(scores, depth_key) if has_depths else scores[0]

    return scores_of_depths(rmsd._rmsd_by_start), scores_of_depths(rmsd._missing_fractions_by_forecast)


def _gridded_scores(
    evaluation: _Evaluation, start: bytes, lead_days: slice, variables: list[Variable], quantities: list[str]
) -> dict[tuple[str, str], tuple[xarray.Dataset, xarray.Dataset]]:
    datasets = _datasets(start)
    datasets = datasets | {_CHALLENGER: subset_dataset_to_region(datasets[_CHALLENGER], evaluation.region)}
    depths = [level.value for level in DepthLevel]
    if "mixed_layer_depth" in quantities:
        depths = [*depths, *_depths_of_the_mixed_layer(datasets[_CHALLENGER])]
    scored = {
        name: _scored_quantities(
            _fields_to_read(dataset.isel({Dimension.LEAD_DAY_INDEX.key(): lead_days}), variables, depths),
            quantities,
            evaluation.process_memory,
        )
        for name, dataset in datasets.items()
    }
    return {
        (quantity, reference): _scores(
            scored[_CHALLENGER][quantity],
            scored[reference][quantity],
            variables if quantity == "variables" else _SCORED_VARIABLES[quantity],
        )
        for quantity in quantities
        for reference in _REFERENCES
    }


def _joined(datasets: list[xarray.Dataset], starts_count: int, lead_days_count: int) -> xarray.Dataset:
    first_day_key, lead_day_key = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    parts_count = len(datasets) // starts_count
    starts = [
        xarray.concat(datasets[first : first + parts_count], lead_day_key).assign_coords(
            {lead_day_key: range(lead_days_count)}
        )
        for first in range(0, len(datasets), parts_count)
    ]
    return xarray.concat(starts, first_day_key)


def _gridded_tables(scores: list[dict], starts_count: int, lead_days_count: int) -> dict[str, pandas.DataFrame]:
    def table(quantity: str, reference: str) -> pandas.DataFrame:
        scores_by_variables = [
            [task_scores[quantity, reference] for task_scores in scores[position :: len(_GRIDDED_TASKS)]]
            for position, (_, quantities) in enumerate(_GRIDDED_TASKS)
            if quantity in quantities
        ]
        rmsd_by_start, missing_fractions = (
            xarray.merge([_joined(datasets, starts_count, lead_days_count) for datasets in datasets_by_variables])
            for datasets_by_variables in zip(*(zip(*variable_scores) for variable_scores in scores_by_variables))
        )
        return rmsd._to_pretty_dataframe(
            rmsd._mean_over_starts(rmsd_by_start),
            _SCORED_VARIABLES[quantity],
            rmsd.missing_fractions_over_forecasts(missing_fractions),
        )

    return {
        f"rmsd_of_{quantity}_compared_to_{reference}": table(quantity, reference)
        for quantity in _SCORED_VARIABLES
        for reference in _REFERENCES
    }


def _class4_table(
    results: list[tuple[pandas.DataFrame, metrics.Class4StartSums | None]], lead_days_count: int
) -> pandas.DataFrame:
    messages = [table for table, sums in results if sums is None]
    if messages:
        return messages[0]
    return class4_table_from_sums(metrics.joined_class4_sums([sums for _, sums in results]), lead_days_count)


def _grid_bytes(challenger_dataset: xarray.Dataset) -> int:
    """One field in double precision."""
    sizes = rename_dataset_with_standard_names(challenger_dataset).sizes
    return sizes[Dimension.LATITUDE.key()] * sizes[Dimension.LONGITUDE.key()] * numpy.dtype("f8").itemsize


def _number_of_processes(challenger_dataset: xarray.Dataset, memory: int) -> int:
    """The largest fields of a task are the temperature and the salinity of the mixed layer, in one dataset."""
    fields_bytes = 2 * _depths_of_the_mixed_layer(challenger_dataset).size * _grid_bytes(challenger_dataset)
    process_bytes = fields_bytes / _MEMORY_OF_THE_FIELDS + _BYTES_OF_THE_LIBRARIES
    return min(max(int(memory // process_bytes), 1), _LARGEST_NUMBER_OF_PROCESSES)


def _number_of_dask_threads(challenger_dataset: xarray.Dataset, process_memory: int) -> int:
    """Each thread decodes one field, which takes about three times the field in double precision."""
    threads_memory = _MEMORY_OF_THE_DASK_THREADS * process_memory
    threads_count = int(threads_memory // (3 * _grid_bytes(challenger_dataset)))
    return min(max(threads_count, 1), _LARGEST_NUMBER_OF_DASK_THREADS)


def _result_of_task(evaluation: _Evaluation, task: tuple):
    function, start, *arguments = task
    set_runtime_configuration(evaluation.runtime_configuration)
    metrics.ocean_mask()
    limit_gpu_memory(evaluation.process_memory)
    threads_count = _number_of_dask_threads(_datasets(start)[_CHALLENGER], evaluation.process_memory)
    with reading_on_gpu(), ThreadPoolExecutor(threads_count) as threads, dask.config.set(pool=threads):
        return function(evaluation, start, *arguments)


@contextmanager
def _processes(count: int) -> Iterator[ProcessPoolExecutor]:
    """
    New processes run the main script again, which would start a second evaluation. An empty script takes its place.

    They are copies of a process that has imported this file and has not used the GPU.
    """
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload([__name__])
    main_script = sys.modules["__main__"]
    sys.modules["__main__"] = ModuleType("__main__")
    try:
        with ProcessPoolExecutor(count, mp_context=context) as processes:
            yield processes
    finally:
        sys.modules["__main__"] = main_script


def metric_tables_on_gpu(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    """The challenger must have been opened inside `reading_on_gpu`."""
    memory = gpu_memory()
    processes_count = _number_of_processes(challenger_dataset, memory)
    start_dates = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    evaluation = _Evaluation(
        region=region,
        last_start_date=pandas.Timestamp(start_dates[-1]).date(),
        runtime_configuration=current_runtime_configuration(),
        process_memory=memory // processes_count - _BYTES_OF_THE_LIBRARIES,
    )
    with _processes(processes_count) as processes:
        results = list(processes.map(partial(_result_of_task, evaluation), _tasks(challenger_dataset, region)))
    tasks_by_start = len(results) // len(start_dates)
    class4_results, *drifts = (results[position::tasks_by_start] for position in range(1 + len(_REFERENCES)))
    gridded_scores = [scores for position, scores in enumerate(results) if position % tasks_by_start > len(_REFERENCES)]
    tables = {
        CLASS4_METRIC_FUNCTION_NAME: _class4_table(class4_results, lead_days_count),
        **{
            name: lagrangian_score_table(
                mean_weekly_lagrangian_deviations(list(chain.from_iterable(by_start))), lead_days_count
            )
            for name, by_start in zip(LAGRANGIAN_METRIC_FUNCTION_NAMES, drifts)
        },
        **_gridded_tables(gridded_scores, len(start_dates), lead_days_count),
    }
    return {name: tables[name] for name in METRIC_FUNCTION_NAMES}
