# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
All the score tables with the fields on the GPU.

The metrics are the ones of the evaluation without a GPU, cut into tasks: the drift of a start against a reference, and
the other scores of the lead days that are stored together, for the variables that are needed together. Each process
does one task after the other. Threads would not do: Python runs one of them at a time in a process.
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from functools import lru_cache, partial
from itertools import chain
from math import ceil
from typing import NamedTuple

import cloudpickle
import dask
import numpy
import pandas
import xarray

from oceanbench.core import metrics, rmsd
from oceanbench.core.arrays import gpu_memory, limit_gpu_memory, on_cpu, on_gpu, read_on_gpu
from oceanbench.core.classIV import class4_table_from_sums
from oceanbench.core.classIV_support import VELOCITY_TARGET_DEPTH_METERS, _bracketing_level_indices
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import DEPTH_BINS_DEFAULT, DepthLevel, Dimension, Variable
from oceanbench.core.derived_quantities import compute_geostrophic_currents, compute_mixed_layer_depth
from oceanbench.core.gpu_reading import reading_on_gpu
from oceanbench.core.lagrangian_support import mean_weekly_lagrangian_deviations
from oceanbench.core.lagrangian_trajectory import lagrangian_score_table, seeding_surface_ocean_mask
from oceanbench.core.mixed_layer_depth import MAXIMUM_MIXED_LAYER_DEPTH
from oceanbench.core.processes import number_of_processes, started_processes
from oceanbench.core.reference_depths import nearest_reference_levels
from oceanbench.core.reference_mixed_layer_depth import saved_mixed_layer_depth
from oceanbench.core.regions import RegionLike, subset_dataset_to_region
from oceanbench.core.resolution import QUARTER_DEGREE_SPACING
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
from oceanbench.core.sharding import joined_class4_sums

_LARGEST_NUMBER_OF_PROCESSES = 8
_HOST_MEMORY_OF_A_PROCESS = 2 * 10**9
_FIELDS_IN_HOST_MEMORY_OF_A_PROCESS = 18
_LARGEST_NUMBER_OF_DASK_THREADS = 32
# Shares of the memory of one process on the GPU. The calculations take the rest.
_MEMORY_OF_THE_FIELDS = 0.75
_SMALLEST_MEMORY_OF_A_BAND = 0.1
_MEMORY_OF_THE_DASK_THREADS = 0.2
# A density takes about five times the memory of its temperature and salinity while it is computed.
_MEMORY_OF_THE_FIELDS_OF_A_DENSITY = 0.04
# What CUDA takes in each process, beside the memory of the arrays.
_BYTES_OF_THE_LIBRARIES = 600 * 10**6

_CHALLENGER = "challenger"
_CLASS4 = "class4"
_REFERENCES = {
    "glorys_reanalysis": metrics.glorys_reanalysis_dataset,
    "glo12_analysis": metrics.glo12_analysis_dataset,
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
    (
        [
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
            Variable.NORTHWARD_SEA_WATER_VELOCITY,
            Variable.EASTWARD_SEA_WATER_VELOCITY,
        ],
        ["variables", "geostrophic_currents"],
    ),
]
_SCORED_DEPTHS = [level.value for level in DepthLevel]


class _Evaluation(NamedTuple):
    region: RegionLike
    last_start_date: date
    lead_days_count: int
    runtime_configuration: RuntimeConfiguration
    process_memory: int


class _Start(NamedTuple):
    datasets: dict[str, xarray.Dataset]
    saved_mixed_layer_depths: dict[str, xarray.Dataset | None] = {}


@lru_cache(maxsize=2)
def _loaded(start: bytes) -> _Start:
    return cloudpickle.loads(start)


def _at_depths(dataset: xarray.Dataset, depths: list[float]) -> xarray.Dataset:
    """Depths that follow each other are not copied, because all the depths of a 1/36 degree field take 20 GB."""
    depth_key = Dimension.DEPTH.key()
    levels = numpy.unique(dataset.indexes[depth_key].get_indexer(depths, method="nearest"))
    together = slice(levels[0], levels[-1] + 1)
    return dataset.isel({depth_key: together if levels.size == together.stop - together.start else levels})


def _fields_to_read(dataset: xarray.Dataset, variables: list[Variable], depths: list[float]) -> xarray.Dataset:
    dataset, depth_key = rename_dataset_with_standard_names(dataset), Dimension.DEPTH.key()
    return _at_depths(rmsd._select_variables(dataset, variables).assign_coords({depth_key: dataset[depth_key]}), depths)


def _depths_of_the_mixed_layer(dataset: xarray.Dataset, challenger_dataset: xarray.Dataset) -> numpy.ndarray:
    """The depths of the dataset that are the nearest to those of the challenger, as in the usual evaluation."""
    depth_key = Dimension.DEPTH.key()
    depths = nearest_reference_levels(dataset, challenger_dataset[depth_key].values)[depth_key].values
    return depths[depths <= MAXIMUM_MIXED_LAYER_DEPTH]


def _depths_around_the_observations(dataset: xarray.Dataset, variables: list[Variable]) -> numpy.ndarray:
    """The currents are observed at one depth, the temperature and the salinity at any depth."""
    depths = numpy.sort(rename_dataset_with_standard_names(dataset)[Dimension.DEPTH.key()].values)
    if Variable.SEA_WATER_POTENTIAL_TEMPERATURE in variables:
        deepest_observation = max(bottom for _, bottom in DEPTH_BINS_DEFAULT.values())
        return depths[: numpy.searchsorted(depths, deepest_observation) + 1]
    return depths[numpy.unique(_bracketing_level_indices(depths, numpy.array([VELOCITY_TARGET_DEPTH_METERS])))]


def _tasks(challenger_dataset: xarray.Dataset, region: RegionLike, lead_days_together: int) -> Iterator[tuple]:
    """The function and the arguments of each task, in the same order for each start: the longest tasks come first."""
    first_day_key, lead_day_key = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    first_start = None
    for position in range(challenger_dataset.sizes[first_day_key]):
        start_dataset = challenger_dataset.isel({first_day_key: slice(position, position + 1)})
        with dask.config.set({"optimization.fuse.active": False}):
            challenger = {_CHALLENGER: dask.optimize(start_dataset)[0]}
        start = cloudpickle.dumps(_Start(challenger))
        first_start = first_start or start
        for metric_name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
            yield _drift, start, first_start, metric_name
        regional_dataset = subset_dataset_to_region(start_dataset, region)
        references = {
            name: subset_dataset_to_region(reference_of(regional_dataset), region)
            for name, reference_of in _REFERENCES.items()
        }
        depths = regional_dataset[Dimension.DEPTH.key()].values
        saved_mixed_layer_depths = {
            name: saved_mixed_layer_depth(name, reference, depths, compute_mixed_layer_depth)
            for name, reference in references.items()
        }
        start = cloudpickle.dumps(_Start(challenger | references, saved_mixed_layer_depths))
        for lead_day in range(0, challenger_dataset.sizes[lead_day_key], lead_days_together):
            for variables, quantities in _GRIDDED_TASKS:
                yield _gridded_scores, start, slice(lead_day, lead_day + lead_days_together), variables, quantities


def _class4_sums(
    evaluation: _Evaluation, challenger_dataset: xarray.Dataset, first_lead_day: int, variables: list[Variable]
) -> tuple[pandas.DataFrame, metrics.Class4StartSums | None]:
    """The lead days of a task are scored as a shorter forecast that starts later."""
    first_day_key, lead_day_key = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    days_before = numpy.timedelta64(first_lead_day, "D")
    lead_days_count = challenger_dataset.sizes[lead_day_key]
    table, class4_sums = metrics.class4_rmsd_and_sums_compared_to_observations(
        challenger_dataset.assign_coords(
            {first_day_key: challenger_dataset[first_day_key] + days_before, lead_day_key: range(lead_days_count)}
        ),
        evaluation.region,
        evaluation.last_start_date + timedelta(days=evaluation.lead_days_count - lead_days_count),
        [variable for variable in metrics._CLASS4_VARIABLES if variable in variables],
    )
    if class4_sums is None:
        return table, None
    sums = class4_sums.sums
    first_days, lead_days = sums["first_day"] - days_before, sums["lead_day"] + first_lead_day
    return table, replace(class4_sums, sums=sums.assign(first_day=first_days, lead_day=lead_days))


def _drift(evaluation: _Evaluation, start: bytes, first_start: bytes, metric_name: str) -> tuple[numpy.ndarray, ...]:
    surface_ocean_mask = seeding_surface_ocean_mask(on_gpu(_loaded(first_start).datasets[_CHALLENGER]))
    return metrics.lagrangian_metric_with_start_deviations(
        metric_name, on_gpu(_loaded(start).datasets[_CHALLENGER]), evaluation.region, surface_ocean_mask
    )[1].by_start


def _latitude_bands(dataset: xarray.Dataset, largest_bytes: float) -> list[xarray.Dataset]:
    latitude_key = Dimension.LATITUDE.key()
    rows = ceil(dataset.sizes[latitude_key] / ceil(dataset.nbytes / largest_bytes))
    return [dataset.isel({latitude_key: slice(row, row + rows)}) for row in range(0, dataset.sizes[latitude_key], rows)]


def _mixed_layer_depth(fields: xarray.Dataset, process_memory: int) -> xarray.Dataset:
    bands = _latitude_bands(fields, _MEMORY_OF_THE_FIELDS_OF_A_DENSITY * process_memory)
    return xarray.concat(map(compute_mixed_layer_depth, bands), Dimension.LATITUDE.key())


def _scored_quantity(quantity: str, fields: xarray.Dataset, process_memory: int) -> xarray.Dataset:
    if quantity == "mixed_layer_depth":
        return _mixed_layer_depth(fields, process_memory)
    if quantity == "geostrophic_currents":
        return compute_geostrophic_currents(fields).compute()
    return fields


def _scored_quantities(
    lazy_fields: xarray.Dataset, depths: dict[str, list[float]], largest_bytes: float, process_memory: int
) -> dict[str, xarray.Dataset]:
    """
    The mixed layer needs many depths, which are read in bands of latitudes on the finest grids.

    The chunks of a field are then read again for each band.
    """
    if "mixed_layer_depth" not in depths or lazy_fields.nbytes <= largest_bytes:
        fields = read_on_gpu(lazy_fields)
        return {
            quantity: _scored_quantity(quantity, _at_depths(fields, quantity_depths), process_memory)
            for quantity, quantity_depths in depths.items()
        }
    lazy_bands = _latitude_bands(_at_depths(lazy_fields, depths["mixed_layer_depth"]), largest_bytes)
    bands = (_mixed_layer_depth(read_on_gpu(band), process_memory) for band in lazy_bands)
    lazy_quantities = {_CLASS4: on_gpu(_at_depths(lazy_fields, depths[_CLASS4]))} if _CLASS4 in depths else {}
    return lazy_quantities | {
        "variables": read_on_gpu(_at_depths(lazy_fields, depths["variables"])),
        "mixed_layer_depth": xarray.concat(bands, Dimension.LATITUDE.key()),
    }


@lru_cache(maxsize=1)
def _ocean_mask_on_gpu() -> xarray.DataArray:
    return on_gpu(metrics.ocean_mask())


def _at_scored_depth(dataset: xarray.Dataset, depth_level: DepthLevel) -> xarray.Dataset:
    lead_day_key = Dimension.LEAD_DAY_INDEX.key()
    return _at_depths(dataset, [depth_level.value]).assign_coords(
        {lead_day_key: range(dataset.sizes[lead_day_key]), Dimension.DEPTH.key(): [rmsd.DEPTH_LABELS[depth_level]]}
    )


def _scores(
    challenger_dataset: xarray.Dataset, reference_dataset: xarray.Dataset, variable: Variable
) -> tuple[xarray.Dataset, xarray.Dataset]:
    datasets = [
        dataset.drop_vars(set(dataset.data_vars) - {variable.key()})
        for dataset in (challenger_dataset, reference_dataset)
    ]
    ocean_mask = rmsd._ocean_mask_on_challenger_grid(_ocean_mask_on_gpu(), challenger_dataset)
    depth_key = Dimension.DEPTH.key()

    def scores_of_depth(depth_level: DepthLevel) -> tuple[xarray.Dataset, xarray.Dataset]:
        """One depth after the other, because the calculation takes several times the memory of its fields."""
        challenger, reference = (_at_scored_depth(dataset, depth_level) for dataset in datasets)
        fields = (
            challenger,
            rmsd._snap_reference_spatial_coordinates_to_challenger(challenger, reference),
            ocean_mask.sel({depth_key: [rmsd.DEPTH_LABELS[depth_level]]}),
        )
        return on_cpu(rmsd._rmsd_by_start(*fields)), on_cpu(rmsd._missing_fractions_by_forecast(*fields))

    if not rmsd._has_depths(challenger_dataset, variable.key()):
        return scores_of_depth(DepthLevel.SURFACE)
    rmsd_by_start, missing_fractions = zip(*map(scores_of_depth, DepthLevel))
    return xarray.concat(rmsd_by_start, depth_key), xarray.concat(missing_fractions, depth_key)


def _scores_of_variables(
    challenger_dataset: xarray.Dataset, reference_dataset: xarray.Dataset, variables: list[Variable]
) -> tuple[xarray.Dataset, xarray.Dataset]:
    scores = [_scores(challenger_dataset, reference_dataset, variable) for variable in variables]
    rmsd_by_start, missing_fractions = map(xarray.merge, zip(*scores))
    return rmsd_by_start, missing_fractions


def _gridded_scores(
    evaluation: _Evaluation, start: bytes, lead_days: slice, variables: list[Variable], quantities: list[str]
) -> dict:
    datasets, saved_mixed_layer_depths = _loaded(start)
    datasets = datasets | {_CHALLENGER: subset_dataset_to_region(datasets[_CHALLENGER], evaluation.region)}
    saved_quantities = {
        name: {"mixed_layer_depth": dataset.isel({Dimension.LEAD_DAY_INDEX.key(): lead_days})}
        for name, dataset in saved_mixed_layer_depths.items()
        if dataset is not None and "mixed_layer_depth" in quantities
    }
    depths = {
        name: {
            quantity: (
                _depths_of_the_mixed_layer(dataset, datasets[_CHALLENGER])
                if quantity == "mixed_layer_depth"
                else _SCORED_DEPTHS
            )
            for quantity in quantities
            if quantity not in saved_quantities.get(name, {})
        }
        for name, dataset in datasets.items()
    }
    depths[_CHALLENGER][_CLASS4] = _depths_around_the_observations(datasets[_CHALLENGER], variables)
    lazy_fields = {
        name: _fields_to_read(
            dataset.isel({Dimension.LEAD_DAY_INDEX.key(): lead_days}), variables, [*chain(*depths[name].values())]
        )
        for name, dataset in datasets.items()
    }
    kept_bytes = {name: _at_depths(fields, _SCORED_DEPTHS).nbytes for name, fields in lazy_fields.items()}
    largest_bytes = max(
        _MEMORY_OF_THE_FIELDS * evaluation.process_memory
        - kept_bytes[_CHALLENGER]
        - max(kept_bytes[reference] for reference in _REFERENCES),
        _SMALLEST_MEMORY_OF_A_BAND * evaluation.process_memory,
    )

    def scored_quantities(name: str) -> dict[str, xarray.Dataset]:
        saved = {quantity: read_on_gpu(dataset) for quantity, dataset in saved_quantities.get(name, {}).items()}
        return saved | _scored_quantities(lazy_fields[name], depths[name], largest_bytes, evaluation.process_memory)

    challenger_quantities = scored_quantities(_CHALLENGER)
    class4_sums = _class4_sums(evaluation, challenger_quantities.pop(_CLASS4), lead_days.start, variables)

    def scores_compared_to(reference: str) -> dict[tuple[str, str], tuple[xarray.Dataset, xarray.Dataset]]:
        """The fields of one reference leave the GPU before the next one is read."""
        reference_quantities = scored_quantities(reference)
        return {
            (quantity, reference): _scores_of_variables(
                challenger_quantities[quantity],
                reference_quantities[quantity],
                variables if quantity == "variables" else _SCORED_VARIABLES[quantity],
            )
            for quantity in quantities
        }

    scores = {key: scores for reference in _REFERENCES for key, scores in scores_compared_to(reference).items()}
    return scores | {_CLASS4: class4_sums}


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
    return class4_table_from_sums(joined_class4_sums([sums for _, sums in results]), lead_days_count)


def _grid_bytes(challenger_dataset: xarray.Dataset) -> int:
    """One field in double precision."""
    sizes = rename_dataset_with_standard_names(challenger_dataset).sizes
    return sizes[Dimension.LATITUDE.key()] * sizes[Dimension.LONGITUDE.key()] * numpy.dtype("f8").itemsize


def _smallest_memory(challenger_dataset: xarray.Dataset) -> float:
    """Two variables of two datasets at the scored depths, for one lead day."""
    return 4 * len(DepthLevel) * _grid_bytes(challenger_dataset) / _MEMORY_OF_THE_FIELDS


def _memory_of_a_lead_day(challenger_dataset: xarray.Dataset) -> float:
    """All the depths of one dataset are read at once, beside the fields at the scored depths."""
    variables, _ = _GRIDDED_TASKS[0]
    depths_count = _depths_around_the_observations(challenger_dataset, variables).size
    all_depths_memory = len(variables) * depths_count * _grid_bytes(challenger_dataset) / _MEMORY_OF_THE_FIELDS
    return all_depths_memory + _smallest_memory(challenger_dataset)


def _lead_days_stored_together(challenger_dataset: xarray.Dataset) -> int:
    """The references hold all the lead days in one chunk at 1/4 degree, and one lead day at 1/12 degree."""
    lead_day_key = Dimension.LEAD_DAY_INDEX.key()
    latitudes = rename_dataset_with_standard_names(challenger_dataset)[Dimension.LATITUDE.key()].values
    if abs(latitudes[1] - latitudes[0]) > 0.9 * QUARTER_DEGREE_SPACING:
        return challenger_dataset.sizes[lead_day_key]
    return max(max(rmsd._chunks_by_dimension(array)[lead_day_key]) for array in challenger_dataset.values())


def _number_of_processes(memory: int, task_memory: float, grid_bytes: int) -> int:
    processes_on_the_gpu = int(memory // (task_memory + _BYTES_OF_THE_LIBRARIES))
    return number_of_processes(
        min(processes_on_the_gpu, _LARGEST_NUMBER_OF_PROCESSES),
        _HOST_MEMORY_OF_A_PROCESS + _FIELDS_IN_HOST_MEMORY_OF_A_PROCESS * grid_bytes,
    )


def _number_of_dask_threads(challenger_dataset: xarray.Dataset, process_memory: int) -> int:
    """Each thread decodes one field, which takes about twice the field in double precision."""
    threads_memory = _MEMORY_OF_THE_DASK_THREADS * process_memory
    threads_count = int(threads_memory // (2.1 * _grid_bytes(challenger_dataset)))
    return min(max(threads_count, 1), _LARGEST_NUMBER_OF_DASK_THREADS)


def _result_of_task(evaluation: _Evaluation, task: tuple):
    function, start, *arguments = task
    set_runtime_configuration(evaluation.runtime_configuration)
    metrics.ocean_mask()
    limit_gpu_memory(evaluation.process_memory)
    threads_count = _number_of_dask_threads(_loaded(start).datasets[_CHALLENGER], evaluation.process_memory)
    with reading_on_gpu(), ThreadPoolExecutor(threads_count) as threads, dask.config.set(pool=threads):
        return function(evaluation, start, *arguments)


def metric_tables_on_gpu(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    """The challenger must have been opened inside `reading_on_gpu`."""
    memory = gpu_memory()
    regional_dataset = subset_dataset_to_region(challenger_dataset, region)
    smallest_memory = _smallest_memory(regional_dataset) + _BYTES_OF_THE_LIBRARIES
    if memory < smallest_memory:
        raise RuntimeError(
            f"This grid needs {smallest_memory / 1e9:.1f} GB of GPU memory, and {memory / 1e9:.1f} GB are free."
            " The evaluation without the GPU option needs none."
        )
    lead_day_memory = _memory_of_a_lead_day(regional_dataset)
    lead_days_together = min(_lead_days_stored_together(challenger_dataset), max(int(memory // lead_day_memory), 1))
    processes_count = _number_of_processes(memory, lead_days_together * lead_day_memory, _grid_bytes(regional_dataset))
    start_dates = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    evaluation = _Evaluation(
        region=region,
        last_start_date=pandas.Timestamp(start_dates[-1]).date(),
        lead_days_count=lead_days_count,
        runtime_configuration=current_runtime_configuration(),
        process_memory=memory // processes_count - _BYTES_OF_THE_LIBRARIES,
    )
    # A new process needs seconds to start CUDA.
    with started_processes(processes_count, __name__, tasks_of_a_process=None) as processes:
        tasks = _tasks(challenger_dataset, region, lead_days_together)
        results = list(processes.map(partial(_result_of_task, evaluation), tasks))
    tasks_by_start = len(results) // len(start_dates)
    drifts = [results[position::tasks_by_start] for position in range(len(_REFERENCES))]
    scores = [result for position, result in enumerate(results) if position % tasks_by_start >= len(_REFERENCES)]
    tables = {
        CLASS4_METRIC_FUNCTION_NAME: _class4_table([task_scores[_CLASS4] for task_scores in scores], lead_days_count),
        **{
            name: lagrangian_score_table(
                mean_weekly_lagrangian_deviations(list(chain.from_iterable(by_start))), lead_days_count
            )
            for name, by_start in zip(LAGRANGIAN_METRIC_FUNCTION_NAMES, drifts)
        },
        **_gridded_tables(scores, len(start_dates), lead_days_count),
    }
    return {name: tables[name] for name in METRIC_FUNCTION_NAMES}
