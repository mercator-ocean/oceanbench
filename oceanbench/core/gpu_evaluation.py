# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
All the score tables with the fields on the GPU.

The metrics are the ones of the evaluation without a GPU, in another order: the fields of the lead days that are
stored together give all the gridded scores of these days, while the observations and the drift go on beside them.
"""

import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import chain
from math import ceil
from threading import Lock
from typing import NamedTuple

import dask
import numpy
import pandas
import xarray

from oceanbench.core import metrics, rmsd
from oceanbench.core.arrays import gpu_memory, on_cpu, on_gpu
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import DepthLevel, Dimension, Variable
from oceanbench.core.derived_quantities import compute_geostrophic_currents, compute_mixed_layer_depth
from oceanbench.core.mixed_layer_depth import MAXIMUM_MIXED_LAYER_DEPTH
from oceanbench.core.regions import RegionLike, subset_dataset_to_region
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
)

_LARGEST_NUMBER_OF_DASK_THREADS = 32
_LARGEST_NUMBER_OF_SCORES_AT_ONCE = 16
# Shares of the memory of the GPU. The calculations take the rest.
_MEMORY_OF_THE_SCORED_FIELDS = 0.5
_MEMORY_OF_THE_DASK_THREADS = 0.2
# Points of the grid whose densities are computed together, at all the depths.
_POINTS_AT_ONCE = 512 * 4320
_ONE_CALCULATION_AT_A_TIME = Lock()
_THREAD_TURN_SECONDS = 0.0001

_CHALLENGER = "challenger"
_REFERENCES = {
    "glorys_reanalysis": metrics._glorys_reanalysis_reference,
    "glo12_analysis": metrics._glo12_analysis_reference,
}
_SCORED_QUANTITIES = [
    *(("variables", [variable]) for variable in metrics._SCORED_OCEAN_VARIABLES),
    ("mixed_layer_depth", [Variable.MIXED_LAYER_DEPTH]),
    (
        "geostrophic_currents",
        [Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY, Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY],
    ),
]
_FIELDS_TO_READ = {
    "mixed_layer_depth": [Variable.SEA_WATER_POTENTIAL_TEMPERATURE, Variable.SEA_WATER_SALINITY],
    "geostrophic_currents": [Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID],
}


class _Task(NamedTuple):
    quantity: str
    variables: list[Variable]
    lazy_fields: dict[str, xarray.Dataset]


def _fields_to_read(
    dataset: xarray.Dataset, quantity: str, variables: list[Variable], mixed_layer_depths: list[float]
) -> xarray.Dataset:
    dataset, depth_key = rename_dataset_with_standard_names(dataset), Dimension.DEPTH.key()
    depths = mixed_layer_depths if quantity == "mixed_layer_depth" else [level.value for level in DepthLevel]
    levels = numpy.unique(dataset.indexes[depth_key].get_indexer(depths, method="nearest"))
    fields = rmsd._select_variables(dataset, _FIELDS_TO_READ.get(quantity, variables))
    return fields.assign_coords({depth_key: dataset[depth_key]}).isel({depth_key: levels})


def _lead_days_stored_together(datasets: Iterable[xarray.Dataset]) -> int:
    chunks = (rmsd._chunks_by_dimension(array) for dataset in datasets for array in dataset.values())
    return max(max(sizes[Dimension.LEAD_DAY_INDEX.key()]) for sizes in chunks)


def _tasks(challenger_dataset: xarray.Dataset, region: RegionLike) -> Iterator[_Task]:
    first_day_key, lead_day_key = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    regional_dataset = subset_dataset_to_region(challenger_dataset, region)
    depths = regional_dataset[Dimension.DEPTH.key()].values
    mixed_layer_depths = depths[depths <= MAXIMUM_MIXED_LAYER_DEPTH]
    for start in range(regional_dataset.sizes[first_day_key]):
        start_dataset = regional_dataset.isel({first_day_key: slice(start, start + 1)})
        datasets = {_CHALLENGER: start_dataset} | {
            name: subset_dataset_to_region(reference_of(start_dataset), region)
            for name, reference_of in _REFERENCES.items()
        }
        days_together = _lead_days_stored_together(datasets.values())
        for lead_day in range(0, regional_dataset.sizes[lead_day_key], days_together):
            lead_days = {lead_day_key: slice(lead_day, lead_day + days_together)}
            fields = {name: dataset.isel(lead_days) for name, dataset in datasets.items()}
            for quantity, variables in _SCORED_QUANTITIES:
                yield _Task(
                    quantity,
                    variables,
                    {
                        name: _fields_to_read(dataset, quantity, variables, mixed_layer_depths)
                        for name, dataset in fields.items()
                    },
                )


def _gpu_bytes(task: _Task) -> int:
    sizes = [fields.nbytes for fields in task.lazy_fields.values()]
    return max(sizes) if task.quantity == "mixed_layer_depth" else sum(sizes)


def _latitude_bands(dataset: xarray.Dataset, bands_count: int) -> list[xarray.Dataset]:
    latitude_key = Dimension.LATITUDE.key()
    rows = ceil(dataset.sizes[latitude_key] / bands_count)
    return [dataset.isel({latitude_key: slice(row, row + rows)}) for row in range(0, dataset.sizes[latitude_key], rows)]


def _mixed_layer_depth(lazy_fields: xarray.Dataset, fields_memory: int) -> xarray.Dataset:
    """The fields of all the depths are read in bands when they are too large, and so are their densities."""

    def mixed_layer_depths(lazy_band: xarray.Dataset) -> list[xarray.Dataset]:
        fields = on_gpu(lazy_band.compute())
        points_count = fields.sizes[Dimension.LATITUDE.key()] * fields.sizes[Dimension.LONGITUDE.key()]
        with _ONE_CALCULATION_AT_A_TIME:
            return list(map(compute_mixed_layer_depth, _latitude_bands(fields, ceil(points_count / _POINTS_AT_ONCE))))

    lazy_bands = _latitude_bands(lazy_fields, ceil(lazy_fields.nbytes / fields_memory))
    return xarray.concat(chain.from_iterable(map(mixed_layer_depths, lazy_bands)), Dimension.LATITUDE.key())


def _scored_dataset(quantity: str, lazy_fields: xarray.Dataset, fields_memory: int) -> xarray.Dataset:
    if quantity == "mixed_layer_depth":
        return _mixed_layer_depth(lazy_fields, fields_memory)
    fields = on_gpu(lazy_fields.compute())
    if quantity == "geostrophic_currents":
        with _ONE_CALCULATION_AT_A_TIME:
            return compute_geostrophic_currents(fields).compute()
    return fields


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


def _scores_of_task(task: _Task, fields_memory: int) -> dict[str, tuple[xarray.Dataset, xarray.Dataset]]:
    datasets = {
        name: _scored_dataset(task.quantity, lazy_fields, fields_memory)
        for name, lazy_fields in task.lazy_fields.items()
    }
    with _ONE_CALCULATION_AT_A_TIME:
        return {
            reference: _scores(datasets[_CHALLENGER], datasets[reference], task.variables) for reference in _REFERENCES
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


def _gridded_tables(
    challenger_dataset: xarray.Dataset, region: RegionLike, fields_memory: int
) -> dict[str, pandas.DataFrame]:
    tasks = list(_tasks(challenger_dataset, region))
    tasks_at_once = fields_memory // max(map(_gpu_bytes, tasks))
    with ThreadPoolExecutor(min(max(tasks_at_once, 1), _LARGEST_NUMBER_OF_SCORES_AT_ONCE)) as task_threads:
        scores = list(task_threads.map(partial(_scores_of_task, fields_memory=fields_memory), tasks))
    starts_count = challenger_dataset.sizes[Dimension.FIRST_DAY_DATETIME.key()]
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]

    def table(quantity: str, reference: str) -> pandas.DataFrame:
        positions = [position for position, (name, _) in enumerate(_SCORED_QUANTITIES) if name == quantity]
        scores_by_variables = [
            [task_scores[reference] for task_scores in scores[position :: len(_SCORED_QUANTITIES)]]
            for position in positions
        ]
        rmsd_by_start, missing_fractions = (
            xarray.merge([_joined(datasets, starts_count, lead_days_count) for datasets in datasets_by_variables])
            for datasets_by_variables in zip(*(zip(*variable_scores) for variable_scores in scores_by_variables))
        )
        return rmsd._to_pretty_dataframe(
            rmsd._mean_over_starts(rmsd_by_start),
            [variable for position in positions for variable in _SCORED_QUANTITIES[position][1]],
            rmsd.missing_fractions_over_forecasts(missing_fractions),
        )

    return {
        f"rmsd_of_{quantity}_compared_to_{reference}": table(quantity, reference)
        for quantity in dict(_SCORED_QUANTITIES)
        for reference in _REFERENCES
    }


def _check_shared_indexes(datasets: list[xarray.Dataset | xarray.DataArray]) -> None:
    """pandas examines an index when it is first used, and answers wrongly to other threads in the meantime."""
    if not all(index.is_unique for dataset in datasets for index in dataset.indexes.values()):
        raise ValueError("The coordinates of the dataset must have no duplicates")


def _number_of_dask_threads(challenger_dataset: xarray.Dataset, threads_memory: int) -> int:
    """Each thread decodes one field, which takes about three times the field in double precision."""
    sizes = rename_dataset_with_standard_names(challenger_dataset).sizes
    field_bytes = sizes[Dimension.LATITUDE.key()] * sizes[Dimension.LONGITUDE.key()] * numpy.dtype("f8").itemsize
    return min(max(threads_memory // (3 * field_bytes), 1), _LARGEST_NUMBER_OF_DASK_THREADS)


@contextmanager
def _short_thread_turns() -> Iterator[None]:
    """
    Each short NumPy or CuPy call gives the Python lock back, then waits for the turn of a busy thread to end.

    With the turns of 5 ms of Python, the drift beside one busy thread is 60 times slower than alone.
    """
    usual_turn = sys.getswitchinterval()
    sys.setswitchinterval(_THREAD_TURN_SECONDS)
    try:
        yield
    finally:
        sys.setswitchinterval(usual_turn)


@_short_thread_turns()
def metric_tables_on_gpu(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    _check_shared_indexes([challenger_dataset, metrics.ocean_mask()])
    challenger_dataset_on_gpu = on_gpu(challenger_dataset)
    memory = gpu_memory()
    dask_threads_count = _number_of_dask_threads(challenger_dataset, int(_MEMORY_OF_THE_DASK_THREADS * memory))
    with ThreadPoolExecutor(dask_threads_count) as dask_threads, ThreadPoolExecutor() as metric_threads:
        with dask.config.set(pool=dask_threads):
            other_tables = {
                name: metric_threads.submit(getattr(metrics, name), challenger_dataset_on_gpu, region)
                for name in [CLASS4_METRIC_FUNCTION_NAME, *LAGRANGIAN_METRIC_FUNCTION_NAMES]
            }
            tables = _gridded_tables(challenger_dataset, region, int(_MEMORY_OF_THE_SCORED_FIELDS * memory)) | {
                name: table.result() for name, table in other_tables.items()
            }
    return {name: tables[name] for name in METRIC_FUNCTION_NAMES}
