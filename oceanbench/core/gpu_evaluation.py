# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
All the score tables with the fields on the GPU.

The metrics are the ones of the evaluation without a GPU, in another order: the fields of one lead day, or of the few
lead days that are stored together, give all the gridded scores of these days, while the observations and the drift go on beside them.
"""

from collections import ChainMap
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import dask
import numpy
import pandas
import xarray

from oceanbench.core import metrics, rmsd
from oceanbench.core.arrays import on_cpu, on_gpu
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

_DASK_THREADS = 32
_LEAD_DAYS_AT_ONCE = 5
_LATITUDES_AT_ONCE = 512
_ONE_CALCULATION_AT_A_TIME = Lock()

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


def _fields_to_read(dataset: xarray.Dataset, mixed_layer_depths: list[float]) -> dict[str, xarray.Dataset]:
    dataset, depth_key = rename_dataset_with_standard_names(dataset), Dimension.DEPTH.key()

    def at_depths(variables: list[Variable], depths: list[float]) -> xarray.Dataset:
        levels = numpy.unique(dataset.indexes[depth_key].get_indexer(depths, method="nearest"))
        return rmsd._select_variables(dataset, variables).isel({depth_key: levels})

    return {
        "variables": at_depths(metrics._SCORED_OCEAN_VARIABLES, [level.value for level in DepthLevel]),
        "mixed_layer_depth": at_depths(
            [Variable.SEA_WATER_POTENTIAL_TEMPERATURE, Variable.SEA_WATER_SALINITY], mixed_layer_depths
        ),
        "geostrophic_currents": rmsd._select_variables(
            dataset, [Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID]
        ).assign_coords({depth_key: dataset[depth_key]}),
    }


def _lead_days_stored_together(datasets: Iterable[xarray.Dataset]) -> int:
    chunks = (rmsd._chunks_by_dimension(array) for dataset in datasets for array in dataset.values())
    return max(max(sizes[Dimension.LEAD_DAY_INDEX.key()]) for sizes in chunks)


def _fields_of_lead_days(
    challenger_dataset: xarray.Dataset, region: RegionLike
) -> Iterator[dict[str, dict[str, xarray.Dataset]]]:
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
            yield {
                name: _fields_to_read(dataset.isel(lead_days), mixed_layer_depths) for name, dataset in datasets.items()
            }


def _in_latitude_bands(function: Callable[[xarray.Dataset], xarray.Dataset], dataset: xarray.Dataset) -> xarray.Dataset:
    """The densities of all the levels need more memory than the fields themselves."""
    latitude_key = Dimension.LATITUDE.key()
    bands = range(0, dataset.sizes[latitude_key], _LATITUDES_AT_ONCE)
    return xarray.concat(
        [function(dataset.isel({latitude_key: slice(band, band + _LATITUDES_AT_ONCE)})) for band in bands], latitude_key
    )


def _scored_dataset(quantity: str, lazy_fields: xarray.Dataset) -> xarray.Dataset:
    fields = on_gpu(lazy_fields.compute())
    with _ONE_CALCULATION_AT_A_TIME:
        if quantity == "mixed_layer_depth":
            return _in_latitude_bands(compute_mixed_layer_depth, fields)
        return compute_geostrophic_currents(fields).compute() if quantity == "geostrophic_currents" else fields


def _scores(
    challenger_dataset: xarray.Dataset, reference_dataset: xarray.Dataset, variables: list[Variable]
) -> tuple[xarray.Dataset, xarray.Dataset]:
    inputs = rmsd._prepared_rmsd_inputs(challenger_dataset, reference_dataset, variables, metrics.ocean_mask())
    datasets = (inputs.challenger_dataset, inputs.reference_dataset, inputs.challenger_ocean_mask)
    return on_cpu(rmsd._rmsd_by_start(*datasets)), on_cpu(rmsd._missing_fractions_by_forecast(*datasets))


def _scores_of_lead_day(lazy_fields: dict[str, dict[str, xarray.Dataset]]) -> dict:
    def scores_of_quantity(quantity: str, variables: list[Variable]) -> dict:
        datasets = {name: _scored_dataset(quantity, fields[quantity]) for name, fields in lazy_fields.items()}
        with _ONE_CALCULATION_AT_A_TIME:
            return {
                f"rmsd_of_{quantity}_compared_to_{reference}": _scores(
                    datasets[_CHALLENGER], datasets[reference], variables
                )
                for reference in _REFERENCES
            }

    return dict(
        ChainMap(*(scores_of_quantity(quantity, variables) for quantity, variables in _SCORED_VARIABLES.items()))
    )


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


def _gridded_tables(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    with ThreadPoolExecutor(_LEAD_DAYS_AT_ONCE) as lead_days:
        scores = list(lead_days.map(_scores_of_lead_day, _fields_of_lead_days(challenger_dataset, region)))
    starts_count = challenger_dataset.sizes[Dimension.FIRST_DAY_DATETIME.key()]
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]

    def table(name: str, variables: list[Variable]) -> pandas.DataFrame:
        rmsd_by_start, missing_fractions = (
            _joined(datasets, starts_count, lead_days_count)
            for datasets in zip(*(lead_day_scores[name] for lead_day_scores in scores))
        )
        return rmsd._to_pretty_dataframe(
            rmsd._mean_over_starts(rmsd_by_start), variables, rmsd.missing_fractions_over_forecasts(missing_fractions)
        )

    return {
        name: table(name, _SCORED_VARIABLES[name.removeprefix("rmsd_of_").split("_compared_to_")[0]])
        for name in scores[0]
    }


def _check_shared_indexes(datasets: list[xarray.Dataset | xarray.DataArray]) -> None:
    """pandas examines an index when it is first used, and answers wrongly to other threads in the meantime."""
    if not all(index.is_unique for dataset in datasets for index in dataset.indexes.values()):
        raise ValueError("The coordinates of the dataset must have no duplicates")


def metric_tables_on_gpu(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    _check_shared_indexes([challenger_dataset, metrics.ocean_mask()])
    challenger_dataset_on_gpu = on_gpu(challenger_dataset)
    with ThreadPoolExecutor(_DASK_THREADS) as dask_threads, ThreadPoolExecutor() as metric_threads:
        with dask.config.set(pool=dask_threads):
            other_tables = {
                name: metric_threads.submit(getattr(metrics, name), challenger_dataset_on_gpu, region)
                for name in [CLASS4_METRIC_FUNCTION_NAME, *LAGRANGIAN_METRIC_FUNCTION_NAMES]
            }
            tables = _gridded_tables(challenger_dataset, region) | {
                name: table.result() for name, table in other_tables.items()
            }
    return {name: tables[name] for name in METRIC_FUNCTION_NAMES}
