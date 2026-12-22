# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
All the score tables with the fields on the GPU.

The metrics are the ones of the evaluation without a GPU, in another order: the gridded metrics of a start are computed
together to read each field once, while the observations and the drift go on beside them.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial, wraps

import dask
import pandas
import xarray

from oceanbench.core import metrics, rmsd
from oceanbench.core.arrays import on_cpu, on_gpu
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.ocean_mask import ocean_mask
from oceanbench.core.regions import RegionLike, subset_dataset_to_region
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
)

_DASK_THREADS = 32
_STARTS_AT_ONCE = 2


def _start_datasets(challenger_dataset: xarray.Dataset) -> list[xarray.Dataset]:
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    return [
        challenger_dataset.isel({first_day_key: slice(start, start + 1)})
        for start in range(challenger_dataset.sizes[first_day_key])
    ]


def _returning(dataset: xarray.Dataset, reference_dataset_of: Callable) -> Callable:
    return wraps(reference_dataset_of)(lambda _challenger_dataset: dataset)


def _lazy_scores(metric_arguments: dict) -> tuple[xarray.Dataset, xarray.Dataset]:
    inputs = rmsd._prepared_rmsd_inputs(**metric_arguments)
    datasets = (inputs.challenger_dataset, inputs.reference_dataset, inputs.challenger_ocean_mask)
    return rmsd._rmsd_by_start(*datasets), rmsd._missing_fractions_by_forecast(*datasets)


def _gridded_scores_of_start(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict:
    metric_parts = metrics._GRIDDED_METRIC_ARGUMENTS_AND_REFERENCES
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    references = {
        reference_dataset_of: _returning(reference_dataset_of(regional_challenger_dataset), reference_dataset_of)
        for reference_dataset_of in {reference_dataset_of for _, reference_dataset_of in metric_parts.values()}
    }
    (scores,) = dask.compute(
        {
            name: _lazy_scores(arguments_of(challenger_dataset, region, references[reference_dataset_of]))
            for name, (arguments_of, reference_dataset_of) in metric_parts.items()
        }
    )
    return {name: tuple(map(on_cpu, datasets)) for name, datasets in scores.items()}


def _gridded_table(scores_of_starts: list[tuple[xarray.Dataset, xarray.Dataset]]) -> pandas.DataFrame:
    rmsd_by_start, missing_fractions = (
        xarray.concat(datasets, Dimension.FIRST_DAY_DATETIME.key()) for datasets in zip(*scores_of_starts)
    )
    variables = [variable for variable in rmsd.Variable if variable.key() in rmsd_by_start]
    return rmsd._to_pretty_dataframe(
        rmsd._mean_over_starts(rmsd_by_start), variables, rmsd.missing_fractions_over_forecasts(missing_fractions)
    )


def _gridded_tables(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    with ThreadPoolExecutor(_STARTS_AT_ONCE) as starts:
        scores_of_starts = list(
            starts.map(partial(_gridded_scores_of_start, region=region), _start_datasets(challenger_dataset))
        )
    return {name: _gridded_table([scores[name] for scores in scores_of_starts]) for name in scores_of_starts[0]}


def _check_shared_indexes(datasets: list[xarray.Dataset | xarray.DataArray]) -> None:
    """pandas examines an index when it is first used, and answers wrongly to other threads in the meantime."""
    if not all(index.is_unique for dataset in datasets for index in dataset.indexes.values()):
        raise ValueError("The coordinates of the dataset must have no duplicates")


def metric_tables_on_gpu(challenger_dataset: xarray.Dataset, region: RegionLike) -> dict[str, pandas.DataFrame]:
    challenger_dataset = on_gpu(challenger_dataset)
    _check_shared_indexes([challenger_dataset, ocean_mask()])
    with ThreadPoolExecutor(_DASK_THREADS) as dask_threads, ThreadPoolExecutor() as metric_threads:
        with dask.config.set(pool=dask_threads):
            other_tables = {
                name: metric_threads.submit(getattr(metrics, name), challenger_dataset, region)
                for name in [CLASS4_METRIC_FUNCTION_NAME, *LAGRANGIAN_METRIC_FUNCTION_NAMES]
            }
            tables = _gridded_tables(challenger_dataset, region) | {
                name: table.result() for name, table in other_tables.items()
            }
    return {name: tables[name] for name in METRIC_FUNCTION_NAMES}
