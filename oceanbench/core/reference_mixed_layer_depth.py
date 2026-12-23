# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Mixed layer depth of the references, read from two saved bits per level instead of temperature and salinity.

For each day and each reference level down to 600 m, one bit says that the density is past the mixed layer depth
threshold, and one bit says that the temperature has a value. The mixed layer depth at any set of these levels
which begins at the first one follows from the bits, so one file per reference and grid serves every model.
Everything else is computed from the reference. The files hold the result of ``saved_levels``: make them again
when the mixed layer depth calculation changes.
"""

import logging
from collections.abc import Callable

import dask.array
import numpy
import xarray

from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.local_stage import (
    local_stage_directory,
    open_or_create_local_stage_dataset,
    should_stage_locally,
    write_dataset_to_local_stage,
)
from oceanbench.core.mixed_layer_depth import is_past_density_threshold, mixed_layer_levels
from oceanbench.core.reference_depths import nearest_reference_levels
from oceanbench.core.remote_http import open_remote_zarr
from oceanbench.core.resolution import get_dataset_resolution

SAVED_LEVELS_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-mld-levels"
PAST_THRESHOLD = "past_density_threshold"
HAS_VALUE = "has_value"

logger = logging.getLogger(__name__)


def saved_levels(dataset: xarray.Dataset) -> xarray.Dataset:
    depth_dimension = Dimension.DEPTH.key()
    levels = mixed_layer_levels(dataset)
    levels_count = levels.sizes[depth_dimension]
    has_value = xarray.ufuncs.isfinite(levels[Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()])
    bits = xarray.DataArray(2 ** numpy.arange(levels_count, dtype="uint32"), dims=depth_dimension)
    return (
        xarray.Dataset(
            {
                PAST_THRESHOLD: (is_past_density_threshold(levels) * bits).sum(depth_dimension),
                HAS_VALUE: (has_value * bits).sum(depth_dimension),
            }
        ).astype("uint32")
        # The next level has no bit, only its depth: a model level can be nearest to it.
        .assign_coords({depth_dimension: dataset[depth_dimension].values[: levels_count + 1]})
    )


def open_saved_levels(reference_name: str, resolution: str) -> xarray.Dataset:
    file_name = f"{reference_name}_{resolution}.zarr"
    url = f"{SAVED_LEVELS_URL}/{file_name}"
    if not should_stage_locally("references"):
        return open_remote_zarr(url, chunks={})
    return open_or_create_local_stage_dataset(
        local_stage_directory() / f"mixed_layer_levels_{file_name}",
        xarray.open_zarr,
        lambda stage_path: write_dataset_to_local_stage(open_remote_zarr(url, chunks={}), stage_path),
    )


def _depth_from_levels(
    past_threshold: numpy.ndarray, has_value: numpy.ndarray, levels: list[int], depths: numpy.ndarray
) -> numpy.ndarray:
    mixed_layer_depth = numpy.full_like(has_value, numpy.nan, dtype=depths.dtype)
    for level in levels:
        mixed_layer_depth[has_value >> level & 1 == 1] = depths[level]
    for level in reversed(levels):
        mixed_layer_depth[past_threshold >> level & 1 == 1] = depths[level]
    mixed_layer_depth[has_value >> levels[0] & 1 == 0] = numpy.nan
    return mixed_layer_depth


def _from_saved_levels(
    saved: xarray.Dataset, template: xarray.DataArray, target_depths: numpy.ndarray
) -> xarray.DataArray | None:
    first_day_dimension, lead_day_dimension = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    depth_dimension, time_dimension = Dimension.DEPTH.key(), Dimension.TIME.key()
    depths = saved[depth_dimension].values
    chosen_depths = mixed_layer_levels(nearest_reference_levels(saved, target_depths))[depth_dimension].values
    levels = numpy.flatnonzero(numpy.isin(depths, chosen_depths)).tolist()
    if 0 not in levels:
        return None
    first_days = template[first_day_dimension].values.astype("datetime64[D]")
    lead_days = numpy.arange(template.sizes[lead_day_dimension])
    grid = {dimension: template[dimension].values for dimension in template.dims if dimension in saved.dims}
    try:
        starts = [saved.sel({time_dimension: (day + lead_days).astype("datetime64[ns]"), **grid}) for day in first_days]
    except KeyError:
        return None
    fields = [
        dask.array.map_blocks(
            _depth_from_levels, start[PAST_THRESHOLD].data, start[HAS_VALUE].data, levels, depths, dtype=depths.dtype
        )
        for start in starts
    ]
    dimensions = (first_day_dimension, lead_day_dimension, *saved[HAS_VALUE].dims[1:])
    data = xarray.DataArray(dask.array.stack(fields), dims=dimensions).transpose(*template.dims).data
    return template.copy(data=data.rechunk(template.chunks))


def saved_mixed_layer_depth(
    reference_name: str,
    reference_dataset: xarray.Dataset,
    target_depths: numpy.ndarray,
    compute: Callable[[xarray.Dataset], xarray.Dataset],
) -> xarray.Dataset | None:
    saved = open_saved_levels(reference_name, get_dataset_resolution(reference_dataset))
    first_level = compute(reference_dataset.isel({Dimension.DEPTH.key(): [0]}))
    key = Variable.MIXED_LAYER_DEPTH.key()
    mixed_layer_depth = _from_saved_levels(saved, first_level[key], target_depths)
    if mixed_layer_depth is not None:
        return first_level.assign({key: mixed_layer_depth})
    logger.warning("No saved levels for these dates or depths: %s mixed layer depth is computed", reference_name)
    return None


def reference_mixed_layer_depth(
    reference_name: str,
    reference_dataset: xarray.Dataset,
    target_depths: numpy.ndarray,
    compute: Callable[[xarray.Dataset], xarray.Dataset],
) -> xarray.Dataset:
    saved = saved_mixed_layer_depth(reference_name, reference_dataset, target_depths, compute)
    return compute(nearest_reference_levels(reference_dataset, target_depths)) if saved is None else saved
