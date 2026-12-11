# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Mixed layer depths computed once per evaluation.

The challenger mixed layer depth is scored against GLORYS and against the GLO12 analysis, and weekly start dates
with 10 lead days share 3 valid dates with the next start, so without reuse the same fields are computed several
times. Inside ``evaluation_cache()``, each field is computed once, written to a local zarr store on disk (not kept
in memory), and read back with the chunks it was computed with, so that the scores do not move. Outside it, the
mixed layer depths are computed as before. The cache and its files are removed when the evaluation ends.

The files go to the system temporary directory (``TMPDIR``). ``OCEANBENCH_MIXED_LAYER_DEPTH_REUSE=0`` turns the reuse
off. A temporary directory on a memory file system (tmpfs, ramfs) is refused: the mixed layer depths are then computed
as before.
"""

import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

import dask
import dask.array
import numpy
import xarray

from oceanbench.core import runtime_configuration
from oceanbench.core.dataset_utils import Dimension, Variable

MEMORY_FILE_SYSTEMS = {"tmpfs", "ramfs", "shm"}

logger = logging.getLogger(__name__)


def _reuse_enabled() -> bool:
    return runtime_configuration.mixed_layer_depth_reuse_enabled()


def _file_system_type(path: str) -> str:
    path = os.path.realpath(path)
    best, best_type = "", "unknown"
    try:
        with open("/proc/mounts", encoding="utf-8") as mounts:
            for line in mounts:
                fields = line.split()
                if len(fields) >= 3:
                    mount_point = fields[1]
                    if (path == mount_point or path.startswith(mount_point.rstrip("/") + "/")) and len(
                        mount_point
                    ) > len(best):
                        best, best_type = mount_point, fields[2]
    except OSError:
        pass
    return best_type


def _uniform_chunks(array: dask.array.Array) -> bool:
    return all(len(set(axis_chunks[:-1])) <= 1 and axis_chunks[-1] <= axis_chunks[0] for axis_chunks in array.chunks)


def _read_back(path: str, like: dask.array.Array, component: str | None = None) -> dask.array.Array:
    read_back = dask.array.from_zarr(path, component=component, chunks=like.chunks)
    if read_back.chunks != like.chunks or read_back.dtype != like.dtype:
        raise RuntimeError(f"mixed layer depth read back from {path} has other chunks or dtype than the computed one")
    return read_back


def _write_and_read_back(array: dask.array.Array, path: str) -> dask.array.Array:
    dask.array.to_zarr(array, path, overwrite=True)
    return _read_back(path, array)


def _why_not_spillable(mld_dataset) -> str:
    if not isinstance(mld_dataset, xarray.Dataset):
        return type(mld_dataset).__name__
    data = _mld_variable(mld_dataset).data
    if not isinstance(data, dask.array.Array):
        return "not a dask array"
    return f"chunks {data.chunks}" if not _uniform_chunks(data) else "no spill directory"


def _mld_variable(mld_dataset: xarray.Dataset) -> xarray.DataArray:
    return mld_dataset[Variable.MIXED_LAYER_DEPTH.key()]


def _with_mld_data(mld_dataset: xarray.Dataset, data: dask.array.Array) -> xarray.Dataset:
    key = Variable.MIXED_LAYER_DEPTH.key()
    return mld_dataset.assign({key: mld_dataset[key].copy(data=data)})


def _valid_date_indices(mld_variable: xarray.DataArray) -> tuple[list[tuple[int, int]], numpy.ndarray]:
    first_days = mld_variable[Dimension.FIRST_DAY_DATETIME.key()].values.astype("datetime64[D]")
    lead_days_count = mld_variable.sizes[Dimension.LEAD_DAY_INDEX.key()]
    date_numbers = numpy.empty((len(first_days), lead_days_count), dtype=int)
    first_fields: list[tuple[int, int]] = []
    seen: dict = {}
    for start_index, first_day in enumerate(first_days):
        for lead_day in range(lead_days_count):
            valid_date = first_day + numpy.timedelta64(lead_day, "D")
            if valid_date not in seen:
                seen[valid_date] = len(first_fields)
                first_fields.append((start_index, lead_day))
            date_numbers[start_index, lead_day] = seen[valid_date]
    return first_fields, date_numbers


class MixedLayerDepthCache:
    """
    The mixed layer depths of one evaluation, keyed by (kind, region, reference) and stored in a spill directory
    created on first use. Only lazy arrays read from that directory are kept, never the input datasets.
    """

    def __init__(self):
        self._directory: str | None = None
        self._directory_resolved = False
        self._entries: dict[tuple, xarray.Dataset] = {}
        self._counter = 0

    def spill_directory(self) -> str | None:
        """The spill directory, created on first call, or None on a memory file system."""
        if self._directory_resolved:
            return self._directory
        self._directory_resolved = True
        parent = tempfile.gettempdir()
        os.makedirs(parent, exist_ok=True)
        file_system = _file_system_type(parent)
        if file_system in MEMORY_FILE_SYSTEMS:
            logger.info("%s is on %s (memory): mixed layer depths not spilled, reuse off", parent, file_system)
            return None
        self._directory = tempfile.mkdtemp(prefix="oceanbench-mld-", dir=parent)
        free_gb = shutil.disk_usage(parent).free / 1e9
        logger.info("spill directory %s on %s, %.0f GB free", self._directory, file_system, free_gb)
        return self._directory

    def close(self) -> None:
        """Forget the stored mixed layer depths and delete their files."""
        self._entries.clear()
        if self._directory:
            shutil.rmtree(self._directory, ignore_errors=True)
        self._directory = None
        self._directory_resolved = False

    def _new_store_path(self, name: str) -> str:
        self._counter += 1
        return os.path.join(self.spill_directory(), f"{self._counter:03d}-{name}.zarr")

    def _spillable(self, mld_dataset: xarray.Dataset) -> bool:
        if not isinstance(mld_dataset, xarray.Dataset):
            return False
        data = _mld_variable(mld_dataset).data
        return isinstance(data, dask.array.Array) and _uniform_chunks(data) and self.spill_directory() is not None

    def challenger_mixed_layer_depth(
        self, key: tuple, challenger_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
    ) -> xarray.Dataset:
        """The challenger mixed layer depth, computed and written once per ``key``, then read back."""
        entry = self._entries.get(("challenger",) + key)
        if entry is not None:
            logger.info("challenger mixed layer depth reused")
            return entry
        mld_dataset = compute(challenger_dataset)
        if not self._spillable(mld_dataset):
            return mld_dataset
        start = perf_counter()
        data = _write_and_read_back(_mld_variable(mld_dataset).data, self._new_store_path("challenger"))
        stored = _with_mld_data(mld_dataset, data)
        self._entries[("challenger",) + key] = stored
        logger.info("challenger mixed layer depth computed and written in %.1f s", perf_counter() - start)
        return stored

    def reference_mixed_layer_depth(
        self, key: tuple, reference_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
    ) -> xarray.Dataset:
        """
        The reference mixed layer depth, with each valid date computed and written once (a valid date shared by two
        start dates is computed for the first one), then read back with the chunks of the computed fields.
        """
        entry = self._entries.get(("reference",) + key)
        if entry is not None:
            logger.info("reference mixed layer depth reused")
            return entry
        mld_dataset = compute(reference_dataset)
        if not self._spillable(mld_dataset):
            reason = _why_not_spillable(mld_dataset)
            logger.info("reference mixed layer depth not spillable (%s): reuse off", reason)
            return mld_dataset
        variable = _mld_variable(mld_dataset)
        start_dimension, lead_dimension = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
        if start_dimension not in variable.dims or lead_dimension not in variable.dims:
            logger.info("reference mixed layer depth has dimensions %s: reuse off", variable.dims)
            return mld_dataset
        other_dimensions = [
            dimension for dimension in variable.dims if dimension not in (start_dimension, lead_dimension)
        ]
        ordered = variable.transpose(start_dimension, lead_dimension, *other_dimensions).data
        computed_chunks = ordered.chunks
        if ordered.chunks[0] != (1,) * ordered.shape[0] or ordered.chunks[1] != (1,) * ordered.shape[1]:
            # The GLORYS reference holds the lead days in one chunk: split it into one field per date (same values).
            logger.info("reference mixed layer depth start and lead chunks %s split per field", ordered.chunks[:2])
            ordered = ordered.rechunk({0: 1, 1: 1})
        first_fields, date_numbers = _valid_date_indices(variable)
        start = perf_counter()
        computed_by_date = [ordered[start_index, lead_day] for start_index, lead_day in first_fields]
        written = _write_and_read_back(dask.array.stack(computed_by_date), self._new_store_path("reference-by-date"))
        stored_by_date = [written[index] for index in range(len(computed_by_date))]
        fields = dask.array.stack(
            [
                dask.array.stack(
                    [stored_by_date[date_numbers[start_index, lead_day]] for lead_day in range(ordered.shape[1])]
                )
                for start_index in range(ordered.shape[0])
            ]
        )
        if fields.chunks != ordered.chunks:
            raise RuntimeError("reference mixed layer depth rebuilt with other chunks than the computed one")
        if fields.chunks != computed_chunks:
            fields = fields.rechunk(computed_chunks)
        data = (
            xarray.DataArray(fields, dims=(start_dimension, lead_dimension, *other_dimensions))
            .transpose(*variable.dims)
            .data
        )
        stored = _with_mld_data(mld_dataset, data)
        self._entries[("reference",) + key] = stored
        logger.info(
            "reference mixed layer depth: %d valid dates for %d fields, done in %.1f s",
            len(first_fields),
            date_numbers.size,
            perf_counter() - start,
        )
        return stored


_active_cache: ContextVar[MixedLayerDepthCache | None] = ContextVar("mixed_layer_depth_cache", default=None)


@contextmanager
def evaluation_cache() -> Iterator[MixedLayerDepthCache | None]:
    """
    Reuse the mixed layer depths inside this block (one evaluation), and delete them when it ends. Yields None when
    the reuse is turned off.
    """
    cache = MixedLayerDepthCache() if _reuse_enabled() else None
    token = _active_cache.set(cache)
    try:
        yield cache
    finally:
        _active_cache.reset(token)
        if cache is not None:
            cache.close()


def challenger_mixed_layer_depth(
    key: tuple, challenger_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
) -> xarray.Dataset:
    """The challenger mixed layer depth, from the cache of the current evaluation when there is one."""
    cache = _active_cache.get()
    if cache is None:
        return compute(challenger_dataset)
    return cache.challenger_mixed_layer_depth(key, challenger_dataset, compute)


def reference_mixed_layer_depth(
    key: tuple, reference_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
) -> xarray.Dataset:
    """The reference mixed layer depth, from the cache of the current evaluation when there is one."""
    cache = _active_cache.get()
    if cache is None:
        return compute(reference_dataset)
    return cache.reference_mixed_layer_depth(key, reference_dataset, compute)
