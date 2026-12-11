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

_MEMORY_FILE_SYSTEMS = {"tmpfs", "ramfs", "shm"}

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


def _why_not_spillable(mixed_layer_depth_dataset) -> str:
    if not isinstance(mixed_layer_depth_dataset, xarray.Dataset):
        return type(mixed_layer_depth_dataset).__name__
    data = _mixed_layer_depth_variable(mixed_layer_depth_dataset).data
    if not isinstance(data, dask.array.Array):
        return "not a dask array"
    return f"chunks {data.chunks}" if not _uniform_chunks(data) else "no spill directory"


def _mixed_layer_depth_variable(mixed_layer_depth_dataset: xarray.Dataset) -> xarray.DataArray:
    return mixed_layer_depth_dataset[Variable.MIXED_LAYER_DEPTH.key()]


def _with_mixed_layer_depth_data(mixed_layer_depth_dataset: xarray.Dataset, data: dask.array.Array) -> xarray.Dataset:
    key = Variable.MIXED_LAYER_DEPTH.key()
    return mixed_layer_depth_dataset.assign({key: mixed_layer_depth_dataset[key].copy(data=data)})


def _valid_date_indices(mixed_layer_depth_variable: xarray.DataArray) -> tuple[list[tuple[int, int]], numpy.ndarray]:
    first_days = mixed_layer_depth_variable[Dimension.FIRST_DAY_DATETIME.key()].values.astype("datetime64[D]")
    lead_days_count = mixed_layer_depth_variable.sizes[Dimension.LEAD_DAY_INDEX.key()]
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


def _start_and_lead_first(mixed_layer_depth_variable: xarray.DataArray) -> tuple[dask.array.Array, list[str]]:
    start_dimension, lead_dimension = Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()
    other_dimensions = [
        dimension for dimension in mixed_layer_depth_variable.dims if dimension not in (start_dimension, lead_dimension)
    ]
    return (
        mixed_layer_depth_variable.transpose(start_dimension, lead_dimension, *other_dimensions).data,
        other_dimensions,
    )


def _one_chunk_per_field(ordered: dask.array.Array) -> dask.array.Array:
    if ordered.chunks[0] == (1,) * ordered.shape[0] and ordered.chunks[1] == (1,) * ordered.shape[1]:
        return ordered
    # The GLORYS reference holds the lead days in one chunk: split it into one field per date (same values).
    logger.info("reference mixed layer depth start and lead chunks %s split per field", ordered.chunks[:2])
    return ordered.rechunk({0: 1, 1: 1})


def _fields_from_dates(stored_by_date: list[dask.array.Array], date_numbers: numpy.ndarray) -> dask.array.Array:
    starts_count, lead_days_count = date_numbers.shape
    return dask.array.stack(
        [
            dask.array.stack(
                [stored_by_date[date_numbers[start_index, lead_day]] for lead_day in range(lead_days_count)]
            )
            for start_index in range(starts_count)
        ]
    )


def _in_computed_layout(
    fields: dask.array.Array,
    per_field_chunks: tuple,
    computed_chunks: tuple,
    mixed_layer_depth_variable: xarray.DataArray,
    other_dimensions: list[str],
) -> dask.array.Array:
    if fields.chunks != per_field_chunks:
        raise RuntimeError("reference mixed layer depth rebuilt with other chunks than the computed one")
    rechunked = fields if fields.chunks == computed_chunks else fields.rechunk(computed_chunks)
    dimensions = (Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key(), *other_dimensions)
    return xarray.DataArray(rechunked, dims=dimensions).transpose(*mixed_layer_depth_variable.dims).data


class _MixedLayerDepthCache:
    # Keeps only lazy arrays read from the spill directory, never the input datasets.
    def __init__(self):
        self._directory: str | None = None
        self._directory_resolved = False
        self._entries: dict[tuple, xarray.Dataset] = {}
        self._counter = 0

    def spill_directory(self) -> str | None:
        if self._directory_resolved:
            return self._directory
        self._directory_resolved = True
        parent = tempfile.gettempdir()
        os.makedirs(parent, exist_ok=True)
        file_system = _file_system_type(parent)
        if file_system in _MEMORY_FILE_SYSTEMS:
            logger.info("%s is on %s (memory): mixed layer depths not spilled, reuse off", parent, file_system)
            return None
        self._directory = tempfile.mkdtemp(prefix="oceanbench-mld-", dir=parent)
        free_gb = shutil.disk_usage(parent).free / 1e9
        logger.info("spill directory %s on %s, %.0f GB free", self._directory, file_system, free_gb)
        return self._directory

    def close(self) -> None:
        self._entries.clear()
        if self._directory:
            shutil.rmtree(self._directory, ignore_errors=True)
        self._directory = None
        self._directory_resolved = False

    def _new_store_path(self, name: str) -> str:
        self._counter += 1
        return os.path.join(self.spill_directory(), f"{self._counter:03d}-{name}.zarr")

    def _spillable(self, mixed_layer_depth_dataset: xarray.Dataset) -> bool:
        if not isinstance(mixed_layer_depth_dataset, xarray.Dataset):
            return False
        data = _mixed_layer_depth_variable(mixed_layer_depth_dataset).data
        return isinstance(data, dask.array.Array) and _uniform_chunks(data) and self.spill_directory() is not None

    def challenger_mixed_layer_depth(
        self, key: tuple, challenger_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
    ) -> xarray.Dataset:
        entry = self._entries.get(("challenger",) + key)
        if entry is not None:
            logger.info("challenger mixed layer depth reused")
            return entry
        mixed_layer_depth_dataset = compute(challenger_dataset)
        if not self._spillable(mixed_layer_depth_dataset):
            return mixed_layer_depth_dataset
        start = perf_counter()
        data = _write_and_read_back(
            _mixed_layer_depth_variable(mixed_layer_depth_dataset).data, self._new_store_path("challenger")
        )
        stored = _with_mixed_layer_depth_data(mixed_layer_depth_dataset, data)
        self._entries[("challenger",) + key] = stored
        logger.info("challenger mixed layer depth computed and written in %.1f s", perf_counter() - start)
        return stored

    def reference_mixed_layer_depth(
        self, key: tuple, reference_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
    ) -> xarray.Dataset:
        entry = self._entries.get(("reference",) + key)
        if entry is not None:
            logger.info("reference mixed layer depth reused")
            return entry
        mixed_layer_depth_dataset = compute(reference_dataset)
        if not self._spillable(mixed_layer_depth_dataset):
            reason = _why_not_spillable(mixed_layer_depth_dataset)
            logger.info("reference mixed layer depth not spillable (%s): reuse off", reason)
            return mixed_layer_depth_dataset
        variable = _mixed_layer_depth_variable(mixed_layer_depth_dataset)
        if not {Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()} <= set(variable.dims):
            logger.info("reference mixed layer depth has dimensions %s: reuse off", variable.dims)
            return mixed_layer_depth_dataset
        ordered, other_dimensions = _start_and_lead_first(variable)
        per_field = _one_chunk_per_field(ordered)
        # A valid date shared by two start dates is computed once, for the first one.
        first_fields, date_numbers = _valid_date_indices(variable)
        start = perf_counter()
        computed_by_date = [per_field[start_index, lead_day] for start_index, lead_day in first_fields]
        written = _write_and_read_back(dask.array.stack(computed_by_date), self._new_store_path("reference-by-date"))
        stored_by_date = [written[index] for index in range(len(computed_by_date))]
        fields = _fields_from_dates(stored_by_date, date_numbers)
        data = _in_computed_layout(fields, per_field.chunks, ordered.chunks, variable, other_dimensions)
        stored = _with_mixed_layer_depth_data(mixed_layer_depth_dataset, data)
        self._entries[("reference",) + key] = stored
        logger.info(
            "reference mixed layer depth: %d valid dates for %d fields, done in %.1f s",
            len(first_fields),
            date_numbers.size,
            perf_counter() - start,
        )
        return stored


_active_cache: ContextVar[_MixedLayerDepthCache | None] = ContextVar("mixed_layer_depth_cache", default=None)


@contextmanager
def evaluation_cache() -> Iterator[_MixedLayerDepthCache | None]:
    cache = _MixedLayerDepthCache() if _reuse_enabled() else None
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
    cache = _active_cache.get()
    if cache is None:
        return compute(challenger_dataset)
    return cache.challenger_mixed_layer_depth(key, challenger_dataset, compute)


def reference_mixed_layer_depth(
    key: tuple, reference_dataset: xarray.Dataset, compute: Callable[[xarray.Dataset], xarray.Dataset]
) -> xarray.Dataset:
    cache = _active_cache.get()
    if cache is None:
        return compute(reference_dataset)
    return cache.reference_mixed_layer_depth(key, reference_dataset, compute)
