# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Challenger mixed layer depths computed once per evaluation.

The challenger mixed layer depth is scored against GLORYS and against the GLO12 analysis, so without reuse the same
fields are computed several times. Inside ``evaluation_cache()``, each field is computed once, written to a local zarr
store on disk (not kept in memory), and read back with the chunks it was computed with, so that the scores do not
move. Outside it, the mixed layer depths are computed as before. The cache and its files are removed when the
evaluation ends.

The files go to the system temporary directory (``TMPDIR``). ``OCEANBENCH_MIXED_LAYER_DEPTH_REUSE=0`` turns the reuse
off. A temporary directory on a memory file system (tmpfs, ramfs) is refused: the mixed layer depths are then computed
as before, and also when a file cannot be written, for example on a full disk.
"""

import logging
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import dask
import dask.array
import xarray

from oceanbench.core import runtime_configuration
from oceanbench.core.dataset_utils import Variable

_MEMORY_FILE_SYSTEMS = {"tmpfs", "ramfs", "shm"}

logger = logging.getLogger(__name__)


def _reuse_enabled() -> bool:
    return runtime_configuration.mixed_layer_depth_reuse_enabled()


def _file_system_type(path: str) -> str:
    if not os.path.exists("/proc/mounts"):
        return "unknown"
    real_path = os.path.realpath(path)
    with open("/proc/mounts", encoding="utf-8") as mount_table:
        mounts = [line.split()[1:3] for line in mount_table if len(line.split()) >= 3]
    containing_mounts = [
        (mount_point, file_system)
        for mount_point, file_system in mounts
        if real_path == mount_point or real_path.startswith(mount_point.rstrip("/") + "/")
    ]
    return max(containing_mounts, key=lambda mount: len(mount[0]), default=("", "unknown"))[1]


def _uniform_chunks(array: dask.array.Array) -> bool:
    return all(len(set(axis_chunks[:-1])) <= 1 and axis_chunks[-1] <= axis_chunks[0] for axis_chunks in array.chunks)


def _write_and_read_back(array: dask.array.Array, path: str) -> dask.array.Array:
    dask.array.to_zarr(array, path, overwrite=True)
    read_back = dask.array.from_zarr(path, chunks=array.chunks)
    if read_back.chunks != array.chunks or read_back.dtype != array.dtype:
        raise RuntimeError(f"mixed layer depth read back from {path} has other chunks or dtype than the computed one")
    return read_back


def _mixed_layer_depth_variable(mixed_layer_depth_dataset: xarray.Dataset) -> xarray.DataArray:
    return mixed_layer_depth_dataset[Variable.MIXED_LAYER_DEPTH.key()]


def _with_mixed_layer_depth_data(mixed_layer_depth_dataset: xarray.Dataset, data: dask.array.Array) -> xarray.Dataset:
    key = Variable.MIXED_LAYER_DEPTH.key()
    return mixed_layer_depth_dataset.assign({key: mixed_layer_depth_dataset[key].copy(data=data)})


class _MixedLayerDepthCache:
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
        if _file_system_type(parent) in _MEMORY_FILE_SYSTEMS:
            return None
        self._directory = tempfile.mkdtemp(prefix="oceanbench-mixed-layer-depth-", dir=parent)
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
        entry = self._entries.get(key)
        if entry is not None:
            return entry
        mixed_layer_depth_dataset = compute(challenger_dataset)
        if not self._spillable(mixed_layer_depth_dataset):
            return mixed_layer_depth_dataset
        path = self._new_store_path("challenger")
        try:
            data = _write_and_read_back(_mixed_layer_depth_variable(mixed_layer_depth_dataset).data, path)
        except OSError as error:
            logger.warning("Mixed layer depth is not kept in %s: %s", path, error)
            shutil.rmtree(path, ignore_errors=True)
            return mixed_layer_depth_dataset
        stored = _with_mixed_layer_depth_data(mixed_layer_depth_dataset, data)
        self._entries[key] = stored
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
