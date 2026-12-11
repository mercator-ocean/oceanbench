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

from oceanbench.core import mixed_layer_depth_store, runtime_configuration
from oceanbench.core.dataset_utils import Dimension, Variable

_MEMORY_FILE_SYSTEMS = {"tmpfs", "ramfs", "shm"}

logger = logging.getLogger(__name__)


def _log_store_use(hits: int, misses: int, why: str = "") -> None:
    level = logging.WARNING if why else logging.INFO
    logger.log(level, "MLD STORE: %d hits, %d misses%s", hits, misses, f" ({why})" if why else "")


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


def _valid_date_names(mixed_layer_depth_variable: xarray.DataArray, first_fields: list[tuple[int, int]]) -> list[str]:
    first_days = mixed_layer_depth_variable[Dimension.FIRST_DAY_DATETIME.key()].values.astype("datetime64[D]")
    return [str(first_days[start_index] + numpy.timedelta64(lead_day, "D")) for start_index, lead_day in first_fields]


def _field_template(mixed_layer_depth_variable: xarray.DataArray, other_dimensions: list[str]) -> xarray.DataArray:
    field = mixed_layer_depth_variable.isel(
        {Dimension.FIRST_DAY_DATETIME.key(): 0, Dimension.LEAD_DAY_INDEX.key(): 0}
    ).transpose(*other_dimensions)
    return xarray.DataArray(
        dask.array.zeros(field.shape, dtype=field.dtype, chunks=-1),
        dims=other_dimensions,
        coords={dimension: field[dimension].values for dimension in other_dimensions if dimension in field.coords},
    )


def _first_store_mismatch(
    from_store: dict[str, dask.array.Array], computed_of: dict[str, dask.array.Array]
) -> str | None:
    for date in list(from_store)[: mixed_layer_depth_store.verify_count()]:
        stored_values, computed_values = dask.compute(from_store[date], computed_of[date])
        if not numpy.array_equal(stored_values, computed_values, equal_nan=True):
            return date
        logger.info("recompute check %s: identical", date)
    return None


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
    def __init__(self, store_write: bool = False):
        self._directory: str | None = None
        self._directory_resolved = False
        self._entries: dict[tuple, xarray.Dataset] = {}
        self._counter = 0
        self._store_write = store_write
        self._store_disabled = False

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

    def has(self, kind: str, key: tuple) -> bool:
        return (kind,) + key in self._entries

    def _new_store_path(self, name: str) -> str:
        self._counter += 1
        return os.path.join(self.spill_directory(), f"{self._counter:03d}-{name}.zarr")

    def _store_directory(self, prefix: str) -> str:
        directory = os.path.join(self.spill_directory(), "store", prefix)
        os.makedirs(directory, exist_ok=True)
        return directory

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

    def _read_from_store(
        self,
        reference_name: str,
        reference_dataset: xarray.Dataset,
        template: xarray.DataArray,
        dates: list[str],
        computed_by_date: list[dask.array.Array],
    ) -> tuple[str, numpy.ndarray | None, dict[str, str], dict[str, dask.array.Array]]:
        start = perf_counter()
        computed_of = dict(zip(dates, computed_by_date))
        try:
            depth_levels = mixed_layer_depth_store.levels(reference_dataset)
            prefix = mixed_layer_depth_store.entry_prefix(reference_name, template, depth_levels)
            store_entries = {date: mixed_layer_depth_store.entry_key(prefix, date) for date in dates}
        except Exception as error:  # the store only saves time: any failure computes every date
            logger.warning("store unusable (%s: %s), computing all %d dates", type(error).__name__, error, len(dates))
            _log_store_use(0, len(dates), "store unusable")
            return "", None, {}, {}
        logger.info("store %s/%s", mixed_layer_depth_store.store_url(), prefix)
        try:
            local_paths = mixed_layer_depth_store.fetch(store_entries, self._store_directory(prefix), template)
            from_store = {
                date: _read_back(local_path, computed_of[date], component=mixed_layer_depth_store.VARIABLE)
                for date, local_path in local_paths.items()
            }
        except Exception as error:  # the store only saves time: any failure computes every date
            logger.warning("store unreadable (%s: %s), computing all %d dates", type(error).__name__, error, len(dates))
            _log_store_use(0, len(dates), "store unreadable")
            return prefix, depth_levels, store_entries, {}
        mismatch_date = _first_store_mismatch(from_store, computed_of)
        if mismatch_date is not None:
            logger.warning(
                "STORE MISMATCH: stored mixed layer depth of %s differs from the recomputed one. The store is"
                " turned off for this job and all %d dates are computed",
                mismatch_date,
                len(dates),
            )
            self._store_disabled = True
            _log_store_use(0, len(dates), "store mismatch")
            return prefix, depth_levels, store_entries, {}
        logger.info("%d of %d dates from the store in %.1f s", len(from_store), len(dates), perf_counter() - start)
        _log_store_use(len(from_store), len(dates) - len(from_store))
        return prefix, depth_levels, store_entries, from_store

    def _upload(self, prefix: str, fields: dict, depth_levels: numpy.ndarray) -> None:
        start = perf_counter()
        try:
            mixed_layer_depth_store.upload(fields, depth_levels, self._store_directory(prefix))
        except Exception as error:  # the store only saves time: the scores do not depend on the upload
            logger.warning("store upload failed (%s: %s), scores unchanged", type(error).__name__, error)
            return
        logger.info("wrote %d dates in %.1f s", len(fields), perf_counter() - start)

    def _written_by_date(
        self, dates: list[str], computed_by_date: list[dask.array.Array], computed_dates: list[str]
    ) -> dict[str, dask.array.Array]:
        if not computed_dates:
            return {}
        computed_of = dict(zip(dates, computed_by_date))
        written = _write_and_read_back(
            dask.array.stack([computed_of[date] for date in computed_dates]),
            self._new_store_path("reference-by-date"),
        )
        return {date: written[index] for index, date in enumerate(computed_dates)}

    def _stored_by_date(
        self,
        reference_name: str,
        reference_dataset: xarray.Dataset,
        template: xarray.DataArray,
        dates: list[str],
        computed_by_date: list[dask.array.Array],
    ) -> tuple[list[dask.array.Array], int]:
        prefix, depth_levels, store_entries, from_store = (
            self._read_from_store(reference_name, reference_dataset, template, dates, computed_by_date)
            if mixed_layer_depth_store.store_url() and not self._store_disabled
            else ("", None, {}, {})
        )
        computed_dates = [date for date in dates if date not in from_store]
        by_date = {**from_store, **self._written_by_date(dates, computed_by_date, computed_dates)}
        if store_entries and self._store_write and not self._store_disabled and computed_dates:
            self._upload(
                prefix,
                {date: (store_entries[date], template.copy(data=by_date[date])) for date in computed_dates},
                depth_levels,
            )
        return [by_date[date] for date in dates], len(from_store)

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
            logger.info("reference mixed layer depth not spillable (%s): store and reuse off", reason)
            return mixed_layer_depth_dataset
        variable = _mixed_layer_depth_variable(mixed_layer_depth_dataset)
        if not {Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key()} <= set(variable.dims):
            logger.info("reference mixed layer depth has dimensions %s: store and reuse off", variable.dims)
            return mixed_layer_depth_dataset
        ordered, other_dimensions = _start_and_lead_first(variable)
        per_field = _one_chunk_per_field(ordered)
        # A valid date shared by two start dates is computed once, for the first one.
        first_fields, date_numbers = _valid_date_indices(variable)
        start = perf_counter()
        computed_by_date = [per_field[start_index, lead_day] for start_index, lead_day in first_fields]
        stored_by_date, from_store_count = self._stored_by_date(
            str(key[-1]),
            reference_dataset,
            _field_template(variable, other_dimensions),
            _valid_date_names(variable, first_fields),
            computed_by_date,
        )
        fields = _fields_from_dates(stored_by_date, date_numbers)
        data = _in_computed_layout(fields, per_field.chunks, ordered.chunks, variable, other_dimensions)
        stored = _with_mixed_layer_depth_data(mixed_layer_depth_dataset, data)
        self._entries[("reference",) + key] = stored
        logger.info(
            "reference mixed layer depth: %d valid dates for %d fields, %d from the store, done in %.1f s",
            len(first_fields),
            date_numbers.size,
            from_store_count,
            perf_counter() - start,
        )
        return stored


_active_cache: ContextVar[_MixedLayerDepthCache | None] = ContextVar("mixed_layer_depth_cache", default=None)


@contextmanager
def evaluation_cache(store_write: bool = False) -> Iterator[_MixedLayerDepthCache | None]:
    # store_write=True uploads the reference dates computed here to the store, to build it.
    cache = _MixedLayerDepthCache(store_write) if _reuse_enabled() else None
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
