# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Read Zarr fields so that they arrive decompressed on the GPU.

Zarr 2 and xarray only know arrays of the CPU. Inside `reading_on_gpu`, the fields of every dataset are read and
decompressed by the functions of this file instead, and the lazy datasets of the evaluation stay as they are.
"""

import asyncio
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache, partial, reduce
from unittest.mock import patch

import dask.array.optimization
import numpy
import xarray.backends.zarr
import xarray.coding.variables
import xarray.core.duck_array_ops
import xarray.core.indexing
import zarr
from copernicusmarine.core_functions import custom_open_zarr
from dask._task_spec import Alias, GraphNode, Task, _execute_subgraph
from numcodecs.blosc import Blosc

from oceanbench.core.arrays import is_on_gpu
from oceanbench.core.gpu_decoding import decode_chunks

# Threads of each process. With more of them, the processor spends its time changing from one to the other.
_TOOLBOX_THREADS = 8
_OBSTORE_THREADS = "2"
_CONNECTIONS = {"timeout": "120s", "pool_max_idle_per_host": "256"}


class _CopernicusStore(custom_open_zarr.CustomS3Store):
    """The store of the toolbox. It remembers how it was made, so that other processes can make the same one."""

    def __init__(self, **options):
        super().__init__(**options)
        self.options = options

    def __reduce__(self) -> tuple:
        return partial(_copernicus_store, **self.options), ()


@lru_cache(maxsize=32)
def _copernicus_store(**options) -> _CopernicusStore:
    return _CopernicusStore(**options)


@lru_cache(maxsize=1)
def _toolbox_threads() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(_TOOLBOX_THREADS)


def _read_from_copernicus(store: _CopernicusStore, keys: list[str]) -> list[bytes | None]:
    return list(_toolbox_threads().map(store.get, keys))


@lru_cache(maxsize=512)
def _http_store(url: str):
    os.environ.setdefault("TOKIO_WORKER_THREADS", _OBSTORE_THREADS)
    import obstore

    return obstore.store.HTTPStore.from_url(url, client_options=_CONNECTIONS)


def _read_from_url(url: str, keys: list[str]) -> list[bytes | None]:
    store = _http_store(url)

    async def read(key: str) -> bytes | None:
        try:
            return await (await store.get_async(key)).bytes_async()
        except FileNotFoundError:
            return None

    async def read_all() -> list[bytes | None]:
        return await asyncio.gather(*map(read, keys))

    return asyncio.run(read_all())


def _read_from_store(store: zarr.storage.Store, keys: list[str]) -> list[bytes | None]:
    chunks = store.getitems(keys, contexts={})
    return [chunks.get(key) for key in keys]


def _chunk_reader(store: zarr.storage.Store) -> Callable[[list[str]], list[bytes | None]]:
    mapping = getattr(store, "_mutable_mapping", None)
    if isinstance(mapping, _CopernicusStore):
        return partial(_read_from_copernicus, mapping)
    url = getattr(store, "path", "")
    if str(url).startswith(("http://", "https://")):
        return partial(_read_from_url, url)
    return partial(_read_from_store, store)


def _is_field_decodable_on_gpu(array: zarr.Array) -> bool:
    compressor = array.compressor
    return (
        array.ndim >= 3
        and isinstance(compressor, Blosc)
        and compressor.cname == "lz4"
        and compressor.shuffle != Blosc.BITSHUFFLE
        and not array.filters
        and array.order == "C"
        and array.dtype.isnative
    )


def _selection_on_gpu(original: Callable, array: zarr.Array, indexer, out=None, fields=None):
    if out is not None or fields or 0 in indexer.shape or not _is_field_decodable_on_gpu(array):
        return original(array, indexer, out=out, fields=fields)
    import cupy

    chunk_coordinates, chunk_selections, selections = zip(*indexer)
    chunks = _chunk_reader(array.chunk_store)([array._chunk_key(coordinates) for coordinates in chunk_coordinates])
    present = [position for position, chunk in enumerate(chunks) if chunk is not None]
    selected = cupy.full(indexer.shape, array.fill_value or 0, dtype=array.dtype)
    if present:
        chunk_bytes = int(numpy.prod(array.chunks)) * array.dtype.itemsize
        decoded = decode_chunks([chunks[position] for position in present], chunk_bytes)
        for position, chunk in zip(present, decoded.view(array.dtype).reshape(-1, *array.chunks)):
            values = chunk[chunk_selections[position]]
            selected[selections[position]] = values.squeeze(indexer.drop_axes) if indexer.drop_axes else values
    return selected if selected.shape else selected[()]


def _values_of_lazy_array(original: Callable, adapter, key):
    result = original(adapter, key)
    return result.get_duck_array() if hasattr(result, "get_duck_array") else result


def _apply_mask_on_gpu(original: Callable, data, encoded_fill_values: list, decoded_fill_value, dtype):
    if not is_on_gpu(data):
        return original(data, encoded_fill_values, decoded_fill_value, dtype)
    import cupy

    values = data.astype(dtype)
    is_missing = reduce(cupy.logical_or, [values == fill_value for fill_value in encoded_fill_values])
    values[is_missing] = decoded_fill_value
    return values


def _wrap_array_of_gpu(original: Callable, adapter, array) -> None:
    if is_on_gpu(array):
        adapter.array = array
    else:
        original(adapter, array)


def _variable_in_whole_fields(original: Callable, store, name: str) -> xarray.Variable:
    """One Dask block holds the whole grid, so that the chunks of a field are read and decompressed together."""
    variable = original(store, name)
    if variable.ndim >= 3:
        preferred_chunks = {**variable.encoding["preferred_chunks"], **dict(list(variable.sizes.items())[-2:])}
        variable.encoding["preferred_chunks"] = preferred_chunks
    return variable


def _without_aliases(task: GraphNode) -> GraphNode:
    if getattr(task, "func", None) is not _execute_subgraph:
        return task
    steps, *arguments = task.args
    aliases = {key: step.target for key, step in steps.items() if isinstance(step, Alias) and step.target in steps}

    def origin(key):
        return origin(aliases[key]) if key in aliases else key

    origins = {key: origin(key) for key in aliases}
    direct_steps = {key: step if key in aliases else step.substitute(origins) for key, step in steps.items()}
    return Task(task.key, _execute_subgraph, direct_steps, *arguments)


def _slices_joined_with_reads(original: Callable, graph: dict) -> dict:
    """Dask reads only the chunks of a slice when nothing stands between the slice and the read, not even an alias."""
    return original({key: _without_aliases(task) for key, task in graph.items()})


def _single_values_as_scalars(original: Callable, *arguments, **options):
    """CuPy takes scalars beside its arrays, but no NumPy array, even with one value."""
    values = original(*arguments, **options)
    return values[()] if isinstance(values, numpy.ndarray) and values.ndim == 0 else values


def _replaced(owner, name: str, function: Callable):
    original = getattr(owner, name)

    def replacement(*arguments, **options):
        return function(original, *arguments, **options)

    return patch.object(owner, name, replacement)


@contextmanager
def reading_on_gpu() -> Iterator[None]:
    """Datasets must be opened and read inside this context."""
    with (
        patch.object(custom_open_zarr, "CustomS3Store", _copernicus_store),
        _replaced(zarr.core.Array, "_get_selection", _selection_on_gpu),
        _replaced(xarray.backends.zarr.ZarrStore, "open_store_variable", _variable_in_whole_fields),
        _replaced(xarray.core.indexing.ImplicitToExplicitIndexingAdapter, "__getitem__", _values_of_lazy_array),
        _replaced(xarray.core.indexing.NumpyIndexingAdapter, "__init__", _wrap_array_of_gpu),
        _replaced(xarray.coding.variables, "_apply_mask", _apply_mask_on_gpu),
        _replaced(xarray.core.duck_array_ops, "asarray", _single_values_as_scalars),
        _replaced(dask.array.optimization, "_optimize_slices", _slices_joined_with_reads),
    ):
        yield
