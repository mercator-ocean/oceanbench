# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Move fields between the memory of the computer and the memory of the GPU."""

import dask
import dask.array
import numpy
import xarray

ArrayLike = numpy.ndarray | xarray.DataArray | xarray.Dataset


def check_gpu() -> None:
    try:
        import cupy
        import nvidia.nvcomp  # noqa: F401
        import obstore  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            f'The GPU evaluation needs more packages ({error}). Install them with: pip install "oceanbench[gpu]"'
        ) from error
    if not cupy.is_available():
        raise RuntimeError("No NVIDIA GPU with CUDA 12 was found. The evaluation without the GPU option needs none.")


def gpu_memory() -> int:
    """Bytes that this process can still use on the GPU."""
    import cupy

    pool = cupy.get_default_memory_pool()
    free_bytes = cupy.cuda.Device().mem_info[0] + pool.free_bytes()
    return min(free_bytes, pool.get_limit() or free_bytes)


def limit_gpu_memory(size: int) -> None:
    """
    The memory of earlier arrays is given back, because large fields do not fit between its pieces.

    The memory of the computer used for the copies to the GPU is given back too, or it grows with each task.
    """
    import cupy

    cupy.get_default_pinned_memory_pool().free_all_blocks()
    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    pool.set_limit(size=size)


def is_on_gpu(data: ArrayLike) -> bool:
    if isinstance(data, xarray.Dataset):
        return any(map(is_on_gpu, data.data_vars.values()))
    array = data.variable._data if isinstance(data, xarray.DataArray) else data
    return type(getattr(array, "_meta", array)).__module__.startswith("cupy")


def _moved_to_gpu(array):
    import cupy

    if isinstance(array, dask.array.Array):
        return array.map_blocks(cupy.asarray, dtype=array.dtype, meta=cupy.empty((0,) * array.ndim, array.dtype))
    return cupy.asarray(array)


def _moved_to_cpu(array):
    import cupy

    if isinstance(array, dask.array.Array):
        return array.map_blocks(cupy.asnumpy, dtype=array.dtype, meta=numpy.empty((0,) * array.ndim, array.dtype))
    return cupy.asnumpy(array)


def on_gpu(data: ArrayLike) -> ArrayLike:
    if is_on_gpu(data):
        return data
    if isinstance(data, xarray.Dataset):
        return data.assign({name: on_gpu(values) for name, values in data.data_vars.items()})
    return data.copy(data=_moved_to_gpu(data.data)) if isinstance(data, xarray.DataArray) else _moved_to_gpu(data)


def on_cpu(data: ArrayLike) -> ArrayLike:
    if not is_on_gpu(data):
        return data
    if isinstance(data, xarray.Dataset):
        return data.assign({name: on_cpu(values) for name, values in data.data_vars.items()})
    return data.copy(data=_moved_to_cpu(data.data)) if isinstance(data, xarray.DataArray) else _moved_to_cpu(data)


def beside(values: ArrayLike, reference: ArrayLike) -> ArrayLike:
    """Return the values, moved to the GPU when the reference is there, and lazy when the reference is lazy."""
    if not is_on_gpu(reference):
        return values
    if not dask.is_dask_collection(reference):
        return on_gpu(values)
    return on_gpu(dask.array.asarray(values) if isinstance(values, numpy.ndarray) else values.chunk())


def read_on_gpu(lazy_fields: xarray.Dataset) -> xarray.Dataset:
    """Each block is copied to its place when it is read. Joining the blocks at the end takes twice the memory."""
    import cupy

    blocks = on_gpu(lazy_fields.chunk())
    fields = blocks.assign(
        {name: array.copy(data=cupy.empty(array.shape, array.dtype)) for name, array in blocks.data_vars.items()}
    )
    dask.array.store([blocks[name].data for name in blocks], [fields[name].data for name in blocks], lock=False)
    return fields
