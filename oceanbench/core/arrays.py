# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Move fields between the memory of the computer and the memory of the GPU."""

import dask
import dask.array
import numpy
import xarray

ArrayLike = numpy.ndarray | xarray.DataArray | xarray.Dataset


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
