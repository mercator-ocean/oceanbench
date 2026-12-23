# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numcodecs.blosc
import numpy
import pytest
import xarray

from oceanbench.core import gpu_reading


@pytest.fixture
def store_path(tmp_path) -> str:
    values = numpy.random.default_rng(0).normal(size=(3, 4, 50, 70)).astype("f4")
    values[:, :, :20, :30] = numpy.nan
    dimensions = ("time", "depth", "latitude", "longitude")
    dataset = xarray.Dataset({"thetao": (dimensions, values), "packed": (dimensions, values)})
    packing = {"dtype": "i2", "scale_factor": 0.001, "add_offset": 1.0, "_FillValue": -32767}
    chunks = {"chunks": (1, 1, 20, 30), "compressor": numcodecs.blosc.Blosc(cname="lz4")}
    path = str(tmp_path / "fields.zarr")
    dataset.to_zarr(path, encoding={"thetao": chunks, "packed": chunks | packing}, write_empty_chunks=False)
    return path


@pytest.mark.parametrize(
    "selection",
    [{}, {"depth": 2}, {"depth": [3, 0], "time": slice(1, None)}, {"latitude": slice(5, 33), "longitude": 69}],
)
def test_fields_are_the_ones_read_on_the_cpu(numpy_as_cupy, store_path, selection):
    expected = xarray.open_dataset(store_path, engine="zarr", chunks={}).isel(selection).compute()
    with gpu_reading.reading_on_gpu():
        fields = xarray.open_dataset(store_path, engine="zarr", chunks={}).isel(selection).compute()
    xarray.testing.assert_identical(fields, expected)


def test_only_the_chunks_of_the_region_are_read(monkeypatch, numpy_as_cupy, store_path):
    read_keys = []
    original = gpu_reading._read_from_store
    monkeypatch.setattr(
        gpu_reading, "_read_from_store", lambda store, keys: read_keys.extend(keys) or original(store, keys)
    )
    with gpu_reading.reading_on_gpu():
        field = xarray.open_dataset(store_path, engine="zarr", chunks={}).thetao.isel(time=slice(1), depth=slice(1))
        field.isel(latitude=slice(25, 45), longitude=slice(35, 55)).compute()
    assert read_keys == ["thetao/0.0.1.1", "thetao/0.0.2.1"]
