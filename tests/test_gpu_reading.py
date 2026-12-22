# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import sys

import numcodecs.blosc
import numpy
import pytest
import xarray

from oceanbench.core import gpu_reading


def _decode_chunks_on_cpu(chunks: list[bytes], chunk_bytes: int) -> numpy.ndarray:
    decoded = [numpy.frombuffer(numcodecs.blosc.decompress(chunk), dtype=numpy.uint8) for chunk in chunks]
    assert {len(chunk) for chunk in decoded} == {chunk_bytes}
    return numpy.stack(decoded)


@pytest.fixture
def numpy_as_cupy(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", numpy)
    monkeypatch.setattr(gpu_reading, "decode_chunks", _decode_chunks_on_cpu)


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
