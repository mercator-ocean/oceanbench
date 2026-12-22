# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import subprocess
import sys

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


def test_the_processes_of_the_toolbox_do_not_run_the_main_script_again(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "from oceanbench.core.gpu_reading import _toolbox_processes\n"
        "print('evaluation')\n"
        "print(_toolbox_processes().submit(abs, -1).result())\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["evaluation", "1"]


@pytest.mark.parametrize(
    "selection",
    [{}, {"depth": 2}, {"depth": [3, 0], "time": slice(1, None)}, {"latitude": slice(5, 33), "longitude": 69}],
)
def test_fields_are_the_ones_read_on_the_cpu(numpy_as_cupy, store_path, selection):
    expected = xarray.open_dataset(store_path, engine="zarr", chunks={}).isel(selection).compute()
    with gpu_reading.reading_on_gpu():
        fields = xarray.open_dataset(store_path, engine="zarr", chunks={}).isel(selection).compute()
    xarray.testing.assert_identical(fields, expected)
