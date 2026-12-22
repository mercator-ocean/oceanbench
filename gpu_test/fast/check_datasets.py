# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""One field of each kind of dataset, read by the prototype and by the usual libraries, must be identical."""

import sys

import numpy
import xarray
from fast.datasets import GLO12_ANALYSIS, GLORYS, HEIGHT, TEMPERATURE, ModelDataset, TwelfthDegreeReference
from fast.reader import ChunkReader

from oceanbench.core import challenger_datasets
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names

START = numpy.datetime64("2024-01-03")
LEAD = 2
LEVEL = 5


def compare(name: str, found: numpy.ndarray, expected: numpy.ndarray) -> None:
    found, expected = numpy.squeeze(found), numpy.squeeze(expected)
    same = found.shape == expected.shape and numpy.array_equal(found, expected, equal_nan=True)
    print("PASS" if same else "FAIL", name, found.shape, found.dtype, expected.shape, expected.dtype)
    if not same and found.shape == expected.shape:
        print("  largest gap", numpy.nanmax(numpy.abs(found - expected)))


def main() -> None:
    reader = ChunkReader(numpy)
    files = ModelDataset(reader, "glonet").at(START)
    path = challenger_datasets._glonet_dataset_path(START.astype("datetime64[us]").item())
    print(path)
    dataset = rename_dataset_with_standard_names(xarray.open_zarr(path))
    found = reader.result(files.request(TEMPERATURE, START, numpy.array([LEAD]), (LEVEL,)))
    compare("glonet temperature", found, dataset[TEMPERATURE][LEAD, LEVEL].values)

    if "copernicus" not in sys.argv:
        return
    import copernicusmarine

    day = str(START + numpy.timedelta64(LEAD, "D"))
    for name, dataset_id, variable in (
        (GLORYS, "cmems_mod_glo_phy_my_0.083deg_P1D-m", "thetao"),
        (GLO12_ANALYSIS, "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m", "thetao"),
    ):
        files = TwelfthDegreeReference(reader, name, START, START + numpy.timedelta64(10, "D")).at(START)
        dataset = copernicusmarine.open_dataset(
            dataset_id=dataset_id, variables=[variable], start_datetime=day, end_datetime=day
        )
        depths = dataset.depth.values
        print(name, "depths equal", numpy.array_equal(numpy.sort(depths), files.depths), files.depths[:2])
        found = reader.result(files.request(TEMPERATURE, START, numpy.array([LEAD]), (LEVEL,)))
        expected = dataset[variable].isel(time=0, depth=int(numpy.argsort(depths)[LEVEL])).values
        compare(f"{name} temperature", found, expected)
        height = reader.result(files.request(HEIGHT, START, numpy.array([LEAD])))
        print(name, "height", height.shape, height.dtype, float(numpy.nanmin(height)), float(numpy.nanmax(height)))


if __name__ == "__main__":
    main()
