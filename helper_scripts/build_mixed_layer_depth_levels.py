# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the saved mixed layer levels of one reference on one grid (see ``reference_mixed_layer_depth.py``).

Contributor housekeeping, run once for each reference and grid when the mixed layer depth calculation changes:

    python helper_scripts/build_mixed_layer_depth_levels.py glorys_reanalysis quarter_degree <output directory>

It only writes to the output directory. The quarter and twelfth degree files need a Copernicus Marine login.
"""

import argparse
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numcodecs
import numpy
import pandas
import xarray

from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import LEAD_DAYS_COUNT, Variable
from oceanbench.core.mixed_layer_depth import MAXIMUM_MIXED_LAYER_DEPTH
from oceanbench.core.reference_mixed_layer_depth import saved_levels
from oceanbench.core.references import glo12, glorys
from oceanbench.core.remote_http import open_remote_zarr

DAYS_BETWEEN_STARTS = 7
LATITUDES_PER_BLOCK = 96
COMPRESSOR = numcodecs.Blosc("zstd", 5, numcodecs.Blosc.SHUFFLE)


class Reference(NamedTuple):
    one_degree_url: Callable[[numpy.datetime64], str]
    quarter_degree_url: Callable[[numpy.datetime64], str]
    open_twelfth_degree: Callable[[numpy.datetime64, int, numpy.ndarray], xarray.Dataset]


REFERENCES = {
    "glorys_reanalysis": Reference(glorys._glorys_1_degree_path, glorys._glorys_1_4_path, glorys._glorys_1_12_path),
    "glo12_analysis": Reference(glo12._glo12_1_degree_path, glo12._glo12_1_4_path, glo12._glo12_1_12_path),
}


def _temperature_and_salinity(dataset: xarray.Dataset) -> xarray.Dataset:
    return rename_dataset_with_standard_names(dataset)[
        [Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), Variable.SEA_WATER_SALINITY.key()]
    ]


def _one_degree(reference: Reference, start: numpy.datetime64) -> xarray.Dataset:
    dataset = open_remote_zarr(reference.one_degree_url(start), chunks={})
    levels_count = int((dataset.depth <= MAXIMUM_MIXED_LAYER_DEPTH).sum()) + 1
    return _temperature_and_salinity(dataset).isel(depth=slice(levels_count))


def _twelfth_degree(reference: Reference, start: numpy.datetime64) -> xarray.Dataset:
    depths = _one_degree(reference, start).depth.values
    return _temperature_and_salinity(reference.open_twelfth_degree(start, LEAD_DAYS_COUNT, depths))


def _quarter_degree(reference: Reference, start: numpy.datetime64) -> xarray.Dataset:
    """The quarter degree reference has only some of the levels, the others come from the twelfth degree one."""
    quarter_degree = _temperature_and_salinity(open_remote_zarr(reference.quarter_degree_url(start), chunks={}))
    twelfth_degree = _twelfth_degree(reference, start)
    other_depths = numpy.setdiff1d(twelfth_degree.depth, quarter_degree.depth)
    other_levels = _on_quarter_degree_grid(twelfth_degree.sel(depth=other_depths), quarter_degree)
    return xarray.concat([quarter_degree, other_levels], "depth").sel(depth=twelfth_degree.depth.values)


def _on_quarter_degree_grid(twelfth_degree: xarray.Dataset, quarter_degree: xarray.Dataset) -> xarray.Dataset:
    """The nearest point, without a value next to land, as in the quarter degree reference."""
    rows = twelfth_degree.indexes["latitude"].get_indexer(quarter_degree.latitude, method="nearest")
    columns = twelfth_degree.indexes["longitude"].get_indexer(quarter_degree.longitude, method="nearest")
    corners = [
        twelfth_degree.isel(
            latitude=numpy.maximum(rows - south, 0),
            longitude=(columns - west) % twelfth_degree.sizes["longitude"],
        ).assign_coords(latitude=quarter_degree.latitude, longitude=quarter_degree.longitude)
        for south, west in product((0, 1), repeat=2)
    ]
    return corners[0].where(xarray.concat([corner.notnull() for corner in corners], "corner").all("corner"))


GRIDS = {"one_degree": _one_degree, "quarter_degree": _quarter_degree, "twelfth_degree": _twelfth_degree}


def _saved_days(dataset: xarray.Dataset, days: pandas.DatetimeIndex) -> xarray.Dataset:
    # Selecting the days stops the build when one is missing.
    blocks = dataset.sel(time=days).chunk({"time": 1, "depth": -1, "latitude": LATITUDES_PER_BLOCK})
    return saved_levels(blocks).assign_coords(time=days).drop_encoding().compute()


def _creation_arguments(days_count: int, saved: xarray.Dataset) -> dict:
    return {
        "mode": "w-",
        "encoding": {
            "time": {"units": "days since 1950-01-01", "dtype": "int64", "chunks": (days_count,)},
            **{
                name: {"compressor": COMPRESSOR, "chunks": (1, *variable.shape[1:])}
                for name, variable in saved.data_vars.items()
            },
        },
    }


def _build(reference_name: str, resolution: str, output_directory: Path, starts: pandas.DatetimeIndex) -> None:
    path = output_directory / f"{reference_name}_{resolution}.zarr"
    days_count = DAYS_BETWEEN_STARTS * (starts.size - 1) + LEAD_DAYS_COUNT
    for start in starts:
        days = pandas.date_range(start, periods=LEAD_DAYS_COUNT if start == starts[-1] else DAYS_BETWEEN_STARTS)
        saved = _saved_days(GRIDS[resolution](REFERENCES[reference_name], start.to_datetime64()), days)
        arguments = _creation_arguments(days_count, saved) if start == starts[0] else {"append_dim": "time"}
        saved.to_zarr(path, **arguments)
        print(f"{path.name}: written up to {days[-1]:%Y-%m-%d}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", choices=REFERENCES)
    parser.add_argument("resolution", choices=GRIDS)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--first-start", default="2024-01-03", help="first weekly start date")
    parser.add_argument("--last-start", default="2024-12-25", help="last weekly start date, built with all its days")
    arguments = parser.parse_args()
    starts = pandas.date_range(arguments.first_start, arguments.last_start, freq=f"{DAYS_BETWEEN_STARTS}D")
    _build(arguments.reference, arguments.resolution, arguments.output_directory, starts)


if __name__ == "__main__":
    main()
