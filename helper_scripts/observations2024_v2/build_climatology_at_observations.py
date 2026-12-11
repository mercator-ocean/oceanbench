#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Write the monthly GLORYS climatology at every observation of each day, one zarr per day, named as the
climatology_at_observations module reads them."""

import argparse
import time
from pathlib import Path

import numcodecs
import pandas
import xarray

from oceanbench.core.anomaly_statistics import point_climatology_reader
from oceanbench.core.references.climatology import glorys_monthly_climatology_dataset
from oceanbench.core.references.climatology_at_observations import climatology_at_observations_of_day


def _encoding(table: xarray.Dataset) -> dict:
    compressor = numcodecs.Blosc("zstd", 5, numcodecs.Blosc.SHUFFLE)
    return {name: {"compressor": compressor, "chunks": table[name].shape} for name in table.data_vars}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="first observation day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last observation day, YYYY-MM-DD, included")
    parser.add_argument("--output-directory", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    point_climatology = point_climatology_reader(glorys_monthly_climatology_dataset())
    for day in pandas.date_range(arguments.start, arguments.end):
        output_path = arguments.output_directory / f"{day:%Y%m%d}.zarr"
        if output_path.exists():
            continue
        start_time = time.perf_counter()
        table = climatology_at_observations_of_day(day.to_datetime64(), point_climatology)
        temporary_path = output_path.with_suffix(".zarr.partial")
        table.to_zarr(temporary_path, mode="w", consolidated=True, encoding=_encoding(table))
        temporary_path.rename(output_path)
        print(f"{day:%Y-%m-%d} {time.perf_counter() - start_time:.1f} s", flush=True)


if __name__ == "__main__":
    main()
