#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Write drogue_lost.csv: when each surface drifter lost its drogue, and the last time of its record.

The dates come from the file headers of the delayed Copernicus product 013_044, read without a login.
Drifters that kept their drogue, or whose record ends before 2024, are not listed.
"""

from pathlib import Path

import netCDF4
import pandas as pd
import s3fs

ENDPOINT = "https://s3.waw3-1.cloudferro.com"
PRODUCT_FOLDER = "mdl-native-03/native/INSITU_GLO_PHY_UV_DISCRETE_MY_013_044"
DATASET = f"{PRODUCT_FOLDER}/cmems_obs-ins_glo_phy-cur_my_drifter_PT1H_202611"
FIRST_DAY = pd.Timestamp("2024-01-01", tz="UTC")
PARALLEL_READS = 8


def _file_paths(file_system: s3fs.S3FileSystem) -> list[str]:
    with file_system.open(f"{DATASET}/index_history.txt") as index_file:
        index = pd.read_csv(index_file, comment="#", header=None, skipinitialspace=True)
    file_names = index[1].str.rsplit("/", n=1).str[-1]
    ends = pd.to_datetime(index[7].str.strip())
    return [f"{DATASET}/history/DC/{file_name}" for file_name in file_names[ends >= FIRST_DAY]]


def _drogue_loss(content: bytes) -> dict[str, str]:
    with netCDF4.Dataset("drifter.nc", memory=content) as drifter:
        return {
            "platform_code": drifter.getncattr("platform_code").strip(),
            "drogue_lost": drifter.getncattr("estimated_drogue_off_date").strip(),
            "last_time": drifter.getncattr("time_coverage_end").strip(),
        }


def main() -> None:
    file_system = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": ENDPOINT})
    contents = file_system.cat(_file_paths(file_system), batch_size=PARALLEL_READS)
    drifters = pd.DataFrame(map(_drogue_loss, contents.values()))
    lost = drifters[~drifters["drogue_lost"].isin(["", "Drogue not lost"])].sort_values("platform_code")
    lost.to_csv(Path(__file__).with_name("drogue_lost.csv"), index=False)
    print(f"{len(drifters)} drifters, {len(lost)} without their drogue")


if __name__ == "__main__":
    main()
