# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open GLOW glowcascade_v5_ring_d10 forecasts with xarray
# Dev test, not an official submission: the served GLOW cascade glowcascade_v5_ring run to 10 lead days, 52 Wednesday
# starts of 2024, 1/4 degree, read from the OceanBench dev bucket. Leads 1-9 are bit-equal to glowcascade_v5_ring;
# lead 10 is forced by the IFS ENS control day 11.
import pandas
import xarray

DEV_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/ml-forecast-outputs/glowcascade_v5_ring_d10"
first_day_datetimes = pandas.date_range("2024-01-03", "2024-12-25", freq="7D")


def open_week(first_day):
    week = xarray.open_zarr(f"{DEV_URL}/{first_day:%Y%m%d}.zarr")
    week = week.rename({"lat": "latitude", "lon": "longitude", "time": "lead_day_index"})
    return week.assign_coords(lead_day_index=range(week.sizes["lead_day_index"]))


challenger_dataset: xarray.Dataset = xarray.concat(
    [open_week(first_day) for first_day in first_day_datetimes], dim="first_day_datetime"
).assign_coords(first_day_datetime=first_day_datetimes.to_pydatetime())

challenger_dataset
