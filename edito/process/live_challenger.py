# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open one forecast of any model with xarray, from the address of its zarr
from os import environ

import xarray

forecast: xarray.Dataset = xarray.open_dataset(environ["FORECAST_URL"], engine="zarr", chunks={}).sel(
    time=slice(None, environ.get("LAST_OBSERVED_DAY"))
)

# octo writes "elevation" as the standard name of depth
challenger_dataset: xarray.Dataset = (
    forecast.assign_coords({"depth": forecast["depth"].assign_attrs(standard_name="depth")})
    .rename({"time": "lead_day_index"})
    .assign_coords({"lead_day_index": range(forecast.sizes["time"])})
    .expand_dims({"first_day_datetime": forecast["time"].values[:1]})
)

challenger_dataset
