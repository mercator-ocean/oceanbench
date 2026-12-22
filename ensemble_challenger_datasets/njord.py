# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the first 10 of the 20 members of the Njord ensemble forecasts with xarray
import xarray

from oceanbench.core.remote_http import open_remote_zarr

DATASET_REVISION = "73e67b2ce0153add148e2991a2c404d5445d6a0f"
MEMBER_COUNT = 10
STANDARD_NAMES = {
    "zos": "sea_surface_height_above_geoid",
    "thetao": "sea_water_potential_temperature",
    "so": "sea_water_salinity",
    "uo": "eastward_sea_water_velocity",
    "vo": "northward_sea_water_velocity",
}

ensemble_dataset = open_remote_zarr(
    f"https://huggingface.co/datasets/deinal/njord-forecasts/resolve/{DATASET_REVISION}"
    "/njord_ifs_ens_mean_ensemble_forecasts.zarr",
    chunks={},
)

challenger_dataset: xarray.Dataset = xarray.Dataset(
    {
        name: ensemble_dataset[name].assign_attrs(standard_name=standard_name)
        for name, standard_name in STANDARD_NAMES.items()
    }
).isel(ensemble_member=slice(MEMBER_COUNT))

challenger_dataset
