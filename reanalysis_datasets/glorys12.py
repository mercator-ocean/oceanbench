# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the GLORYS12 reanalysis of 2024 from Copernicus Marine, with one field per day.
import copernicusmarine
import xarray

challenger_dataset: xarray.Dataset = (
    copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
        variables=["thetao", "so", "uo", "vo", "zos"],
        start_datetime="2024-01-03T00:00:00",
        end_datetime="2024-12-31T00:00:00",
        service="arco-geo-series",
        chunk_size_limit=0,
    )
    # Chunk first so that the cast to float32 stays lazy.
    .chunk({"time": 1, "depth": 1, "latitude": -1, "longitude": -1})
    .astype("float32")
    .assign_attrs(assimilated_observations={"profiles": True, "sea_level": True, "drifter_currents": False})
)

challenger_dataset
