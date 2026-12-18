# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the GLO12 analysis of 2024 as a challenger: the year is cut into the 52 weeks that start on the
# Wednesdays of the benchmark, and lead day index 0 to 6 hold the daily means of the 7 days of each week,
# so that each day from 2024-01-03 to 2024-12-31 is scored once.
import copernicusmarine
import xarray

FIRST_DAY = "2024-01-03"
LAST_DAY = "2024-12-31"
DAYS_PER_WEEK = 7
VARIABLES_BY_DATASET_IDENTIFIER = {
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": ["thetao"],
    "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m": ["so"],
    "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m": ["uo", "vo"],
    "cmems_mod_glo_phy_anfc_0.083deg_P1D-m": ["zos"],
}

daily_dataset: xarray.Dataset = xarray.merge(
    [
        copernicusmarine.open_dataset(
            dataset_id=dataset_identifier,
            variables=variables,
            start_datetime=f"{FIRST_DAY}T00:00:00",
            end_datetime=f"{LAST_DAY}T00:00:00",
            service="arco-geo-series",
            chunk_size_limit=0,
        )
        for dataset_identifier, variables in VARIABLES_BY_DATASET_IDENTIFIER.items()
    ]
)
# Chunk first so that the cast to float32 stays lazy.
daily_dataset = daily_dataset.chunk({"time": 1, "depth": 1, "latitude": -1, "longitude": -1}).astype("float32")

challenger_dataset: xarray.Dataset = (
    daily_dataset.coarsen(time=DAYS_PER_WEEK, boundary="exact")
    .construct(time=("first_day_datetime", "lead_day_index"))
    .drop_vars("time")
    .assign_coords(
        first_day_datetime=daily_dataset["time"].values[::DAYS_PER_WEEK],
        lead_day_index=range(DAYS_PER_WEEK),
    )
)

challenger_dataset
