# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open GLO12 persistence baseline 1 degree interpolated forecasts with xarray
import xarray
import oceanbench

challenger_dataset: xarray.Dataset = (
    oceanbench.datasets.challenger.glo12_persistence_1_degree()
)

challenger_dataset
