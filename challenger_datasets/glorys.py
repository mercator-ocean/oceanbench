# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open GLORYS 1/4 degree reanalysis as a reference challenger with xarray
import xarray
from oceanbench.core import challenger_datasets

challenger_dataset: xarray.Dataset = challenger_datasets.glorys()

challenger_dataset
