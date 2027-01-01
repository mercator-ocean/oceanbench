# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open Y23 forecasts, r10, with xarray (test branch only)
import xarray
import oceanbench

challenger_dataset: xarray.Dataset = oceanbench.datasets.challenger.nextgen_y23_r10()

challenger_dataset
