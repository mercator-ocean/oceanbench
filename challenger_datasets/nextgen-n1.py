# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the N1 next-gen dev forecasts with xarray (test branch only)
#
# A next-gen network trained 2013-2022 with cleaned float targets and real float arrival dates, same architecture as
# glow-nextgen-base2, fed from the as-issued 2024 observation pack.
#
# Sea surface height: zos as in glow-nextgen-base2.
import xarray
import oceanbench

challenger_dataset: xarray.Dataset = oceanbench.datasets.challenger.nextgen_n1()

challenger_dataset
