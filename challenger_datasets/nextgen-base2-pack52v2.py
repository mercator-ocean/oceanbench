# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the Base 2 obs pack next-gen dev forecasts with xarray (test branch only)
#
# The network of glow-nextgen-base2, fed from the as-issued 2024 observation pack instead of the inputs of
# glow-nextgen-base2.
#
# Sea surface height: zos as in glow-nextgen-base2.
import xarray
import oceanbench

challenger_dataset: xarray.Dataset = oceanbench.datasets.challenger.nextgen_base2_pack52v2()

challenger_dataset
