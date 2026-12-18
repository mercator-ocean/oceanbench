# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the Base 2 no late floats next-gen dev forecasts with xarray (test branch only)
#
# The Base 2 network and inputs of glow-nextgen-base2, less the Argo profiles that were not yet on the Argo data centre
# (GDAC) at the start date, by their creation date there. Some of these profiles reached forecast centres earlier by
# another route, so this run removes more profiles than a real-time system would.
#
# Sea surface height: zos as in glow-nextgen-base2.
import xarray
import oceanbench

challenger_dataset: xarray.Dataset = oceanbench.datasets.challenger.nextgen_base2_nolate()

challenger_dataset
