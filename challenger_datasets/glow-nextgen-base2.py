# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Open the Base 2 next-gen dev forecasts with xarray (test branch only)
#
# Base 2: a network trained twice as long, with unsmoothed satellite SST as input. Each start uses only inputs
# available in real time at that start, with sea level lag files picked by age minus the 1-day margin, no Argo grey
# list.
#
# Sea surface height: zos = SLA_net + MDT_GLO12 - 0.1148 m, where MDT_GLO12 is GLO-MFC_001_024_mdt on the store grid
# (the file OceanBench reads for 1/4 degree, public/GLO12_MDT/GLO-MFC_001_024_mdt_025deg.zarr). OceanBench's conversion
# zos - MDT - REANALYSIS_MEAN_SEA_SURFACE_HEIGHT_SHIFT (shift -0.1148 m) gives back SLA_net. SLA_net includes the
# model's own sea level offset table (sla_offset_v1, a linear fit on 2010-2021, extrapolated to 2024), not GLO12's.
import xarray
import oceanbench

challenger_dataset: xarray.Dataset = oceanbench.datasets.challenger.glow_nextgen_base2()

challenger_dataset
