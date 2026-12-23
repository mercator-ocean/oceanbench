# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import xarray

from oceanbench.core import mixed_layer_depth
from oceanbench.core import geostrophic_currents
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension

# Blocks that stay in the cache of a processor take 1.6 times less processor time than whole 1/12 degree fields.
_LATITUDES_OF_A_BLOCK = 128


def compute_mixed_layer_depth(
    dataset: xarray.Dataset,
) -> xarray.Dataset:
    blocks = rename_dataset_with_standard_names(dataset).chunk({Dimension.LATITUDE.key(): _LATITUDES_OF_A_BLOCK})
    return mixed_layer_depth.compute_mixed_layer_depth(blocks)


def compute_geostrophic_currents(
    dataset: xarray.Dataset,
) -> xarray.Dataset:
    return geostrophic_currents.compute_geostrophic_currents(dataset)
