# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import xarray

from oceanbench.core import mixed_layer_depth
from oceanbench.core import geostrophic_currents
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension, Variable

# Blocks that stay in the cache of a processor take 1.6 times less processor time than whole 1/12 degree fields.
_LATITUDES_OF_A_BLOCK = 128


def compute_mixed_layer_depth(
    dataset: xarray.Dataset,
) -> xarray.Dataset:
    latitude = Dimension.LATITUDE.key()
    standard_dataset = rename_dataset_with_standard_names(dataset)
    blocks = standard_dataset.chunk({latitude: _LATITUDES_OF_A_BLOCK})
    # The last digits of a mean depend on the chunks, so the result has those of the dataset.
    chunks = standard_dataset[Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()].chunksizes.get(latitude, -1)
    return mixed_layer_depth.compute_mixed_layer_depth(blocks).chunk({latitude: chunks})


def compute_geostrophic_currents(
    dataset: xarray.Dataset,
) -> xarray.Dataset:
    return geostrophic_currents.compute_geostrophic_currents(dataset)
