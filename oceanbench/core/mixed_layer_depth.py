# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import gsw
import xarray

from oceanbench.core.arrays import beside, is_on_gpu
from oceanbench.core.climate_forecast_standard_names import (
    StandardVariable,
    rename_dataset_with_standard_names,
)
from oceanbench.core.dataset_utils import (
    Dimension,
    Variable,
)
from oceanbench.core.seawater_density import potential_density as potential_density_on_gpu

MAXIMUM_MIXED_LAYER_DEPTH = 600.0
DENSITY_THRESHOLD = 0.03  # kg/m^3 threshold for MLD definition


def compute_mixed_layer_depth(dataset: xarray.Dataset) -> xarray.Dataset:
    return _compute_mixed_layer_depth(mixed_layer_levels(dataset))


def mixed_layer_levels(dataset: xarray.Dataset) -> xarray.Dataset:
    return _cap_depth(_harmonise_dataset(dataset))


def _harmonise_dataset(dataset: xarray.Dataset) -> xarray.Dataset:
    return rename_dataset_with_standard_names(dataset)


def _cap_depth(dataset: xarray.Dataset) -> xarray.Dataset:
    depth_dimension = Dimension.DEPTH.key()
    depth = dataset[depth_dimension]
    return dataset.isel({depth_dimension: (depth <= MAXIMUM_MIXED_LAYER_DEPTH).values})


def _compute_absolute_salinity(
    salinity: xarray.DataArray,
    depth: xarray.DataArray,
    longitude: xarray.DataArray,
    latitude: xarray.DataArray,
) -> xarray.DataArray:
    pressure = gsw.p_from_z(-depth, latitude)
    return gsw.SA_from_SP(salinity, pressure, longitude, latitude)


def _compute_potential_density(
    absolute_salinity: xarray.DataArray,
    temperature: xarray.DataArray,
) -> xarray.DataArray:
    absolute_salinity = absolute_salinity.clip(min=0)  # filter out negative salinities

    conservative_temperature = gsw.CT_from_pt(absolute_salinity, temperature)
    return gsw.sigma0(absolute_salinity, conservative_temperature)


def is_past_density_threshold(dataset: xarray.Dataset) -> xarray.DataArray:
    temperature = dataset[Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()]
    salinity = dataset[Variable.SEA_WATER_SALINITY.key()]
    depth = dataset[Dimension.DEPTH.key()]
    latitude = dataset[Dimension.LATITUDE.key()]
    longitude = dataset[Dimension.LONGITUDE.key()]
    potential_density = (
        potential_density_on_gpu(salinity, temperature)
        if is_on_gpu(salinity)
        else _compute_potential_density(
            _compute_absolute_salinity(salinity, depth, longitude, latitude),
            temperature,
        )
    )
    surface_density = potential_density.isel({Dimension.DEPTH.key(): 0})

    delta_density = potential_density - surface_density
    return delta_density >= DENSITY_THRESHOLD


def _compute_mixed_layer_depth(dataset: xarray.Dataset) -> xarray.Dataset:
    temperature = dataset[Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()]
    depth = dataset[Dimension.DEPTH.key()]
    mask = is_past_density_threshold(dataset)
    threshold_crossed = mask.any(dim=Dimension.DEPTH.key())

    threshold_mixed_layer_depth_index = mask.argmax(dim=Dimension.DEPTH.key())
    deepest_valid_depth_index = _deepest_valid_depth_index(temperature)
    mixed_layer_depth_index = threshold_mixed_layer_depth_index.where(threshold_crossed, deepest_valid_depth_index)
    mixed_layer_depth_depth = _depths_for_indices(depth, mixed_layer_depth_index).assign_attrs(
        {"standard_name": StandardVariable.MIXED_LAYER_THICKNESS.value}
    )
    temperature_mask = xarray.ufuncs.isfinite(temperature.isel({Dimension.DEPTH.key(): 0}))

    masked_mixed_layer_depth = beside(mixed_layer_depth_depth.where(temperature_mask), temperature)

    return xarray.Dataset(
        data_vars={Variable.MIXED_LAYER_DEPTH.key(): masked_mixed_layer_depth},
        coords=dataset.coords,
    )


def _deepest_valid_depth_index(temperature: xarray.DataArray) -> xarray.DataArray:
    depth_dimension = Dimension.DEPTH.key()
    reversed_valid_temperature = xarray.ufuncs.isfinite(temperature).isel({depth_dimension: slice(None, None, -1)})
    reversed_index = reversed_valid_temperature.argmax(dim=depth_dimension)
    return temperature.sizes[depth_dimension] - 1 - reversed_index


def _depths_for_indices(depth: xarray.DataArray, indices: xarray.DataArray) -> xarray.DataArray:
    def depths_of_block(block):
        return beside(depth.values, block)[block]

    return xarray.apply_ufunc(depths_of_block, indices, dask="parallelized", output_dtypes=[depth.dtype])
