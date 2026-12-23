# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import xarray

from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import VARIABLE_METADATA, Dimension, Variable
from oceanbench.pyramids.builder import LEAD_DAY_DIMENSION, START_DATE_DIMENSION, VariableSpec

# The viewer maps show these variables at the surface (shallowest level), the currents at 15 m, and temperature and
# salinity at the model levels nearest to three depths.
_SURFACE_DEPTH_LABEL = "surface"
_FIFTEEN_METRE_DEPTH_LABEL = "15m"
_FIFTEEN_METRES = 15.0
_LEVEL_DEPTHS = (92, 222, 318)
_LARGEST_LEVEL_DISTANCE_IN_METRES = 1.0

_SURFACE_VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(),
    Variable.SEA_WATER_SALINITY.key(),
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(),
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(),
]
_FIFTEEN_METRE_VARIABLES = [
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(),
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(),
]
_LEVEL_VARIABLES = [
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(),
    Variable.SEA_WATER_SALINITY.key(),
]

_DISPLAY_COLORMAP = {
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): "balance",
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): "thermal",
    Variable.SEA_WATER_SALINITY.key(): "haline",
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(): "balance",
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): "balance",
}


def _rename_to_viewer_coordinates(field: xarray.DataArray) -> xarray.DataArray:
    lead_days = field[Dimension.LEAD_DAY_INDEX.key()].values + 1
    return (
        field.rename(
            {
                Dimension.FIRST_DAY_DATETIME.key(): START_DATE_DIMENSION,
                Dimension.LEAD_DAY_INDEX.key(): LEAD_DAY_DIMENSION,
            }
        )
        .assign_coords({LEAD_DAY_DIMENSION: lead_days})
        .reset_coords(drop=True)
    )


def _surface_layer(dataset: xarray.Dataset, variable_key: str) -> xarray.DataArray:
    field = dataset[variable_key]
    if Dimension.DEPTH.key() in field.dims:
        field = field.isel({Dimension.DEPTH.key(): 0})
    return _rename_to_viewer_coordinates(field)


def _fifteen_metre_layer(dataset: xarray.Dataset, variable_key: str) -> xarray.DataArray:
    field = dataset[variable_key].interp({Dimension.DEPTH.key(): _FIFTEEN_METRES})
    return _rename_to_viewer_coordinates(field)


def _level_layer(dataset: xarray.Dataset, variable_key: str, depth: int) -> xarray.DataArray | None:
    """The model level nearest to ``depth``, without interpolation, or None when the model has none that close."""
    field = dataset[variable_key]
    if Dimension.DEPTH.key() not in field.dims:
        return None
    level = field.sel({Dimension.DEPTH.key(): depth}, method="nearest")
    level_depth = float(level[Dimension.DEPTH.key()])
    if abs(level_depth - depth) > _LARGEST_LEVEL_DISTANCE_IN_METRES:
        return None
    return _rename_to_viewer_coordinates(level).assign_attrs(level_depth=level_depth)


def _layer_spec(variable_key: str, depth_label: str) -> VariableSpec:
    return VariableSpec(
        standard_name=variable_key,
        depth=depth_label,
        units=VARIABLE_METADATA[variable_key][1],
        default_colormap=_DISPLAY_COLORMAP[variable_key],
    )


def viewer_layers(dataset: xarray.Dataset) -> tuple[xarray.Dataset, dict[str, VariableSpec]]:
    """Layer dataset and per-layer specs ready for :func:`builder.build_pyramid`."""
    standardised = rename_dataset_with_standard_names(dataset)
    layers: dict[str, xarray.DataArray] = {}
    specs: dict[str, VariableSpec] = {}

    for variable_key in _SURFACE_VARIABLES:
        if variable_key in standardised.data_vars:
            layers[variable_key] = _surface_layer(standardised, variable_key)
            specs[variable_key] = _layer_spec(variable_key, _SURFACE_DEPTH_LABEL)

    for variable_key in _FIFTEEN_METRE_VARIABLES:
        if variable_key in standardised.data_vars and Dimension.DEPTH.key() in standardised[variable_key].dims:
            layer_key = f"{variable_key}_{_FIFTEEN_METRE_DEPTH_LABEL}"
            layers[layer_key] = _fifteen_metre_layer(standardised, variable_key)
            specs[layer_key] = _layer_spec(variable_key, _FIFTEEN_METRE_DEPTH_LABEL)

    for variable_key in _LEVEL_VARIABLES:
        for depth in _LEVEL_DEPTHS if variable_key in standardised.data_vars else ():
            layer = _level_layer(standardised, variable_key, depth)
            if layer is not None:
                layers[f"{variable_key}_{depth}m"] = layer
                specs[f"{variable_key}_{depth}m"] = _layer_spec(variable_key, f"{depth}m")

    for layer_key, layer in layers.items():
        # The zarr attributes spell the units like the manifest, not like the source (degrees_C, 1e-3).
        layer.attrs["units"] = specs[layer_key].units
    return xarray.Dataset(layers), specs
