# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import xarray

from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import VARIABLE_METADATA, Dimension, Variable
from oceanbench.pyramids.builder import LEAD_DAY_DIMENSION, START_DATE_DIMENSION, STORED_VALUES, variable_of_layer

_DEPTH = Dimension.DEPTH.key()
_CURRENTS = (Variable.EASTWARD_SEA_WATER_VELOCITY.key(), Variable.NORTHWARD_SEA_WATER_VELOCITY.key())
_CURRENTS_DEPTH = 15
_LEVEL_VARIABLES = (Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), Variable.SEA_WATER_SALINITY.key())
_LEVEL_DEPTHS = (92, 222, 318)
_LARGEST_LEVEL_DISTANCE_IN_METRES = 1.0


def _deep_layers(name: str, field: xarray.DataArray) -> dict[str, xarray.DataArray]:
    """The currents at 15 m, and temperature and salinity at the model levels that lie at the three depths."""
    if name in _CURRENTS:
        return {f"{name}_{_CURRENTS_DEPTH}m": field.interp({_DEPTH: float(_CURRENTS_DEPTH)})}
    layers = {}
    for depth in _LEVEL_DEPTHS if name in _LEVEL_VARIABLES else ():
        level = field.sel({_DEPTH: depth}, method="nearest")
        level_depth = float(level[_DEPTH])
        if abs(level_depth - depth) <= _LARGEST_LEVEL_DISTANCE_IN_METRES:
            layers[f"{name}_{depth}m"] = level.assign_attrs(level_depth=level_depth)
    return layers


def viewer_layers(dataset: xarray.Dataset) -> xarray.Dataset:
    """The maps of the viewer: the surface, then the deep ones named with their depth. The currents have 15 m only."""
    standardised = rename_dataset_with_standard_names(dataset)
    layers: dict[str, xarray.DataArray] = {}
    for name in STORED_VALUES:
        if name not in standardised.data_vars:
            continue
        field = standardised[name]
        has_depth = _DEPTH in field.dims
        if name not in _CURRENTS:
            layers[name] = field.isel({_DEPTH: 0}) if has_depth else field
        layers |= _deep_layers(name, field) if has_depth else {}
    return (
        xarray.Dataset(
            {
                name: layer.reset_coords(drop=True).assign_attrs(units=VARIABLE_METADATA[variable_of_layer(name)][1])
                for name, layer in layers.items()
            }
        )
        .rename(
            {
                Dimension.FIRST_DAY_DATETIME.key(): START_DATE_DIMENSION,
                Dimension.LEAD_DAY_INDEX.key(): LEAD_DAY_DIMENSION,
            }
        )
        .assign_coords({LEAD_DAY_DIMENSION: dataset[Dimension.LEAD_DAY_INDEX.key()].values + 1})
    )
