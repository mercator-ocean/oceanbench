# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from enum import Enum

import numpy

from oceanbench.core.climate_forecast_standard_names import (
    StandardDimension,
    StandardVariable,
)


SPATIAL_COORDINATE_ALIGNMENT_ATOL = 1e-4


class Variable(Enum):
    SEA_SURFACE_HEIGHT_ABOVE_GEOID = StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID
    SEA_WATER_POTENTIAL_TEMPERATURE = StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE
    SEA_WATER_SALINITY = StandardVariable.SEA_WATER_SALINITY
    NORTHWARD_SEA_WATER_VELOCITY = StandardVariable.NORTHWARD_SEA_WATER_VELOCITY
    EASTWARD_SEA_WATER_VELOCITY = StandardVariable.EASTWARD_SEA_WATER_VELOCITY
    MIXED_LAYER_DEPTH = StandardVariable.MIXED_LAYER_THICKNESS
    GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY = (
        StandardVariable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY
    )
    GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY = (
        StandardVariable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY
    )

    def key(self) -> str:
        return self.value.value


class Dimension(Enum):
    DEPTH = StandardDimension.DEPTH
    LATITUDE = StandardDimension.LATITUDE
    LONGITUDE = StandardDimension.LONGITUDE
    TIME = StandardDimension.TIME
    LEAD_DAY_INDEX = "lead_day_index"
    FIRST_DAY_DATETIME = "first_day_datetime"

    def key(self) -> str:
        return (
            self.value.value
            if isinstance(self.value, StandardDimension)
            else self.value
        )


def is_global_longitude_grid(longitudes: numpy.ndarray) -> bool:
    """A global grid stops one step short of closing the circle."""
    longitude_step = (longitudes[-1] - longitudes[0]) / (longitudes.size - 1)
    return bool(
        abs(longitudes[-1] - longitudes[0] + longitude_step - 360) < longitude_step / 2
    )


class DepthLevel(Enum):
    SURFACE = 4.940250e-01
    MINUS_50_METERS = 4.737369e01
    MINUS_100_METERS = 9.232607e01
    MINUS_200_METERS = 2.224752e02
    MINUS_300_METERS = 3.181274e02
    MINUS_500_METERS = 5.410889e02


VARIABLE_METADATA: dict[str, tuple[str, str]] = {
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): ("sea surface height", "m"),
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): ("temperature", "°C"),
    Variable.SEA_WATER_SALINITY.key(): ("salinity", "PSU"),
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): ("meridional current", "m/s"),
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(): ("zonal current", "m/s"),
    Variable.MIXED_LAYER_DEPTH.key(): ("mixed layer depth", "m"),
    Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY.key(): (
        "meridional geostrophic current",
        "m/s",
    ),
    Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY.key(): (
        "zonal geostrophic current",
        "m/s",
    ),
}

VARIABLE_LABELS: dict[str, str] = {
    variable_key: display_name
    for variable_key, (display_name, _unit) in VARIABLE_METADATA.items()
}

DEPTH_LABELS: dict[DepthLevel, str] = {
    DepthLevel.SURFACE: "surface",
    DepthLevel.MINUS_50_METERS: "50m",
    DepthLevel.MINUS_100_METERS: "100m",
    DepthLevel.MINUS_200_METERS: "200m",
    DepthLevel.MINUS_300_METERS: "300m",
    DepthLevel.MINUS_500_METERS: "500m",
}

LEAD_DAYS_COUNT = 10

# Every challenger and reference is opened with one dask chunk per horizontal field (one variable, one day, one
# depth): the native zarr tiles (512 x 2048 for the references, 640 x 1280 for the GLO12 forecasts, 256 x 512 for
# LangYa, WenHai and XiHe) give many more dask tasks per start date, and tilings that differ between a challenger and
# its reference make every comparison rechunk. Stored chunks that hold several days or depths are kept whole (GLONET
# 2 days x 3 depths, GLO36v1 7 depths, the quarter degree references 10 days), so no stored chunk is read twice.
HORIZONTAL_DIMENSIONS = ("latitude", "longitude", "lat", "lon")
LATITUDE_DIMENSIONS = ("latitude", "lat")
# Upper bound of one dask chunk; above it the field is split along latitude at the store's own latitude tiles.
# The largest layout today is GLO36v1, 7 depths x 2041 x 4320 float32 = 247 MB.
MAXIMUM_CHUNK_BYTES = 256 * 1024 * 1024


def _stored_chunks(variable) -> dict[str, int]:
    """The chunk sizes of the store a variable was read from, by dimension, from its own encoding (zarr metadata)."""
    preferred = variable.encoding.get("preferred_chunks")
    if isinstance(preferred, dict):
        return {
            name: int(size) for name, size in preferred.items() if isinstance(size, int)
        }
    stored = variable.encoding.get("chunks")
    if isinstance(stored, (tuple, list)) and len(stored) == len(variable.dims):
        return {name: int(size) for name, size in zip(variable.dims, stored)}
    return {}


def field_chunks(variable) -> dict[str, int]:
    """One chunk per horizontal field; along any other dimension 1, unless the store's chunks hold several steps
    there, in which case the store's chunk size, so that no stored chunk is read twice. A chunk larger than
    ``MAXIMUM_CHUNK_BYTES`` is split along latitude in whole stored latitude tiles."""
    stored = _stored_chunks(variable)
    chunks = {
        name: (
            -1
            if name in HORIZONTAL_DIMENSIONS
            else max(1, min(stored.get(name, 1), variable.sizes[name]))
        )
        for name in variable.dims
    }
    sizes = [
        variable.sizes[name] if size == -1 else size for name, size in chunks.items()
    ]
    chunk_bytes = int(numpy.prod(sizes)) * variable.dtype.itemsize
    latitude = next(
        (name for name in variable.dims if name in LATITUDE_DIMENSIONS), None
    )
    if chunk_bytes > MAXIMUM_CHUNK_BYTES and latitude is not None:
        tile = max(1, min(stored.get(latitude, 1), variable.sizes[latitude]))
        rows_allowed = max(
            1, MAXIMUM_CHUNK_BYTES * variable.sizes[latitude] // chunk_bytes
        )
        chunks[latitude] = min(
            variable.sizes[latitude], max(tile, rows_allowed // tile * tile)
        )
    return chunks


def chunked_by_field(dataset):
    """The dataset with every gridded variable chunked by ``field_chunks``; the shared chunking of every challenger
    and reference opening. Variables with no horizontal dimension (coordinates, scalars) are left as they are.
    """
    return dataset.assign(
        {
            name: variable.chunk(field_chunks(variable))
            for name, variable in dataset.data_vars.items()
            if any(dimension in HORIZONTAL_DIMENSIONS for dimension in variable.dims)
        }
    )


# For class IV validation :

DEPTH_BINS_DEFAULT: dict[str, tuple[float, float]] = {
    "0-5m": (0, 5),
    "5-100m": (5, 100),
    "100-300m": (100, 300),
    "300-600m": (300, 600),
}

VARIABLE_DISPLAY_ORDER: dict[str, int] = {
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): 0,
    Variable.SEA_WATER_SALINITY.key(): 1,
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): 2,
    Variable.EASTWARD_SEA_WATER_VELOCITY.key(): 3,
    Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): 4,
}

DEPTH_BIN_DISPLAY_ORDER: dict[str, int] = {
    name: index
    for index, name in enumerate(
        ["surface", "0-5m", "5-100m", "100-300m", "300-600m", "15m"]
    )
}
