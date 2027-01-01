# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Callable
from enum import Enum
from functools import wraps

import numpy
import xarray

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
    GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY = StandardVariable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY
    GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY = StandardVariable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY

    def key(self) -> str:
        return self.value.value


class Dimension(Enum):
    DEPTH = StandardDimension.DEPTH
    LATITUDE = StandardDimension.LATITUDE
    LONGITUDE = StandardDimension.LONGITUDE
    TIME = StandardDimension.TIME
    LEAD_DAY_INDEX = "lead_day_index"
    FIRST_DAY_DATETIME = "first_day_datetime"
    ENSEMBLE_MEMBER = "ensemble_member"

    def key(self) -> str:
        return self.value.value if isinstance(self.value, StandardDimension) else self.value


def ensemble_mean(dataset: xarray.Dataset) -> xarray.Dataset:
    member_key = Dimension.ENSEMBLE_MEMBER.key()
    return dataset.mean(member_key, skipna=False, keep_attrs=True) if member_key in dataset.dims else dataset


def is_global_longitude_grid(longitudes: numpy.ndarray) -> bool:
    """A global grid stops one step short of closing the circle."""
    longitude_step = (longitudes[-1] - longitudes[0]) / (longitudes.size - 1)
    return bool(abs(longitudes[-1] - longitudes[0] + longitude_step - 360) < longitude_step / 2)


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
    Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY.key(): ("meridional geostrophic current", "m/s"),
    Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY.key(): ("zonal geostrophic current", "m/s"),
}

VARIABLE_LABELS: dict[str, str] = {
    variable_key: display_name for variable_key, (display_name, _unit) in VARIABLE_METADATA.items()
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

FIELD_CHUNKS = {"time": 1, "depth": 1, "latitude": -1, "longitude": -1}


def chunked_by_field(dataset: xarray.Dataset) -> xarray.Dataset:
    chunks = {**FIELD_CHUNKS, "lat": -1, "lon": -1}
    return dataset.chunk({name: size for name, size in chunks.items() if name in dataset.dims})


def cached_for_the_last_dataset(
    open_reference_dataset: Callable[[xarray.Dataset], xarray.Dataset],
) -> Callable[[xarray.Dataset], xarray.Dataset]:
    last_dataset = None
    last_reference_dataset = None

    @wraps(open_reference_dataset)
    def cached_reference_dataset(dataset: xarray.Dataset) -> xarray.Dataset:
        nonlocal last_dataset, last_reference_dataset
        if dataset is not last_dataset:
            last_reference_dataset = open_reference_dataset(dataset)
            last_dataset = dataset
        return last_reference_dataset

    return cached_reference_dataset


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
    name: index for index, name in enumerate(["surface", "0-5m", "5-100m", "100-300m", "300-600m", "15m"])
}
