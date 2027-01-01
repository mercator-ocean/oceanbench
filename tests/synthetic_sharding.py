# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""A small challenger with four start dates, its reference and its observations, for the sharding tests."""

import numpy
import pandas
import xarray

from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.ocean_mask import OCEAN_MASK_STANDARD_DEPTHS
from oceanbench.core.references.observations import climatology_variable_key
from tests import synthetic_class4

FIRST_DAYS = numpy.array(["2023-01-04", "2023-01-11", "2023-01-18", "2023-01-25"], dtype="datetime64[ns]")
LEAD_DAYS_COUNT = 4
LATITUDES_OUTSIDE_EQUATORIAL_BAND = numpy.arange(10.0, 14.01, 0.25)
LONGITUDES = numpy.arange(10.0, 14.01, 0.25)
DEPTHS = numpy.array(OCEAN_MASK_STANDARD_DEPTHS[:3])


def _dataset(seed: int, scale: float) -> xarray.Dataset:
    generator = numpy.random.default_rng(seed)
    dimensions = [
        Dimension.FIRST_DAY_DATETIME.key(),
        Dimension.LEAD_DAY_INDEX.key(),
        Dimension.DEPTH.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
    ]
    shape = (len(FIRST_DAYS), LEAD_DAYS_COUNT, len(DEPTHS), len(LATITUDES_OUTSIDE_EQUATORIAL_BAND), len(LONGITUDES))
    temperature = 15.0 + scale * generator.normal(0.0, 1.0, shape)
    salinity = 35.0 + scale * generator.normal(0.0, 0.1, shape)
    eastward = 0.2 + scale * generator.normal(0.0, 0.05, shape)
    northward = 0.1 + scale * generator.normal(0.0, 0.05, shape)
    height = 0.5 + scale * generator.normal(0.0, 0.05, shape[:2] + shape[3:])
    height[:, :, 8, 8] = numpy.nan
    third_start_only_height_gap = (2, slice(None), slice(2, 6), slice(2, 6))
    height[third_start_only_height_gap] = numpy.nan
    for values in (temperature, salinity, eastward, northward):
        values[:, :, :, 8, 8] = numpy.nan
    return xarray.Dataset(
        {
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (dimensions, temperature),
            Variable.SEA_WATER_SALINITY.key(): (dimensions, salinity),
            Variable.EASTWARD_SEA_WATER_VELOCITY.key(): (dimensions, eastward),
            Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): (dimensions, northward),
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): (
                [dimension for dimension in dimensions if dimension != Dimension.DEPTH.key()],
                height,
            ),
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): FIRST_DAYS,
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(LEAD_DAYS_COUNT),
            Dimension.DEPTH.key(): DEPTHS,
            Dimension.LATITUDE.key(): LATITUDES_OUTSIDE_EQUATORIAL_BAND,
            Dimension.LONGITUDE.key(): LONGITUDES,
        },
    )


def ocean_mask() -> xarray.DataArray:
    mask = synthetic_class4.ocean_mask()
    return mask.assign_coords({Dimension.LATITUDE.key(): mask[Dimension.LATITUDE.key()] + 10.0})


def challenger_dataset() -> xarray.Dataset:
    return _dataset(seed=1, scale=1.0).chunk({Dimension.FIRST_DAY_DATETIME.key(): 1})


def reference_dataset(challenger: xarray.Dataset) -> xarray.Dataset:
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    return (
        _dataset(seed=3, scale=0.5)
        .sel({start_date_dimension: challenger[start_date_dimension].values})
        .chunk({start_date_dimension: 1})
    )


def start_observations(first_day: numpy.datetime64, observation_count: int = 300) -> xarray.Dataset:
    generator = numpy.random.default_rng(pandas.Timestamp(first_day).toordinal())
    unsorted_lead_days = generator.integers(0, LEAD_DAYS_COUNT, observation_count)
    observation_dimension = "observation"
    return xarray.Dataset(
        {
            Dimension.TIME.key(): (
                observation_dimension,
                numpy.full(observation_count, first_day)
                + unsorted_lead_days.astype("timedelta64[D]").astype("timedelta64[ns]"),
            ),
            Dimension.LATITUDE.key(): (observation_dimension, generator.uniform(10.5, 13.5, observation_count)),
            Dimension.LONGITUDE.key(): (observation_dimension, generator.uniform(10.5, 13.5, observation_count)),
            Dimension.FIRST_DAY_DATETIME.key(): (observation_dimension, numpy.full(observation_count, first_day)),
            Dimension.DEPTH.key(): (observation_dimension, generator.uniform(0.0, 120.0, observation_count)),
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (
                observation_dimension,
                15.0 + generator.normal(0.0, 1.0, observation_count),
            ),
            Variable.SEA_WATER_SALINITY.key(): (
                observation_dimension,
                35.0 + generator.normal(0.0, 0.1, observation_count),
            ),
            climatology_variable_key(Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()): (
                observation_dimension,
                15.0 + generator.normal(0.0, 0.5, observation_count),
            ),
        }
    )


def _next_file_observations(first_day: numpy.datetime64, observation_count: int = 40) -> xarray.Dataset:
    observations = start_observations(first_day + numpy.timedelta64(1, "D"), observation_count)
    last_day = first_day + numpy.timedelta64(LEAD_DAYS_COUNT - 1, "D")
    return observations.assign(
        {
            Dimension.TIME.key(): ("observation", numpy.full(observation_count, last_day)),
            Dimension.FIRST_DAY_DATETIME.key(): ("observation", numpy.full(observation_count, first_day)),
        }
    )


def observation_platforms(day) -> pandas.DataFrame:
    """What ``references.observations.observation_platforms`` gives for these observations."""
    observations = pandas.concat([start_observations(first_day).to_dataframe() for first_day in FIRST_DAYS])
    of_previous_day = [
        _next_file_observations(first_day).to_dataframe()
        for first_day in FIRST_DAYS
        if day == pandas.Timestamp(first_day) + pandas.Timedelta(days=LEAD_DAYS_COUNT)
    ]
    daily_file = pandas.concat([observations[observations[Dimension.TIME.key()] == day], *of_previous_day])
    places = daily_file[[Dimension.TIME.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]]
    platforms = places.assign(
        platform=[f"float-{row % 7}" for row in range(len(places))], instrument="argo_profile 854"
    )
    return pandas.concat(
        [
            platforms.assign(variable=variable.key())
            for variable in (Variable.SEA_WATER_POTENTIAL_TEMPERATURE, Variable.SEA_WATER_SALINITY)
        ],
        ignore_index=True,
    )


def observations_by_start(challenger: xarray.Dataset, last_start_date=None):
    first_days = challenger[Dimension.FIRST_DAY_DATETIME.key()].values
    last_start = numpy.datetime64(last_start_date, "ns") if last_start_date is not None else first_days.max()
    return (
        (
            xarray.concat([start_observations(first_day), _next_file_observations(first_day)], dim="observation")
            if first_day < last_start
            else start_observations(first_day)
        )
        for first_day in first_days
    )
