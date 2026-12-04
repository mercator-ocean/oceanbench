# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""A small challenger with four start dates, its reference and its observations, for the sharding tests."""

import numpy
import pandas
import xarray

from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.ocean_mask import OCEAN_MASK_STANDARD_DEPTHS

FIRST_DAYS = numpy.array(
    ["2023-01-04", "2023-01-11", "2023-01-18", "2023-01-25"], dtype="datetime64[ns]"
)
LEAD_DAYS_COUNT = 4
LATITUDES = numpy.arange(0.0, 4.01, 0.25)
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
    shape = (
        len(FIRST_DAYS),
        LEAD_DAYS_COUNT,
        len(DEPTHS),
        len(LATITUDES),
        len(LONGITUDES),
    )
    temperature = 15.0 + scale * generator.normal(0.0, 1.0, shape)
    salinity = 35.0 + scale * generator.normal(0.0, 0.1, shape)
    eastward = 0.2 + scale * generator.normal(0.0, 0.05, shape)
    northward = 0.1 + scale * generator.normal(0.0, 0.05, shape)
    height = 0.5 + scale * generator.normal(0.0, 0.05, shape[:2] + shape[3:])
    height[:, :, 8, 8] = numpy.nan
    # A third start date with other sea surface height NaN, so a shard seeding on its own first start date would seed
    # other particles than the whole evaluation.
    height[2, :, 2:6, 2:6] = numpy.nan
    for values in (temperature, salinity, eastward, northward):
        values[:, :, :, 8, 8] = numpy.nan
    return xarray.Dataset(
        {
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (dimensions, temperature),
            Variable.SEA_WATER_SALINITY.key(): (dimensions, salinity),
            Variable.EASTWARD_SEA_WATER_VELOCITY.key(): (dimensions, eastward),
            Variable.NORTHWARD_SEA_WATER_VELOCITY.key(): (dimensions, northward),
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): (
                [
                    dimension
                    for dimension in dimensions
                    if dimension != Dimension.DEPTH.key()
                ],
                height,
            ),
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): FIRST_DAYS,
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(LEAD_DAYS_COUNT),
            Dimension.DEPTH.key(): DEPTHS,
            Dimension.LATITUDE.key(): LATITUDES,
            Dimension.LONGITUDE.key(): LONGITUDES,
        },
    )


def challenger_dataset() -> xarray.Dataset:
    """Chunked by start date, as the challengers read from Zarr stores: the merge is exact for these chunks."""
    return _dataset(seed=1, scale=1.0).chunk({Dimension.FIRST_DAY_DATETIME.key(): 1})


def reference_dataset(challenger: xarray.Dataset) -> xarray.Dataset:
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    return (
        _dataset(seed=3, scale=0.5)
        .sel({start_date_dimension: challenger[start_date_dimension].values})
        .chunk({start_date_dimension: 1})
    )


def start_observations(
    first_day: numpy.datetime64, observation_count: int = 300
) -> xarray.Dataset:
    """The observations of one start date, the same whatever the other start dates of the evaluation."""
    generator = numpy.random.default_rng(pandas.Timestamp(first_day).toordinal())
    lead_days = generator.integers(0, LEAD_DAYS_COUNT, observation_count)
    observation_dimension = "observation"
    # Shuffled times, so the match-ups of one start date are not in a sorted order.
    return xarray.Dataset(
        {
            Dimension.TIME.key(): (
                observation_dimension,
                numpy.full(observation_count, first_day)
                + lead_days.astype("timedelta64[D]").astype("timedelta64[ns]"),
            ),
            Dimension.LATITUDE.key(): (
                observation_dimension,
                generator.uniform(0.5, 3.5, observation_count),
            ),
            Dimension.LONGITUDE.key(): (
                observation_dimension,
                generator.uniform(10.5, 13.5, observation_count),
            ),
            Dimension.FIRST_DAY_DATETIME.key(): (
                observation_dimension,
                numpy.full(observation_count, first_day),
            ),
            Dimension.DEPTH.key(): (
                observation_dimension,
                generator.uniform(0.0, 120.0, observation_count),
            ),
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (
                observation_dimension,
                15.0 + generator.normal(0.0, 1.0, observation_count),
            ),
            Variable.SEA_WATER_SALINITY.key(): (
                observation_dimension,
                35.0 + generator.normal(0.0, 0.1, observation_count),
            ),
        }
    )


def _next_file_observations(
    first_day: numpy.datetime64, observation_count: int = 40
) -> xarray.Dataset:
    """Observations of the last forecast day of a start date that are in the next day file, read only when the
    observations go on after the forecast of that start date."""
    observations = start_observations(
        first_day + numpy.timedelta64(1, "D"), observation_count
    )
    last_day = first_day + numpy.timedelta64(LEAD_DAYS_COUNT - 1, "D")
    return observations.assign(
        {
            Dimension.TIME.key(): (
                "observation",
                numpy.full(observation_count, last_day),
            ),
            Dimension.FIRST_DAY_DATETIME.key(): (
                "observation",
                numpy.full(observation_count, first_day),
            ),
        }
    )


def observations_by_start(challenger: xarray.Dataset, last_start_date=None):
    """As ``observations.observations_by_start``: the observations stop after the forecast of the last start date
    of the challenger, or of ``last_start_date`` when given."""
    first_days = challenger[Dimension.FIRST_DAY_DATETIME.key()].values
    last_start = (
        numpy.datetime64(last_start_date, "ns")
        if last_start_date is not None
        else first_days.max()
    )
    return (
        (
            xarray.concat(
                [start_observations(first_day), _next_file_observations(first_day)],
                dim="observation",
            )
            if first_day < last_start
            else start_observations(first_day)
        )
        for first_day in first_days
    )
