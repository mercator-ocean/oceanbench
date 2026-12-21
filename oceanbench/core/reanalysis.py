# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
A reanalysis or analysis has one field per day, on a time dimension, and no lead days. It is scored against the
observations of its own days, by giving each day to the Class IV code as a start date with a single lead day.
"""

import pandas
import xarray

from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension, Variable

# The days that lead days 1 to 7 of the 52 forecasts of 2024 cover.
FIRST_SCORED_DAY = pandas.Timestamp("2024-01-03")
LAST_SCORED_DAY = pandas.Timestamp("2024-12-31")
DAYS_PER_WEEK = 7

ASSIMILATED_OBSERVATIONS_ATTRIBUTE = "assimilated_observations"
PROFILES = "profiles"
SEA_LEVEL = "sea_level"
DRIFTER_TEMPERATURE = "drifter_temperature"
DRIFTER_CURRENTS = "drifter_currents"
OBSERVATION_TYPES = [PROFILES, SEA_LEVEL, DRIFTER_TEMPERATURE, DRIFTER_CURRENTS]

_SURFACE_OBSERVATION_TYPES = {
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): SEA_LEVEL,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): DRIFTER_TEMPERATURE,
}
_CURRENT_VARIABLES = [Variable.EASTWARD_SEA_WATER_VELOCITY.key(), Variable.NORTHWARD_SEA_WATER_VELOCITY.key()]


def is_reanalysis(dataset: xarray.Dataset) -> bool:
    dimensions = rename_dataset_with_standard_names(dataset).dims
    return Dimension.TIME.key() in dimensions and Dimension.LEAD_DAY_INDEX.key() not in dimensions


def observation_type(standard_name: str, depth: str) -> str:
    if standard_name in _CURRENT_VARIABLES:
        return DRIFTER_CURRENTS
    if depth == "surface":
        return _SURFACE_OBSERVATION_TYPES[standard_name]
    return PROFILES


def assimilated_observations(reanalysis_dataset: xarray.Dataset) -> dict[str, bool]:
    declared = reanalysis_dataset.attrs.get(ASSIMILATED_OBSERVATIONS_ATTRIBUTE)
    if (
        not isinstance(declared, dict)
        or not set(declared) <= set(OBSERVATION_TYPES)
        or not all(isinstance(value, bool) for value in declared.values())
    ):
        raise ValueError(
            f"A reanalysis dataset needs an {ASSIMILATED_OBSERVATIONS_ATTRIBUTE!r} attribute, a dictionary of True or "
            f"False for each of {', '.join(OBSERVATION_TYPES)}. Leave out the ones you do not know. Found {declared!r}."
        )
    return declared


def _days(reanalysis_dataset: xarray.Dataset) -> pandas.DatetimeIndex:
    days = pandas.DatetimeIndex(reanalysis_dataset[Dimension.TIME.key()].values).floor("D")
    if not (days.is_monotonic_increasing and days.is_unique):
        raise ValueError("A reanalysis dataset must have one field per day, in increasing order of time")
    return days


def _is_in_a_whole_scored_week(days: pandas.DatetimeIndex) -> pandas.Series:
    is_scored = pandas.Series((days >= FIRST_SCORED_DAY) & (days <= LAST_SCORED_DAY))
    weeks = pandas.Series((days - FIRST_SCORED_DAY).days // DAYS_PER_WEEK)
    return is_scored & (weeks.groupby(weeks).transform("size") == DAYS_PER_WEEK)


def scored_days_as_start_dates(reanalysis_dataset: xarray.Dataset) -> xarray.Dataset:
    dataset = rename_dataset_with_standard_names(reanalysis_dataset)
    days = _days(dataset)
    is_scored = _is_in_a_whole_scored_week(days).to_numpy()
    if not is_scored.any():
        raise ValueError(
            "A reanalysis is scored on whole weeks, Wednesday to Tuesday, "
            f"from {FIRST_SCORED_DAY.date()} to {LAST_SCORED_DAY.date()}, and the dataset has none"
        )
    return (
        dataset.isel({Dimension.TIME.key(): is_scored})
        .drop_vars(Dimension.TIME.key())
        .rename({Dimension.TIME.key(): Dimension.FIRST_DAY_DATETIME.key()})
        .assign_coords({Dimension.FIRST_DAY_DATETIME.key(): days[is_scored].to_numpy()})
        .expand_dims({Dimension.LEAD_DAY_INDEX.key(): [0]})
    )
