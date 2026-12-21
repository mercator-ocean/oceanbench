# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest
import xarray

from oceanbench.core.classIV import class4_rmsd_and_sums
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.reanalysis import (
    assimilated_observations,
    is_reanalysis,
    observation_type,
    scored_days_as_start_dates,
)
from tests import synthetic_class4

_TIME = Dimension.TIME.key()
_FIRST_DAY = Dimension.FIRST_DAY_DATETIME.key()
_LEAD_DAY = Dimension.LEAD_DAY_INDEX.key()


def _daily_dataset(first_day: str, last_day: str, **attributes) -> xarray.Dataset:
    days = pandas.date_range(first_day, last_day)
    return xarray.Dataset(
        {"thetao": (_TIME, numpy.arange(len(days)), {"standard_name": "sea_water_potential_temperature"})},
        coords={_TIME: (_TIME, days, {"standard_name": "time"})},
        attrs=attributes,
    )


def _scored_days(dataset: xarray.Dataset) -> list[str]:
    return [str(day)[:10] for day in scored_days_as_start_dates(dataset)[_FIRST_DAY].values]


def test_the_shape_tells_a_reanalysis_from_a_forecast():
    assert is_reanalysis(_daily_dataset("2024-01-03", "2024-01-09"))
    assert not is_reanalysis(synthetic_class4.challenger_dataset())


def test_a_full_year_is_scored_on_the_days_of_lead_days_1_to_7():
    days = _scored_days(_daily_dataset("2023-12-01", "2025-02-01"))
    assert (len(days), days[0], days[-1]) == (364, "2024-01-03", "2024-12-31")


def test_each_scored_day_keeps_its_own_field():
    scored = scored_days_as_start_dates(_daily_dataset("2024-01-01", "2024-01-09"))
    assert scored["sea_water_potential_temperature"].sizes == {_LEAD_DAY: 1, _FIRST_DAY: 7}
    assert scored["sea_water_potential_temperature"].values[0].tolist() == [2, 3, 4, 5, 6, 7, 8]


def test_a_week_with_a_missing_day_is_not_scored():
    dataset = _daily_dataset("2024-01-03", "2024-01-23").drop_sel({_TIME: "2024-01-12"})
    days = _scored_days(dataset)
    assert (len(days), days[6], days[7]) == (14, "2024-01-09", "2024-01-17")


def test_fields_dated_at_noon_belong_to_their_day():
    dataset = _daily_dataset("2024-01-03", "2024-01-09")
    at_noon = dataset.assign_coords({_TIME: dataset[_TIME] + numpy.timedelta64(12, "h")})
    assert _scored_days(at_noon) == _scored_days(dataset)


def test_a_dataset_without_a_whole_scored_week_is_refused():
    with pytest.raises(ValueError, match="whole weeks"):
        scored_days_as_start_dates(_daily_dataset("2024-01-04", "2024-01-10"))


def test_two_fields_on_the_same_day_are_refused():
    dataset = _daily_dataset("2024-01-03", "2024-01-09")
    with pytest.raises(ValueError, match="one field per day"):
        scored_days_as_start_dates(xarray.concat([dataset, dataset.isel({_TIME: [-1]})], dim=_TIME))


@pytest.mark.parametrize(
    "attributes",
    [{}, {"assimilated_observations": {"argo": True}}, {"assimilated_observations": {"profiles": "yes"}}],
)
def test_a_dataset_must_declare_its_assimilated_observations(attributes):
    with pytest.raises(ValueError, match="assimilated_observations"):
        assimilated_observations(_daily_dataset("2024-01-03", "2024-01-09", **attributes))


def test_an_unknown_observation_type_may_be_left_out():
    declared = {"profiles": True, "drifter_currents": False}
    assert assimilated_observations(_daily_dataset("2024-01-03", "2024-01-09", assimilated_observations=declared)) == (
        declared
    )


@pytest.mark.parametrize(
    ("standard_name", "depth", "expected"),
    [
        ("sea_water_potential_temperature", "surface", "drifter_temperature"),
        ("sea_water_potential_temperature", "0-5m", "profiles"),
        ("sea_water_salinity", "300-600m", "profiles"),
        ("sea_surface_height_above_geoid", "surface", "sea_level"),
        ("eastward_sea_water_velocity", "15m", "drifter_currents"),
        ("northward_sea_water_velocity", "15m", "drifter_currents"),
    ],
)
def test_each_score_has_an_observation_type(standard_name, depth, expected):
    assert observation_type(standard_name, depth) == expected


def _week_long_forecast() -> xarray.Dataset:
    return (
        synthetic_class4.challenger_dataset()
        .isel({_FIRST_DAY: [0], _LEAD_DAY: [0, 1, 2, 0, 1, 2, 0]})
        .assign_coords({_LEAD_DAY: numpy.arange(7)})
    )


def _first_start_observations() -> xarray.Dataset:
    observations = synthetic_class4.observations_dataset()
    return observations.isel(observation=observations[_FIRST_DAY].values == synthetic_class4.FIRST_DAYS[0])


def _pooled_rmsd(challenger: xarray.Dataset, observations: xarray.Dataset) -> pandas.Series:
    _, sums = class4_rmsd_and_sums(
        challenger, observations, synthetic_class4.ocean_mask(), synthetic_class4.VARIABLES, keep_sums=True
    )
    totals = sums.groupby(["variable", "depth_bin"], observed=True)[["sum_of_squares", "scored"]].sum()
    return numpy.sqrt(totals["sum_of_squares"] / totals["scored"])


def test_daily_fields_score_like_the_lead_days_of_a_forecast_that_holds_the_same_fields():
    forecast = _week_long_forecast()
    days = pandas.date_range(synthetic_class4.FIRST_DAYS[0], periods=7)
    daily = forecast.isel({_FIRST_DAY: 0}, drop=True).rename({_LEAD_DAY: _TIME}).assign_coords({_TIME: days})
    observations = _first_start_observations()
    daily_observations = observations.assign({_FIRST_DAY: observations[_TIME].dt.floor("D")}).sortby(_FIRST_DAY)

    expected = _pooled_rmsd(forecast, observations)
    actual = _pooled_rmsd(scored_days_as_start_dates(daily), daily_observations)

    assert len(expected) > 0
    pandas.testing.assert_series_equal(actual, expected, check_exact=False, rtol=1e-12)
