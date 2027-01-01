# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest
import xarray

from oceanbench.core import taylor_diagram
from oceanbench.core.classIV import ANOMALY_SUM_COLUMNS, _class4_start_sums, class4_rmsd_and_sums_by_start
from oceanbench.core.taylor_diagram import with_taylor_statistics
from tests import synthetic_sharding

VARIABLE = "sea_water_potential_temperature"
ROW = {"standard_name": VARIABLE, "depth": "0-5m", "lead_day": 1, "reference": "observations", "value": 1.0}


def _match_ups(start_dates_count: int, observations_per_start: int = 50) -> pandas.DataFrame:
    generator = numpy.random.default_rng(3)
    count = start_dates_count * observations_per_start
    climatology = generator.uniform(0, 30, count)
    observed_anomaly = generator.normal(0.3, 1.0, count)
    return pandas.DataFrame(
        {
            "first_day": numpy.repeat(pandas.date_range("2024-01-03", periods=start_dates_count, freq="7D"), 50),
            "depth_bin": "0-5m",
            "lead_day": 0,
            "climatology_value": climatology,
            "observation_value": climatology + observed_anomaly,
            "model_value": climatology + 0.7 * observed_anomaly + generator.normal(0, 0.4, count),
        }
    )


def _taylor(match_ups: pandas.DataFrame) -> dict | None:
    return with_taylor_statistics([ROW], _class4_start_sums(match_ups, VARIABLE))[0].get("taylor")


def test_the_statistics_are_those_of_the_anomalies_of_all_start_dates_together() -> None:
    match_ups = _match_ups(3)
    match_ups.loc[4, "model_value"] = numpy.nan
    match_ups.loc[70, "climatology_value"] = numpy.nan
    match_ups.loc[90, "observation_value"] = numpy.nan
    used = match_ups.dropna()
    model_anomaly = used["model_value"] - used["climatology_value"]
    observed_anomaly = used["observation_value"] - used["climatology_value"]

    taylor = _taylor(match_ups)

    assert taylor["correlation"] == pytest.approx(numpy.corrcoef(model_anomaly, observed_anomaly)[0, 1], rel=1e-10)
    assert taylor["standard_deviation_ratio"] == pytest.approx(model_anomaly.std() / observed_anomaly.std(), rel=1e-10)
    assert taylor["uncertainty"] is None


def test_the_uncertainty_is_the_covariance_of_the_position_over_redrawn_start_dates() -> None:
    match_ups = _match_ups(20)
    sums = _class4_start_sums(match_ups, VARIABLE)[ANOMALY_SUM_COLUMNS].to_numpy(dtype=float)
    weights = taylor_diagram._bootstrap_weights(20)
    positions = []
    for start_date_weights in weights:
        count, model, observed, model_square, observed_square, product = start_date_weights @ sums
        observed_variance = observed_square / count - (observed / count) ** 2
        ratio = numpy.sqrt((model_square / count - (model / count) ** 2) / observed_variance)
        correlation = (product / count - model * observed / count**2) / observed_variance / ratio
        positions.append((ratio * correlation, ratio * numpy.sqrt(1 - correlation**2)))
    covariance = numpy.cov(numpy.transpose(positions))

    assert (weights.sum(axis=1) == 20).all()
    assert _taylor(match_ups)["uncertainty"] == pytest.approx([covariance[0, 0], covariance[0, 1], covariance[1, 1]])


def test_start_dates_are_redrawn_in_blocks_of_consecutive_ones() -> None:
    first_weights = taylor_diagram._bootstrap_weights(8)
    assert (first_weights == 1).all()


def test_a_row_without_climatology_or_of_another_reference_has_no_statistics() -> None:
    match_ups = _match_ups(3)
    assert _taylor(match_ups.drop(columns="climatology_value")) is None

    gridded_row = ROW | {"reference": "glorys_reanalysis"}
    assert with_taylor_statistics([gridded_row], _class4_start_sums(match_ups, VARIABLE)) == [gridded_row]


def _class4_sums(challenger: xarray.Dataset) -> pandas.DataFrame:
    return class4_rmsd_and_sums_by_start(
        challenger,
        synthetic_sharding.observations_by_start(challenger),
        synthetic_sharding.ocean_mask(),
        synthetic_sharding.synthetic_class4.VARIABLES,
        keep_sums=True,
    )[1]


def _taylor_by_depth_and_lead_day(sums: pandas.DataFrame) -> list[dict]:
    rows = [
        ROW | {"depth": depth_bin, "lead_day": lead_day + 1}
        for depth_bin in sums["depth_bin"].unique()
        for lead_day in range(synthetic_sharding.LEAD_DAYS_COUNT)
    ]
    return [row["taylor"] for row in with_taylor_statistics(rows, sums) if "taylor" in row]


def test_each_member_has_the_statistics_it_has_alone_and_the_mean_keeps_its_own() -> None:
    ensemble = synthetic_sharding.ensemble_dataset()
    ensemble_taylor = _taylor_by_depth_and_lead_day(_class4_sums(ensemble))
    mean_taylor = _taylor_by_depth_and_lead_day(_class4_sums(ensemble.mean("ensemble_member", skipna=False)))
    taylor_by_member = [
        _taylor_by_depth_and_lead_day(_class4_sums(ensemble.isel(ensemble_member=member))) for member in range(3)
    ]

    assert ensemble_taylor
    for position, taylor in enumerate(ensemble_taylor):
        assert taylor["members"] == [
            [member[position]["correlation"], member[position]["standard_deviation_ratio"]]
            for member in taylor_by_member
        ]
        for statistic, value in mean_taylor[position].items():
            assert taylor[statistic] == (None if value is None else pytest.approx(value, rel=1e-9))
        assert numpy.mean([correlation * ratio for correlation, ratio in taylor["members"]]) == pytest.approx(
            taylor["correlation"] * taylor["standard_deviation_ratio"], rel=1e-9
        )


def test_the_members_use_only_the_observations_where_every_member_has_a_value() -> None:
    ensemble = synthetic_sharding.ensemble_dataset().load()
    is_missing = (ensemble["latitude"] < 11.5) & (ensemble["ensemble_member"] == 1)
    sums = _class4_sums(ensemble.where(~is_missing))

    member_counts = numpy.array(sums["member_anomaly_sums"].tolist())[:, :, 0]
    assert sums["anomaly_count"].sum() < _class4_sums(ensemble)["anomaly_count"].sum()
    assert (member_counts == sums["anomaly_count"].to_numpy(dtype=float)[:, None])[sums["anomaly_count"].notna()].all()


def test_a_forecast_without_members_has_no_member_statistics() -> None:
    sums = _class4_sums(synthetic_sharding.challenger_dataset())
    assert "member_anomaly_sums" not in sums
    assert all("members" not in taylor for taylor in _taylor_by_depth_and_lead_day(sums))
