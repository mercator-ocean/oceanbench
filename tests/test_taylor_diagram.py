# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest

from oceanbench.core import taylor_diagram
from oceanbench.core.classIV import ANOMALY_SUM_COLUMNS, _class4_start_sums
from oceanbench.core.taylor_diagram import with_taylor_statistics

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
