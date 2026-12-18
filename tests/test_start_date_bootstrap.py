# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest

from oceanbench.core.anomaly_statistics import (
    STATISTICS_COLUMNS,
    captured_drawn_by_cell,
    captured_drawn_start_dates,
    captured_drawn_table,
    merged_sufficient_statistics,
)
from oceanbench.core.dataset_utils import Variable
from oceanbench.core.start_date_bootstrap import (
    BLOCK_LENGTH,
    MINIMUM_START_DATES,
    RESAMPLES,
    captured_drawn_rmsd,
    error_bars,
    error_sums,
    map_coordinates,
    paired_error_ratio_interval,
    relative_error,
    resampling_weights,
)

TEMPERATURE = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
START_COUNT = 52
OBSERVATIONS_PER_START = 200


def _sums(observed: numpy.ndarray, forecast: numpy.ndarray) -> list[float]:
    return [
        observed.size,
        numpy.sum(observed * observed),
        numpy.sum(forecast * forecast),
        numpy.sum(observed * forecast),
        numpy.sum(observed),
        numpy.sum(forecast),
    ]


def _per_start_sums(seed: int, start_count: int = START_COUNT, error_scale: float = 0.5) -> numpy.ndarray:
    generator = numpy.random.default_rng(seed)
    seasonal = numpy.sin(2 * numpy.pi * numpy.arange(start_count) / start_count)
    per_start = []
    for start in range(start_count):
        observed = seasonal[start] + generator.normal(size=OBSERVATIONS_PER_START)
        forecast = 0.8 * observed + generator.normal(scale=error_scale, size=OBSERVATIONS_PER_START)
        per_start.append(_sums(observed, forecast))
    return numpy.array(per_start)


def _statistics(per_start_sums: numpy.ndarray, first_day: str = "2024-01-03") -> pandas.DataFrame:
    first_days = pandas.date_range(first_day, periods=len(per_start_sums), freq="7D")
    return pandas.DataFrame(
        [
            {"first_day": day, "lead_day": 0, "depth_bin": "surface"} | dict(zip(STATISTICS_COLUMNS, sums))
            for day, sums in zip(first_days, per_start_sums)
        ]
    )


def test_the_redrawn_years_are_the_same_for_the_same_seed_and_differ_for_another() -> None:
    weights = resampling_weights(START_COUNT)

    numpy.testing.assert_array_equal(weights, resampling_weights(START_COUNT))
    assert weights.shape == (RESAMPLES, START_COUNT)
    assert not numpy.array_equal(weights, resampling_weights(START_COUNT, seed=1))


def test_a_redrawn_year_has_as_many_start_dates_as_the_year_and_draws_the_first_and_last_ones_as_often() -> None:
    weights = resampling_weights(START_COUNT, resamples=20000)

    assert (weights.sum(axis=1) == START_COUNT).all()
    mean_draws = weights.mean(axis=0)
    numpy.testing.assert_allclose(mean_draws[[0, -1]], 1.0, atol=0.05)
    numpy.testing.assert_allclose(mean_draws, 1.0, atol=0.05)


def test_the_blocks_are_consecutive_start_dates_and_wrap_around_the_end_of_the_year() -> None:
    weights = resampling_weights(10, block_length=4, resamples=500)
    wrapping = [row for row in weights if row[-1] > 0 and row[0] > 0 and row[1:4].min() > 0]

    assert wrapping
    assert (weights.sum(axis=1) == 10).all()
    numpy.testing.assert_array_equal(resampling_weights(3, block_length=BLOCK_LENGTH, resamples=4), numpy.ones((4, 3)))


def test_every_start_date_once_gives_back_the_published_scores() -> None:
    per_start_sums = _per_start_sums(1)
    published = captured_drawn_table(_statistics(per_start_sums)).iloc[0]

    captured, drawn, rmsd = captured_drawn_rmsd(per_start_sums.sum(axis=0))
    error = relative_error(error_sums(per_start_sums).sum(axis=0))

    assert captured == pytest.approx(published["captured"], rel=1e-12)
    assert drawn == pytest.approx(published["drawn"], rel=1e-12)
    expected_rmsd = numpy.sqrt(published["bias"] ** 2 + published["observed_variance"] * (1 + drawn - 2 * captured))
    assert rmsd == pytest.approx(expected_rmsd, rel=1e-12)
    assert error == pytest.approx(numpy.sqrt(1 + drawn - 2 * captured), rel=1e-12)


def test_the_error_bars_hold_the_published_point_and_their_ellipse_is_the_covariance_of_the_redrawn_points() -> None:
    per_start_sums = _per_start_sums(2)
    weights = resampling_weights(START_COUNT)
    captured, drawn, rmsd = captured_drawn_rmsd(per_start_sums.sum(axis=0))

    bars = error_bars(per_start_sums, weights)

    assert bars["captured"][0] < captured < bars["captured"][1]
    assert bars["drawn"][0] < drawn < bars["drawn"][1]
    assert bars["rmsd"][0] < rmsd < bars["rmsd"][1]
    redrawn = numpy.cov(*map_coordinates(*captured_drawn_rmsd(weights @ per_start_sums)[:2]))
    numpy.testing.assert_allclose(bars["map_covariance"], [redrawn[0, 0], redrawn[0, 1], redrawn[1, 1]])
    assert bars == error_bars(per_start_sums)


def test_four_times_the_start_dates_halve_the_error_bars() -> None:
    per_start_sums = _per_start_sums(3)
    one_year = error_bars(per_start_sums)
    four_years = error_bars(numpy.tile(per_start_sums, (4, 1)))

    for score in ("captured", "drawn", "rmsd"):
        assert numpy.diff(one_year[score]) / numpy.diff(four_years[score]) == pytest.approx(2, rel=0.25)
    numpy.testing.assert_allclose(
        numpy.array(one_year["map_covariance"])[[0, 2]] / numpy.array(four_years["map_covariance"])[[0, 2]], 4, rtol=0.3
    )


def test_a_challenger_compared_with_itself_is_exactly_zero_apart() -> None:
    sums = error_sums(_per_start_sums(4))

    assert paired_error_ratio_interval(sums, sums) == [0.0, 0.0]


def test_the_paired_interval_holds_the_published_ratio_and_tells_a_clearly_better_challenger_apart() -> None:
    reference = error_sums(_per_start_sums(5, error_scale=0.6))
    better = error_sums(_per_start_sums(5, error_scale=0.4))
    published_ratio = relative_error(better.sum(axis=0)) / relative_error(reference.sum(axis=0)) - 1

    interval = paired_error_ratio_interval(better, reference)

    assert interval[0] < published_ratio < interval[1] < 0
    with pytest.raises(ValueError):
        paired_error_ratio_interval(better[1:], reference)


def test_a_cell_without_observations_has_no_error_bars() -> None:
    bars = error_bars(numpy.zeros((START_COUNT, len(STATISTICS_COLUMNS))))

    assert bars == {"map_covariance": None, "captured": [None, None], "drawn": [None, None], "rmsd": [None, None]}


def test_the_captured_and_drawn_field_stores_the_error_bars_and_the_per_start_error_sums() -> None:
    per_start_sums = _per_start_sums(6)

    cell = captured_drawn_by_cell({TEMPERATURE: _statistics(per_start_sums)})[(TEMPERATURE, "surface", 0)]

    assert cell["error_bars"] == error_bars(per_start_sums)
    stored = numpy.array([cell["per_start"][name] for name in cell["per_start"]]).T
    numpy.testing.assert_allclose(stored, error_sums(per_start_sums), rtol=1e-5)
    assert cell["per_start"]["count"] == [OBSERVATIONS_PER_START] * START_COUNT


@pytest.mark.parametrize("start_count", [1, MINIMUM_START_DATES - 1])
def test_an_evaluation_with_too_few_start_dates_has_no_error_bars(start_count: int) -> None:
    per_start_sums = _per_start_sums(6, start_count=start_count)

    cell = captured_drawn_by_cell({TEMPERATURE: _statistics(per_start_sums)})[(TEMPERATURE, "surface", 0)]

    assert "error_bars" not in cell
    assert cell["per_start"]["count"] == [OBSERVATIONS_PER_START] * start_count


def test_an_evaluation_with_the_minimum_start_dates_has_error_bars_of_some_width() -> None:
    per_start_sums = _per_start_sums(6, start_count=MINIMUM_START_DATES)

    cell = captured_drawn_by_cell({TEMPERATURE: _statistics(per_start_sums)})[(TEMPERATURE, "surface", 0)]

    assert cell["error_bars"]["captured"][0] < cell["error_bars"]["captured"][1]


def test_the_per_start_error_sums_follow_the_start_dates_of_all_variables_with_zeros_where_a_cell_has_none() -> None:
    salinity = Variable.SEA_WATER_SALINITY.key()
    statistics = {
        TEMPERATURE: _statistics(_per_start_sums(7, start_count=4)),
        salinity: _statistics(_per_start_sums(8, start_count=2), "2024-01-17"),
    }

    cells = captured_drawn_by_cell(statistics)

    assert captured_drawn_start_dates(statistics) == ["2024-01-03", "2024-01-10", "2024-01-17", "2024-01-24"]
    assert cells[(salinity, "surface", 0)]["per_start"]["count"] == [
        0,
        0,
        OBSERVATIONS_PER_START,
        OBSERVATIONS_PER_START,
    ]


def test_the_error_bars_of_merged_shards_are_those_of_one_evaluation() -> None:
    statistics = _statistics(_per_start_sums(9))
    shards = [{TEMPERATURE: statistics.iloc[20:]}, {TEMPERATURE: statistics.iloc[:20]}]

    merged = captured_drawn_by_cell(merged_sufficient_statistics(shards))

    assert merged == captured_drawn_by_cell({TEMPERATURE: statistics})
