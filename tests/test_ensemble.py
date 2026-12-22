# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from pathlib import Path
import sys

import numpy
import pandas
import pytest
import xarray

import oceanbench
from oceanbench.core import metrics as core_metrics
from oceanbench.core.classIV import class4_rmsd_and_sums_by_start
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.ensemble import (
    CRPS_METRIC_NAME,
    ENSEMBLE_MEAN_METRIC_NAME,
    SINGLE_MEMBERS_METRIC_NAME,
    SPREAD_OVER_ERROR_METRIC_NAME,
    ensemble_sums_by_start,
    ensemble_tables_from_sums,
    fair_crps,
    observation_error,
    spread_over_error,
    unbiased_member_variance,
)
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.scores import SCORES_SCHEMA_VERSION, score_rows
from tests import synthetic_class4

sys.path.insert(0, str(Path(__file__).parents[1] / "helper_scripts"))

from build_ensemble_page import ensemble_page
from evaluate_ensembles import added_parts

FIRST_DAY = Dimension.FIRST_DAY_DATETIME.key()
MEMBER = Dimension.ENSEMBLE_MEMBER.key()
MEMBER_COUNT = 5


def _observations_by_start() -> list[xarray.Dataset]:
    observations = synthetic_class4.observations_dataset()
    first_days = observations[FIRST_DAY].values
    return [observations.isel(observation=first_days == first_day) for first_day in synthetic_class4.FIRST_DAYS]


def _ensemble(first_seed: int = 1) -> xarray.Dataset:
    seeds = range(first_seed, first_seed + MEMBER_COUNT)
    return xarray.concat([synthetic_class4.challenger_dataset(seed) for seed in seeds], dim=MEMBER)


def _shifted_ensemble(shifts: list[float]) -> xarray.Dataset:
    challenger = synthetic_class4.challenger_dataset()
    return xarray.concat([challenger + shift for shift in shifts], dim=MEMBER)


def _sums(start_observations: list[xarray.Dataset] | None = None, **challenger_datasets) -> pandas.DataFrame:
    return ensemble_sums_by_start(
        challenger_datasets,
        _observations_by_start() if start_observations is None else start_observations,
        synthetic_class4.ocean_mask(),
        synthetic_class4.VARIABLES,
    )


def _scored(sums: pandas.DataFrame) -> pandas.DataFrame:
    return sums[sums["scored"] > 0]


def _sums_of_a_single_forecast(single_forecast: xarray.Dataset) -> pandas.DataFrame:
    _, sums = class4_rmsd_and_sums_by_start(
        single_forecast,
        _observations_by_start(),
        synthetic_class4.ocean_mask(),
        synthetic_class4.VARIABLES,
        keep_sums=True,
    )
    return sums[["variable", "first_day", "depth_bin", "lead_day", "sum_of_squares", "scored", "count", "missing"]]


def _double_sum_crps(member_values: numpy.ndarray, observation_values: numpy.ndarray) -> numpy.ndarray:
    member_count = len(member_values)
    pair_distances = numpy.abs(member_values[:, None] - member_values[None, :]).sum(axis=(0, 1))
    return numpy.abs(member_values - observation_values).mean(axis=0) - pair_distances / (
        2 * member_count * (member_count - 1)
    )


def test_fair_crps_of_a_case_solved_by_hand() -> None:
    # Members 0, 1 and 3 with an observation of 2: the distances to the observation are 2, 1 and 1, mean 4/3.
    # The distances between members are 1, 3 and 2, mean 2. The fair CRPS is 4/3 - 2/2 = 1/3, in any member order.
    observation = numpy.array([2.0])

    numpy.testing.assert_allclose(fair_crps(numpy.array([[0.0], [1.0], [3.0]]), observation), 1 / 3)
    numpy.testing.assert_allclose(fair_crps(numpy.array([[3.0], [0.0], [1.0]]), observation), 1 / 3)


@pytest.mark.parametrize("member_count", [2, 5, 20])
def test_fair_crps_equals_the_sum_over_all_pairs(member_count: int) -> None:
    generator = numpy.random.default_rng(0)
    member_values = generator.normal(size=(member_count, 200))
    observation_values = generator.normal(size=200)

    numpy.testing.assert_allclose(
        fair_crps(member_values, observation_values), _double_sum_crps(member_values, observation_values), atol=1e-12
    )


def test_one_member_has_its_absolute_error_as_crps_and_no_variance() -> None:
    member_values = numpy.array([[1.0, -2.0]])

    assert fair_crps(member_values, numpy.array([3.0, 1.0])).tolist() == [2.0, 3.0]
    assert numpy.isnan(unbiased_member_variance(member_values)).all()


@pytest.mark.parametrize("member_count", [2, 10, 20])
@pytest.mark.parametrize("error_of_observations", [0.0, 1.0])
def test_a_reliable_ensemble_has_the_known_crps_and_a_spread_over_error_of_one(
    member_count: int, error_of_observations: float
) -> None:
    generator = numpy.random.default_rng(1)
    predictable = generator.normal(0.0, 3.0, 200_000)
    truth = predictable + generator.normal(size=200_000)
    observation_values = truth + error_of_observations * generator.normal(size=200_000)
    member_values = predictable + generator.normal(size=(member_count, 200_000))
    mean_squared_error = ((member_values.mean(axis=0) - observation_values) ** 2).mean()
    mean_variance = unbiased_member_variance(member_values).mean()

    # The members differ from the observation by a normal error, whose mean size minus half of the mean
    # distance between members does not depend on the number of members.
    expected_crps = numpy.sqrt(2 / numpy.pi) * (numpy.sqrt(2 + error_of_observations**2) - numpy.sqrt(2) / 2)
    numpy.testing.assert_allclose(fair_crps(member_values, observation_values).mean(), expected_crps, rtol=0.01)
    numpy.testing.assert_allclose(
        spread_over_error(mean_variance, mean_squared_error, member_count, error_of_observations), 1.0, rtol=0.01
    )


def test_a_narrow_ensemble_has_a_spread_over_error_below_one() -> None:
    assert spread_over_error(0.25, 1 + 0.25 / 20, 20, 0.0) == pytest.approx(0.509175, abs=1e-6)


def test_observation_error_combines_representativeness_and_instrument() -> None:
    assert observation_error("sea_surface_height_above_geoid", "surface") == pytest.approx(0.016087, abs=1e-6)
    assert numpy.isnan(observation_error("sea_water_salinity", "surface"))


def test_the_mean_of_the_members_and_each_member_are_scored_like_single_forecasts() -> None:
    ensemble = _ensemble()
    sums = _sums(ensemble=ensemble)

    for column, single_forecasts in {
        "ensemble_mean_squared_error": [ensemble.mean(MEMBER, skipna=False)],
        "single_members_squared_error": [ensemble.isel({MEMBER: member}) for member in range(MEMBER_COUNT)],
    }.items():
        every_expected = [_sums_of_a_single_forecast(single_forecast) for single_forecast in single_forecasts]
        expected = every_expected[0].assign(
            sum_of_squares=sum(sums["sum_of_squares"] for sums in every_expected) / len(every_expected)
        )
        actual = sums.assign(sum_of_squares=sums[column].fillna(0.0))[expected.columns]
        assert expected["missing"].sum() > 0
        pandas.testing.assert_frame_equal(actual, expected, rtol=1e-10, check_dtype=False)


def test_single_members_score_of_a_case_solved_by_hand() -> None:
    # Every observation is 0 and the members are -3, -1 and 2: their squared errors are 9, 1 and 4, 14/3 on
    # average in any order. The mean of the members is -2/3, with a squared error of 4/9.
    zero = xarray.zeros_like(synthetic_class4.challenger_dataset())
    observations = [
        dataset.assign({variable.key(): 0.0 * dataset[variable.key()] for variable in synthetic_class4.VARIABLES})
        for dataset in _observations_by_start()
    ]
    for shifts in ([-3.0, -1.0, 2.0], [2.0, -3.0, -1.0]):
        members = xarray.concat([zero + shift for shift in shifts], dim=MEMBER)
        sums = _scored(_sums(observations, forecast=members))
        temperature = sums[sums["variable"] == "sea_water_potential_temperature"]

        assert len(temperature) > 0
        numpy.testing.assert_allclose(temperature["single_members_squared_error"] / temperature["scored"], 14 / 3)
        numpy.testing.assert_allclose(temperature["ensemble_mean_squared_error"] / temperature["scored"], 4 / 9)


def test_members_at_known_distances() -> None:
    middle = _scored(_sums(forecast=synthetic_class4.challenger_dataset())).reset_index()
    ensemble = _scored(_sums(forecast=_shifted_ensemble([-100.0, 0.0, 100.0]))).reset_index()

    # The far members are 100 away on each side: their distances to the observation add up to 200,
    # and the three distances between members to 400.
    numpy.testing.assert_allclose(
        ensemble["crps"] / ensemble["scored"], (200 + middle["crps"] / middle["scored"]) / 3 - 400 / 6
    )
    numpy.testing.assert_allclose(ensemble["member_variance"] / ensemble["scored"], 100.0**2)
    numpy.testing.assert_allclose(ensemble["ensemble_mean_squared_error"], middle["ensemble_mean_squared_error"])


def test_every_challenger_is_scored_on_the_same_observations() -> None:
    single_forecast = synthetic_class4.challenger_dataset(20)
    north = single_forecast[Dimension.LATITUDE.key()] > 2
    ensemble = _ensemble()
    half_missing_in_one_member = ensemble.where((ensemble[MEMBER] != 2) | ~north)
    alone = _sums(single=single_forecast)
    together = _sums(single=single_forecast, ensemble=half_missing_in_one_member)
    expected = _sums(single=single_forecast.where(~north))
    counts = together.groupby("challenger")[["scored", "count", "missing"]].sum()

    assert counts.loc["single"].tolist() == counts.loc["ensemble"].tolist()
    assert 0 < counts.loc["single", "scored"] < alone["scored"].sum()
    pandas.testing.assert_frame_equal(together[together["challenger"] == "single"].reset_index(drop=True), expected)


def test_the_order_of_the_members_changes_no_score() -> None:
    ensemble = _ensemble()
    reversed_ensemble = ensemble.isel({MEMBER: slice(None, None, -1)})

    pandas.testing.assert_frame_equal(_sums(ensemble=reversed_ensemble), _sums(ensemble=ensemble), rtol=1e-12)


def test_starts_scored_apart_and_members_read_lazily_give_the_same_sums() -> None:
    ensemble = _ensemble()
    whole = _sums(ensemble=ensemble)
    parts = [_sums([observations], ensemble=ensemble) for observations in _observations_by_start()]

    pandas.testing.assert_frame_equal(pandas.concat(parts, ignore_index=True), whole)
    pandas.testing.assert_frame_equal(_sums(ensemble=ensemble.chunk({MEMBER: 1, FIRST_DAY: 1})), whole)


def test_parts_written_to_files_are_added(tmp_path) -> None:
    ensemble = _ensemble()
    lead_days_count = synthetic_class4.LEAD_DAYS_COUNT
    paths = [tmp_path / "first.csv", tmp_path / "second.csv"]
    for path, observations in zip(paths, _observations_by_start()):
        _sums([observations], ensemble=ensemble).to_csv(path, index=False)
    expected = ensemble_tables_from_sums(_sums(ensemble=ensemble), lead_days_count)["ensemble"]
    start_dates = ensemble[FIRST_DAY].values
    actual = ensemble_tables_from_sums(added_parts(paths, start_dates), lead_days_count)["ensemble"]

    for metric_name, table in expected.items():
        pandas.testing.assert_frame_equal(actual[metric_name], table)
    with pytest.raises(ValueError, match="several parts"):
        added_parts([paths[0], paths[0]], start_dates)
    with pytest.raises(ValueError, match="do not both have"):
        added_parts(paths[:1], start_dates)


def test_challengers_must_start_on_the_same_days_with_the_same_lead_days() -> None:
    forecast = synthetic_class4.challenger_dataset()
    one_day_later = forecast.assign_coords({FIRST_DAY: forecast[FIRST_DAY] + numpy.timedelta64(1, "D")})
    shorter = forecast.isel({Dimension.LEAD_DAY_INDEX.key(): slice(0, 2)})

    with pytest.raises(ValueError, match="start dates of later"):
        _sums(forecast=forecast, later=one_day_later)
    with pytest.raises(ValueError, match="same number of lead days"):
        _sums(forecast=forecast, shorter=shorter)


def test_public_tables_have_the_columns_of_the_other_observation_scores(monkeypatch) -> None:
    monkeypatch.setattr(core_metrics, "observations_by_start", lambda *_arguments: iter(_observations_by_start()))
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_class4.ocean_mask)
    monkeypatch.setattr(core_metrics, "_CLASS4_VARIABLES", synthetic_class4.VARIABLES)
    challengers = {"ensemble": _ensemble(), "single": synthetic_class4.challenger_dataset(20)}

    tables = oceanbench.metrics.ensemble_scores_compared_to_observations(challengers)
    totals = _sums(**challengers).query("challenger == 'single' and lead_day == 0 and depth_bin == '5-100m'")
    temperature = totals[totals["variable"] == "sea_water_potential_temperature"]
    temperature_label = next(
        label for label in tables["single"][CRPS_METRIC_NAME].index if "5-100m" in label and "emperature" in label
    )

    assert list(tables["single"]) == [CRPS_METRIC_NAME, ENSEMBLE_MEAN_METRIC_NAME]
    assert list(tables["ensemble"]) == [
        CRPS_METRIC_NAME,
        ENSEMBLE_MEAN_METRIC_NAME,
        SINGLE_MEMBERS_METRIC_NAME,
        SPREAD_OVER_ERROR_METRIC_NAME,
    ]
    assert tables["single"][CRPS_METRIC_NAME].loc[temperature_label].iloc[0] == pytest.approx(
        temperature["crps"].sum() / temperature["scored"].sum()
    )


def test_the_page_shows_the_scores_of_the_three_models() -> None:
    lead_days_count = synthetic_class4.LEAD_DAYS_COUNT
    single = synthetic_class4.challenger_dataset()
    tables = ensemble_tables_from_sums(_sums(njord=_ensemble(), glo12=single, glonet=single), lead_days_count)
    documents = {
        model: {
            "rows": [row for metric_name, table in metrics.items() for row in score_rows(metric_name, table)],
            "ensemble_member_count": MEMBER_COUNT if model == "njord" else 1,
            "selected_start_dates": ["2024-01-03", "2024-01-10"],
        }
        for model, metrics in tables.items()
    }
    page = ensemble_page(documents)
    shown_crps = next(
        row["value"]
        for row in documents["njord"]["rows"]
        if row["metric"] == "crps_of_variables" and row["lead_day"] == 3 and row["depth"] == "5-100m"
    )

    assert "This is a test, not a ranking.</strong>\nStart dates: only 2024-01-03, 2024-01-10, too few" in page
    assert f"The first {MEMBER_COUNT} are used here." in page
    assert f"<td>{shown_crps:.3f}</td>" in page
    with pytest.raises(ValueError, match="needs the scores files"):
        ensemble_page({"njord": documents["njord"]})


def test_ensemble_scores_fit_the_scores_file_schema() -> None:
    lead_days_count = synthetic_class4.LEAD_DAYS_COUNT
    tables = ensemble_tables_from_sums(_sums(ensemble=_ensemble()), lead_days_count)["ensemble"]
    rows = [row for metric_name, table in tables.items() for row in score_rows(metric_name, table)]
    units = {row["metric"]: row["unit"] for row in rows if "temperature" in row["variable"]}

    assert {row["reference"] for row in rows} == {"observations"}
    assert units["spread_over_error"] == "1"
    assert units["crps_of_variables"] == units["rmsd_of_ensemble_mean"] == units["rmsd_of_single_members"] != "1"
    validate_against_schema(
        {
            "schema_version": SCORES_SCHEMA_VERSION,
            "challenger": "ensemble",
            "oceanbench_version": "0.0.0",
            "region": {"id": "global", "display_name": "Global", "official": True, "bounds": None},
            "lead_days_count": lead_days_count,
            "ensemble_member_count": MEMBER_COUNT,
            "challenger_code": "",
            "created_at": "2026-01-01T00:00:00+00:00",
            "timings": {},
            "rows": rows,
        },
        f"scores-v{SCORES_SCHEMA_VERSION}",
    )
