# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import xarray

from oceanbench.core import classIV_support, metrics
from oceanbench.core.classIV_support import format_class4_results
from oceanbench.core.references.observations import ObservationDataUnavailableError
from oceanbench.core import sharding
from oceanbench.core.classIV import CLASS4_SUM_COLUMNS
from oceanbench.core.scores import score_rows

LEAD_DAYS_COUNT = 10
SWOT_VARIABLE = "high resolution sea level anomaly (swot)"
CHALLENGER_DATASET = xarray.Dataset(
    coords={"first_day_datetime": numpy.datetime64("2024-09-04")}
)


def _class4_scores(variables_and_depth_bins: list[tuple[str, str]]) -> pandas.DataFrame:
    results = pandas.DataFrame(
        [
            (variable, depth_bin, lead_day, 0.05 + lead_day / 100, 1000, 0)
            for variable, depth_bin in variables_and_depth_bins
            for lead_day in range(LEAD_DAYS_COUNT)
        ],
        columns=["variable", "depth_bin", "lead_day", "rmsd", "count", "missing"],
    )
    return format_class4_results(results, LEAD_DAYS_COUNT)


def _nadir_and_in_situ_scores() -> pandas.DataFrame:
    return _class4_scores(
        [
            ("sea_water_potential_temperature", "surface"),
            ("sea_surface_height_above_geoid", "surface"),
        ]
    )


def _swot_class4_scores() -> pandas.DataFrame:
    return _class4_scores([("sea_surface_height_above_geoid", "surface")])


def _use_fake_class4_inputs(monkeypatch, swot_observations) -> list[xarray.Dataset]:
    nadir_observations_dataset = xarray.Dataset()
    swot_observations_dataset = xarray.Dataset()
    reference_datasets = []

    def fake_class4_rmsd_and_sums(
        challenger_dataset, reference_dataset, ocean_mask, variables, keep_sums
    ):
        classIV_support.reset_class4_observations_cache()
        reference_datasets.append(reference_dataset)
        scores = (
            _nadir_and_in_situ_scores()
            if reference_dataset is nadir_observations_dataset
            else _swot_class4_scores()
        )
        return scores, None

    monkeypatch.setattr(
        metrics, "observations", lambda _challenger_dataset: nadir_observations_dataset
    )
    monkeypatch.setattr(
        metrics, "swot_observations", swot_observations(swot_observations_dataset)
    )
    monkeypatch.setattr(metrics, "ocean_mask", lambda: xarray.DataArray())
    monkeypatch.setattr(metrics, "class4_rmsd_and_sums", fake_class4_rmsd_and_sums)
    return reference_datasets


def _unavailable_swot_observations(_swot_observations_dataset):
    def raise_unavailable(_challenger_dataset):
        raise ObservationDataUnavailableError(
            "No converted SWOT observation day covers its forecast period."
        )

    return raise_unavailable


def test_swot_score_label_is_parsed_as_its_own_variable():
    swot_scores = _swot_class4_scores().rename(index=metrics._swot_score_label)

    swot_rows = score_rows("rmsd_of_variables_compared_to_observations", swot_scores)

    assert {
        (row["variable"], row["standard_name"], row["depth"], row["unit"])
        for row in swot_rows
    } == {(SWOT_VARIABLE, "sea_surface_height_above_geoid", "surface", "m")}


def test_observation_scores_end_with_the_swot_row(monkeypatch):
    _use_fake_class4_inputs(
        monkeypatch, lambda dataset: lambda _challenger_dataset: dataset
    )

    scores = metrics.rmsd_of_variables_compared_to_observations(CHALLENGER_DATASET)

    assert list(scores.index) == [
        "Temperature (°C) [sea_water_potential_temperature]{surface}",
        "Sea level anomaly (m) [sea_surface_height_above_geoid]{surface}",
        "High resolution sea level anomaly (SWOT) (m) [sea_surface_height_above_geoid]{surface}",
    ]


def test_observation_scores_without_swot_observations_keep_the_other_rows(monkeypatch):
    reference_datasets = _use_fake_class4_inputs(
        monkeypatch, _unavailable_swot_observations
    )

    scores = metrics.rmsd_of_variables_compared_to_observations(CHALLENGER_DATASET)

    assert len(reference_datasets) == 1
    score_variables = {
        row["variable"]
        for row in score_rows("rmsd_of_variables_compared_to_observations", scores)
    }
    assert SWOT_VARIABLE not in score_variables
    assert len(scores) == 2


def test_class4_observations_cache_is_released_after_each_score_table(monkeypatch):
    _use_fake_class4_inputs(
        monkeypatch, lambda dataset: lambda _challenger_dataset: dataset
    )
    classIV_support._CLASS4_OBSERVATIONS_CACHE[(0, LEAD_DAYS_COUNT)] = (
        pandas.DataFrame(),
        None,
        "observations",
    )

    metrics.rmsd_of_variables_compared_to_observations(CHALLENGER_DATASET)

    assert classIV_support._CLASS4_OBSERVATIONS_CACHE == {}


def _swot_sums(start_days: list[str]) -> pandas.DataFrame:
    return pandas.DataFrame(
        [
            (
                "sea_surface_height_above_geoid",
                start_day,
                "surface",
                lead_day,
                0.05,
                100,
                100,
                0,
            )
            for start_day in start_days
            for lead_day in range(LEAD_DAYS_COUNT)
        ],
        columns=CLASS4_SUM_COLUMNS,
    )


def test_shard_entry_point_combines_nadir_and_swot(monkeypatch):
    challenger = xarray.Dataset(
        coords={
            "first_day_datetime": numpy.array(
                ["2024-09-04", "2024-09-11"], dtype="datetime64[ns]"
            ),
            "lead_day_index": numpy.arange(LEAD_DAYS_COUNT),
        }
    )
    monkeypatch.setattr(
        metrics,
        "_class4_compared_to_observations",
        lambda *arguments, **keywords: (_nadir_and_in_situ_scores(), None),
    )
    monkeypatch.setattr(
        metrics,
        "_class4_compared_to_swot_observations",
        lambda *arguments, **keywords: (
            _swot_class4_scores().rename(index=metrics._swot_score_label),
            _swot_sums(["2024-09-04", "2024-09-11"]),
        ),
    )

    table, observation_sums, swot_sums = (
        metrics._class4_rmsd_and_sums_compared_to_observations_with_swot(challenger)
    )

    assert (
        "High resolution sea level anomaly (SWOT) (m) [sea_surface_height_above_geoid]{surface}"
        in table.index
    )
    assert observation_sums is None
    assert swot_sums is not None and len(swot_sums) == 2 * LEAD_DAYS_COUNT


def test_merged_swot_sums_give_the_swot_score_row():
    sums = _swot_sums(["2024-09-04", "2024-09-11"])

    rows = sharding._class4_rows(sums, sums, [], LEAD_DAYS_COUNT)

    swot_rows = [
        row
        for row in rows
        if row["variable"] == "high resolution sea level anomaly (swot)"
    ]
    assert len(swot_rows) == LEAD_DAYS_COUNT
    assert all(
        row["standard_name"] == "sea_surface_height_above_geoid" for row in swot_rows
    )


def test_merge_without_swot_sums_keeps_the_nadir_rows_only():
    sums = _swot_sums(["2024-09-04"])

    rows = sharding._class4_rows(sums, None, [], LEAD_DAYS_COUNT)

    assert all(
        row["variable"] != "high resolution sea level anomaly (swot)" for row in rows
    )
    assert len(rows) == LEAD_DAYS_COUNT
