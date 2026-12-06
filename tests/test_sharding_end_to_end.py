# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from datetime import date

import numpy
import pandas
import pytest
import xarray

import oceanbench.core.metrics as core_metrics
from oceanbench.core import evaluate, sharding
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.regions import resolve_region
from oceanbench.core.scores import SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME, score_rows
from oceanbench.core.smoothing_controlled_rmsd import (
    ACTIVITY_ROW_FIELD,
    SMOOTHING_SLOPE_ROW_FIELD,
    SMOOTHING_WIDTH_ROW_FIELD,
    SUFFICIENT_STATISTICS_ATTRIBUTE,
    class4_validation_table_from_statistics,
    merged_sufficient_statistics,
    read_sufficient_statistics,
    write_sufficient_statistics,
)
from oceanbench.core.start_date_selection import StartDateSelection, start_date_selection
from oceanbench.core import lagrangian_trajectory
from tests import synthetic_class4, synthetic_sharding

_METRIC_FUNCTION_NAMES = [
    "rmsd_of_variables_compared_to_glorys_reanalysis",
    "rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis",
    "rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis",
    "rmsd_of_variables_compared_to_observations",
    "deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis",
    SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME,
]
_CHALLENGER_CODE = """
from tests import synthetic_sharding

challenger_dataset = synthetic_sharding.challenger_dataset()
"""


def _synthetic_climatology() -> xarray.Dataset:
    challenger = synthetic_sharding.challenger_dataset()
    months = pandas.date_range("2004-01-01", periods=12, freq="MS").values
    return xarray.Dataset(
        {
            variable.key(): (
                [Dimension.TIME.key(), Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
                numpy.broadcast_to(
                    challenger[variable.key()].isel(first_day_datetime=0, lead_day_index=0).values,
                    (len(months),) + challenger[variable.key()].shape[2:],
                ).copy(),
            )
            for variable in synthetic_class4.VARIABLES
        },
        coords={
            Dimension.TIME.key(): months,
            Dimension.DEPTH.key(): synthetic_sharding.DEPTHS,
            Dimension.LATITUDE.key(): synthetic_sharding.LATITUDES,
            Dimension.LONGITUDE.key(): synthetic_sharding.LONGITUDES,
        },
    )


@pytest.fixture
def synthetic_references(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "METRIC_FUNCTION_NAMES", _METRIC_FUNCTION_NAMES)
    monkeypatch.setattr(sharding, "METRIC_FUNCTION_NAMES", _METRIC_FUNCTION_NAMES)
    monkeypatch.setattr(core_metrics, "glorys_reanalysis_dataset", synthetic_sharding.reference_dataset)
    monkeypatch.setattr(core_metrics, "observations_by_start", synthetic_sharding.observations_by_start)
    monkeypatch.setattr(core_metrics, "CLASS4_VARIABLES", synthetic_class4.VARIABLES)
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_sharding.ocean_mask)
    monkeypatch.setattr(core_metrics, "glorys_monthly_climatology_dataset", _synthetic_climatology)
    validation = core_metrics.smoothing_controlled_rmsd_class4_validation
    monkeypatch.setattr(
        core_metrics,
        "smoothing_controlled_rmsd_class4_validation",
        lambda **arguments: validation(**(arguments | {"variables": synthetic_class4.VARIABLES})),
    )


def _rows_by_metric(rows: list[dict]) -> dict:
    return {
        name: [row for row in rows if f"{row['metric']}_compared_to_{row['reference']}" == name]
        for name in _METRIC_FUNCTION_NAMES
    }


def test_two_shards_merge_into_the_scores_of_one_evaluation(synthetic_references, tmp_path) -> None:
    region = resolve_region("global")
    challenger = evaluate.open_challenger_dataset(_CHALLENGER_CODE, start_date_selection())
    unsplit = evaluate.evaluate_metrics(challenger, region, {})
    unsplit_rows = [row for name, table in unsplit.tables.items() for row in score_rows(name, table)]

    shard_directories = []
    for shard_dates in (["2023-01-04", "2023-01-11"], ["2023-01-18", "2023-01-25"]):
        directory = tmp_path / shard_dates[0]
        sharding.evaluate_shard(
            _CHALLENGER_CODE,
            "synthetic",
            region,
            directory,
            start_date_selection(",".join(shard_dates)),
            seeding_start_date=date(2023, 1, 4),
            last_start_date=date(2023, 1, 25),
        )
        shard_directories.append(directory)
    merged_file = sharding.merge(
        _CHALLENGER_CODE, "synthetic", region, shard_directories, tmp_path / "merged", start_date_selection()
    )
    merged_rows = json.loads(merged_file.read_text())["rows"]

    unsplit_by_metric = _rows_by_metric(unsplit_rows)
    merged_by_metric = _rows_by_metric(merged_rows)
    for name in _METRIC_FUNCTION_NAMES:
        assert any(isinstance(row.get("value"), float) for row in unsplit_by_metric[name]), name
        assert merged_by_metric[name] == unsplit_by_metric[name], name
    # The smoothing-controlled rows carry their diagnostics, merged from the shards as one evaluation computes them.
    assert all(
        {SMOOTHING_WIDTH_ROW_FIELD, SMOOTHING_SLOPE_ROW_FIELD, ACTIVITY_ROW_FIELD} <= set(row)
        for row in merged_by_metric[SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME]
    )


def test_a_shard_seeding_on_its_own_first_start_date_is_refused(synthetic_references, tmp_path) -> None:
    region = resolve_region("global")
    shard_directories = []
    for shard_dates in (["2023-01-04", "2023-01-11"], ["2023-01-18", "2023-01-25"]):
        directory = tmp_path / shard_dates[0]
        sharding.evaluate_shard(
            _CHALLENGER_CODE,
            "synthetic",
            region,
            directory,
            start_date_selection(",".join(shard_dates)),
            last_start_date=date(2023, 1, 25),
        )
        shard_directories.append(directory)
    with pytest.raises(ValueError, match="seeded the particles on"):
        sharding.merge(
            _CHALLENGER_CODE, "synthetic", region, shard_directories, tmp_path / "merged", start_date_selection()
        )


def test_the_seeding_mask_of_the_first_start_date_seeds_the_particles_of_one_evaluation(synthetic_references) -> None:
    challenger = synthetic_sharding.challenger_dataset()
    reference = synthetic_sharding.reference_dataset(challenger)
    seeding_mask = lagrangian_trajectory.seeding_surface_ocean_mask(challenger.isel(first_day_datetime=[0]))
    _, unseeded = lagrangian_trajectory.deviation_of_lagrangian_trajectories(
        challenger, reference, particle_count=50, keep_start_deviations=True
    )
    _, seeded = lagrangian_trajectory.deviation_of_lagrangian_trajectories(
        challenger, reference, particle_count=50, surface_ocean_mask=seeding_mask, keep_start_deviations=True
    )
    assert seeded.particles_sha256 == unseeded.particles_sha256
    assert all(numpy.array_equal(a, b, equal_nan=True) for a, b in zip(seeded.by_start, unseeded.by_start))


def test_a_shard_reading_the_observations_up_to_its_own_last_start_date_is_refused(
    synthetic_references, tmp_path
) -> None:
    region = resolve_region("global")
    shard_directories = []
    for shard_dates in (["2023-01-04", "2023-01-11"], ["2023-01-18", "2023-01-25"]):
        directory = tmp_path / shard_dates[0]
        sharding.evaluate_shard(
            _CHALLENGER_CODE,
            "synthetic",
            region,
            directory,
            start_date_selection(",".join(shard_dates)),
            seeding_start_date=date(2023, 1, 4),
        )
        shard_directories.append(directory)
    with pytest.raises(ValueError, match="Class IV observations up to"):
        sharding.merge(
            _CHALLENGER_CODE, "synthetic", region, shard_directories, tmp_path / "merged", start_date_selection()
        )


def test_the_start_dates_are_selected_from_the_environment(monkeypatch) -> None:
    monkeypatch.delenv("OCEANBENCH_START_DATES", raising=False)
    monkeypatch.delenv("OCEANBENCH_START_COUNT", raising=False)
    assert evaluate._start_date_selection_from_environment() == StartDateSelection()
    monkeypatch.setenv("OCEANBENCH_START_DATES", "2023-01-04, 2023-01-11")
    assert evaluate._start_date_selection_from_environment().dates == (date(2023, 1, 4), date(2023, 1, 11))
    monkeypatch.setenv("OCEANBENCH_START_COUNT", "2")
    with pytest.raises(ValueError):
        evaluate._start_date_selection_from_environment()
    monkeypatch.delenv("OCEANBENCH_START_DATES")
    assert evaluate._start_date_selection_from_environment().count == 2


def test_shards_of_odd_sizes_merge_in_any_order_into_the_smoothing_controlled_scores_of_one_evaluation(
    synthetic_references, monkeypatch, tmp_path
) -> None:
    metric_function_names = [SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME]
    monkeypatch.setattr(evaluate, "METRIC_FUNCTION_NAMES", metric_function_names)
    monkeypatch.setattr(sharding, "METRIC_FUNCTION_NAMES", metric_function_names)
    region = resolve_region("global")
    all_dates = ["2023-01-04", "2023-01-11", "2023-01-18"]
    challenger = evaluate.open_challenger_dataset(_CHALLENGER_CODE, start_date_selection(",".join(all_dates)))
    unsplit = evaluate.evaluate_metrics(challenger, region, {})
    unsplit_table = unsplit.tables[SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME]
    unsplit_rows = score_rows(SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME, unsplit_table)
    assert unsplit_rows

    statistics = unsplit_table.attrs[SUFFICIENT_STATISTICS_ATTRIBUTE]
    standalone = class4_validation_table_from_statistics(statistics, synthetic_sharding.LEAD_DAYS_COUNT)
    assert score_rows(SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME, standalone) == unsplit_rows
    write_sufficient_statistics(statistics, tmp_path / "statistics.npz")
    read_back = read_sufficient_statistics(tmp_path / "statistics.npz")
    for variable_key, variable_statistics in statistics.items():
        pandas.testing.assert_frame_equal(read_back[variable_key], variable_statistics, check_dtype=False)

    shard_directories = []
    for shard_dates in (["2023-01-04", "2023-01-11"], ["2023-01-18"]):
        directory = tmp_path / shard_dates[0]
        sharding.evaluate_shard(
            _CHALLENGER_CODE,
            "synthetic",
            region,
            directory,
            start_date_selection(",".join(shard_dates)),
            last_start_date=date(2023, 1, 18),
        )
        shard_directories.append(directory)
    shuffled = merged_sufficient_statistics(
        [
            read_sufficient_statistics(directory / sharding.MERGE_INPUTS_DIRECTORY / sharding.SMOOTHING_STATISTICS_FILE)
            for directory in reversed(shard_directories)
        ],
        [variable.key() for variable in synthetic_class4.VARIABLES],
    )
    shuffled_table = class4_validation_table_from_statistics(shuffled, synthetic_sharding.LEAD_DAYS_COUNT)
    assert score_rows(SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME, shuffled_table) == unsplit_rows

    merged_file = sharding.merge(
        _CHALLENGER_CODE,
        "synthetic",
        region,
        shard_directories,
        tmp_path / "merged",
        start_date_selection(",".join(all_dates)),
    )
    merged_rows = json.loads(merged_file.read_text())["rows"]
    assert [row for row in merged_rows if row["metric"] == unsplit_rows[0]["metric"]] == unsplit_rows
