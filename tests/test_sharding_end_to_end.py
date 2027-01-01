# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from datetime import date

import numpy
import pytest

import oceanbench.core.metrics as core_metrics
from oceanbench.core import evaluate, sharding
from oceanbench.core.references import glorys
from oceanbench.core.regions import resolve_region
from oceanbench.core.scores import score_rows
from oceanbench.core.start_date_selection import StartDateSelection, start_date_selection
from oceanbench.core.taylor_diagram import with_taylor_statistics
from oceanbench.core import lagrangian_trajectory
from tests import synthetic_class4, synthetic_sharding

_METRIC_FUNCTION_NAMES = [
    "rmsd_of_variables_compared_to_glorys_reanalysis",
    "rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis",
    "rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis",
    "rmsd_of_variables_compared_to_observations",
    "deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis",
]
_CHALLENGER_CODE = """
from tests import synthetic_sharding

challenger_dataset = synthetic_sharding.challenger_dataset()
"""
_ENSEMBLE_CODE = _CHALLENGER_CODE.replace("challenger_dataset()", "ensemble_dataset()")


@pytest.fixture
def synthetic_references(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evaluate, "METRIC_FUNCTION_NAMES", _METRIC_FUNCTION_NAMES)
    monkeypatch.setattr(sharding, "METRIC_FUNCTION_NAMES", _METRIC_FUNCTION_NAMES)
    monkeypatch.setattr(glorys, "_glorys_reanalysis_dataset_1_4", synthetic_sharding.reference_dataset)
    monkeypatch.setattr(core_metrics, "observations_by_start", synthetic_sharding.observations_by_start)
    monkeypatch.setattr(core_metrics, "_CLASS4_VARIABLES", synthetic_class4.VARIABLES)
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_sharding.ocean_mask)


def _rows_by_metric(rows: list[dict]) -> dict:
    return {
        name: [row for row in rows if f"{row['metric']}_compared_to_{row['reference']}" == name]
        for name in _METRIC_FUNCTION_NAMES
    }


@pytest.mark.parametrize(("challenger_code", "has_members"), [(_CHALLENGER_CODE, False), (_ENSEMBLE_CODE, True)])
def test_two_shards_merge_into_the_scores_of_one_evaluation(
    synthetic_references, tmp_path, challenger_code, has_members
) -> None:
    region = resolve_region("global")
    challenger = evaluate.open_challenger_dataset(challenger_code, start_date_selection())
    unsplit = evaluate.evaluate_metrics(challenger, region, {})
    unsplit_rows = [row for name, table in unsplit.tables.items() for row in score_rows(name, table)]

    shard_directories = []
    for shard_dates in (["2023-01-04", "2023-01-11"], ["2023-01-18", "2023-01-25"]):
        directory = tmp_path / shard_dates[0]
        shard_file = sharding.evaluate_shard(
            challenger_code,
            "synthetic",
            region,
            directory,
            start_date_selection(",".join(shard_dates)),
            seeding_start_date=date(2023, 1, 4),
            last_start_date=date(2023, 1, 25),
        )
        assert json.loads(shard_file.read_text())["selected_start_dates"] == shard_dates
        shard_directories.append(directory)
    merged_file = sharding.merge(
        challenger_code, "synthetic", region, shard_directories, tmp_path / "merged", start_date_selection()
    )
    merged_document = json.loads(merged_file.read_text())
    assert "selected_start_dates" not in merged_document
    merged_rows = merged_document["rows"]

    unsplit_by_metric = _rows_by_metric(with_taylor_statistics(unsplit_rows, unsplit.class4_sums.sums))
    merged_by_metric = _rows_by_metric(merged_rows)
    for name in _METRIC_FUNCTION_NAMES:
        assert any(isinstance(row.get("value"), float) for row in unsplit_by_metric[name]), name
        assert merged_by_metric[name] == unsplit_by_metric[name], name
    taylor_statistics = [row["taylor"] for row in merged_rows if "taylor" in row]
    assert taylor_statistics
    assert all(("members" in taylor) == has_members for taylor in taylor_statistics)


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


def test_the_merge_refuses_merge_inputs_of_another_format_version(synthetic_references, tmp_path) -> None:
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
            last_start_date=date(2023, 1, 25),
        )
        shard_directories.append(directory)
    format_file = shard_directories[1] / sharding.MERGE_INPUTS_DIRECTORY / sharding._MERGE_INPUTS_FORMAT_FILE
    assert json.loads(format_file.read_text()) == {"format_version": sharding._MERGE_INPUTS_FORMAT_VERSION}

    format_file.write_text(json.dumps({"format_version": sharding._MERGE_INPUTS_FORMAT_VERSION + 1}))
    with pytest.raises(ValueError, match=f"format version {sharding._MERGE_INPUTS_FORMAT_VERSION + 1}, but"):
        sharding.merge(
            _CHALLENGER_CODE, "synthetic", region, shard_directories, tmp_path / "merged", start_date_selection()
        )
    format_file.unlink()
    with pytest.raises(ValueError, match="format version None, but"):
        sharding.merge(
            _CHALLENGER_CODE, "synthetic", region, shard_directories, tmp_path / "merged", start_date_selection()
        )
    assert not (tmp_path / "merged").exists()


def test_the_seeding_mask_of_the_first_start_date_seeds_the_particles_of_one_evaluation(synthetic_references) -> None:
    challenger = synthetic_sharding.challenger_dataset()
    reference = synthetic_sharding.reference_dataset(challenger)
    seeding_mask = lagrangian_trajectory.seeding_surface_ocean_mask(challenger.isel(first_day_datetime=[0]))
    _, unseeded = lagrangian_trajectory.deviation_of_lagrangian_trajectories_with_start_deviations(
        challenger, reference, particle_count=50
    )
    _, seeded = lagrangian_trajectory.deviation_of_lagrangian_trajectories_with_start_deviations(
        challenger, reference, particle_count=50, surface_ocean_mask=seeding_mask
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
    assert evaluate.start_date_selection_from_environment() == StartDateSelection()
    monkeypatch.setenv("OCEANBENCH_START_DATES", "2023-01-04, 2023-01-11")
    assert evaluate.start_date_selection_from_environment().dates == (date(2023, 1, 4), date(2023, 1, 11))
    monkeypatch.setenv("OCEANBENCH_START_COUNT", "2")
    with pytest.raises(ValueError):
        evaluate.start_date_selection_from_environment()
    monkeypatch.delenv("OCEANBENCH_START_DATES")
    assert evaluate.start_date_selection_from_environment().count == 2
