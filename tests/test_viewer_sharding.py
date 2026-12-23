# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from oceanbench.core import evaluate, sharding
from oceanbench.core.regions import resolve_region
from oceanbench.core.start_date_selection import start_date_selection
from oceanbench.core.viewer_parts import CLASS4_VIEWER_PARTS, VIEWER_PARTS, parse_viewer_parts
from tests import synthetic_sharding
from tests.test_sharding_end_to_end import _CHALLENGER_CODE, synthetic_references  # noqa: F401

_NAME = "synthetic"
_REGION = resolve_region("global")
_SHARD_START_DATES = [["2023-01-04", "2023-01-11"], ["2023-01-18", "2023-01-25"]]


def _remove_empty_directories(directory: Path) -> None:
    # The bucket between the shards and the merge stores files only.
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def _write_shards(directory: Path, viewer_parts=None, class4_only: bool = False) -> list[Path]:
    shard_directories = [directory / start_dates[0] for start_dates in _SHARD_START_DATES]
    for shard_directory, start_dates in zip(shard_directories, _SHARD_START_DATES, strict=True):
        sharding.evaluate_shard(
            _CHALLENGER_CODE,
            _NAME,
            _REGION,
            shard_directory,
            start_date_selection(",".join(start_dates)),
            seeding_start_date=date(2023, 1, 4),
            last_start_date=date(2023, 1, 25),
            viewer_parts=viewer_parts,
            class4_only=class4_only,
        )
        _remove_empty_directories(shard_directory)
    return shard_directories


def _merge(shard_directories: list[Path], directory: Path, **options) -> list[dict]:
    scores_file = sharding.merge(
        _CHALLENGER_CODE, _NAME, _REGION, shard_directories, directory, start_date_selection(), **options
    )
    return json.loads(scores_file.read_text())["rows"]


def _without_generation_time(document):
    if isinstance(document, dict):
        return {key: _without_generation_time(value) for key, value in document.items() if key != "generated_at"}
    return document


def _content(path: Path):
    if path.suffix == ".json":
        return _without_generation_time(json.loads(path.read_text()))
    return path.read_bytes()


def _assert_same_viewer_data(directory: Path, expected_directory: Path) -> None:
    files, expected_files = (
        sorted(path.relative_to(root) for path in root.rglob("*") if path.is_file())
        for root in (directory, expected_directory)
    )
    assert files == expected_files
    for file in files:
        assert _content(directory / file) == _content(expected_directory / file), file


@pytest.fixture
def unsharded(synthetic_references, tmp_path):  # noqa: F811
    challenger_file = tmp_path / f"{_NAME}.py"
    challenger_file.write_text(_CHALLENGER_CODE)
    evaluate.evaluate_challenger(str(challenger_file), viewer_artifacts_directory=str(tmp_path / "unsharded"))
    scores_file = tmp_path / f"{_NAME}.global.scores.json"
    return json.loads(scores_file.read_text())["rows"], scores_file, tmp_path / "unsharded"


def test_sharded_viewer_data_equals_the_viewer_data_of_one_evaluation(unsharded, tmp_path) -> None:
    unsharded_rows, _, unsharded_viewer = unsharded
    assert (unsharded_viewer / f"{_NAME}.zarr").is_dir()

    shard_directories = _write_shards(tmp_path / "shards", VIEWER_PARTS)
    rows = _merge(shard_directories, tmp_path / "merged", viewer_directory=tmp_path / "viewer")

    assert rows == unsharded_rows
    _assert_same_viewer_data(tmp_path / "viewer", unsharded_viewer)


def test_class4_only_shards_update_the_scores_and_the_viewer_data_to_those_of_a_full_build(
    unsharded, tmp_path, monkeypatch
) -> None:
    rows, scores_file, viewer_directory = unsharded
    first_start = synthetic_sharding.FIRST_DAYS[0]
    unchanged_observations = synthetic_sharding.start_observations

    def corrected_observations(first_day, observation_count=300):
        observations = unchanged_observations(first_day, observation_count)
        return observations.isel(observation=slice(5, None)) if first_day == first_start else observations

    monkeypatch.setattr(synthetic_sharding, "start_observations", corrected_observations)
    full_rows = _merge(
        _write_shards(tmp_path / "full-shards", VIEWER_PARTS), tmp_path / "full", viewer_directory=tmp_path / "expected"
    )
    assert full_rows != rows

    updated_files = tmp_path / "updated-viewer"
    updated_rows = _merge(
        _write_shards(tmp_path / "class4-shards", CLASS4_VIEWER_PARTS, class4_only=True),
        tmp_path / "updated",
        viewer_directory=updated_files,
        earlier_scores_file=scores_file,
    )
    shutil.copytree(updated_files, viewer_directory, dirs_exist_ok=True)

    assert updated_rows == full_rows
    _assert_same_viewer_data(viewer_directory, tmp_path / "expected")


def test_the_merge_checks_the_earlier_scores_of_class4_only_shards(unsharded, tmp_path) -> None:
    _, scores_file, _ = unsharded
    class4_shards = _write_shards(tmp_path / "class4-shards", class4_only=True)

    with pytest.raises(ValueError, match="hold only the Class IV scores"):
        _merge(class4_shards, tmp_path / "merged")

    document = json.loads(scores_file.read_text())
    scores_file.write_text(json.dumps(document | {"selected_start_dates": ["2023-01-04"]}))
    with pytest.raises(ValueError, match="The earlier scores file has"):
        _merge(class4_shards, tmp_path / "merged", earlier_scores_file=scores_file)


def test_the_parts_left_out_are_not_built(synthetic_references, tmp_path) -> None:  # noqa: F811
    shard_directories = _write_shards(tmp_path / "shards", ("maps",))
    _merge(shard_directories, tmp_path / "merged", viewer_directory=tmp_path / "viewer")

    assert sorted(path.name for path in (tmp_path / "viewer").iterdir()) == [
        f"{_NAME}.viewer-manifest.json",
        f"{_NAME}.zarr",
    ]


def test_shards_with_different_viewer_parts_are_refused(synthetic_references, tmp_path) -> None:  # noqa: F811
    observations_shards = _write_shards(tmp_path / "observations", ("observations",))
    errors_shards = _write_shards(tmp_path / "errors", ("errors",))
    plain_shards = _write_shards(tmp_path / "plain")

    for shard_directories in ([observations_shards[0], errors_shards[1]], [observations_shards[0], plain_shards[1]]):
        with pytest.raises(ValueError, match="do not hold the same kinds"):
            _merge(shard_directories, tmp_path / "merged", viewer_directory=tmp_path / "viewer")


def test_viewer_parts_are_read_from_a_comma_separated_list() -> None:
    assert parse_viewer_parts(None) == parse_viewer_parts("") == parse_viewer_parts("all") == VIEWER_PARTS
    assert parse_viewer_parts("errors, maps") == ("maps", "errors")
    with pytest.raises(ValueError, match="Unknown viewer parts"):
        parse_viewer_parts("maps,spectra")
