# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from datetime import date
from pathlib import Path

from oceanbench.core import sharding
from oceanbench.core.regions import resolve_region
from oceanbench.core.start_date_selection import start_date_selection
from tests.test_sharding_end_to_end import _CHALLENGER_CODE, synthetic_references  # noqa: F401

_NAME = "synthetic"
_REGION = resolve_region("global")


def _write_shard(directory: Path, *start_dates: str) -> Path:
    sharding.evaluate_shard(
        _CHALLENGER_CODE,
        _NAME,
        _REGION,
        directory,
        start_date_selection(",".join(start_dates)),
        seeding_start_date=date(2023, 1, 4),
        last_start_date=date(2023, 1, 25),
        viewer=True,
    )
    # The bucket between the shards and the merge stores files only.
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return directory


def _contents(directory: Path) -> dict[Path, bytes]:
    return {path.relative_to(directory): path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def test_the_viewer_files_of_shards_equal_those_of_one_shard(synthetic_references, tmp_path) -> None:  # noqa: F811
    whole = _write_shard(tmp_path / "whole", "2023-01-04", "2023-01-11", "2023-01-18", "2023-01-25")
    shards = [
        _write_shard(tmp_path / "first", "2023-01-04", "2023-01-11"),
        _write_shard(tmp_path / "second", "2023-01-18", "2023-01-25"),
    ]
    sharding.merge(
        _CHALLENGER_CODE,
        _NAME,
        _REGION,
        shards,
        tmp_path / "merged",
        start_date_selection(),
        viewer_directory=tmp_path / "viewer",
    )

    expected, merged = _contents(whole / "viewer"), _contents(tmp_path / "viewer")
    assert {path.parts[0] for path in merged} == {f"{_NAME}.zarr", f"{_NAME}.viewer-manifest.json", "matchups"}
    assert merged.keys() == expected.keys()
    assert [path for path, content in merged.items() if content != expected[path]] == []
