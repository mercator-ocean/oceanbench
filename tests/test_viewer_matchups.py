# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from pathlib import Path

import numpy
import pandas
import pyarrow.parquet
import pytest

from oceanbench.core.dataset_utils import DEPTH_BIN_DISPLAY_ORDER, Dimension, Variable
from oceanbench.core.references.observations import EXPECTED_OBSERVATIONS_BASIS_VERSION, OBSERVATIONS_URL
from oceanbench.publish import viewer_matchups
from tests.test_classiv_matchups import matchup_table

_VARIABLE = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
_PLACE_KEYS = [Dimension.TIME.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]


@pytest.fixture
def matchups(monkeypatch, tmp_path_factory) -> pandas.DataFrame:
    table = matchup_table(tmp_path_factory.mktemp("scored"))
    platforms = table[[*_PLACE_KEYS, "variable"]].drop_duplicates()
    described = platforms.assign(
        platform=platforms["latitude"].map("float {:.6f}".format), instrument="argo_profile 854"
    )
    monkeypatch.setattr(viewer_matchups, "observation_platforms", lambda _day: described)
    return table


def _write(table: pandas.DataFrame, directory: Path) -> Path:
    matchups_directory = directory / "scored"
    for (first_day, variable), rows in table.groupby(["first_day", "variable"]):
        path = matchups_directory / first_day.date().isoformat() / f"{variable}.arrow"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows.reset_index(drop=True).to_feather(path)
    viewer_matchups.write_matchups(matchups_directory, directory / "viewer", "global", 10, "synthetic")
    return directory / "viewer" / "matchups" / "global"


def _read(directory, table: pandas.DataFrame) -> tuple[list[dict], list[pandas.DataFrame]]:
    start_date = pandas.Timestamp(table["first_day"].min()).date().isoformat()
    file = pyarrow.parquet.ParquetFile(directory / start_date / f"{_VARIABLE}.parquet")
    parts = json.loads(file.schema_arrow.metadata[viewer_matchups.METADATA_KEY])["parts"]
    assert file.num_row_groups == len(parts)
    return parts, [file.read_row_group(index).to_pandas() for index in range(len(parts))]


def test_observations_and_errors_hold_the_matchups_row_by_row(matchups, tmp_path) -> None:
    written = _write(matchups, tmp_path)

    observation_parts, observations = _read(written / "observations", matchups)
    error_parts, errors = _read(written / "errors" / "synthetic", matchups)

    assert observation_parts == error_parts
    order = [(part["lead_day"], DEPTH_BIN_DISPLAY_ORDER[part["layer"]]) for part in error_parts]
    assert order == sorted(order)
    first_start = matchups[(matchups["first_day"] == matchups["first_day"].min()) & (matchups["variable"] == _VARIABLE)]
    assert sum(part["rows"] for part in error_parts) == len(first_start)
    assert first_start["model_value"].isna().any()
    for part, observed, error in zip(error_parts, observations, errors, strict=True):
        expected = first_start[
            (first_start["lead_day"] == part["lead_day"] - 1) & (first_start["depth_bin"] == part["layer"])
        ]
        assert len(observed) == len(error) == part["rows"]
        assert list(observed["platform"]) == [f"float {latitude:.6f}" for latitude in expected["latitude"]]
        for name, column, step in (
            ("latitude", "latitude", 0.0001),
            ("longitude", "longitude", 0.0001),
            ("depth", "depth", 0.01),
            ("observation", "observation_value", 0.001),
        ):
            numpy.testing.assert_allclose(observed[name] * step, expected[column], atol=0.51 * step)
        times = expected["first_day"] + pandas.to_timedelta(observed["time"].to_numpy(), unit="s")
        assert list(times) == list(expected[Dimension.TIME.key()])
        numpy.testing.assert_allclose(
            error["error"].to_numpy("float64") * 0.001,
            expected["model_value"] - expected["observation_value"],
            atol=0.00051,
        )


def test_every_file_names_the_version_of_its_observations(matchups, tmp_path) -> None:
    _write(matchups, tmp_path)

    sources = [
        json.loads(pyarrow.parquet.read_schema(path).metadata[viewer_matchups.METADATA_KEY])["source"]
        for path in tmp_path.rglob("*.parquet")
    ]
    indexes = [json.loads(path.read_text())["source"] for path in tmp_path.rglob("index.json")]

    assert len(sources) > len(indexes) == 2
    assert all(
        source == {"address": OBSERVATIONS_URL, "version": EXPECTED_OBSERVATIONS_BASIS_VERSION}
        for source in [*sources, *indexes]
    )


def test_checksums_follow_the_observations_and_not_the_model(matchups, tmp_path) -> None:
    other_model = matchups.assign(model_value=matchups["model_value"] + 1.0)
    first_row = matchups.index[matchups["variable"] == _VARIABLE][0]
    corrected = matchups.assign(
        observation_value=matchups["observation_value"].where(matchups.index != first_row, 12.345)
    )
    parts, other_parts, corrected_parts = (
        _read(_write(table, tmp_path / name) / "errors" / "synthetic", matchups)[0]
        for name, table in (("model", matchups), ("other", other_model), ("corrected", corrected))
    )
    assert other_parts == parts
    changed = [part != corrected_part for part, corrected_part in zip(parts, corrected_parts, strict=True)]
    assert sum(changed) == 1


def test_merged_shards_equal_the_files_of_every_start_date(matchups, tmp_path) -> None:
    whole = _write(matchups, tmp_path / "whole")
    first_days = sorted(matchups["first_day"].unique())
    shard_directories = [tmp_path / str(first_day)[:10] for first_day in first_days]
    for first_day, shard_directory in zip(first_days, shard_directories, strict=True):
        _write(matchups[matchups["first_day"] == first_day], shard_directory)
    viewer_directories = [directory / "viewer" for directory in [*shard_directories, tmp_path / "without-matchups"]]

    viewer_matchups.merge_shards(viewer_directories, tmp_path / "merged", "global", 10, "synthetic")

    merged = tmp_path / "merged" / "matchups" / "global"
    files, merged_files = (
        {path.relative_to(directory): path.read_bytes() for path in directory.rglob("*.*")}
        for directory in (whole, merged)
    )
    assert merged_files == files
    index = json.loads((merged / "errors" / "synthetic" / "index.json").read_text())
    assert index["start_dates"] == [str(first_day)[:10] for first_day in first_days]
    assert index["dataset"] == "synthetic"


def test_an_observation_without_platform_is_refused(matchups, tmp_path, monkeypatch) -> None:
    unknown = viewer_matchups.observation_platforms(None).iloc[1:]
    monkeypatch.setattr(viewer_matchups, "observation_platforms", lambda _day: unknown)

    with pytest.raises(ValueError, match="have no platform"):
        _write(matchups, tmp_path)
