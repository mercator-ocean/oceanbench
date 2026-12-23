# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import io
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet
import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPOSITORY / "website"), str(REPOSITORY / "edito" / "process")]

import edito_job  # noqa: E402
import update_viewer_data  # noqa: E402
from helpers.matchup_alignment import align_errors  # noqa: E402
from helpers.yearly_errors import build_yearly_errors  # noqa: E402
from test_website_yearly_errors import (  # noqa: E402
    OBSERVATION_STEPS,
    OBSERVATIONS,
    STARTS,
    VARIABLE,
    _matchups,
    _write,
)

PRESENT = update_viewer_data.VIEWER_DATA_PREFIX
RUN = "dev/benchmark/edito-button/some-branch/12-1"
NEW_ERRORS = [100, 300, -200]
OTHER_ORDER = [2, 0, 1]


class _Bucket:
    def __init__(self, folder: Path):
        self.folder = folder

    def list_objects_v2(self, Bucket, Prefix, Delimiter=None, MaxKeys=None):
        keys = sorted(str(path.relative_to(self.folder)) for path in self.folder.rglob("*") if path.is_file())
        keys = [key for key in keys if key.startswith(Prefix)]
        if Delimiter:
            folders = {Prefix + key[len(Prefix) :].split("/")[0] + "/" for key in keys if "/" in key[len(Prefix) :]}
            return {"CommonPrefixes": [{"Prefix": folder} for folder in sorted(folders)]}
        return {"Contents": [{"Key": key, "LastModified": datetime.now(UTC)} for key in keys]}

    def get_paginator(self, _operation):
        return self

    def paginate(self, **query):
        return [self.list_objects_v2(**query)]

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO((self.folder / Key).read_bytes())}

    def download_file(self, _bucket, key, path):
        shutil.copyfile(self.folder / key, path)


def _write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def _scores(errors_by_lead_day: list[float]) -> dict:
    row = {"reference": "observations", "metric": "rmsd_of_variables", "standard_name": VARIABLE, "depth": "0-5m"}
    return {
        "rows": [
            row | {"lead_day": lead_day, "observations": 6, "value": error}
            for lead_day, error in enumerate(errors_by_lead_day, 1)
        ]
    }


def _new_matchups(directory: Path, errors: list, observations: dict = OBSERVATIONS) -> Path:
    """Match-ups of Njord alone, with the observations in another order."""
    observations = {name: [values[row] for row in OTHER_ORDER] for name, values in observations.items()}
    index = {"region": "global", "start_dates": STARTS, "variables": [VARIABLE], "source": {"version": "test"}}
    for start in STARTS:
        name = f"{start}/{VARIABLE}.parquet"
        _write(directory / "observations" / name, observations, OBSERVATION_STEPS, 2, "new")
        new_errors = {"error": [errors[row] for row in OTHER_ORDER]}
        _write(directory / "errors" / "njord" / name, new_errors, {"error": 0.001}, 2, "new")
    _write_json(directory / "observations" / "index.json", index)
    _write_json(directory / "errors" / "njord" / "index.json", index | {"lead_days": 2})
    return directory


def _add_run(bucket: Path, errors: list = NEW_ERRORS, error: float = (0.14 / 3) ** 0.5) -> None:
    merged = bucket / RUN / "njord" / "merged"
    _new_matchups(merged / "viewer" / "matchups" / "global", errors)
    variables = {"surface": {}, "deep": {"depth": "92m"}}
    _write_json(merged / "viewer" / "njord.viewer-manifest.json", {"variables": variables})
    _write_json(merged / "njord.global.scores.json", _scores([error, error]))


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    folder = tmp_path / "bucket"
    matchups = _matchups(folder / PRESENT / "matchups")
    with ThreadPoolExecutor(1) as executor:
        catalog = build_yearly_errors(matchups, tmp_path / "present", executor)
    _write_json(folder / PRESENT / "catalog.json", catalog)
    first_models = json.loads(update_viewer_data.FIRST_MODELS.read_text())
    for model in ("glonet", "langya"):
        errors = [day["error"] for day in catalog["layers"][VARIABLE]["0-5m"]["published"][model]]
        _write_json(folder / first_models[model]["scores"], _scores(errors))
    for module in (edito_job, update_viewer_data):
        monkeypatch.setattr(module, "s3_client", lambda: _Bucket(folder))
    return folder


def _updated(tmp_path: Path) -> dict:
    with ThreadPoolExecutor(1) as executor:
        update_viewer_data.update([RUN], tmp_path / "new", executor)
    return json.loads((tmp_path / "new" / "catalog.json").read_text())


def _errors(path: Path) -> list:
    return pyarrow.parquet.ParquetFile(path).read_row_group(0)["error"].to_pylist()


def test_a_new_model_is_added_to_the_present_ones(bucket, tmp_path):
    _add_run(bucket)
    models = {model["name"]: model for model in _updated(tmp_path)["models"]}
    assert list(models) == ["glonet", "langya", "njord"]
    assert models["njord"]["maps"] == models["njord"]["deep_maps"] == f"{RUN}/njord/merged/viewer"
    assert models["njord"]["scores"] == f"{RUN}/njord/merged/njord.global.scores.json"
    assert models["glonet"]["maps"].endswith("/176-1/glonet/merged/viewer")
    assert "deep_maps" not in models["langya"]
    assert [model["lost_observations"] for model in models.values()] == [0, 2, 0]
    assert _errors(tmp_path / "new/matchups/errors/njord" / STARTS[0] / f"{VARIABLE}.parquet") == NEW_ERRORS
    assert (tmp_path / "new" / "positions" / VARIABLE).is_dir()


def test_the_next_update_keeps_the_folders_of_the_catalog(bucket, tmp_path, monkeypatch):
    _add_run(bucket)
    catalog = _updated(tmp_path)
    monkeypatch.setattr(update_viewer_data, "FIRST_MODELS", _empty_list(tmp_path))
    models = update_viewer_data._present_models(catalog)
    assert models["njord"]["maps"] == f"{RUN}/njord/merged/viewer"
    assert models["njord"]["matchups"] == f"{PRESENT}/matchups"


def _empty_list(tmp_path: Path) -> Path:
    path = tmp_path / "models.json"
    path.write_text("{}")
    return path


def test_a_new_model_that_loses_more_observations_than_the_others_waits_for_a_person(bucket, tmp_path, monkeypatch):
    _add_run(bucket, [100, None, -200], (0.05 / 2) ** 0.5)
    with pytest.raises(SystemExit, match="njord has no value at 4 observations, the present models at 2 at most"):
        _updated(tmp_path)
    assert not (tmp_path / "new" / "catalog.json").exists()
    accepted = {"njord": update_viewer_data.CHALLENGERS["njord"] | {"accepted_lost_observations": 4}}
    monkeypatch.setattr(update_viewer_data, "CHALLENGERS", accepted)
    shutil.rmtree(tmp_path / "new")
    assert _updated(tmp_path)["models"][2]["lost_observations"] == 4


def test_other_scores_than_those_of_the_scores_file_stop_the_update(bucket, tmp_path):
    _add_run(bucket, error=0.3)
    with pytest.raises(SystemExit, match="njord sea_water_salinity 0-5m day 1: error 0.21.* on 6 observations, 0.3 on"):
        _updated(tmp_path)
    assert not (tmp_path / "new" / "catalog.json").exists()


def test_a_new_model_without_maps_stops_the_update(bucket, tmp_path):
    _add_run(bucket)
    (bucket / RUN / "njord/merged/viewer/njord.viewer-manifest.json").unlink()
    with pytest.raises(SystemExit, match="The runs have no maps of the new model njord"):
        _updated(tmp_path)


def test_a_run_without_viewer_files_stops_the_update(bucket, tmp_path):
    with pytest.raises(SystemExit, match="No viewer files"):
        _updated(tmp_path)


def _aligned(tmp_path: Path, observations: dict) -> list:
    _matchups(tmp_path / "target")
    source = _new_matchups(tmp_path / "source", NEW_ERRORS, observations)
    with ThreadPoolExecutor(1) as executor:
        align_errors(source, "njord", tmp_path / "target", executor)
    return _errors(tmp_path / "target/errors/njord" / STARTS[1] / f"{VARIABLE}.parquet")


def test_the_error_follows_an_observation_rounded_the_other_way(tmp_path):
    assert _aligned(tmp_path, OBSERVATIONS | {"observation": [35001, 35100, 7000]}) == [101, 300, -200]


@pytest.mark.parametrize("change", [{"observation": [35002, 35100, 7000]}, {"depth": [115, 200, 60]}])
def test_errors_of_other_observations_are_not_aligned(tmp_path, change):
    with pytest.raises(ValueError, match="njord 2024-01-03 sea_water_salinity"):
        _aligned(tmp_path, OBSERVATIONS | change)
