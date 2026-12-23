# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edito" / "process"))

import live  # noqa: E402
from edito_fakes import StubEdito, StubS3, event  # noqa: E402

RUN_FOLDER = "dev/live/runs/7-1"
OCTO_GLONET = f"{live._STORE_URL}/{live._octo_forecast('glonet', '2026-12-09')}/_SUCCESS"


class RecordingEdito(StubEdito):
    def __init__(self, events=()):
        super().__init__()
        self.bodies, self.calls, self._events = {}, [], list(events)

    def events(self, seconds):
        return self._events

    def call(self, method, path, body=None):
        self.calls.append((method, body["name"] if body else path.rsplit("=", 1)[1]))
        if method == "PUT":
            self.bodies[body["name"]] = body
        return super().call(method, path, body)


def score(monkeypatch, existing_urls, models="glonet", events=()):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "copernicus-login")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "copernicus-login")
    scores = json.dumps({"lead_days_count": 10, "rows": []}).encode()
    s3 = StubS3(
        {f"{RUN_FOLDER}/scores/{model}/live_challenger.global.scores.json": scores for model in models.split(",")}
        | {f"{RUN_FOLDER}/observations/20261210.zarr/.zgroup": b""}
    )
    edito = RecordingEdito(events)
    monkeypatch.setattr(live, "Edito", lambda: edito)
    monkeypatch.setattr(live, "s3_client", lambda: s3)
    monkeypatch.setattr(live, "_exists", existing_urls)
    arguments = SimpleNamespace(
        forecast_date="2026-12-09",
        models=models,
        observations_store="https://x/observations",
        last_observed_day="2026-12-15",
        output_prefix="dev/live",
        run_id="7-1",
        repository="https://x/repo.git",
        branch="main",
        commit="abc",
        max_minutes=1,
    )
    try:
        live.score_live_forecasts(arguments)
    finally:
        assert sorted(edito.deleted) == sorted(edito.bodies)
    return edito, s3


def _inputs(body):
    return {item["name"]: item["value"] for item in body["options"]["processInputs"]}


def test_a_forecast_octo_keeps_is_scored_where_it_is(monkeypatch):
    edito, s3 = score(monkeypatch, lambda _url: True)
    assert list(edito.bodies) == ["ob-live-glonet-7-1-scores"]
    inputs = _inputs(edito.bodies["ob-live-glonet-7-1-scores"])
    assert inputs["FORECAST_URL"] == OCTO_GLONET.removesuffix("/_SUCCESS")
    assert inputs["OCEANBENCH_OBSERVATIONS_STORE"] == "https://x/observations"
    assert inputs["LAST_OBSERVED_DAY"] == "2026-12-15"
    assert list(s3.objects) == ["dev/live/scores/2026-12-09/glonet.json"]
    assert json.loads(s3.objects["dev/live/scores/2026-12-09/glonet.json"])["live"]["forecast_date"] == "2026-12-09"


def test_a_forecast_octo_deleted_is_made_again_then_scored(monkeypatch):
    edito, _s3 = score(monkeypatch, lambda url: url != OCTO_GLONET)
    assert list(edito.bodies) == ["ob-live-glonet-7-1-forecast", "ob-live-glonet-7-1-scores"]
    forecast, scoring = (_inputs(body) for body in edito.bodies.values())
    assert forecast["FORECAST_DATE"] == "2026-12-09"
    assert forecast["S3_OUTPUT_FOLDER"].endswith("/runs/7-1/forecasts/glonet/2026-12-09/2026-12-09.zarr")
    assert scoring["FORECAST_URL"] == f"{live._STORE_URL}/{forecast['S3_OUTPUT_FOLDER']}"
    assert "copernicus-login" not in json.dumps(edito.bodies)
    assert edito.bodies["ob-live-glonet-7-1-forecast"]["options"]["configuration"]["containerImage"]["path"]


def test_each_model_is_made_again_with_its_own_process_from_the_inputs_octo_saved(monkeypatch):
    models = ["wenhai", "xihe", "langya"]
    edito, _s3 = score(monkeypatch, lambda url: "/ai-gallery/" not in url, models=",".join(models))
    for model in models:
        body = edito.bodies[f"ob-live-{model}-7-1-forecast"]
        configuration = body["options"]["configuration"]
        assert f"/{model}-inference@sha256:" in configuration["containerImage"]["tag"]
        assert f"python run_{model}_inference.py" in configuration["script"]["entrypointPath"]
        assert _inputs(body)["GLO12_BACKUP_URL"] == "moiai-octo-bucket/public/data_backup/glo12"
        assert _inputs(body)["IFS_BACKUP_URL"] == "moiai-octo-bucket/public/data_backup/ifs"
    # one GPU at a time: a forecast is deleted before the next one is launched
    assert edito.calls[:4] == [
        ("PUT", "ob-live-wenhai-7-1-forecast"),
        ("DELETE", "ob-live-wenhai-7-1-forecast"),
        ("PUT", "ob-live-xihe-7-1-forecast"),
        ("DELETE", "ob-live-xihe-7-1-forecast"),
    ]


def test_a_model_that_cannot_be_made_again_stops_the_run(monkeypatch):
    with pytest.raises(SystemExit, match="mfwam"):
        score(monkeypatch, lambda _url: False, models="glonet,mfwam")


@pytest.mark.parametrize("reason", ["BackoffLimitExceeded", "Completed"])
def test_a_job_that_ends_without_its_result_stops_the_run(monkeypatch, reason):
    ended = event("ob-live-glonet-7-1-forecast", reason, kind="Job")
    with pytest.raises(SystemExit, match="Failed on EDITO: ob-live-glonet-7-1-forecast"):
        score(monkeypatch, lambda _url: False, events=[ended])


@pytest.mark.parametrize(("today", "status"), [(date(2026, 12, 18), "provisional"), (date(2026, 12, 19), "final")])
def test_scores_are_final_42_days_after_the_last_predicted_day(today, status):
    assert live.live_status("2026-10-28", 10, today) == status
