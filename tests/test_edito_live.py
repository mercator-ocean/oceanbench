# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edito" / "process"))

import live  # noqa: E402
import live_job  # noqa: E402
import live_observations_job  # noqa: E402
import live_plan  # noqa: E402
from edito_fakes import StubEdito, StubS3, event  # noqa: E402

FOLDER = "dev/live"
TODAY = date(2027, 2, 12)
FINAL_START = date(2026, 12, 22)
EARLY_START = date(2027, 2, 8)
BUCKET_URL = f"{live.STORE_URL}/{live.BUCKET}/"


class LiveEdito(StubEdito):
    """Runs each job at once: it writes the forecast or the scores, unless a part of its name is in "broken"."""

    def __init__(self, s3, broken=()):
        super().__init__()
        self.s3, self.broken, self.bodies, self.calls = s3, broken, {}, []

    def events(self, seconds):
        return [event(name, "BackoffLimitExceeded", kind="Job") for name in self.bodies]

    def call(self, method, path, body=None):
        if method == "GET":
            catalog = {"latestPackages": {"generic": {"version": "9.9.9"}}}
            return 200, {"catalogs": [{"id": "core-processes", "catalog": catalog}]}
        self.calls.append((method, body["name"] if body else path.rsplit("=", 1)[1]))
        if method == "PUT":
            self.bodies[body["name"]] = body
            if not any(part in body["name"] for part in self.broken):
                self._run(_inputs(body))
        return super().call(method, path, body)

    def _run(self, inputs):
        if "FORECAST_DATE" in inputs:
            self.s3.objects[f"{inputs['S3_OUTPUT_FOLDER'].removeprefix(live.BUCKET + '/')}/_SUCCESS"] = b""
            return
        folder = inputs["OUTPUT_PREFIX"]
        self.s3.objects[f"{folder}/_SHARD_DONE"] = b"{}"
        if "OBSERVATION_DAYS" in inputs:
            return
        for forecast in json.loads(self.s3.objects[f"{folder}/forecasts.json"]):
            if forecast["model"] not in self.broken:
                self.s3.objects[live_job.forecast_scores_key(folder, forecast)] = json.dumps(
                    {"rows": [forecast]}
                ).encode()


def _inputs(body):
    return {item["name"]: item["value"] for item in body["options"]["processInputs"]}


def _manifest(day, age=42, sea_level_age=21, **streams):
    sea_level = [
        {"key": f"folder/nrt_global_al_phy_l3_1hz_{day:%Y%m%d}_{day + timedelta(days=sea_level_age):%Y%m%d}.nc"}
    ]
    sources = {"currents": [{}], "profiles": [{}], "drifter_sst": [{}], "sla": sea_level, **streams}
    built = f"{day + timedelta(days=age)}T05:00:00+00:00"
    return {"status": "written", "build_timestamp_utc": built, "source_files": sources}


def _observations(start, **options):
    return {
        f"{FOLDER}/observations/{day:%Y%m%d}.manifest.json": json.dumps(_manifest(day, **options)).encode()
        for day in live_plan.predicted_days(start)
    }


def _scores(start, status, models, scored_on="2027-02-11"):
    scores = {"status": status, "scored_on": scored_on, "models": {model: {"rows": ["old"]} for model in models}}
    return {f"{FOLDER}/scores/{start}.json": json.dumps(scores).encode()}


@pytest.fixture
def world(monkeypatch):
    """octo keeps the five forecasts of EARLY_START and the inputs of FINAL_START. Nothing is scored yet.
    No observations have to be built."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_USERNAME", "copernicus-login")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "copernicus-login")
    s3 = StubS3()
    octo = {
        f"{live.STORE_URL}/{live_plan.octo_forecast(model, EARLY_START)}/_SUCCESS" for model in live_plan.EARLY_MODELS
    }
    exists = lambda url: url in octo or url.removeprefix(BUCKET_URL) in s3.objects  # noqa: E731
    monkeypatch.setattr(live, "exists", exists)
    monkeypatch.setattr(live_plan, "exists", exists)
    monkeypatch.setattr(live_plan, "_folder_exists", lambda folder: str(FINAL_START) in folder)
    monkeypatch.setattr(live, "s3_client", lambda: s3)
    monkeypatch.setattr(live, "_now", lambda: datetime(2027, 2, 12, 18, tzinfo=timezone.utc))
    monkeypatch.setattr(live, "observation_days", lambda *_: [])
    pauses = []
    monkeypatch.setattr(live.time, "sleep", pauses.append)
    return SimpleNamespace(s3=s3, octo=octo, pauses=pauses)


def _score(monkeypatch, s3, broken=(), run_id="7"):
    edito = LiveEdito(s3, broken)
    monkeypatch.setattr(live, "Edito", lambda: edito)
    live.score_live_forecasts(
        SimpleNamespace(
            output_prefix=FOLDER,
            run_id=run_id,
            repository="https://x/repo.git",
            branch="main",
            commit="abc",
            maximum_final_starts=2,
        )
    )
    assert set(edito.deleted) == set(edito.bodies)
    assert not [key for key in s3.objects if "/runs/" in key]
    return edito


def _published(s3, start):
    return json.loads(s3.objects[f"{FOLDER}/scores/{start}.json"])


def test_forecasts_octo_keeps_are_scored_where_they_are_on_the_days_observed_so_far(world, monkeypatch):
    world.s3.objects.update(_observations(EARLY_START, age=1))
    edito = _score(monkeypatch, world.s3)
    assert list(edito.bodies) == ["ob-live-scores-7-provisional-0208"]
    published = _published(world.s3, EARLY_START)
    assert (published["status"], published["scored_on"]) == ("provisional", "2027-02-12")
    assert list(published["models"]) == list(live_plan.EARLY_MODELS)
    forecast = published["models"]["xihe"]["rows"][0]
    assert forecast["url"].endswith(
        "/moiai-octo-bucket/public/octo/v0/ai-gallery/octo-xihe-p1d/2027-02-08/2027-02-08.zarr"
    )
    assert forecast["last_observed_day"] == "2027-02-11"


@pytest.mark.parametrize("broken", [[], ["observations"]])
def test_the_observations_are_built_before_the_scoring_which_goes_on_without_them(world, monkeypatch, broken):
    monkeypatch.setattr(live, "observation_days", lambda *_: [date(2027, 2, 10), date(2027, 2, 11)])
    world.s3.objects.update(_observations(EARLY_START, age=1))
    edito = _score(monkeypatch, world.s3, broken=broken)
    assert list(edito.bodies) == ["ob-live-observations-7-0211", "ob-live-scores-7-provisional-0208"]
    body = edito.bodies["ob-live-observations-7-0211"]
    assert _inputs(body)["JOB_SCRIPT"] == "live_observations_job.py"
    assert _inputs(body)["OBSERVATION_DAYS"] == "2027-02-10,2027-02-11"
    assert _inputs(body)["OBSERVATIONS_TARGET"] == f"s3://{live.BUCKET}/{FOLDER}/observations"
    assert "copernicus-login" not in json.dumps(body)
    assert _published(world.s3, EARLY_START)["status"] == "provisional"


def test_a_second_run_on_the_same_day_does_nothing(world, monkeypatch):
    world.s3.objects.update(_observations(EARLY_START, age=1) | _observations(FINAL_START))
    _score(monkeypatch, world.s3)
    before = dict(world.s3.objects)
    assert not _score(monkeypatch, world.s3, run_id="8").bodies
    assert world.s3.objects == before
    assert live_plan.observation_days(world.s3, FOLDER, TODAY) == live_plan.observation_days(
        StubS3(before), FOLDER, TODAY
    )


def test_early_scores_stay_once_octo_deletes_one_of_the_forecasts(world, monkeypatch):
    world.s3.objects.update(_observations(EARLY_START, age=1) | _scores(EARLY_START, "provisional", live_plan.MODELS))
    world.octo.remove(f"{live.STORE_URL}/{live_plan.octo_forecast('glonet', EARLY_START)}/_SUCCESS")
    assert not _score(monkeypatch, world.s3).bodies


def test_a_model_without_new_early_scores_does_not_keep_the_old_ones(world, monkeypatch):
    world.s3.objects.update(_observations(EARLY_START, age=1) | _scores(EARLY_START, "provisional", live_plan.MODELS))
    _score(monkeypatch, world.s3, broken=["xihe"])
    assert list(_published(world.s3, EARLY_START)["models"]) == ["glonet", "wenhai", "langya", "glonet3"]


def test_a_forecast_that_octo_does_not_have_does_not_change_the_other_scores(world, monkeypatch):
    world.s3.objects.update(_observations(EARLY_START, age=1))
    before = dict(world.s3.objects)
    _score(monkeypatch, world.s3)
    complete = _published(world.s3, EARLY_START)["models"]
    world.s3.objects.clear()
    world.s3.objects.update(before)
    world.octo.remove(f"{live.STORE_URL}/{live_plan.octo_forecast('glonet3', EARLY_START)}/_SUCCESS")
    _score(monkeypatch, world.s3)
    assert _published(world.s3, EARLY_START)["models"] == {model: complete[model] for model in live_plan.MODELS}


def test_forecasts_are_made_again_one_at_a_time_when_the_observations_are_final(world, monkeypatch):
    world.s3.objects.update(_observations(FINAL_START) | _scores(FINAL_START, "provisional", ["glonet", "wenhai"]))
    edito = _score(monkeypatch, world.s3)
    assert [method for method, _name in edito.calls] == ["PUT", "DELETE"] * 5
    for model in live_plan.MODELS:
        body = edito.bodies[f"ob-live-{model}-7-1222"]
        configuration = body["options"]["configuration"]
        assert f"/{model}-inference@sha256:" in configuration["containerImage"]["tag"]
        assert configuration["containerImage"]["path"]
        assert f"python run_{model}_inference.py" in configuration["script"]["entrypointPath"]
        assert _inputs(body)["S3_OUTPUT_FOLDER"].endswith(f"/forecasts/{model}/2026-12-22/2026-12-22.zarr")
        assert _inputs(body)["IFS_BACKUP_URL"] == "moiai-octo-bucket/public/data_backup/ifs"
    published = _published(world.s3, FINAL_START)
    assert published["status"] == "final" and list(published["models"]) == list(live_plan.MODELS)
    assert "copernicus-login" not in json.dumps(edito.bodies)


def test_starts_are_made_one_after_the_other_the_latest_then_the_oldest_with_a_pause(world, monkeypatch):
    starts = [FINAL_START - timedelta(days=age) for age in range(3)]
    monkeypatch.setattr(live_plan, "_folder_exists", lambda folder: True)
    for start in starts:
        world.s3.objects.update(_observations(start))
    edito = _score(monkeypatch, world.s3)
    names = [f"ob-live-{job}-7-{day}" for day in ("1222", "1220") for job in live_plan.MODELS]
    names = [*names[:4], "ob-live-scores-7-final-1222", *names[4:], "ob-live-scores-7-final-1220"]
    assert edito.calls == [(method, name) for name in names for method in ("PUT", "DELETE")]
    assert world.pauses == [600]
    assert [f"{FOLDER}/scores/{start}.json" in world.s3.objects for start in starts] == [True, False, True]


def test_early_scores_that_never_come_hold_the_other_starts_for_one_hour_only(world, monkeypatch):
    world.s3.objects.update(_observations(EARLY_START, age=1) | _observations(FINAL_START))
    monkeypatch.setattr(LiveEdito, "events", lambda self, seconds: [])
    monkeypatch.setattr(live.time, "monotonic", lambda: sum(world.pauses))
    edito = _score(monkeypatch, world.s3, broken=["provisional"])
    assert 3600 <= sum(world.pauses) <= 3660
    assert edito.deleted[0] == "ob-live-scores-7-provisional-0208"
    assert f"{FOLDER}/scores/{EARLY_START}.json" not in world.s3.objects
    assert _published(world.s3, FINAL_START)["status"] == "final"


def test_no_start_is_begun_shortly_before_octo_makes_its_own_forecasts(world, monkeypatch):
    monkeypatch.setattr(live_plan, "_folder_exists", lambda folder: True)
    world.s3.objects.update(_observations(FINAL_START) | _observations(FINAL_START - timedelta(days=1)))
    clock = [datetime(2027, 2, 12, 6, 59, tzinfo=timezone.utc)]
    monkeypatch.setattr(live, "_now", lambda: clock[0])
    monkeypatch.setattr(live.time, "sleep", lambda seconds: clock.append(clock.pop() + timedelta(seconds=seconds)))
    _score(monkeypatch, world.s3)
    assert f"{FOLDER}/scores/{FINAL_START}.json" in world.s3.objects
    assert f"{FOLDER}/scores/{FINAL_START - timedelta(days=1)}.json" not in world.s3.objects


def test_a_start_without_scores_is_scored_on_the_present_observations_after_the_final_ones(world, monkeypatch):
    empty_start = date(2027, 1, 20)
    monkeypatch.setattr(live_plan, "_folder_exists", lambda folder: True)
    world.s3.objects.update(_observations(FINAL_START) | _observations(empty_start, age=9))
    edito = _score(monkeypatch, world.s3)
    names = [f"ob-live-{job}-7-{day}" for day in ("1222", "0120") for job in live_plan.MODELS]
    assert list(edito.bodies) == [
        *names[:4],
        "ob-live-scores-7-final-1222",
        *names[4:],
        "ob-live-scores-7-provisional-0120",
    ]
    published = _published(world.s3, empty_start)
    assert published["status"] == "provisional" and list(published["models"]) == list(live_plan.MODELS)
    assert published["models"]["xihe"]["rows"][0]["last_observed_day"] == "2027-01-30"
    # The next run does not make them again, and the final scores replace them later
    assert not _score(monkeypatch, world.s3, run_id="8").bodies
    assert live_plan.models_without_scores(world.s3, FOLDER, empty_start, "final") == list(live_plan.MODELS)


def test_the_days_of_the_starts_without_scores_are_built_once(world):
    days = live_plan.observation_days(world.s3, FOLDER, TODAY)
    assert days[-1] == TODAY - timedelta(days=1) and len(days) == len(set(days))
    recent = date(2027, 1, 25)
    assert recent in days
    world.s3.objects[f"{FOLDER}/observations/{recent:%Y%m%d}.manifest.json"] = json.dumps(_manifest(recent, 9)).encode()
    assert recent not in live_plan.observation_days(world.s3, FOLDER, TODAY)


def test_nothing_more_is_launched_after_a_failure_and_the_rest_is_made_by_the_next_run(world, monkeypatch):
    monkeypatch.setattr(live_plan, "_folder_exists", lambda folder: True)
    world.s3.objects.update(_observations(FINAL_START) | _observations(FINAL_START - timedelta(days=1)))
    with pytest.raises(SystemExit, match="langya, wenhai, xihe for 2026-12-22"):
        _score(monkeypatch, world.s3, broken=["wenhai"])
    assert list(_published(world.s3, FINAL_START)["models"]) == ["glonet"]
    assert not world.pauses and not [key for key in world.s3.objects if "/runs/" in key]
    edito = _score(monkeypatch, world.s3, run_id="8")
    assert list(edito.bodies)[:2] == ["ob-live-wenhai-8-1222", "ob-live-xihe-8-1222"]
    assert sorted(_published(world.s3, FINAL_START)["models"]) == sorted(live_plan.MODELS)


def test_a_launch_that_edito_refuses_is_tried_again_a_few_times(world, monkeypatch):
    world.s3.objects.update(_observations(FINAL_START))
    answers, call = [500] * 6, LiveEdito.call
    monkeypatch.setattr(
        LiveEdito,
        "call",
        lambda self, method, *rest: (answers.pop(), None) if method == "PUT" and answers else call(self, method, *rest),
    )
    with pytest.raises(SystemExit, match="Stopped: no final scores"):
        _score(monkeypatch, world.s3)
    assert world.pauses == [300] * 3 and len(answers) == 2
    edito = _score(monkeypatch, world.s3, run_id="8")
    assert world.pauses == [300] * 5 and [name for method, name in edito.calls if method == "PUT"] == list(edito.bodies)
    assert sorted(_published(world.s3, FINAL_START)["models"]) == sorted(live_plan.MODELS)


def test_octo_is_only_asked_about_the_starts_made_again(world, monkeypatch):
    asked = []
    monkeypatch.setattr(live_plan, "_folder_exists", lambda folder: asked.append(folder) or True)
    world.s3.objects.update(_observations(FINAL_START) | _observations(FINAL_START - timedelta(days=1)))
    next(live_plan.forecasts_to_make_again(world.s3, FOLDER, TODAY))
    assert asked and all(str(FINAL_START) in folder for folder in asked)


def test_a_start_waits_for_the_last_observations(world, monkeypatch):
    late_day = {
        f"{FOLDER}/observations/20270101.manifest.json": json.dumps(_manifest(date(2027, 1, 1), age=41)).encode()
    }
    early_scores = _scores(FINAL_START, "provisional", live_plan.MODELS)
    world.s3.objects.update(_observations(FINAL_START) | late_day | early_scores)
    assert not _score(monkeypatch, world.s3).bodies
    days = live_plan.observation_days(world.s3, FOLDER, TODAY)
    assert date(2027, 1, 1) in days and date(2026, 12, 31) not in days
    assert [day for day in days if day > EARLY_START] == [EARLY_START + timedelta(days=lead) for lead in (1, 2, 3)]


@pytest.mark.parametrize(
    ("options", "final"),
    [({}, True), ({"age": 41}, False), ({"currents": []}, False), ({"sla": []}, False), ({"sea_level_age": 2}, False)],
)
def test_a_day_is_final_when_all_its_files_are_the_last_ones(options, final):
    day = date(2026, 12, 23)
    assert live_plan.is_final_day(_manifest(day, **options), day) == final


def test_a_forecast_that_cannot_be_scored_does_not_stop_the_others(monkeypatch):
    forecasts = [
        {"forecast_date": "2026-12-22", "model": model, "url": f"https://x/{model}", "last_observed_day": "2027-01-01"}
        for model in ("glonet", "wenhai")
    ]
    s3 = StubS3({"dev/live/runs/7/final/forecasts.json": json.dumps(forecasts).encode()})
    uploaded, markers = [], []
    s3.upload_file = lambda _file, _bucket, key: uploaded.append(key)
    monkeypatch.setenv("OUTPUT_BUCKET", "bucket")
    monkeypatch.setenv("OUTPUT_PREFIX", "dev/live/runs/7/final")
    monkeypatch.setattr(live_job, "s3_client", lambda: s3)
    monkeypatch.setattr(live_job, "put_marker", lambda *arguments: markers.append(arguments))
    monkeypatch.setattr(
        live_job.subprocess,
        "run",
        lambda *_, env, **__: SimpleNamespace(
            returncode=env["FORECAST_URL"].endswith("glonet"), stdout="log\nbad file"
        ),
    )
    live_job.main()
    assert uploaded == ["dev/live/runs/7/final/2026-12-22/wenhai.json"]
    assert markers == [("bucket", "dev/live/runs/7/final", "_SHARD_DONE", "glonet 2026-12-22: bad file")]


@pytest.mark.parametrize(("status", "message"), [(0, "exit status 0"), (1, "FAILED 2027-02-10: no file")])
def test_the_observations_job_ends_with_its_marker_even_when_a_day_fails(monkeypatch, status, message):
    commands, markers = [], []
    monkeypatch.setenv("OBSERVATION_DAYS", "2027-02-10,2027-02-11")
    monkeypatch.setenv("OBSERVATIONS_TARGET", "s3://bucket/dev/live/observations")
    monkeypatch.setenv("OUTPUT_BUCKET", "bucket")
    monkeypatch.setenv("OUTPUT_PREFIX", "dev/live/runs/7/observations")
    monkeypatch.setattr(live_observations_job, "put_marker", lambda *arguments: markers.append(arguments))

    def run(command, **_):
        commands.append(command)
        return SimpleNamespace(returncode=status, stdout="start\nFAILED 2027-02-10: no file\nend" if status else "end")

    monkeypatch.setattr(live_observations_job.subprocess, "run", run)
    live_observations_job.main()
    build = commands[-1]
    assert Path(build[1]).is_file()
    assert build[2:7] == ["--dates", "2027-02-10", "2027-02-11", "--target", "s3://bucket/dev/live/observations"]
    assert markers[0][:3] == ("bucket", "dev/live/runs/7/observations", "_SHARD_DONE") and message in markers[0][3]
