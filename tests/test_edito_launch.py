# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of the launch and cleanup actions and of putting jobs on EDITO."""

import argparse
import json
import sys
import time
from pathlib import Path

import pytest
import yaml

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_job  # noqa: E402
import edito_client  # noqa: E402
import run_state  # noqa: E402
import job_launch  # noqa: E402
import launch  # noqa: E402
from edito_fakes import (  # noqa: E402
    START_ARGUMENTS,
    StubEdito,
    StubS3,
    UninstallEdito,
    cancel,
    cleanup_bucket,
    diagnostics_settings,
    event,
    launch_arguments,
    patch_edito,
    relaunch_check,
    resume_bucket,
    run_cleanup,
    run_launch,
)


def test_a_job_that_dies_on_a_new_node_is_relaunched_after_a_wait(monkeypatch):
    sleeps, outcomes = [], iter(["failed", "failed", "started"])
    monkeypatch.setattr(time, "sleep", sleeps.append)
    patch_edito(monkeypatch, "put_job", lambda *_: None)
    patch_edito(monkeypatch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-glonet-1-shard-1", "inputs": {}}
    edito = StubEdito(states={"ob-glonet-1-shard-1": "failed", "ob-glonet-1-shard-1-r1": "failed"})
    assert job_launch.start_with_retries(edito, [job], arguments) == []
    assert sleeps == [180, 180] and job["name"].endswith("-r2")
    assert edito.deleted == ["ob-glonet-1-shard-1", "ob-glonet-1-shard-1-r1"]


def test_a_pod_pending_on_nodes_never_relaunches(monkeypatch):
    job, launched, deleted, failures = relaunch_check(monkeypatch, "pending")
    assert (job["state"], launched, deleted, failures) == ("pending", [], [], [])


def test_a_failed_clone_is_deleted_then_relaunched(monkeypatch):
    order = []
    monkeypatch.setattr(StubEdito, "call", lambda self, m, p, b=None: order.append(m) or (200, {}))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    patch_edito(monkeypatch, "put_job", lambda _edito, job: order.append("PUT " + job["name"]))
    outcomes = iter(["failed", "started"])
    patch_edito(monkeypatch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="1", max_start_minutes="45"
    )
    job = {"name": "ob-a", "inputs": {}}
    assert job_launch.start_with_retries(StubEdito(states={"ob-a": "failed"}), [job], arguments) == []
    assert order == ["DELETE", "PUT ob-a-r1"] and job["dead_names"] == ["ob-a"]


def test_a_status_never_read_is_a_warning_not_a_failure(monkeypatch, capsys):
    class _Unreadable:
        def service_status(self, name):
            return "HTTP 500"

        def events(self, seconds):
            return []

    monkeypatch.setattr(time, "sleep", lambda _: None)
    arguments = argparse.Namespace(
        verify_minutes="0", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-glonet-1-shard-1", "inputs": {}}
    assert job_launch.start_with_retries(_Unreadable(), [job], arguments) == []
    assert job["state"] == run_state.UNKNOWN and "check it with action report" in capsys.readouterr().out


def test_a_status_read_later_in_the_check_replaces_unknown(monkeypatch):
    class _Late:
        answers = iter(["HTTP 503", "deployed"])

        def service_status(self, name):
            return next(self.answers)

        def events(self, seconds):
            return [{"involvedObject": {"name": "ob-a-x1y2z"}, "reason": "Started", "message": "process"}]

    assert job_launch.verify_started(_Late(), ["ob-a"], 1) == {"ob-a": "started"}


def test_cleanup_deletes_the_services_only_once_the_merge_is_written(monkeypatch):
    entry, s3 = cleanup_bucket()
    assert run_cleanup(monkeypatch, entry, s3) == []
    entry, s3 = cleanup_bucket("merged/comparison-with-main.md")
    assert run_cleanup(monkeypatch, entry, s3) == [job["name"] for job in entry["jobs"]]


def test_cleanup_keeps_the_last_shard_while_it_merges(monkeypatch):
    entry, s3 = cleanup_bucket()
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    assert run_cleanup(monkeypatch, entry, s3, state="running") == []
    assert run_cleanup(monkeypatch, entry, s3) == []


def test_cleanup_keeps_every_service_of_a_failed_merge(monkeypatch):
    entry, s3 = cleanup_bucket("_MERGE_FAILED")
    assert run_cleanup(monkeypatch, entry, s3) == []


def test_cleanup_of_a_cancelled_run_deletes_every_service_running_or_not(monkeypatch):
    entry, s3 = cleanup_bucket()
    names = [job["name"] for job in entry["jobs"]]
    edito = StubEdito(services=names, states={names[0]: "running", names[1]: "failed"})
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: edito)
    arguments = launch._parser().parse_args(
        ["cleanup", "--cancelled", "--output-prefix", "dev/benchmark/test", "--run-number", "7"]
    )
    launch.cleanup(arguments)
    assert edito.deleted == names


def test_the_cleanup_on_cancel_uses_the_prefix_of_the_launch_and_its_run_number():
    workflow = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text())
    step = workflow["jobs"]["cleanup-on-cancel"]["steps"][-1]
    assert step["env"]["OUTPUT_PREFIX"].startswith("${{ needs.evaluate-on-edito.outputs.output_prefix ||")
    assert step["env"]["RUN_NUMBER"] == "${{ github.run_number }}" and '--run-number "$RUN_NUMBER"' in step["run"]
    # Only a run that claimed its prefix may delete on it: a launch refused for a taken prefix deletes nothing.
    assert "needs.evaluate-on-edito.outputs.claimed == 'true'" in workflow["jobs"]["cleanup-on-cancel"]["if"]


@pytest.mark.parametrize("answer", [(200, {"success": False}), (500, {}), OSError("reset")])
def test_a_cancelled_cleanup_whose_delete_fails_goes_on_then_ends_red(monkeypatch, answer):
    entry, s3 = cleanup_bucket()
    names = [job["name"] for job in entry["jobs"]]
    edito = UninstallEdito([names[0]], answer, services=names)
    with pytest.raises(SystemExit, match=names[0]):
        cancel(monkeypatch, s3, edito, "7")
    assert edito.deleted == names


@pytest.mark.parametrize("quota", [(4.0, 512.0), (128.0, 20.0)])
def test_only_a_job_larger_than_the_whole_quota_is_refused(monkeypatch, quota):
    with pytest.raises(SystemExit, match="whole project quota"):
        run_launch(monkeypatch, StubEdito(quota=quota), StubS3(), challengers="glonet")


def test_a_launch_failure_is_recorded_in_the_manifest_not_raised(monkeypatch):
    class _Broken(StubEdito):
        def call(self, method, path, body=None):
            return 500, {"detail": "boom"}

    s3 = StubS3()
    patch_edito(monkeypatch, "Edito", lambda *_: _Broken())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "verify_started", lambda *_: pytest.fail("a failed launch is not watched"))
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    with pytest.raises(SystemExit, match="launch failed"):
        launch.launch(launch_arguments(challengers="glonet", scope="quick", **START_ARGUMENTS))
    manifest = json.loads(s3.objects["dev/benchmark/test/glonet/_services.json"])
    assert [job["state"] for job in manifest["jobs"]] == [run_state.LAUNCH_FAILED]


def test_a_connection_reset_on_a_launch_call_does_not_stop_the_other_challengers(monkeypatch):
    import urllib.error

    puts = []

    class _Resetting(StubEdito):
        def call(self, method, path, body=None):
            if method == "PUT":
                puts.append(path)
                if len(puts) == 1:
                    raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
            return 200, {}

    checked = []
    s3 = StubS3()
    patch_edito(monkeypatch, "Edito", lambda *_: _Resetting())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "start_with_retries", lambda _e, jobs, *_a, **_k: checked.extend(jobs) or [])
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    launch.launch(launch_arguments(challengers="glonet,xihe", scope="quick", **START_ARGUMENTS))
    manifests = [json.loads(s3.objects[f"dev/benchmark/test/{c}/_services.json"]) for c in ("glonet", "xihe")]
    states = [job.get("state") for manifest in manifests for job in manifest["jobs"]]
    # The reset job stays unknown for the start check; every other job of both challengers was still launched.
    assert len(puts) == len(states) == len(checked) == 3
    assert states.count(run_state.UNKNOWN) == 1, states


def test_a_job_refused_by_edito_for_the_quota_is_recorded_not_fatal(monkeypatch):
    class _Refusing(StubEdito):
        def call(self, method, path, body=None):
            return 403, {"detail": 'pods "x" is forbidden: exceeded quota: project-quota'}

    s3 = StubS3()
    patch_edito(monkeypatch, "Edito", lambda *_: _Refusing())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "verify_started", lambda *_: pytest.fail("a refused job is not watched"))
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    launch.launch(launch_arguments(challengers="glonet", scope="quick", **START_ARGUMENTS))
    manifest = json.loads(s3.objects["dev/benchmark/test/glonet/_services.json"])
    assert [job["state"] for job in manifest["jobs"]] == [run_state.QUOTA_REFUSED]
    assert manifest["version"] == 2 and manifest["jobs"][0]["inputs"]["CHALLENGER"] == "glonet"


def test_a_claimed_prefix_is_refused(monkeypatch):
    s3 = StubS3({"dev/benchmark/test/glonet/_LAUNCH_CLAIM": b"run 6\n"})
    with pytest.raises(SystemExit):
        run_launch(monkeypatch, StubEdito(), s3, challengers="glonet")


def test_a_job_still_pending_is_a_warning_not_a_failure(monkeypatch, capsys):
    patch_edito(monkeypatch, "verify_started", lambda _edito, names, _minutes: {n: "pending" for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    assert job_launch.start_with_retries(None, [{"name": "ob-x"}], arguments) == []
    assert "warning" in capsys.readouterr().out


def test_a_relaunch_at_start_overwrites_the_failed_marker_of_its_first_attempt(monkeypatch):
    states = iter([{"ob-x": "failed"}, {"ob-x-r1": "started"}])
    patch_edito(monkeypatch, "verify_started", lambda _edito, _names, _minutes: next(states))
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    put = []
    patch_edito(monkeypatch, "put_job", lambda _e, job: put.append(dict(job["inputs"])))
    arguments = argparse.Namespace(
        verify_minutes="1", relaunch_wait_minutes="0", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-x", "inputs": {"MODE": "shard"}}
    assert job_launch.start_with_retries(StubEdito(states={"ob-x": "failed"}), [job], arguments) == []
    assert put == [{"MODE": "shard", "OVERWRITE": "true"}] and job["name"] == "ob-x-r1"


def test_replayed_events_are_counted_once(monkeypatch):
    event = {"metadata": {"uid": "u1"}, "involvedObject": {"name": "ob-x"}, "reason": "Scheduled"}
    seen = []

    class _Edito:
        def service_status(self, _name):
            return "deployed"

        def events(self, seconds):
            seen.append(seconds)
            return [event, dict(event)]

    captured = []
    patch_edito(monkeypatch, "job_state", lambda events, _name: captured.append(len(events)) or "pending")
    clock = iter([0.0, 0.0, 10.0, 20.0, 999.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    job_launch.verify_started(_Edito(), ["ob-x"], 1)
    assert captured and set(captured) == {1}


def test_a_running_pod_is_never_relaunched_even_if_an_event_says_failed(monkeypatch):
    job, launched, deleted, failures = relaunch_check(monkeypatch, "running")
    assert (job["state"], launched, deleted, failures) == ("started", [], [], [])


def test_a_relaunched_shard_starts_from_an_empty_prefix(monkeypatch):
    import edito_job

    s3 = StubS3(
        {
            "dev/t/glo12/shards/shard-1/_SHARD_FAILED": b"{}",
            "dev/t/glo12/shards/shard-1/_SHARD_HEARTBEAT": b"",
            "dev/t/glo12/shards/shard-1/results/2024-01-03.json": b"partial",
            "dev/t/glo12/shards/shard-10/results/2024-01-03.json": b"other shard",
        }
    )
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-1")
    assert list(s3.objects) == ["dev/t/glo12/shards/shard-10/results/2024-01-03.json"]


@pytest.mark.parametrize("prefix", ["public", "public/x/shards/shard-1", "dev", "dev/t/glo12", "dev/../shards/shard-1"])
def test_clearing_refuses_a_prefix_that_is_not_a_dev_shard(monkeypatch, prefix):
    import edito_job

    s3 = StubS3({f"{prefix}/file": b"x"})
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    with pytest.raises(SystemExit, match="Refusing"):
        edito_job.clear_shard_output("bucket", prefix)
    assert f"{prefix}/file" in s3.objects


@pytest.mark.parametrize("marker", ["_SHARD_DONE", "_SHARD_HEARTBEAT"])
def test_clearing_refuses_a_done_shard_or_one_another_job_writes(monkeypatch, marker):
    import edito_job

    key = f"dev/t/glo12/shards/shard-1/{marker}"
    s3 = StubS3({key: b"{}"}, times={key: time.time() - 60})
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    with pytest.raises(SystemExit, match="Refusing"):
        edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-1")
    assert key in s3.objects


@pytest.mark.parametrize(
    "writer, job_name, cleared",
    [
        ("ob-glo12-1-s2", "ob-glo12-1-s2-r1", True),
        ("ob-glo12-1-s2-r1", "ob-glo12-1-s2-r2", True),
        ("ob-glo12-1-s3", "ob-glo12-1-s2-r1", False),
        ("ob-glo12-1-s2-r2", "ob-glo12-1-s2-r1", False),
        ("ob-glo12-1-s2", "ob-glo12-1-s2", False),
        ("ob-glo12-1-s2", "", False),
    ],
)
def test_only_an_earlier_attempt_of_the_same_shard_has_its_heartbeat_ignored(monkeypatch, writer, job_name, cleared):
    import edito_job

    key = "dev/t/glo12/shards/shard-2/_SHARD_HEARTBEAT"
    body = json.dumps({"status": "_SHARD_HEARTBEAT", "message": writer}).encode()
    s3 = StubS3({key: body}, times={key: time.time() - 60})
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    if cleared:
        edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-2", job_name)
        assert key not in s3.objects
    else:
        with pytest.raises(SystemExit, match="Refusing"):
            edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-2", job_name)
        assert key in s3.objects


def test_the_workflow_leaves_both_time_limits_empty():
    workflow = (Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text()
    inputs = workflow.split("max_runtime_hours:", 1)[1]
    assert "default: ''" in inputs.split("mld_store:", 1)[0]
    assert "--max-runtime-hours" not in workflow.split("launch.py watch", 1)[1].split("\n", 1)[0]
    assert '--deadline-hours "$DEADLINE_HOURS"' in workflow


def test_launch_pauses_between_waves(monkeypatch):
    pauses = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    arguments = argparse.Namespace(wave_size="2", wave_pause_seconds="30")
    for launched in range(5):
        job_launch.wave_pause(arguments, launched)
    assert pauses == [30.0, 30.0]


def test_the_watch_job_never_watches_a_prefix_that_the_launch_refused():
    workflow = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text())
    condition = workflow["jobs"]["watch"]["if"]
    assert "outputs.claimed == 'true'" in condition and "!cancelled()" in condition
    assert workflow["jobs"]["evaluate-on-edito"]["outputs"]["claimed"] == "${{ steps.run.outputs.claimed }}"


@pytest.mark.parametrize("busy", [True, False])
def test_launch_says_claimed_only_once_it_claims_a_prefix(monkeypatch, tmp_path, busy):
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    s3 = StubS3({"dev/benchmark/test/glonet/x": b"{}"} if busy else {})
    if busy:
        with pytest.raises(SystemExit):
            run_launch(monkeypatch, StubEdito(), s3, challengers="glonet", scope="quick")
    else:
        run_launch(monkeypatch, StubEdito(), s3, challengers="glonet", scope="quick")
    assert ("claimed=true" in (output.read_text() if output.exists() else "")) != busy


def test_a_shard_uploads_its_diagnostics_with_its_heartbeat_history(monkeypatch, tmp_path):
    job_runner, settings, paths = diagnostics_settings(tmp_path)
    paths.monitor.mkdir(parents=True)
    paths.memory_csv.write_text("epoch,current_bytes\n1,5\n")
    paths.step_markers.write_text("step 1\nstep 2 compute rmse\n")
    paths.pip_freeze.write_text("xarray==2025.1.2\n")
    s3 = StubS3()
    monkeypatch.setattr(job_runner.sys, "stdout", job_runner.LogTail(job_runner.sys.stdout, lines=2))
    print("line a\nline b\nline c")
    history: list[str] = []
    job_runner.upload_diagnostics(settings, paths, "oceanbench evaluate shard", 3_000_000_000, history, s3)
    job_runner.upload_diagnostics(settings, paths, "oceanbench evaluate shard", 4_000_000_000, history, s3)
    name = settings.job_name
    folder = f"dev/t/glo12/shards/shard-1/diagnostics/{name}"
    assert sorted(s3.objects) == sorted(
        f"{folder}/{file}"
        for file in ("memory.csv", "step_markers.txt", "log-tail.txt", "heartbeat.txt", "pip-freeze.txt")
    )
    assert s3.objects[f"{folder}/pip-freeze.txt"] == b"xarray==2025.1.2\n"
    assert s3.objects[f"{folder}/log-tail.txt"] == b"line b\nline c\n"
    lines = s3.objects[f"{folder}/heartbeat.txt"].decode().splitlines()
    assert len(lines) == 2 and lines[-1].endswith(f"\t{name}\toceanbench evaluate shard\tstep 2 compute rmse\t4.00 GB")
    trace = edito_job.last_trace(s3, "bucket", "dev/t/glo12/shards/shard-1")
    assert trace.startswith(f"attempt {name} last at ") and "step step 2 compute rmse, peak memory 4.00 GB" in trace


def test_a_failed_shard_uploads_its_log_tail_with_the_traceback_before_its_failed_marker(monkeypatch, tmp_path):
    job_runner, settings, paths = diagnostics_settings(tmp_path)
    paths.monitor.mkdir(parents=True)
    uploads, order = [], []
    monkeypatch.setattr(job_runner.sys, "stdout", job_runner.LogTail(job_runner.sys.stdout))
    monkeypatch.setattr(job_runner.edito_job, "put_marker", lambda *_a, **_k: None)
    monkeypatch.setattr(job_runner.edito_job, "HEARTBEAT_MINUTES", 60.0)
    monkeypatch.setattr(
        job_runner,
        "upload_diagnostics",
        lambda *_a, **_k: (uploads.append(job_runner.sys.stdout.text()), order.append("diagnostics")),
    )
    with pytest.raises(RuntimeError):
        with job_runner._heartbeat(settings, paths):
            print("Traceback (most recent call last):\nValueError: last words")
            raise RuntimeError("CalledProcessError")
    order.append("failed marker")
    assert order[-2:] == ["diagnostics", "failed marker"]
    assert "ValueError: last words" in uploads[-1] and "failed: RuntimeError" in uploads[-1]


def test_the_merge_skips_diagnostics_and_clearing_keeps_them(monkeypatch, tmp_path):
    import edito_job

    prefix = "dev/t/glo12/shards/shard-1"
    kept = f"{prefix}/diagnostics/ob-glo12-s1/memory.csv"
    s3 = StubS3({f"{prefix}/results/a.json": b"{}", f"{prefix}/_SHARD_HEARTBEAT": b"{}", kept: b"x"})
    s3.download_file = lambda bucket, key, path: Path(path).write_bytes(s3.objects[key])
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    edito_job.download_shard("bucket", prefix, tmp_path)
    assert (tmp_path / "results/a.json").is_file() and not (tmp_path / "diagnostics").exists()
    edito_job.clear_shard_output("bucket", prefix, "ob-glo12-s1-r1")
    assert list(s3.objects) == [kept]


def test_a_different_challenger_is_not_an_earlier_attempt():
    assert not edito_job._earlier_attempt("ob-glo12-persistence-run1-s3", "ob-glo12-run1-s3-r1")
    assert not edito_job._earlier_attempt("ob-glonet-1-degree-run1-s3", "ob-glonet-run1-s3-r1")
    assert edito_job._earlier_attempt("ob-glonet-run1-s3", "ob-glonet-run1-s3-r1")


@pytest.mark.parametrize(
    "capacity, free, waiting, own_live, other_runs, expected",
    [
        (17, 17, 151, 0, 0, 17),
        (17, 5, 100, 3, 1, 5),
        (17, 17, 100, 9, 1, 0),
        (17, 17, 100, 4, 1, 5),
        (17, 17, 10, 0, 40, 1),
        (17, 0, 10, 0, 0, 0),
        (17, 17, 2, 0, 0, 2),
    ],
)
def test_a_run_launches_the_free_room_within_its_share(capacity, free, waiting, own_live, other_runs, expected):
    assert job_launch.jobs_to_launch(capacity, free, waiting, own_live, other_runs) == expected


def test_the_events_of_each_job_are_appended_without_repeats_or_secrets():
    entry, s3, _ = resume_bucket(time.time())
    job = entry["jobs"][1]
    name = job["name"]
    first = {**event(f"{name}-ab1cd", "Scheduled", "assigned to node-1"), "lastTimestamp": "2026-12-03T10:00:00Z"}
    secret = {**event(f"{name}-ab1cd", "Failed", "bad token abc"), "lastTimestamp": "2026-12-03T10:01:00Z"}
    other = event("ob-other-s1-ab1cd", "Scheduled", "elsewhere")
    job_launch.save_events(s3, lambda: [first, other], [job])
    job_launch.save_events(s3, lambda: [first, secret, other], [job])
    key = f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{name}/events.txt"
    lines = s3.objects[key].decode().splitlines()
    assert lines == [
        f"2026-12-03T10:00:00Z\tPod/{name}-ab1cd\tScheduled\tassigned to node-1",
        edito_client.HIDDEN_LINE,
    ]


def test_the_start_check_saves_the_events_of_a_job_that_died_before_its_relaunch(monkeypatch):
    entry, s3, _ = resume_bucket(time.time())
    job = {**entry["jobs"][1], "state": "launched"}
    name = job["name"]
    mount = {**event(f"{name}-ab1cd", "FailedMount", "kube-root-ca.crt not registered"), "lastTimestamp": "t1"}
    gave_up = {
        **event(name, "BackoffLimitExceeded", "Job has reached the backoff limit", "Job"),
        "lastTimestamp": "t2",
    }
    saved_before_relaunch = []

    class _Edito(StubEdito):
        def events(self, seconds):
            return [mount, gave_up, event("ob-other-s1-ab1cd", "Scheduled")]

    def relaunch(_edito, relaunched):
        saved_before_relaunch.append(f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{name}/events.txt" in s3.objects)
        relaunched["name"] += "-r1"
        return True

    outcomes = iter(["failed", "started"])
    monkeypatch.setattr(time, "sleep", lambda _: None)
    patch_edito(monkeypatch, "relaunch_job", relaunch)
    patch_edito(monkeypatch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    edito = _Edito(states={name: "failed"})
    assert job_launch.start_with_retries(edito, [job], arguments, client=s3) == []
    key = f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{name}/events.txt"
    assert saved_before_relaunch == [True]
    assert s3.objects[key].decode().splitlines() == [
        f"t1\tPod/{name}-ab1cd\tFailedMount\tkube-root-ca.crt not registered",
        f"t2\tJob/{name}\tBackoffLimitExceeded\tJob has reached the backoff limit",
    ]
