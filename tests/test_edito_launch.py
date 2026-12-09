# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of the launch and cleanup actions and of putting jobs on EDITO."""

import argparse
import json
import socket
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
import planning  # noqa: E402
from edito_fakes import (  # noqa: E402
    StubEdito,
    StubS3,
    UninstallEdito,
    cancel,
    cleanup_bucket,
    diagnostics_settings,
    event,
    launch_arguments,
    patch_edito,
    resume_bucket,
    run_cleanup,
    run_launch,
)


def test_cleanup_deletes_the_services_only_once_the_merge_is_written(monkeypatch):
    entry, s3 = cleanup_bucket()
    assert run_cleanup(monkeypatch, entry, s3) == []
    entry, s3 = cleanup_bucket("merged/glo12.global.scores.json")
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
        ["cleanup", "--cancelled", "--output-prefix", "dev/benchmark/test", "--run-id", "7"]
    )
    launch.cleanup(arguments)
    assert edito.deleted == names


def test_the_cleanup_on_cancel_uses_the_prefix_of_the_launch_and_its_run_id():
    workflow = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text())
    step = workflow["jobs"]["cleanup-on-cancel"]["steps"][-1]
    assert step["env"]["OUTPUT_PREFIX"] == (
        "${{ needs.evaluate-on-edito.outputs.output_prefix || inputs.output_prefix || format('"
        + planning.LAUNCH_PREFIX_ROOT
        + "/{0}/{1}-{2}', github.ref_name, github.run_number, github.run_attempt) }}"
    )
    assert step["env"]["RUN_ATTEMPT"] == "${{ github.run_attempt }}"
    assert '--run-id "$RUN_NUMBER-$RUN_ATTEMPT"' in step["run"]
    # A cancelled job may not set its outputs: the cleanup reads the manifests, and deletes only this run's services.
    assert "claimed" not in workflow["jobs"]["cleanup-on-cancel"]["if"]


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
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    launch.launch(launch_arguments(challengers="glonet", scope="quick"))
    manifest = json.loads(s3.objects["dev/benchmark/test/glonet/_services.json"])
    assert [job["state"] for job in manifest["jobs"]] == [run_state.LAUNCH_FAILED]


@pytest.mark.parametrize(
    "inputs, label",
    [
        (
            {"MODE": "shard", "OUTPUT_PREFIX": "dev/x/glo12/shards/shard-3", "START_DATES": "2024-05-22,2024-05-29"},
            "shard 3, 2 start dates from 2024-05-22 to 2024-05-29",
        ),
        ({"MODE": "evaluate", "OUTPUT_PREFIX": "dev/x/glo12", "START_COUNT": "2"}, "evaluate, first 2 start dates"),
        ({"MODE": "merge", "OUTPUT_PREFIX": "dev/x/glo12"}, "merge, all start dates"),
    ],
)
def test_the_launch_line_names_the_shard_and_counts_its_start_dates(monkeypatch, capsys, inputs, label):
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    job = {"name": "julien-test-glo12-93-1-s3", "inputs": inputs, "repository": "r", "branch": "b"}
    job_launch.put_job(StubEdito(), job)
    assert f"launched julien-test-glo12-93-1-s3: {label}\n" in capsys.readouterr().out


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

    s3 = StubS3()
    patch_edito(monkeypatch, "Edito", lambda *_: _Resetting())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    launch.launch(launch_arguments(challengers="glonet,xihe", scope="quick"))
    manifests = [json.loads(s3.objects[f"dev/benchmark/test/{c}/_services.json"]) for c in ("glonet", "xihe")]
    states = [job.get("state") for manifest in manifests for job in manifest["jobs"]]
    # The reset job stays unknown for the watch; every other job of both challengers was still launched.
    assert len(puts) == len(states) == 2
    assert states.count(run_state.UNKNOWN) == 1, states


def test_each_job_is_in_the_manifest_before_its_launch_call(monkeypatch):
    s3, seen = StubS3(), []

    def _put(_edito, job):
        manifest = json.loads(s3.objects[f"dev/benchmark/test/{job['inputs']['CHALLENGER']}/_services.json"])
        seen.append({entry["name"]: entry["state"] for entry in manifest["jobs"]}[job["name"]])

    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "put_job", _put)
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    launch.launch(launch_arguments(challengers="glonet,xihe", scope="quick"))
    assert seen == [run_state.UNKNOWN, run_state.UNKNOWN]


def test_a_job_refused_by_edito_for_the_quota_is_recorded_not_fatal(monkeypatch):
    class _Refusing(StubEdito):
        def call(self, method, path, body=None):
            return 403, {"detail": 'pods "x" is forbidden: exceeded quota: project-quota'}

    s3 = StubS3()
    patch_edito(monkeypatch, "Edito", lambda *_: _Refusing())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    patch_edito(monkeypatch, "launch_body", lambda *_: {})
    launch.launch(launch_arguments(challengers="glonet", scope="quick"))
    manifest = json.loads(s3.objects["dev/benchmark/test/glonet/_services.json"])
    assert [job["state"] for job in manifest["jobs"]] == [run_state.QUOTA_REFUSED]
    assert manifest["version"] == 2 and manifest["jobs"][0]["inputs"]["CHALLENGER"] == "glonet"


def test_a_claimed_prefix_is_refused(monkeypatch):
    s3 = StubS3({"dev/benchmark/test/glonet/_LAUNCH_CLAIM": b"run 6\n"})
    with pytest.raises(SystemExit):
        run_launch(monkeypatch, StubEdito(), s3, challengers="glonet")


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
    edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-1", "ob-glo12-s1-r1")
    assert sorted(s3.objects) == [
        "dev/t/glo12/shards/shard-1/_SHARD_HEARTBEAT",
        "dev/t/glo12/shards/shard-10/results/2024-01-03.json",
    ]
    owner = edito_job.heartbeat_writer(s3, "bucket", "dev/t/glo12/shards/shard-1")
    assert owner == edito_job.heartbeat_owner("ob-glo12-s1-r1") == f"ob-glo12-s1-r1 {socket.gethostname()}"


# The heartbeat names this pod before the first delete: a pod of another job that checks it meanwhile is refused, and
# an older pod of this one stops before it uploads again.
def test_clearing_claims_the_heartbeat_before_it_deletes(monkeypatch):
    prefix = "dev/t/glo12/shards/shard-1"
    s3 = StubS3({f"{prefix}/_SHARD_HEARTBEAT": b"{}", f"{prefix}/results/a.json": b"partial"})
    owners = []
    delete = s3.delete_object
    s3.delete_object = lambda Bucket, Key: (
        owners.append(edito_job.heartbeat_writer(s3, Bucket, prefix)),
        delete(Bucket, Key),
    )
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    edito_job.clear_shard_output("bucket", prefix, "ob-glo12-s1-r1")
    assert owners == [edito_job.heartbeat_owner("ob-glo12-s1-r1")]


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


# A fresh heartbeat is ignored when an earlier attempt (-rN) or an earlier pod of the same Job wrote it; another job, a
# later attempt, or a job without a name is refused. Older heartbeats name only the job, newer ones the job and its pod.
@pytest.mark.parametrize(
    "writer, job_name, cleared",
    [
        ("ob-glo12-1-s2", "ob-glo12-1-s2-r1", True),
        ("ob-glo12-1-s2-r1", "ob-glo12-1-s2-r2", True),
        ("ob-glo12-1-s2 ob-glo12-1-s2-x7k2p", "ob-glo12-1-s2-r1", True),
        ("ob-glo12-1-s2 ob-glo12-1-s2-x7k2p", "ob-glo12-1-s2", True),
        ("ob-glo12-1-s2", "ob-glo12-1-s2", True),
        ("ob-glo12-1-s3", "ob-glo12-1-s2-r1", False),
        ("ob-glo12-1-s3 ob-glo12-1-s3-x7k2p", "ob-glo12-1-s2", False),
        ("ob-glo12-1-s2-r2", "ob-glo12-1-s2-r1", False),
        ("ob-glo12-1-s2-r1 ob-glo12-1-s2-r1-x7k2p", "ob-glo12-1-s2", False),
        ("ob-glo12-1-s2", "", False),
    ],
)
def test_only_an_earlier_attempt_or_pod_of_the_same_shard_has_its_heartbeat_ignored(
    monkeypatch, writer, job_name, cleared
):
    import edito_job

    key = "dev/t/glo12/shards/shard-2/_SHARD_HEARTBEAT"
    body = json.dumps({"status": "_SHARD_HEARTBEAT", "message": writer}).encode()
    s3 = StubS3({key: body, "dev/t/glo12/shards/shard-2/results/a.json": b"partial"}, times={key: time.time() - 60})
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    if cleared:
        edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-2", job_name)
        assert sorted(s3.objects) == [key]
        assert edito_job.heartbeat_writer(s3, "bucket", "dev/t/glo12/shards/shard-2") == edito_job.heartbeat_owner(
            job_name
        )
    else:
        with pytest.raises(SystemExit, match="Refusing"):
            edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-2", job_name)
        assert s3.objects[key] == body and len(s3.objects) == 2


# A dispatch has no deadline_hours input: the watch gets an empty deadline, its default. A calling workflow sets one.
def test_the_workflow_leaves_both_time_limits_empty():
    workflow = (Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text()
    triggers = yaml.safe_load(workflow)[True]
    assert "MAX_RUNTIME_HOURS: ''\n" in workflow
    assert "DEADLINE_HOURS: ${{ inputs.deadline_hours }}\n" in workflow
    assert "deadline_hours" not in triggers["workflow_dispatch"]["inputs"]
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


def test_a_resume_that_took_the_lease_is_followed_by_the_watch():
    workflow = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text())
    condition = workflow["jobs"]["watch"]["if"]
    assert "(inputs.action == 'resume' && needs.evaluate-on-edito.result == 'success')" in condition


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
    job_runner._upload_diagnostics(settings, paths, "oceanbench evaluate shard", 3_000_000_000, history, s3)
    job_runner._upload_diagnostics(settings, paths, "oceanbench evaluate shard", 4_000_000_000, history, s3)
    name = settings.job_name
    folder = f"dev/t/glo12/shards/shard-1/diagnostics/{name}/{socket.gethostname()}"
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
        "_upload_diagnostics",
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
    assert sorted(s3.objects) == [f"{prefix}/_SHARD_HEARTBEAT", kept]


# Two pods of one Job each keep their diagnostics, and the trace is that of the latest pod.
def test_each_pod_keeps_its_own_diagnostics_and_the_trace_is_the_latest_pods(monkeypatch, tmp_path):
    job_runner, settings, paths = diagnostics_settings(tmp_path)
    paths.monitor.mkdir(parents=True)
    s3 = StubS3()
    for pod, peak, when in (("ob-glo12-s1-r2-aaaaa", 3e9, 100.0), ("ob-glo12-s1-r2-bbbbb", 5e9, 200.0)):
        monkeypatch.setattr(socket, "gethostname", lambda pod=pod: pod)
        job_runner._upload_diagnostics(settings, paths, "oceanbench evaluate shard", peak, [], s3)
        s3.times.update({key: when for key in s3.objects if f"/{pod}/" in key})
    folder = "dev/t/glo12/shards/shard-1/diagnostics/ob-glo12-s1-r2"
    assert edito_job.heartbeat_histories(s3, "bucket", f"{folder}/") == [
        f"{folder}/ob-glo12-s1-r2-aaaaa/heartbeat.txt",
        f"{folder}/ob-glo12-s1-r2-bbbbb/heartbeat.txt",
    ]
    assert edito_job.last_trace(s3, "bucket", "dev/t/glo12/shards/shard-1").endswith("peak memory 5.00 GB")
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-1", "ob-glo12-s1-r2")
    assert len(edito_job.heartbeat_histories(s3, "bucket", f"{folder}/")) == 2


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


def test_a_new_challenger_launches_with_a_warning_in_the_summary(monkeypatch, tmp_path):
    monkeypatch.setattr(planning, "_available_challengers", lambda: ["glonet", "new_model"])
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    launched = run_launch(monkeypatch, StubEdito(), StubS3(), challengers="new_model")
    assert len(launched) == 13
    assert "no measured time per start date for new_model" in (tmp_path / "summary").read_text()


@pytest.mark.parametrize(
    "action, run, prefix",
    [
        ("launch", "", f"{planning.LAUNCH_PREFIX_ROOT}/feature/12-1"),
        ("report", "", f"{planning.LAUNCH_PREFIX_ROOT}/feature/9-1"),
    ],
)
def test_the_output_prefix_of_a_launch_is_new_and_the_other_actions_find_the_latest(
    monkeypatch, capsys, action, run, prefix
):
    s3 = StubS3({f"{planning.LAUNCH_PREFIX_ROOT}/feature/9-1/_planned.json": b"[]"})
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    arguments = launch._parser().parse_args(
        ["output-prefix", "--action", action, "--branch", "feature", "--run-id", "12-1", "--run", run]
    )
    launch.output_prefix(arguments)
    assert capsys.readouterr().out.strip() == prefix


def test_the_evaluate_on_edito_workflow_installs_boto3_at_the_locked_version():
    workflow = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "evaluate-on-edito.yml").read_text()
    installs = [line.strip() for line in workflow.splitlines() if "pip install" in line]
    assert installs and all("--constraint constraints.txt" in line for line in installs)
    assert workflow.count("lock_constraints.py poetry.lock > constraints.txt") == len(installs)


# Run 98: the launch printed "project quota: room for 15 of 17 jobs" and the CPU quota then held langya s2 for
# 10.5 minutes. The line names the CPU or memory quota when it is what limits the room, from the usage it read.
@pytest.mark.parametrize(
    "usage, held",
    [
        ({"requests.cpu": "14400m", "requests.memory": "40Gi", "count/pods": "3"}, " (CPU quota: 14.4 of 128 CPUs"),
        ({"requests.cpu": "1", "requests.memory": "70Gi", "count/pods": "3"}, " (memory quota: 70 of 512 GiB"),
        ({"requests.cpu": "1", "requests.memory": "1Gi", "count/pods": "85"}, ""),
    ],
)
def test_the_quota_line_names_the_cpu_or_memory_quota_that_limits_the_room(monkeypatch, capsys, usage, held):
    monkeypatch.setattr(edito_client, "_SAID", {})
    quota = {"spec": {"requests.cpu": "128", "requests.memory": "512Gi", "count/pods": "100"}, "usage": usage}
    edito = edito_client.Edito.__new__(edito_client.Edito)
    edito.retry_gets = True
    edito.call = lambda method, path, body=None: (200, quota)
    assert job_launch.room_now(edito, StubS3(), "dev/benchmark/test", 103, 0) == 15
    line = capsys.readouterr().out.strip()
    assert line.startswith(f"project quota: room for 15 of 17 jobs{held}")
    assert line.endswith("0 of this run live, 0 other run(s) waiting: launching 15 of 103")
    if held:
        assert line.count(" requested), ") == 1
