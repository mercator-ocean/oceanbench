# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of the run state, the watch and the resume action."""

import argparse
import calendar
import json
import sys
import time
from pathlib import Path

import pytest

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_job  # noqa: E402
import edito_client  # noqa: E402
import planning  # noqa: E402
import run_state  # noqa: E402
import job_launch  # noqa: E402
import report  # noqa: E402
import watch  # noqa: E402
import launch  # noqa: E402
import publish  # noqa: E402
from edito_fakes import (  # noqa: E402
    action_arguments,
    EventsEdito,
    LeaseS3,
    PodlessEdito,
    PutEdito,
    StubEdito,
    StoreError,
    StubS3,
    UnreadEdito,
    cancel,
    cleanup_bucket,
    done_shard_1,
    event,
    failed_log_tail,
    failed_quick_test,
    launch_arguments,
    merge_inputs_pass_the_job_runner,
    on_github_actions,
    paced_launch,
    patch_edito,
    plan_of,
    quota_event,
    resume_bucket,
    run_launch,
    run_pass,
    run_resume,
    run_watch,
    setup_marker,
    shard_2,
    shard_2_deletions,
)


@pytest.fixture(autouse=True)
def _no_lease_settle(monkeypatch):
    monkeypatch.setattr(watch, "LEASE_SETTLE_SECONDS", 0)


@pytest.fixture(autouse=True)
def _a_new_watch(monkeypatch):
    monkeypatch.setattr(edito_client, "_SAID", {})
    monkeypatch.setattr(publish, "_PUT_BY_THIS_WATCH", set())


def test_cleanup_deletes_a_service_only_after_its_success_object():
    entry = plan_of(challengers="glo12", shards="2", scope="quick")[0]
    keys = {job["name"]: run_state._success_key(entry["prefix"], job) for job in entry["jobs"]}
    assert [key.rsplit("/", 1)[1] for key in keys.values()] == ["_SHARD_DONE", "_SHARD_DONE"]


def test_a_cancelled_run_deletes_only_its_own_services_and_leaves_the_waiting_board(monkeypatch):
    entry, s3 = cleanup_bucket()
    names = [job["name"] for job in entry["jobs"]]
    board = run_state._board_key("dev/benchmark/test")
    s3.objects[board] = b"{}"
    # Another run on the same output prefix (run 8) is cancelled: the services of run 7 stay, and its board entry.
    edito = StubEdito(services=names)
    cancel(monkeypatch, s3, edito, "8")
    assert edito.deleted == [] and board in s3.objects
    with pytest.raises(SystemExit):
        cancel(monkeypatch, s3, edito, "")
    cancel(monkeypatch, s3, edito, "7")
    assert edito.deleted == names and board not in s3.objects


def test_a_racing_launch_loses_the_conditional_claim():
    s3 = StubS3()
    assert run_state.claim_prefix(s3, "dev/x/glonet", "1")
    s3.objects.clear()
    s3.objects["dev/x/glonet/_LAUNCH_CLAIM"] = b"run 2\n"
    assert not run_state.claim_prefix(s3, "dev/x/glonet", "1")


def test_relaunched_and_dead_names_are_in_the_manifest():
    entry = plan_of(challengers="glonet", scope="quick")[0]
    entry["jobs"][0]["dead_names"] = ["ob-glonet-7-all"]
    entry["jobs"][0]["name"] = "ob-glonet-7-all-r1"
    s3 = StubS3()
    run_state.write_manifest(s3, entry)
    (job,) = run_state._read_manifest(s3, "dev/benchmark/test/glonet/_services.json")["jobs"]
    assert (job["dead_names"], job["name"]) == (["ob-glonet-7-all"], "ob-glonet-7-all-r1")


def test_resume_relaunches_a_dead_shard_with_its_inputs_and_a_new_name(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    original = dict(entry["jobs"][1])
    ((job, branch),) = run_resume(monkeypatch, s3, services=[original["name"]], states={original["name"]: "failed"})
    assert job["name"] == original["name"] + "-r1" and branch == "feature"
    assert job["inputs"] == {**original["inputs"], "OVERWRITE": "true"}
    _, resumed = run_state._read_manifest(s3, manifest_key)["jobs"]
    assert resumed["name"] == job["name"] and resumed["dead_names"] == [original["name"]]


def test_resume_never_relaunches_a_pending_or_running_pod(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    name, prefix = entry["jobs"][1]["name"], entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    # Queued for hours with no heartbeat, or running with a heartbeat stopped 2 h ago: both may still write.
    assert run_resume(monkeypatch, s3, services=[name], states={name: "pending"}) == []
    assert run_resume(monkeypatch, s3, services=[name]) == []
    s3.objects[f"{prefix}/_SHARD_FAILED"] = b"{}"
    assert run_resume(monkeypatch, s3, services=[name]) == []


def test_resume_relaunches_a_dead_shard_while_its_siblings_run(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    shard_1, shard_2 = entry["jobs"]
    s3.objects.pop(f"{shard_1['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE")
    ((job, _),) = run_resume(monkeypatch, s3, services=[shard_1["name"]])
    assert job["name"] == shard_2["name"] + "-r1"


def test_resume_relaunches_a_failed_shard(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    name, prefix = entry["jobs"][1]["name"], entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    s3.objects[f"{prefix}/_SHARD_FAILED"] = b"{}"
    ((job, _),) = run_resume(monkeypatch, s3, services=[name], states={name: "succeeded"})
    assert job["name"] == name + "-r1"


@pytest.mark.parametrize("failed", [False, True])
def test_resume_relaunches_a_stalled_or_failed_merge(monkeypatch, failed):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    if failed:
        # Where job_runner._merge_if_last writes it: next to the merge claim, in the challenger prefix.
        s3.objects[f"{entry['prefix']}/_MERGE_FAILED"] = b"{}"
    ((job, _),) = run_resume(monkeypatch, s3)
    assert job["inputs"]["MODE"] == "merge" and job["inputs"]["OVERWRITE"] == "true"
    assert job["success_key"] == f"{entry['prefix']}/merged/glo12.global.scores.json"
    assert f"{entry['prefix']}/_MERGE_FAILED" not in s3.objects
    assert len(run_state._read_manifest(s3, manifest_key)["jobs"]) == 3
    settings = merge_inputs_pass_the_job_runner(job["inputs"])
    assert settings.mode == "merge" and settings.output_prefix == f"{entry['prefix']}/merged"
    assert settings.shard_prefixes == tuple(shard["inputs"]["OUTPUT_PREFIX"] for shard in entry["jobs"])


def test_a_failed_merge_job_is_relaunched_as_any_job(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    run_resume(monkeypatch, s3)
    ((job, _),) = run_resume(monkeypatch, s3, services=[], states={})
    assert job["name"].endswith("-merge-r1") and len(run_state._read_manifest(s3, manifest_key)["jobs"]) == 3


def test_resume_does_not_relaunch_a_merge_while_the_last_shard_runs(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    done = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.objects[done], s3.times[done] = b"{}", now - 60
    assert run_resume(monkeypatch, s3) == []


@pytest.mark.parametrize("beat_age, relaunched", [(5, False), (45, True)])
def test_the_merge_is_judged_by_its_own_heartbeat_not_the_shard_services(monkeypatch, beat_age, relaunched):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    done = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.objects[done], s3.times[done] = b"{}", now - 3 * 3600
    s3.objects[f"{entry['prefix']}/_MERGE_CLAIM"] = b"{}"
    s3.times[f"{entry['prefix']}/_MERGE_CLAIM"] = now - 3 * 3600
    beat = f"{entry['prefix']}/merged-heartbeat/_SHARD_HEARTBEAT"
    s3.objects[beat], s3.times[beat] = b"{}", now - beat_age * 60
    # the shard services read as unread or podless forever: they no longer block the merge
    put = run_resume(monkeypatch, s3, states={job["name"]: "pending" for job in entry["jobs"]})
    assert bool(put) == relaunched


def test_a_merge_claim_without_heartbeat_waits_for_the_job_runtime(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    done = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.objects[done], s3.times[done] = b"{}", now - 3 * 3600
    claim = f"{entry['prefix']}/_MERGE_CLAIM"
    s3.objects[claim], s3.times[claim] = b"{}", now - 3 * 3600
    assert run_resume(monkeypatch, s3) == []
    s3.times[claim] = now - 14 * 3600
    assert len(run_resume(monkeypatch, s3)) == 1


def test_a_setup_failure_marker_is_relaunched_and_counted(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": "setup: failed before job_runner.py"}).encode()
    s3.times[f"{prefix}/_SHARD_FAILED"] = now
    run_pass(monkeypatch, s3, PutEdito())
    job = shard_2(s3, manifest_key)
    assert job["name"].endswith("-r1") and job.get("relaunches") == 1
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": "evaluation error"}).encode()
    s3.times[f"{prefix}/_SHARD_FAILED"] = time.time() + 1
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []


def test_a_timed_out_shard_is_reported_not_relaunched(monkeypatch, capsys):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": "timeout: failed in stage x: TimeoutError"}).encode()
    for cap in (run_state.MAX_RELAUNCHES, None):
        monkeypatch.setattr(edito_client, "_SAID", {})
        edito = PutEdito()
        run_pass(monkeypatch, s3, edito, cap)
        assert edito.put_names == [] and not shard_2(s3, manifest_key)["name"].endswith("-r1")
        assert "timeout: rerun with more shards" in capsys.readouterr().out
    rows, state = run_state.run_state(s3, StubEdito(), "dev/benchmark/test")
    assert state == "ended" and "failed" in rows[0][1]


def test_a_repeated_setup_failure_stops_at_once(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    setup_marker(s3, prefix, "failed in stage pip install: CalledProcessError")
    run_pass(monkeypatch, s3, PutEdito())
    assert shard_2(s3, manifest_key)["name"].endswith("-r1")
    setup_marker(s3, prefix, "failed in stage pip install: CalledProcessError")
    s3.times[f"{prefix}/_SHARD_FAILED"] = time.time() + 1
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    rows, state = run_state.run_state(s3, StubEdito(), "dev/benchmark/test")
    assert state == "ended"


def test_different_setup_failures_use_the_relaunch_budget(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    for attempt in range(run_state.MAX_RELAUNCHES + 1):
        setup_marker(s3, prefix, f"failed in stage clone: error {attempt}")
        s3.times[f"{prefix}/_SHARD_FAILED"] = time.time() + 1
        edito = PutEdito()
        run_pass(monkeypatch, s3, edito)
        assert bool(edito.put_names) == (attempt < run_state.MAX_RELAUNCHES)
    job = shard_2(s3, manifest_key)
    assert job["relaunches"] == len(job["setup_failures"]) == run_state.MAX_RELAUNCHES


@pytest.mark.parametrize(
    "message, relaunched",
    [
        ("setup: failed in stage fetch shards: EndpointConnectionError", True),
        ("timeout: x", False),
        ("out of shard time: failed in stage merge shards: TimeoutError", True),
    ],
)
def test_a_merge_setup_failure_or_out_of_shard_time_is_relaunched_and_a_timeout_reported(
    monkeypatch, message, relaunched
):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    s3.objects[f"{entry['prefix']}/_MERGE_FAILED"] = json.dumps({"message": message}).encode()
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert bool(edito.put_names) == relaunched
    assert (f"{entry['prefix']}/_MERGE_FAILED" not in s3.objects) == relaunched
    if relaunched:
        manifest = run_state._read_manifest(s3, manifest_key)
        assert manifest["jobs"][-1]["inputs"]["MODE"] == "merge"
        assert manifest.get("merge_setup_failures", []) == ([message] if message.startswith("setup") else [])


def test_resume_of_a_merge_job_clears_its_stale_failed_marker(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    run_resume(monkeypatch, s3)
    failed = f"{entry['prefix']}/_MERGE_FAILED"
    s3.objects[failed] = json.dumps({"message": "failed in stage merge: ValueError"}).encode()
    ((job, _),) = run_resume(monkeypatch, s3)
    assert job["inputs"]["MODE"] == "merge" and job["name"].endswith("-r1")
    assert failed not in s3.objects


def test_went_stale_reads_the_heartbeat_time_as_utc(monkeypatch):
    s3 = StubS3()
    job = {"name": "j", "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "dev/x/shard-1"}}
    key = f"{edito_job.heartbeat_prefix('shard', 'dev/x/shard-1')}/diagnostics/j/heartbeat.txt"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60))
    s3.objects[key] = f"{stamp}\tbeat".encode()
    assert not watch._went_stale(s3, job)
    monkeypatch.setattr(
        time,
        "time",
        lambda: calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")) + 3600 * 24,
    )
    assert watch._went_stale(s3, job)


# With one heartbeat history per pod, the latest pod's says whether the job went stale.
def test_went_stale_reads_the_history_of_the_latest_pod():
    s3 = StubS3()
    job = {"name": "j", "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "dev/x/shard-1"}}
    for pod, age, written in (("j-aaaaa", 3600 * 24, 1.0), ("j-bbbbb", 60, 2.0)):
        key = f"dev/x/shard-1/diagnostics/j/{pod}/heartbeat.txt"
        s3.objects[key] = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(time.time() - age))}\tbeat".encode()
        s3.times[key] = written
    assert not watch._went_stale(s3, job)
    s3.times["dev/x/shard-1/diagnostics/j/j-aaaaa/heartbeat.txt"] = 3.0
    assert watch._went_stale(s3, job)


def test_resume_takes_the_next_retry_number(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    run_resume(monkeypatch, s3)
    s3.times[manifest_key] = now - 4 * 3600
    ((job, _),) = run_resume(monkeypatch, s3)
    assert job["name"].endswith("-r2")
    assert len(run_state._read_manifest(s3, manifest_key)["jobs"][1]["dead_names"]) == 2


def test_report_shows_how_many_relaunches_each_job_needed(monkeypatch, tmp_path):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    name = entry["jobs"][1]["name"]
    entry["jobs"][1].update(name=name + "-r3", dead_names=[name, name + "-r1", name + "-r2"])
    run_state.write_manifest(s3, entry)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito(states={name + "-r3": "pending"}))
    report.report(argparse.Namespace(output_prefix="dev/benchmark/test"))
    assert f"`{name}-r3` 3" in summary.read_text() and "still in progress" in summary.read_text()


def test_resume_leaves_a_shard_that_finished_since_the_listing(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    job = entry["jobs"][1]

    class _FinishesWhileRead(StubEdito):
        def service_state(self, name):
            s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
            return "succeeded"

    put = []
    patch_edito(monkeypatch, "Edito", lambda *_: _FinishesWhileRead(services=[job["name"]]))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "put_job", lambda _e, relaunched: put.append(relaunched["name"]))
    watch.resume(action_arguments())
    assert put == []


def test_launch_refuses_a_prefix_that_holds_a_previous_run():
    s3 = StubS3({f"dev/t/glo12/{run_state.SERVICES_FILE_NAME}": b"{}"})
    assert run_state.claim_prefix(s3, "dev/t/glo12", "2") is False


@pytest.mark.parametrize("refusal", [500, 403])
def test_a_refused_relaunch_is_not_counted_and_keeps_its_name(monkeypatch, refusal):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    original = entry["jobs"][1]["name"]
    for _ in range(6):
        run_pass(monkeypatch, s3, PutEdito(puts=[refusal]))
    job = shard_2(s3, manifest_key)
    # One attempt that existed died (the original); every later PUT was refused: no relaunch counted.
    assert job["name"] == original + "-r1" and job["dead_names"] == [original]
    assert job.get("relaunches", 0) == 0 and job["state"] in (run_state.LAUNCH_FAILED, run_state.QUOTA_REFUSED)
    run_pass(monkeypatch, s3, PutEdito())
    job = shard_2(s3, manifest_key)
    assert job["name"] == original + "-r1" and job["dead_names"] == [original] and job.get("relaunches", 0) == 0


def test_a_successful_relaunch_of_an_attempt_that_existed_counts(monkeypatch):
    patch_edito(monkeypatch, "_attempt_started", lambda *_: True)
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    run_pass(monkeypatch, s3, PutEdito())
    run_pass(monkeypatch, s3, PutEdito())
    job = shard_2(s3, manifest_key)
    assert job["name"].endswith("-r2") and job["relaunches"] == 2


def test_free_relaunches_leave_the_budget_whole(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    name = manifest["jobs"][1]["name"]
    patch_edito(monkeypatch, "_attempt_started", lambda *_: True)
    # Four free relaunches (attempts that died before starting) leave the whole budget.
    manifest["jobs"][1].update(name=f"{name}-r4", dead_names=[name, f"{name}-r1", f"{name}-r2", f"{name}-r3"])
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [f"{name}-r5"]
    for _ in range(5):
        run_pass(monkeypatch, s3, PutEdito())
    job = shard_2(s3, manifest_key)
    assert job["relaunches"] == run_state.MAX_RELAUNCHES and job["name"].endswith("-r8")


# EDITO where every attempt of a job dies in its repository clone, with the harmless mount warning that follows.
class StartDeathEdito(PutEdito):

    def events(self, **_):
        return [
            event
            for name in self.names
            for event in (
                {
                    "involvedObject": {"name": name},
                    "reason": "Started",
                    "message": "Started container clone-user-repository",
                },
                {
                    "involvedObject": {"name": name},
                    "reason": "FailedMount",
                    "message": "kube-root-ca.crt not registered",
                },
            )
        ]


def test_the_watch_gives_up_a_job_that_never_starts(monkeypatch, capsys):
    patch_edito(monkeypatch, "_attempt_started", lambda *_: False)
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    edito = StartDeathEdito()
    edito.names = [shard_2(s3, manifest_key)["name"]]
    for _ in range(run_state.MAX_START_DEATHS):
        run_pass(monkeypatch, s3, edito)
        edito.names.append(shard_2(s3, manifest_key)["name"])
    job = shard_2(s3, manifest_key)
    assert job["start_deaths"] == run_state.MAX_START_DEATHS and job.get("relaunches", 0) == 0
    assert len(edito.put_names) == run_state.MAX_START_DEATHS
    run_pass(monkeypatch, s3, edito)
    assert len(edito.put_names) == run_state.MAX_START_DEATHS
    out = capsys.readouterr().out
    assert run_state.MAX_START_DEATHS == 2 and "FailedMount" not in out
    assert (
        "the job never started (3 attempts in a row died before computing),"
        " given up: Started Started container clone-user-repository"
    ) in out
    rows, state = run_state.run_state(s3, edito, "dev/benchmark/test")
    assert state == "ended" and "the job never started" in rows[0][1]


def test_an_attempt_that_computed_resets_the_start_deaths(monkeypatch):
    patch_edito(monkeypatch, "_attempt_started", lambda *_: True)
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][1]["start_deaths"] = run_state.MAX_START_DEATHS
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    job = shard_2(s3, manifest_key)
    assert len(edito.put_names) == 1 and job["start_deaths"] == 0 and job["relaunches"] == 1


def test_the_watch_does_not_relaunch_a_shard_that_failed_in_the_evaluation(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"] = b"{}"
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    rows, state = run_state.run_state(s3, edito, "dev/benchmark/test")
    assert state == "ended" and rows[0][1].startswith("failed: ")


@pytest.mark.parametrize("github", [False, True])
def test_a_pass_prints_a_failed_shard_once_with_its_job_and_exception(monkeypatch, capsys, github):
    error = on_github_actions(monkeypatch, github)
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    job = entry["jobs"][1]
    prefix = job["inputs"]["OUTPUT_PREFIX"]
    message = "failed in stage oceanbench evaluate shard: CalledProcessError"
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": message}).encode()
    s3.objects[f"{prefix}/diagnostics/{job['name']}/log-tail.txt"] = failed_log_tail("RuntimeError: blosc -1")
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    for _ in range(2):
        run_pass(monkeypatch, s3, PutEdito())
    errors = [line for line in capsys.readouterr().out.splitlines() if line.startswith(error)]
    assert errors == [
        f"{error}{job['name']}: glo12 shard-2 failed in step oceanbench evaluate shard: RuntimeError: blosc -1"
    ]


@pytest.mark.parametrize("github", [False, True])
def test_the_watch_reports_a_quick_test_that_failed_while_computing_once_and_does_not_relaunch_it(
    monkeypatch, capsys, github
):
    error = on_github_actions(monkeypatch, github)
    job, s3 = failed_quick_test(time.time(), failed_log_tail("ValueError: shapes differ"))
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    edito = PutEdito()
    for _ in range(2):
        run_pass(monkeypatch, s3, edito)
    out = capsys.readouterr().out
    assert (
        edito.put_names == [] and f"{job['name']}: failed inside the evaluation (failed marker), not relaunched" in out
    )
    errors = [line for line in out.splitlines() if line.startswith(error)]
    assert errors == [
        f"{error}{job['name']}: glonet evaluate job failed in step oceanbench evaluate: ValueError: shapes differ"
    ]
    rows, state = run_state.run_state(s3, edito, "dev/benchmark/test")
    assert state == "ended" and rows[0][1] == f"failed: {job['name']}"


# The bucket of run 99 (a quick test of glonet_1_degree) on the pass that ended it: its first job died before its
# process started and was relaunched as -r1, which failed while computing and wrote its failed marker; the job names,
# marker message and the end of the log tail are those of that run.
def _run_99_bucket(now):
    entry = plan_of(challengers="glonet_1_degree", shards="1", scope="quick")[0]
    entry["launched_at"] = now - 600
    s3 = StubS3()
    run_state.write_manifest(s3, entry)
    manifest_key = f"{entry['prefix']}/_services.json"
    manifest = run_state._read_manifest(s3, manifest_key)
    (job,) = manifest["jobs"]
    first = job["name"]
    job.update(name=f"{first}-r1", dead_names=[first], launched_at=now - 150, relaunches=0, start_deaths=1)
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    heartbeat = f"{job['inputs']['OUTPUT_PREFIX']}-heartbeat"
    tail = (
        '[02:14:38]     raise ValueError("deliberate test failure")\n'
        "[02:14:38] ValueError: deliberate test failure\n"
        "[02:14:40] FAIL: /tmp/oceanbench-job/challenger/glonet_1_degree.py: ValueError: deliberate test failure\n"
        "[02:14:40] 0 succeeded, 1 failed\n"
        "[2026-12-08T02:14:40Z] failed: CalledProcessError: Command '['oceanbench', 'evaluate']' returned non-zero"
        " exit status 1.\n"
    )
    written = {
        f"{heartbeat}/_SHARD_HEARTBEAT": b"{}",
        f"{heartbeat}/_SHARD_FAILED": json.dumps(
            {"status": "_SHARD_FAILED", "message": "failed in stage oceanbench evaluate: CalledProcessError"}
        ).encode(),
        f"{heartbeat}/diagnostics/{first}/events.txt": b"FailedScheduling\n",
        f"{heartbeat}/diagnostics/{job['name']}/log-tail.txt": (
            "[02:14:38] Traceback (most recent call last):\n" + tail
        ).encode(),
    }
    s3.objects.update(written)
    s3.times.update({key: now - 60 for key in written})
    return job, s3


@pytest.mark.parametrize("github", [False, True])
def test_a_quick_test_found_failed_on_the_pass_that_ends_the_run_gets_its_error_line(
    monkeypatch, capsys, tmp_path, github
):
    error = on_github_actions(monkeypatch, github)
    job, s3 = _run_99_bucket(time.time())
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    run_watch(monkeypatch, s3, tmp_path, iter([]))
    errors = [line for line in capsys.readouterr().out.splitlines() if line.startswith(error)]
    assert errors == [
        f"{error}{job['name']}: glonet_1_degree evaluate job failed in step oceanbench evaluate:"
        " ValueError: deliberate test failure"
    ]


@pytest.mark.parametrize("github", [False, True])
def test_failed_shards_found_on_the_pass_that_ends_the_run_get_one_error_line_each(
    monkeypatch, capsys, tmp_path, github
):
    error = on_github_actions(monkeypatch, github)
    entry, s3, _ = resume_bucket(time.time())
    for job in entry["jobs"]:
        prefix = job["inputs"]["OUTPUT_PREFIX"]
        s3.objects.pop(f"{prefix}/_SHARD_DONE", None)
        message = "failed in stage oceanbench evaluate shard: CalledProcessError"
        s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": message}).encode()
        s3.objects[f"{prefix}/diagnostics/{job['name']}/log-tail.txt"] = failed_log_tail(
            "ValueError: deliberate test failure"
        )
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    run_watch(monkeypatch, s3, tmp_path, iter([]))
    errors = [line for line in capsys.readouterr().out.splitlines() if line.startswith(error)]
    assert errors == [
        f"{error}{job['name']}: glo12 shard-{index} failed in step oceanbench evaluate shard:"
        " ValueError: deliberate test failure"
        for index, job in enumerate(entry["jobs"], start=1)
    ]


# A failure the passes already printed is not printed again when the run ends.
def test_a_failure_printed_by_a_pass_is_not_printed_again_when_the_run_ends(monkeypatch, capsys, tmp_path):
    error = on_github_actions(monkeypatch, True)
    _job, s3 = _run_99_bucket(time.time())
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    report.report_failures(s3, run_state.list_keys(s3, "dev/benchmark/test"))
    run_watch(monkeypatch, s3, tmp_path, iter([]))
    assert sum(line.startswith(error) for line in capsys.readouterr().out.splitlines()) == 1


def test_a_watch_that_ends_red_prints_its_ending_once_and_names_each_challenger(monkeypatch, capsys, tmp_path):
    _job, s3 = _run_99_bucket(time.time())
    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([]))
    captured = capsys.readouterr()
    ending = report.WATCH_ENDINGS["ended"]
    assert error.code == 1 and (captured.out + captured.err).count(ending) == 1 and summary.count(ending) == 1
    assert "watch: " not in captured.out
    assert "| `glonet_1_degree` | failed: " in summary and "| `dev/benchmark" not in summary


@pytest.mark.parametrize("github", [False, True])
def test_a_timed_out_quick_test_is_not_told_to_use_more_shards(monkeypatch, capsys, github):
    warning = "::warning::" if on_github_actions(monkeypatch, github) == "::error::" else "warning: "
    job, s3 = failed_quick_test(time.time(), failed_log_tail("TimeoutError"), message="timeout: failed in stage x")
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    out = capsys.readouterr().out
    advice = "rerun with a larger max_runtime_hours, or split it with the shards input"
    assert f"{warning}{job['name']}: timeout: {advice} (stopped at MAX_RUNTIME_HOURS), not relaunched" in out
    assert "more shards" not in out and edito.put_names == []


@pytest.mark.parametrize("github", [False, True])
def test_a_warning_found_again_on_each_pass_is_printed_once_and_again_when_it_changes(monkeypatch, capsys, github):
    warning = "::warning::" if on_github_actions(monkeypatch, github) == "::error::" else "warning: "
    job, s3 = failed_quick_test(time.time(), failed_log_tail("ValueError: x"), message="timeout: failed in stage x")
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    edito = PutEdito()
    for _ in range(3):
        run_pass(monkeypatch, s3, edito)
    timeout = f"{warning}{job['name']}: timeout: "
    assert [line.startswith(timeout) for line in capsys.readouterr().out.splitlines()].count(True) == 1
    marker = f"{job['inputs']['OUTPUT_PREFIX']}-heartbeat/_SHARD_FAILED"
    s3.objects[marker] = json.dumps({"message": "failed in stage oceanbench evaluate: ValueError"}).encode()
    for _ in range(2):
        run_pass(monkeypatch, s3, edito)
    changed = f"{warning}{job['name']}: failed inside the evaluation (failed marker), not relaunched"
    assert capsys.readouterr().out.splitlines().count(changed) == 1


def test_the_lease_warning_is_printed_once_while_another_watcher_holds_it(monkeypatch, capsys):
    on_github_actions(monkeypatch, False)
    for _ in range(3):
        watch.say_once("dev/benchmark/test", "lease", "another watcher holds the lease of dev/benchmark/test/")
    watch.forget_said("dev/benchmark/test", "lease")
    watch.say_once("dev/benchmark/test", "lease", "another watcher holds the lease of dev/benchmark/test/")
    assert capsys.readouterr().out.count("warning: another watcher") == 2


def test_the_watch_relaunches_a_quick_test_whose_pod_was_lost(monkeypatch):
    job, s3 = failed_quick_test(time.time(), b"[12:17:43] computing sea_surface_height\n", message="")
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [f"{job['name']}-r1"]


def test_resume_relaunches_a_failed_quick_test_and_deletes_its_stale_failed_marker(monkeypatch):
    job, s3 = failed_quick_test(time.time(), failed_log_tail("ValueError: shapes differ"))
    marker = f"{job['inputs']['OUTPUT_PREFIX']}-heartbeat/_SHARD_FAILED"
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito, cap=None)
    assert edito.put_names == [f"{job['name']}-r1"] and marker not in s3.objects


def test_a_relaunched_shard_is_not_judged_by_the_failed_marker_of_an_earlier_attempt(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    marker = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[marker] = b"{}"
    s3.times[marker] = now - 3600
    manifest = run_state._read_manifest(s3, manifest_key)
    first = manifest["jobs"][1]["name"]
    manifest["jobs"][1].update(name=first + "-r1", dead_names=[first], launched_at=now - 15 * 60)
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    name = first + "-r1"
    gave_up = [event(f"{name}-ab1cd", "Scheduled"), event(name, "BackoffLimitExceeded", kind="Job")]
    edito = PodlessEdito(minutes=11, events=gave_up)
    assert run_state.run_state(s3, edito, "dev/benchmark/test")[1] == "open"
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [first + "-r2"]
    job = shard_2(s3, manifest_key)
    assert job["start_deaths"] == 1 and job.get("relaunches", 0) == 0
    # A marker written by the current attempt still stops it.
    s3.times[marker] = job["launched_at"] + 60
    edito = PodlessEdito(minutes=11, events=[event(first + "-r2", "BackoffLimitExceeded", kind="Job")])
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []


def test_the_watch_does_not_relaunch_a_failed_merge(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    s3.objects[f"{entry['prefix']}/{edito_job.MERGE_FAILED}"] = b"{}"
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    assert run_state.run_state(s3, edito, "dev/benchmark/test")[1] == "ended"


def test_the_manifest_keeps_a_relaunch_when_a_later_put_raises(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects.pop(f"{entry['jobs'][0]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE")
    first, second = entry["jobs"][0]["name"], entry["jobs"][1]["name"]
    run_pass(monkeypatch, s3, PutEdito(puts=[200, OSError("connection reset")]))
    jobs = run_state._read_manifest(s3, manifest_key)["jobs"]
    assert jobs[0]["name"] == first + "-r1" and jobs[0]["dead_names"] == [first]
    # The PUT that raised may have created the service: its new name is kept, as an attempt that exists.
    assert jobs[1]["name"] == second + "-r1" and jobs[1]["state"] == run_state.UNKNOWN


def test_given_up_only_once_the_last_attempt_is_not_live(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][1].update(name="ob-x-r8", relaunches=4)
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    assert run_state.run_state(s3, StubEdito(states={"ob-x-r8": "running"}), "dev/benchmark/test")[1] == "open"
    rows, state = run_state.run_state(s3, StubEdito(states={"ob-x-r8": "failed"}), "dev/benchmark/test")
    assert state == "ended" and rows[0][1] == "given up: ob-x-r8 (after 4 relaunches)"


def test_attempts_that_die_before_starting_are_relaunched_without_using_the_budget(monkeypatch, capsys):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    # The heartbeat (2 h old) follows only the first launch: the later attempts never started and cost nothing,
    # up to MAX_START_DEATHS of them in a row.
    for _ in range(run_state.MAX_START_DEATHS):
        run_pass(monkeypatch, s3, PutEdito())
        job = shard_2(s3, manifest_key)
        job_launched = job.get("launched_at")
        if job_launched:
            manifest = run_state._read_manifest(s3, manifest_key)
            manifest["jobs"][1]["launched_at"] = now - 3600
            s3.objects[manifest_key] = json.dumps(manifest).encode()
    job = shard_2(s3, manifest_key)
    assert job["relaunches"] == 1 and job["name"].endswith(f"-r{run_state.MAX_START_DEATHS}")
    assert job["start_deaths"] == run_state.MAX_START_DEATHS - 1 and "given up" not in capsys.readouterr().out
    rows, state = run_state.run_state(s3, StubEdito(), "dev/benchmark/test")
    assert state == "open"


@pytest.mark.parametrize("delete_status", [200, 404])
def test_an_unreadable_dead_shard_is_deleted_and_relaunched(monkeypatch, delete_status):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    name = entry["jobs"][1]["name"]
    edito = UnreadEdito(delete_status=delete_status)
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [f"{name}-r1"] and shard_2_deletions(edito, entry) == [edito.deleted[-1]]
    assert name in edito.deleted[-1]


@pytest.mark.parametrize("history_age, relaunched", [(None, False), (10, False), (120, True)])
@pytest.mark.parametrize("delete_status", [500, RuntimeError("HTTP 500")])
def test_an_undeleted_unreadable_shard_needs_a_stale_history(monkeypatch, delete_status, history_age, relaunched):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    job = entry["jobs"][1]
    if history_age is not None:
        line = edito_job.heartbeat_line(now - history_age * 60, job["name"], "compute", "s", 1)
        s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{job['name']}/heartbeat.txt"] = line.encode()
    edito = UnreadEdito(delete_status=delete_status)
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == ([f"{job['name']}-r1"] if relaunched else [])


def test_a_dead_podless_shard_is_deleted_before_its_relaunch(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    edito = PodlessEdito(minutes=run_state.NO_POD_DEAD_MINUTES + 30)
    run_pass(monkeypatch, s3, edito)
    assert shard_2_deletions(edito, entry) == [entry["jobs"][1]["name"]] and edito.put_names == [
        entry["jobs"][1]["name"] + "-r1"
    ]


@pytest.mark.parametrize("case", ["young", "recent output", "fresh heartbeat"])
def test_an_unreadable_shard_that_may_live_is_left_alone(monkeypatch, case):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    if case == "young":
        manifest = run_state._read_manifest(s3, manifest_key)
        manifest["jobs"][1]["launched_at"] = now - 20 * 60
        s3.objects[manifest_key] = json.dumps(manifest).encode()
    elif case == "recent output":
        s3.objects[f"{prefix}/part.zarr/0"] = b"x"
        s3.times[f"{prefix}/part.zarr/0"] = now - 5 * 60
    else:
        s3.times[f"{prefix}/_SHARD_HEARTBEAT"] = now - 5 * 60
    edito = UnreadEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [] and shard_2_deletions(edito, entry) == []
    assert run_state.run_state(s3, edito, "dev/benchmark/test")[1] == "open"


def test_the_deadline_is_separate_from_the_job_time_limit():
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    first = now - 4 * 3600
    assert watch._run_deadline(s3, "dev/benchmark/test") == first + 49 * 3600
    assert watch._run_deadline(s3, "dev/benchmark/test", "1") == first + 2 * 3600
    assert watch._run_deadline(s3, "dev/benchmark/test", "60") == first + 61 * 3600
    assert "larger deadline_hours" in report.WATCH_ENDINGS["deadline"]


def test_the_merge_is_not_relaunched_once_it_has_merged_since_the_listing(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    merged = f"{entry['prefix']}/merged/glo12.global.scores.json"
    patch_edito(monkeypatch, "key_exists", lambda _c, _b, key: key == merged)
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito, cap=None)
    assert edito.put_names == []


def test_one_watcher_at_a_time_on_a_prefix(monkeypatch):
    s3 = StubS3()
    assert watch._take_lease(s3, "dev/p", "github-1", 600)
    assert not watch._take_lease(s3, "dev/p", "github-2", 600)
    assert watch._take_lease(s3, "dev/p", "github-1", 600)
    monkeypatch.setattr(time, "time", lambda: 10**12)
    assert watch._take_lease(s3, "dev/p", "github-2", 600)
    watch._release_lease(s3, "dev/p", "github-1")
    assert "dev/p/_WATCH_LEASE" in s3.objects
    watch._release_lease(s3, "dev/p", "github-2")
    assert "dev/p/_WATCH_LEASE" not in s3.objects


def test_releasing_a_lease_already_gone_prints_nothing(capsys):
    class _EmptyS3(StubS3):
        def get_object(self, Bucket, Key):
            raise StoreError("NoSuchKey")

    watch._release_lease(_EmptyS3(), "dev/p", "github-1")
    assert capsys.readouterr().out == ""


def test_resume_refuses_a_prefix_held_by_a_watch(monkeypatch):
    now = time.time()
    _entry, s3, _ = resume_bucket(now)
    watch._take_lease(s3, "dev/benchmark/test", "github-other", 600)
    monkeypatch.setenv("GITHUB_RUN_ID", "mine")
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    with pytest.raises(SystemExit, match="Another watch"):
        watch.resume(action_arguments(max_start_minutes="45"))


def test_watch_survives_errors_and_ends_green_once_every_challenger_has_merged(monkeypatch, tmp_path):
    now = time.time()
    entry, s3, _ = resume_bucket(now, scope="year")
    merged = f"{entry['prefix']}/merged/glo12.global.scores.json"
    sites = []

    def broken():
        raise RuntimeError("EDITO 503")

    def merges():
        s3.objects[merged] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
        return []

    def exits():
        raise OSError("S3 down")

    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([broken, exits, merges]), sites=sites)
    assert error is None and "Every challenger has merged" in summary
    assert f"s3://{planning.BUCKET}/{entry['prefix']}/merged/" in summary and "| merged |" in summary
    reports = "dev/benchmark/feature/evaluation-reports"
    assert sites == [("feature", reports)] and f"{reports}/0.7.0/glo12.global.scores.json" in s3.objects
    assert json.loads(s3.objects[f"{reports}/index.json"])["versions"] == {"0.7.0": {"challengers": ["glo12"]}}
    assert "no `cleanup` is needed" in summary
    assert summary.rstrip().endswith("https://oceanbench-feature.lab.dive.edito.eu")
    assert "dev/benchmark/test/_WATCH_LEASE" not in s3.objects


def test_the_watch_lease_outlasts_a_pass_and_the_website_deploy(monkeypatch, tmp_path):
    entry, s3, _ = resume_bucket(time.time(), scope="year")
    lease_seconds = []
    take_lease = watch._take_lease

    def recorded(client, base, owner, seconds):
        lease_seconds.append(seconds)
        return take_lease(client, base, owner, seconds)

    monkeypatch.setattr(watch, "_take_lease", recorded)

    def merges():
        s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b'{"oceanbench_version": "0.7.0"}'
        return []

    run_watch(monkeypatch, s3, tmp_path, iter([merges]))
    assert lease_seconds and min(lease_seconds) > 60 * watch.PASS_MINUTES + watch.DEPLOY_TIMEOUT_SECONDS


def test_watch_stops_on_an_error_that_is_not_transient(monkeypatch, tmp_path):
    now = time.time()
    _entry, s3, _ = resume_bucket(now)

    def bug():
        raise KeyError("name_parts")

    with pytest.raises(KeyError):
        run_watch(monkeypatch, s3, tmp_path, iter([bug]))


def test_watch_deletes_every_service_left_once_the_run_merged_even_a_live_pod(monkeypatch, tmp_path):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b"{}"
    first, second = (job["name"] for job in entry["jobs"])
    edito = StubEdito(services=[first, second, "ob-someone-else"], states={first: "succeeded", second: "running"})
    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([]), edito=edito)
    assert error is None and edito.deleted == [first, second]
    assert [job["service_deleted"] for job in run_state._read_manifest(s3, manifest_key)["jobs"]] == [first, second]
    assert "Every service of this run is deleted" in summary


def test_the_end_of_the_watch_leaves_a_run_alone_while_another_watcher_holds_its_lease(monkeypatch, tmp_path):
    entry, s3, _ = resume_bucket(time.time(), scope="year")
    s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b'{"oceanbench_version": "0.7.0"}'
    watch._take_lease(s3, "dev/benchmark/test", "github-other", 3600)
    first, second = (job["name"] for job in entry["jobs"])
    edito = StubEdito(services=[first, second], states={first: "succeeded", second: "running"})
    sites = []
    error, _summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([]), edito=edito, sites=sites)
    assert error is None and edito.deleted == [] and sites == []
    assert json.loads(s3.objects["dev/benchmark/test/_WATCH_LEASE"])["owner"] == "github-other"
    assert "dev/benchmark/test/_WATCH_ENDED" not in s3.objects


def test_watch_ends_red_on_an_empty_prefix(monkeypatch, tmp_path):
    error, summary, _ = run_watch(monkeypatch, StubS3(), tmp_path, iter([]))
    assert error is not None and "No run under this output prefix" in summary


def test_watch_ends_red_when_a_challenger_is_given_up(monkeypatch, tmp_path):
    now = time.time()
    _entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][1]["relaunches"] = 4
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([]))
    assert error is not None and "given up" in summary


def test_watch_ends_red_past_the_deadline(monkeypatch, tmp_path):
    now = time.time()
    _entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["launched_at"] = now - 50 * 3600
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([]))
    assert error is not None and "past its deadline" in summary


def test_a_run_that_ended_red_shows_one_red_part(monkeypatch, tmp_path):
    now = time.time()
    _entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["launched_at"] = now - 50 * 3600
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    monkeypatch.setenv("GITHUB_RUN_ID", "41")
    (tmp_path / "1").mkdir(), (tmp_path / "2").mkdir(), (tmp_path / "3").mkdir()
    first, _summary, _ = run_watch(monkeypatch, s3, tmp_path / "1", iter([]), part="1", parts="3")
    second, summary, _ = run_watch(monkeypatch, s3, tmp_path / "2", iter([]), part="2", parts="3")
    assert first.code and second.code == 0
    assert "Part 1 of this watch ended the run: the run is past its deadline. Its summary has the table." in summary
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    other, summary, _ = run_watch(monkeypatch, s3, tmp_path / "3", iter([]), part="2", parts="3")
    assert other.code and "past its deadline" in summary


@pytest.mark.parametrize("part, red", [("1", False), ("3", True)])
def test_watch_hands_over_or_ends_red_at_its_time_with_a_margin(monkeypatch, tmp_path, part, red):
    now = time.time()
    _entry, s3, _ = resume_bucket(now)
    starts = []
    clock_reader = []

    def one_pass():
        starts.append(clock_reader[0]())
        return []

    monkeypatch.setattr(time, "monotonic", lambda: 0.0)
    clock_reader.append(lambda: time.monotonic())
    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([one_pass] * 100), part=part, parts="3")
    assert (error is not None) == red and "running, 1 of 2 jobs done" in summary
    # Every pass starts with a whole pass left before the 320 min.
    assert starts and max(starts) <= 60 * (320 - watch.PASS_MINUTES)


@pytest.mark.parametrize("cap", [run_state.MAX_RELAUNCHES, None])
def test_a_job_with_no_pod_long_after_its_start_is_dead(monkeypatch, cap):
    entry, s3, manifest_key = resume_bucket(time.time())
    edito = PodlessEdito(minutes=run_state.NO_POD_DEAD_MINUTES + 30)
    run_pass(monkeypatch, s3, edito, cap=cap)
    assert edito.put_names == [entry["jobs"][1]["name"] + "-r1"]


@pytest.mark.parametrize(
    "minutes, events, fresh_heartbeat",
    [
        (run_state.NO_POD_DEAD_MINUTES - 5, (), False),  # too young
        (None, (), False),  # it has a pod
        (run_state.NO_POD_DEAD_MINUTES + 30, "quota", False),  # queued for the quota
        (run_state.NO_POD_DEAD_MINUTES + 30, None, False),  # events unread: cannot tell from a queued job
        (run_state.NO_POD_DEAD_MINUTES + 30, (), True),  # an attempt still beats
    ],
)
def test_a_podless_job_that_may_still_start_is_left_alone(monkeypatch, minutes, events, fresh_heartbeat):
    entry, s3, _ = resume_bucket(time.time())
    name = entry["jobs"][1]["name"]
    if events == "quota":
        events = [quota_event(name)]
    if fresh_heartbeat:
        s3.times[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"] = time.time() - 60
    edito = PodlessEdito(minutes=minutes, events=events, states={name: "pending"})
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []


def test_a_job_that_gave_up_while_queued_for_the_quota_is_relaunched_without_using_its_budget(monkeypatch):
    entry, s3, manifest_key = resume_bucket(time.time())
    name = entry["jobs"][1]["name"]
    gave_up = event(name, "DeadlineExceeded", kind="Job")
    assert edito_client.job_state([quota_event(name), gave_up], name) == edito_client.QUOTA_EXPIRED
    assert edito_client.job_state([quota_event(name), event(f"{name}-ab1cd", "Scheduled"), gave_up], name) == "failed"
    manifest = json.loads(s3.objects[manifest_key])
    manifest["jobs"][1]["relaunches"] = run_state.MAX_RELAUNCHES
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    s3.times[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"] = time.time() - 5 * 3600
    edito = PodlessEdito(minutes=run_state.NO_POD_DEAD_MINUTES + 75, events=[quota_event(name), gave_up])
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [name + "-r1"]
    assert shard_2(s3, manifest_key)["relaunches"] == run_state.MAX_RELAUNCHES


def test_watch_takes_over_a_run_launched_before_the_lease_and_the_watch_budget(monkeypatch):
    entry, s3, manifest_key = resume_bucket(time.time())
    old = json.loads(s3.objects[manifest_key])
    for job in old["jobs"]:
        for field in ("relaunches", "dead_names", "state"):
            job.pop(field, None)
    s3.objects[manifest_key] = json.dumps(old).encode()
    assert watch._take_lease(s3, "dev/benchmark/test", "github-1", 60)
    edito = PodlessEdito(minutes=run_state.NO_POD_DEAD_MINUTES + 30)
    run_pass(monkeypatch, s3, edito)
    job = shard_2(s3, manifest_key)
    assert job["name"] == entry["jobs"][1]["name"] + "-r1" and job["relaunches"] == 1


@pytest.mark.parametrize("mode", ["merge", "evaluate"])
def test_a_podless_merge_or_evaluate_job_is_dead_only_without_a_fresh_heartbeat(mode):
    edito = PodlessEdito(minutes=run_state.NO_POD_DEAD_MINUTES + 300)
    job = {"name": "j", "inputs": {"MODE": mode, "OUTPUT_PREFIX": "c/merged"}}
    s3 = StubS3()
    assert run_state.dead_without_pod(edito, s3, job, lambda: []).startswith("no pod")
    s3.objects["c/merged-heartbeat/_SHARD_HEARTBEAT"] = b"{}"
    s3.times["c/merged-heartbeat/_SHARD_HEARTBEAT"] = time.time() - 60
    assert run_state.dead_without_pod(edito, s3, job, lambda: []) == ""


def test_a_job_that_gave_up_says_whether_its_pod_ran_and_why_it_ended():
    job = {"name": "j", "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "c/s6"}, "launched_at": time.time() - 3600}
    manifest = {"launched_at": time.time() - 7200, "jobs": [job]}
    edito, gave_up = PodlessEdito(minutes=81), event("j", "BackoffLimitExceeded", kind="Job")
    lost_node = [event("j-ab1cd", "Scheduled"), event("j-ab1cd", "NodeNotReady"), event("j-ab1cd", "NodeNotReady")]
    lost_node = [event("j-ab1cd", "Started", "Started container execute-process"), *lost_node]
    assert run_state.dead_without_pod(edito, StubS3(), job, lambda: [*lost_node, gave_up], manifest=manifest) == (
        "its process started, then its pod ended without success (NodeNotReady), job gave up;"
        " no pod left 81 min after its launch"
    )
    never = "no pod left 81 min after its launch, job gave up; no event read shows a pod of it starting"
    assert run_state.dead_without_pod(edito, StubS3(), job, lambda: [gave_up], manifest=manifest) == never
    # Its start events are gone, but the attempt wrote its heartbeat: its pod ran.
    s3 = StubS3({"c/s6/_SHARD_HEARTBEAT": b"{}"}, {"c/s6/_SHARD_HEARTBEAT": time.time() - 3000})
    assert run_state.dead_without_pod(edito, s3, job, lambda: [gave_up], manifest=manifest).startswith(
        "its process started, then its pod ended without success (no event read says why)"
    )
    # A heartbeat of an earlier attempt says nothing of this one.
    s3.times["c/s6/_SHARD_HEARTBEAT"] = time.time() - 5000
    assert run_state.dead_without_pod(edito, s3, job, lambda: [gave_up], manifest=manifest) == never


# The events of run 99's first job, in their order: it waited for a node, was scheduled and cloned the repository,
# then its Job gave up with no event of its process container starting. The kube-root-ca.crt warning is no cause.
def test_a_job_whose_clone_ran_but_not_its_process_says_its_clone_failed():
    name = "julien-testglonet-1-degree-99-1-all"
    pod = f"{name}-k48qm"
    events = [
        event(pod, "FailedScheduling", "0/94 nodes are available"),
        event(name, "SuccessfulCreate", f"Created pod: {pod}", kind="Job"),
        event(pod, "FailedScheduling", "0/94 nodes are available"),
        event(pod, "TriggeredScaleUp", "pod triggered scale-up"),
        event(pod, "FailedScheduling", "0/97 nodes are available"),
        event(pod, "Scheduled", f"Successfully assigned project-oceanbench/{pod}"),
        event(pod, "Pulled", 'Container image "alpine/git:2.49.0" already present on machine'),
        event(pod, "Created", "Created container clone-user-repository"),
        event(pod, "Started", "Started container clone-user-repository"),
        event(pod, "FailedMount", 'object "project-oceanbench"/"kube-root-ca.crt" not registered'),
        event(name, "BackoffLimitExceeded", "Job has reached the specified backoff limit", kind="Job"),
    ]
    job = {"name": name, "inputs": {"MODE": "evaluate", "OUTPUT_PREFIX": "c/merged"}, "launched_at": time.time() - 660}
    manifest = {"launched_at": time.time() - 660, "jobs": [job]}
    reason = run_state.dead_without_pod(PodlessEdito(minutes=11), StubS3(), job, lambda: events, manifest=manifest)
    assert reason == (
        "its repository clone or another init container failed, its process never started (no event read says why),"
        " job gave up; no pod left 11 min after its launch"
    )


# Run 117: Kubernetes started a new pod of the Job after each pod that died while computing, then the Job gave up. The
# reason counts the pods that computed, and a wait for a node is no reason why a pod ended.
def test_a_job_whose_pods_all_died_while_computing_says_how_many_computed():
    name = "ob-glonet-117-1-s1"
    job = {"name": name, "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "c/s1"}, "launched_at": time.time() - 3600}
    manifest = {"launched_at": time.time() - 7200, "jobs": [job]}
    events = [event(f"{name}-{pod}", "Started", "Started container execute-process") for pod in ("aaaaa", "bbbbb")]
    events += [
        event(f"{name}-bbbbb", "FailedScheduling", "0/94 nodes are available"),
        event(f"{name}-aaaaa", "Evicted"),
    ]
    events.append(event(name, "BackoffLimitExceeded", kind="Job"))
    histories = {f"c/s1/diagnostics/{name}/{name}-{pod}/heartbeat.txt": b"beat\n" for pod in ("aaaaa", "bbbbb")}
    reason = run_state.dead_without_pod(
        PodlessEdito(minutes=60), StubS3(histories), job, lambda: events, manifest=manifest
    )
    assert reason == (
        "its process started in 2 pods, each ended without success (Evicted), job gave up;"
        " no pod left 60 min after its launch"
    )


def test_a_podless_job_whose_job_gave_up_is_dead_at_once_and_relaunched_on_the_next_pass(monkeypatch):
    job = {"name": "j", "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "c/s1"}}
    s3 = StubS3()
    s3.objects["c/s1/_SHARD_HEARTBEAT"] = b"{}"
    s3.times["c/s1/_SHARD_HEARTBEAT"] = time.time() - 60
    edito = PodlessEdito(minutes=5)
    assert run_state.dead_without_pod(edito, s3, job, lambda: []) == ""
    gave_up = [event("j-ab1cd", "Scheduled"), event("j", "BackoffLimitExceeded", kind="Job")]
    assert run_state.dead_without_pod(edito, s3, job, lambda: gave_up) == (
        "its pod was scheduled, but nothing shows its process starting (no event read says why), job gave up;"
        " no pod left 5 min after its launch"
    )
    assert run_state.dead_without_pod(edito, s3, job, lambda: None) == ""
    entry, s3, manifest_key = resume_bucket(time.time())
    name = entry["jobs"][1]["name"]
    edito = PodlessEdito(
        minutes=5, events=[event(f"{name}-ab1cd", "Scheduled"), event(name, "BackoffLimitExceeded", kind="Job")]
    )
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [name + "-r1"]
    edito = PodlessEdito(minutes=5)
    entry, s3, manifest_key = resume_bucket(time.time())
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []


def test_the_watch_and_report_show_the_last_trace_of_a_dead_shard(monkeypatch, tmp_path, capsys):
    import edito_job

    now = time.time()
    entry, s3, _ = resume_bucket(now)
    job = entry["jobs"][1]
    line = edito_job.heartbeat_line(now - 7200, job["name"], "oceanbench evaluate shard", "step 4", 61_000_000_000)
    s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/ob-old/heartbeat.txt"] = b"old"
    s3.times[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/ob-old/heartbeat.txt"] = now - 9000
    s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{job['name']}/heartbeat.txt"] = line.encode()
    s3.times[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{job['name']}/heartbeat.txt"] = now - 7200
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    report.report(argparse.Namespace(output_prefix="dev/benchmark/test"))
    assert "step step 4, peak memory 61.00 GB" in summary.read_text()
    run_pass(monkeypatch, s3, PutEdito())
    assert f"{job['name']}: last trace: attempt {job['name']}" in capsys.readouterr().out


# Run 98 printed the raw marker: "step 1796711284.8 begin rmsd_of_geostrophic_currents_compared_to_glo12_analysis 0 0".
@pytest.mark.parametrize(
    "marker, step",
    [
        (
            "1796711284.8 begin rmsd_of_geostrophic_currents_compared_to_glo12_analysis 0 0",
            "rmsd_of_geostrophic_currents_compared_to_glo12_analysis",
        ),
        (
            "1796711290.1 end rmsd_of_geostrophic_currents_compared_to_glo12_analysis 412 3",
            "rmsd_of_geostrophic_currents_compared_to_glo12_analysis (ended)",
        ),
        ("1796711291.0 mld store 3 hits 1 misses", "mld store 3 hits 1 misses"),
    ],
)
def test_the_last_trace_names_the_step_without_its_raw_marker(marker, step):
    import edito_job

    s3 = StubS3()
    line = edito_job.heartbeat_line(
        1796711289.0, "julien-testxihe-98-1-s8-r1", "oceanbench evaluate shard", marker, 12_700_000_000
    )
    s3.objects["dev/x/shards/shard-8/diagnostics/julien-testxihe-98-1-s8-r1/heartbeat.txt"] = line.encode()
    trace = edito_job.last_trace(s3, "bucket", "dev/x/shards/shard-8")
    assert trace.endswith(f", stage oceanbench evaluate shard, step {step}, peak memory 12.70 GB")


def test_a_last_trace_that_may_hold_a_secret_is_hidden():
    s3 = StubS3()
    line = edito_job.heartbeat_line(1796711289.0, "job-s1", "oceanbench evaluate shard", "TOKEN=abc", 1_000_000_000)
    s3.objects["dev/x/shards/shard-1/diagnostics/job-s1/heartbeat.txt"] = line.encode()
    job = {"name": "job-s1", "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "dev/x/shards/shard-1"}}
    assert run_state.job_trace(s3, job) == edito_client.HIDDEN_LINE


@pytest.mark.parametrize("conditional_put", [True, False])
def test_an_expired_lease_is_taken_without_a_conditional_delete(conditional_put):
    s3 = LeaseS3({"owner": "other", "expires": 0}, conditional_put)
    assert watch._take_lease(s3, "b", "me", 60) and s3.lease["owner"] == "me"
    assert not watch._take_lease(s3, "b", "other", 60)


def test_a_lease_written_by_another_watcher_at_the_same_time_is_not_held():
    s3 = LeaseS3({"owner": "other", "expires": 0}, conditional_put=False)
    original_put = s3.put_object

    def put_then_overwritten(**kwargs):
        original_put(**kwargs)
        s3.lease = {"owner": "third", "expires": time.time() + 600}

    s3.put_object = put_then_overwritten
    assert not watch._take_lease(s3, "b", "me", 60) and s3.lease["owner"] == "third"


def test_an_expired_lease_rewritten_after_it_was_read_is_not_taken_and_nothing_is_deleted():
    s3 = LeaseS3({"owner": "other", "expires": 0})
    original_get = s3.get_object

    def read_then_taken(**kwargs):
        response = original_get(**kwargs)
        s3.lease = {"owner": "third", "expires": time.time() + 600}
        return response

    s3.get_object = read_then_taken
    assert not watch._take_lease(s3, "b", "me", 60) and s3.lease["owner"] == "third" and s3.deleted == []


def test_a_lease_put_failing_for_another_reason_is_raised_not_retried_without_condition():
    s3 = LeaseS3({"owner": "other", "expires": 0})
    puts = []

    def denied(**kwargs):
        puts.append(kwargs)
        raise StoreError("AccessDenied")

    s3.put_object = denied
    with pytest.raises(StoreError):
        watch._take_lease(s3, "b", "me", 60)
    assert len(puts) == 1 and s3.lease["owner"] == "other"


def test_a_put_that_raises_leaves_the_unlaunched_jobs_as_launch_failures(monkeypatch):
    s3 = StubS3()
    calls = []

    def put(_edito, job):
        calls.append(job["name"])
        if len(calls) == 2:
            raise OSError("timeout")

    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "put_job", put)
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    with pytest.raises(OSError):
        launch.launch(launch_arguments(challengers="glonet", shards="3"))
    manifest = next(json.loads(v) for k, v in s3.objects.items() if k.endswith("_services.json"))
    states = [job.get("state") for job in manifest["jobs"]]
    assert states[0] != run_state.LAUNCH_FAILED and states[2] == run_state.LAUNCH_FAILED


def test_a_planned_challenger_without_manifest_is_not_launched_and_red():
    s3 = StubS3()
    run_state.add_planned(s3, "dev/benchmark/test", ["dev/benchmark/test/glonet"])
    rows, state = run_state.run_state(s3, StubEdito(), "dev/benchmark/test")
    assert state != "empty" and any("not launched" in row[1] for row in rows)


def test_a_prefix_claimed_by_another_run_is_not_planned(monkeypatch):
    s3 = StubS3()
    first = planning.plan(launch_arguments(challengers="glonet"))[0]["prefix"]
    s3.objects[f"{first}/other-run.txt"] = b"x"
    with pytest.raises(SystemExit):
        run_launch(monkeypatch, StubEdito(quota=(64.0, 512.0)), s3, challengers="glonet,glo12")
    assert first not in run_state._planned_prefixes(s3, "dev/benchmark/test")
    assert len(run_state._planned_prefixes(s3, "dev/benchmark/test")) == 1


def test_the_launch_starts_only_the_jobs_that_fit_and_the_others_wait(monkeypatch):
    s3, launched, manifest_key = paced_launch(monkeypatch, (17, 5), challengers="glonet", shards="8")
    jobs = run_state._read_manifest(s3, manifest_key)["jobs"]
    assert launched == [job["name"] for job in jobs[:5]] and len(jobs) > 5
    assert all(job["state"] == run_state.WAITING and "launched_at" not in job for job in jobs[5:])
    assert all(job.get("state") != run_state.WAITING and job["launched_at"] > 0 for job in jobs[:5])
    board = json.loads(s3.objects[run_state._board_key("dev/benchmark/test")])
    assert board["waiting"] == len(jobs) - 5


def test_the_watch_launches_the_waiting_jobs_as_room_frees(monkeypatch):
    real_put = job_launch.put_job
    s3, launched, manifest_key = paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    patch_edito(monkeypatch, "put_job", real_put)
    first, second, third = run_state._read_manifest(s3, manifest_key)["jobs"]
    assert launched == [first["name"]]
    # Full: nothing launched, the waiting jobs keep their state and their names.
    edito = PutEdito(services=[first["name"]], room=(17, 0))
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    assert [job["state"] for job in run_state._read_manifest(s3, manifest_key)["jobs"][1:]] == [run_state.WAITING] * 2
    # One job of room: the next waiting job starts under its first name, not as a relaunch.
    edito = PutEdito(services=[first["name"]], room=(17, 1))
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [second["name"]]
    jobs = run_state._read_manifest(s3, manifest_key)["jobs"]
    assert jobs[1].get("state") != run_state.WAITING and jobs[1]["dead_names"] == [] and jobs[1]["launched_at"] > 0
    assert jobs[2]["state"] == run_state.WAITING
    edito = PutEdito(services=[first["name"], second["name"]], room=(17, 4))
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [third["name"]]
    assert run_state._board_key("dev/benchmark/test") not in s3.objects


# Run 98 printed "project quota: room for 0 of 17 jobs ...", "88 launch(es) left for a later pass" and "0 job(s)
# launched under ..." on every pass of a full quota.
def test_a_watch_pass_with_a_full_quota_says_its_launch_lines_only_when_they_change(monkeypatch, capsys):
    real_put = job_launch.put_job
    s3, _, manifest_key = paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    patch_edito(monkeypatch, "put_job", real_put)
    first = run_state._read_manifest(s3, manifest_key)["jobs"][0]
    capsys.readouterr()
    for _ in range(3):
        run_pass(monkeypatch, s3, PutEdito(services=[first["name"]], room=(17, 0)))
    full = [line for line in capsys.readouterr().out.splitlines() if "launch" in line]
    assert full == [
        "project quota: room for 0 of 17 jobs, 1 of this run live, 0 other run(s) waiting: launching 0 of 2",
        "2 launch(es) left for a later pass: no room in the project quota",
    ]
    run_pass(monkeypatch, s3, PutEdito(services=[first["name"]], room=(17, 1)))
    freed = [line for line in capsys.readouterr().out.splitlines() if "launch" in line]
    assert (
        freed[0] == "project quota: room for 1 of 17 jobs, 1 of this run live, 0 other run(s) waiting: launching 1 of 2"
    )
    assert freed[-2:] == [
        "1 launch(es) left for a later pass: no room in the project quota",
        "1 job(s) launched under dev/benchmark/test/",
    ]


def test_a_waiting_job_is_no_attempt_and_never_dead(monkeypatch):
    s3, _, manifest_key = paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    manifest = json.loads(s3.objects[manifest_key])
    waiting = manifest["jobs"][1]
    assert not waiting.get("dead_names") and "launched_at" not in waiting
    rows, state = run_state.run_state(s3, StubEdito(services=[manifest["jobs"][0]["name"]]), "dev/benchmark/test")
    assert state == "open" and "2 waiting for room" in rows[0][1]
    # Its service is missing, as for a dead job, yet nothing is counted or relaunched.
    edito = PutEdito(services=[manifest["jobs"][0]["name"]], room=(17, 0))
    run_pass(monkeypatch, s3, edito)
    after = run_state._read_manifest(s3, manifest_key)["jobs"][1]
    assert after["dead_names"] == [] and after.get("relaunches", 0) == 0


def test_a_dead_job_left_for_lack_of_room_costs_no_budget(monkeypatch):
    entry, s3, manifest_key = resume_bucket(time.time())
    name = entry["jobs"][1]["name"]
    edito = PutEdito(services=[name], states={name: "failed"}, room=(17, 0))
    run_pass(monkeypatch, s3, edito)
    job = run_state._read_manifest(s3, manifest_key)["jobs"][1]
    assert edito.put_names == [] and job["name"] == name and job["dead_names"] == []
    assert job.get("relaunches", 0) == 0
    edito = PutEdito(services=[name], states={name: "failed"}, room=(17, 1))
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == [name + "-r1"]


def test_no_waiting_shard_is_launched_once_a_shard_of_its_challenger_failed_for_good(monkeypatch):
    real_put = job_launch.put_job
    s3, launched, manifest_key = paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    patch_edito(monkeypatch, "put_job", real_put)
    first = run_state._read_manifest(s3, manifest_key)["jobs"][0]
    failed = f"{first['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[failed] = b"{}"
    s3.times[failed] = time.time()
    edito = PutEdito(services=[], room=(17, 10))
    run_pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    assert run_state.run_state(s3, edito, "dev/benchmark/test")[1] == "ended"


def test_the_waiting_board_counts_only_the_other_fresh_runs():
    s3 = StubS3()
    run_state.post_waiting(s3, "dev/benchmark/a", 10)
    run_state.post_waiting(s3, "dev/benchmark/b", 3)
    run_state.post_waiting(s3, "dev/benchmark/c", 3)
    now = time.time()
    s3.times.update({run_state._board_key("dev/benchmark/a"): now, run_state._board_key("dev/benchmark/b"): now})
    s3.times[run_state._board_key("dev/benchmark/c")] = now - 60 * (run_state.WAITING_BOARD_FRESH_MINUTES + 1)
    assert run_state.other_waiting_runs(s3, "dev/benchmark/a") == 1
    assert run_state.other_waiting_runs(s3, "dev/benchmark/z") == 2
    run_state.post_waiting(s3, "dev/benchmark/b", 0)
    assert run_state.other_waiting_runs(s3, "dev/benchmark/a") == 0


def test_a_done_shard_keeps_its_service_within_the_grace(monkeypatch):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    done_shard_1(s3, entry, watch.SERVICE_DELETE_GRACE_MINUTES / 2, now)
    s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b"x"
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert entry["jobs"][0]["name"] not in edito.deleted


@pytest.mark.parametrize("marker", ["merged/glo12.global.scores.json", edito_job.MERGE_FAILED])
def test_a_done_shard_is_deleted_once_its_challenger_merged_or_the_merge_ended(monkeypatch, marker):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    done_shard_1(s3, entry, 10, now)
    s3.objects[f"{entry['prefix']}/{marker}"] = b"{}"
    name = entry["jobs"][0]["name"]
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert edito.deleted.count(name) == 1
    assert run_state._read_manifest(s3, manifest_key)["jobs"][0]["service_deleted"] == name
    run_pass(monkeypatch, s3, edito)
    assert edito.deleted.count(name) == 1


@pytest.mark.parametrize("holder, deleted", [(1, False), (2, True)])
def test_a_done_shard_holding_the_merge_claim_keeps_its_service(monkeypatch, holder, deleted):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    done_shard_1(s3, entry, edito_job.STALE_HEARTBEAT_MINUTES + 10, now)
    prefix = entry["jobs"][holder - 1]["inputs"]["OUTPUT_PREFIX"].strip("/")
    s3.objects[f"{entry['prefix']}/{edito_job.MERGE_CLAIM}"] = f"{prefix}\n".encode()
    s3.times[f"{entry['prefix']}/{edito_job.MERGE_CLAIM}"] = now - 60
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert (entry["jobs"][0]["name"] in edito.deleted) == deleted


@pytest.mark.parametrize("minutes_ago, deleted", [(10, False), (edito_job.STALE_HEARTBEAT_MINUTES + 10, True)])
def test_a_done_shard_with_no_merge_claim_is_deleted_once_it_stopped(monkeypatch, minutes_ago, deleted):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    done_shard_1(s3, entry, minutes_ago, now)
    edito = PutEdito()
    run_pass(monkeypatch, s3, edito)
    assert (entry["jobs"][0]["name"] in edito.deleted) == deleted


def test_a_shard_failed_for_good_is_deleted_after_its_events_and_ends_the_run(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    shard_1, shard_2 = entry["jobs"]
    s3.times[f"{shard_1['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = now - 60
    failed = f"{shard_2['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[failed] = json.dumps({"message": "failed in stage compute: ValueError"}).encode()
    s3.times[failed] = now - 60
    edito = EventsEdito(events=[quota_event(shard_2["name"])], services=[shard_2["name"]], states={})
    run_pass(monkeypatch, s3, edito)
    assert edito.deleted == [shard_2["name"]] and edito.calls[:2] == ["events", "delete"]
    folder = f"{shard_2['inputs']['OUTPUT_PREFIX']}/diagnostics/{shard_2['name']}/events.txt"
    assert "exceeded quota" in s3.objects[folder].decode()
    assert run_state._read_manifest(s3, manifest_key)["jobs"][1]["service_deleted"] == shard_2["name"]
    assert edito.put_names == []
    s3.times[f"{shard_1['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = now - 3600
    assert run_state.run_state(s3, edito, "dev/benchmark/test")[1] == "ended"


def test_a_failed_marker_from_an_earlier_attempt_does_not_delete_the_current_one(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][1]["launched_at"] = now - 10 * 60
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    failed = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[failed], s3.times[failed] = b"{}", now - 3600
    edito = PutEdito(services=[entry["jobs"][1]["name"]])
    run_pass(monkeypatch, s3, edito)
    assert entry["jobs"][1]["name"] not in edito.deleted


@pytest.mark.parametrize("state, kept", [("merged", False), ("failed: glo12-s2", False), ("running, 1 of 2", True)])
def test_the_final_sweep_deletes_every_service_a_finished_challenger_left(monkeypatch, state, kept):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    shard_1, shard_2 = entry["jobs"]
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][1].update(name=f"{shard_2['name']}-r3", dead_names=[f"{shard_2['name']}-r2"])
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    retry, leftover = f"{shard_2['name']}-r3", f"{shard_2['name']}-r2"
    services = [shard_1["name"], leftover, retry, "ob-someone-else"]
    edito = EventsEdito(services=services, states={shard_1["name"]: "succeeded", leftover: "failed", retry: "pending"})
    left = watch._final_sweep(s3, edito, "dev/benchmark/test", [(entry["prefix"], state, "")])
    assert sorted(edito.deleted) == sorted([shard_1["name"], leftover] + ([] if kept else [retry]))
    assert left == ([retry] if kept else [])
    assert run_state._read_manifest(s3, manifest_key)["jobs"][1].get("service_deleted") == (None if kept else retry)


@pytest.mark.parametrize(
    "left, text",
    [([], "Every service of this run is deleted"), (["julien-x-r3"], "**Services left in place**: `julien-x-r3`")],
)
def test_the_watch_summary_says_no_cleanup_only_when_no_service_is_left(monkeypatch, tmp_path, left, text):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    report.watch_summary("dev/benchmark/test", [], "merged", left=left)
    written = summary.read_text()
    assert text in written and ("no `cleanup` is needed" in written) == (not left)


@pytest.mark.parametrize("github", [False, True])
def test_resume_says_why_it_relaunches_a_job_and_does_not_report_its_old_failure_as_a_new_one(
    monkeypatch, capsys, github
):
    error = on_github_actions(monkeypatch, github)
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    job, s3 = failed_quick_test(time.time(), failed_log_tail("ValueError: shapes differ"))
    run_pass(monkeypatch, s3, PutEdito(), cap=None)
    out = capsys.readouterr().out
    step = "oceanbench evaluate: ValueError: shapes differ"
    reason = f"{job['name']}: relaunched by resume; its last attempt failed in step {step}"
    assert [line for line in out.splitlines() if line.startswith(reason)] and error not in out
    assert "Traceback" not in out and "failed for good" not in out


@pytest.mark.parametrize("github", [False, True])
def test_a_watch_after_a_resume_does_not_report_the_failed_marker_of_an_earlier_attempt(monkeypatch, capsys, github):
    error = on_github_actions(monkeypatch, github)
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    marker = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[marker] = json.dumps({"message": "failed in stage oceanbench evaluate: CalledProcessError"}).encode()
    s3.times[marker] = now - 3600
    manifest = run_state._read_manifest(s3, manifest_key)
    first = manifest["jobs"][1]["name"]
    manifest["jobs"][1].update(name=first + "-r1", dead_names=[first], launched_at=now - 15 * 60)
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    run_pass(monkeypatch, s3, PutEdito(services=[first + "-r1"], states={first + "-r1": "running"}))
    out = capsys.readouterr().out
    assert (
        f"{first}-r1: pod running, computation not started yet, left alone" in out
        and error not in out
        and "failed in step" not in out
    )
    # Once the relaunched attempt fails too, its marker is reported.
    s3.times[marker] = now - 60
    run_pass(monkeypatch, s3, PutEdito(services=[first + "-r1"], states={first + "-r1": "running"}))
    assert error in capsys.readouterr().out


# Run 98: Onyxia listed no pod for jobs that computed, and the watch printed "<job>: pending, left alone" on each of
# its passes (492 lines). A job with a fresh heartbeat of its attempt is said to compute, once while that holds.
def test_a_job_listed_with_no_pod_but_a_fresh_heartbeat_is_said_to_compute_once(monkeypatch, capsys):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    heartbeat = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"
    s3.times[heartbeat] = now - 120
    name = shard_2(s3, manifest_key)["name"]
    for _ in range(3):
        run_pass(monkeypatch, s3, PodlessEdito(60, events=[], services=[name]))
    lines = capsys.readouterr().out.splitlines()
    assert lines.count(f"{name}: computing, left alone") == 1
    assert not [line for line in lines if "pending" in line]


# Run 98: langya s2 waited 10 minutes for the CPU quota (its FailedCreate events) before its pod was created; it is
# said to wait for the quota, then to compute once its heartbeat comes.
def test_a_job_queued_for_the_quota_is_said_to_wait_then_to_compute(monkeypatch, capsys):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    heartbeat = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"
    s3.objects.pop(heartbeat), s3.times.pop(heartbeat)
    name = shard_2(s3, manifest_key)["name"]
    queued = {
        **quota_event(name),
        "message": f'Error creating: pods "{name}-xxzrt" is forbidden: exceeded quota: onyxia-quota, requested:'
        " requests.cpu=7200m, used: requests.cpu=123, limited: requests.cpu=128",
    }
    for _ in range(2):
        run_pass(monkeypatch, s3, PodlessEdito(20, events=[queued], services=[name]))
    s3.objects[heartbeat], s3.times[heartbeat] = b"{}", now - 60
    run_pass(monkeypatch, s3, PodlessEdito(20, events=[], services=[name]))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(f"{name}: ")]
    assert lines == [
        f"{name}: waiting for room in the project quota, left alone",
        f"{name}: computing, left alone",
    ]


# Run 98 said "finished", "done, its challenger merged or the merge ended" and "done, another shard merges" for the
# same state: a shard whose success object is written.
@pytest.mark.parametrize("case", ["merged", "another shard holds the claim", "no claim, stopped"])
def test_a_done_shard_is_said_done_in_one_wording_whatever_let_its_service_go(monkeypatch, capsys, case):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    minutes = edito_job.STALE_HEARTBEAT_MINUTES + 10 if case != "merged" else 10
    done_shard_1(s3, entry, minutes, now)
    if case == "merged":
        s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b"{}"
    if case == "another shard holds the claim":
        claim = f"{entry['prefix']}/{edito_job.MERGE_CLAIM}"
        s3.objects[claim] = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX'].strip('/')}\n".encode()
        s3.times[claim] = now - 60
    name = entry["jobs"][0]["name"]
    run_pass(monkeypatch, s3, PutEdito())
    deleted = [line for line in capsys.readouterr().out.splitlines() if "service deleted" in line]
    assert deleted == [f"{name}: done, service deleted after its events were saved"]


def test_the_final_sweep_says_done_for_a_done_job_and_ended_for_the_others(monkeypatch, capsys):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    shard_1, shard_2 = entry["jobs"]
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][1].update(name=f"{shard_2['name']}-r3", dead_names=[f"{shard_2['name']}-r2"])
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    retry, leftover = f"{shard_2['name']}-r3", f"{shard_2['name']}-r2"
    edito = EventsEdito(services=[shard_1["name"], leftover, retry], states={retry: "pending"})
    watch._final_sweep(s3, edito, "dev/benchmark/test", [(entry["prefix"], "merged", "")])
    assert sorted(capsys.readouterr().out.splitlines()) == sorted(
        [
            f"{shard_1['name']}: done, service deleted after its events were saved",
            f"{leftover}: ended with the run, service deleted after its events were saved",
            f"{retry}: ended with the run, service deleted after its events were saved",
        ]
    )


# EDITO failing the helm uninstall of each service in ``failing`` (HTTP 200 with success false).
class UninstallFailsEdito(PutEdito):

    def __init__(self, failing=(), **kwargs):
        super().__init__(**kwargs)
        self.failing = set(failing)

    def call(self, method, path, body=None):
        if method == "DELETE" and path.rsplit("=", 1)[1] in self.failing:
            return 200, {"success": False}
        return super().call(method, path, body)


def test_the_watch_summary_names_a_service_whose_delete_failed_though_edito_no_longer_lists_it(monkeypatch, tmp_path):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    first, old = (job["name"] for job in entry["jobs"])
    run_pass(monkeypatch, s3, UninstallFailsEdito(failing=[old], services=[old], states={old: "failed"}))
    assert shard_2(s3, manifest_key)["delete_failures"] == {old: edito_client.UNINSTALL_FAILED}
    s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b"{}"
    edito = StubEdito(services=[first, old + "-r1"], states={first: "succeeded", old + "-r1": "succeeded"})
    error, summary, _ = run_watch(monkeypatch, s3, tmp_path, iter([]), edito=edito)
    assert error is None and "Every service of this run is deleted" not in summary
    assert (
        f"No service of this run is left on EDITO. Deleting `{old}` (helm uninstall failed) failed: EDITO no longer"
        " lists it, but Kubernetes objects of it may remain, which the workflow cannot see or delete." in summary
    )


def test_a_delete_that_works_later_forgets_the_earlier_failure(monkeypatch):
    now = time.time()
    entry, s3, manifest_key = resume_bucket(now)
    first, second = (job["name"] for job in entry["jobs"])
    s3.objects[f"{entry['prefix']}/merged/glo12.global.scores.json"] = b"{}"
    manifest = run_state._read_manifest(s3, manifest_key)
    manifest["jobs"][0]["delete_failures"] = {first: "500"}
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    edito = EventsEdito(services=[first], states={first: "succeeded"})
    assert watch._final_sweep(s3, edito, "dev/benchmark/test", [(entry["prefix"], "merged", "")]) == []
    assert "delete_failures" not in run_state._read_manifest(s3, manifest_key)["jobs"][0]
    assert watch._delete_failures(s3, "dev/benchmark/test") == {}
