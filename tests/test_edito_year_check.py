# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of the full-year check: its plan, its verdict (passed, failed, not tested) and its share of the quota."""

import datetime
import json
import sys
import time
from pathlib import Path

import pytest

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_job  # noqa: E402
import job_launch  # noqa: E402
import planning  # noqa: E402
import publish  # noqa: E402
import run_state  # noqa: E402
import watch  # noqa: E402
import year_check  # noqa: E402
from edito_fakes import StubEdito, StubS3, plan_of  # noqa: E402

BASE = "dev/benchmark/ci/pr-12/5-1"
BUTTON_BASE = "dev/benchmark/edito-button/julien-test/40-1"
REFERENCE = year_check.REFERENCE_SCORES
WAITING = year_check.PULL_REQUEST_WAITING_HOURS


def _year_run(s3: StubS3, launched_at: float = 1000.0) -> dict:
    entry = plan_of(shards="2", output_prefix=BASE)[0]
    entry["launched_at"] = launched_at
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="julien-test")
    run_state.write_manifest(s3, entry)
    return entry


def _manifest_key(entry: dict) -> str:
    return f"{entry['prefix']}/{run_state.SERVICES_FILE_NAME}"


def _update_jobs(s3: StubS3, entry: dict, **fields) -> None:
    key = _manifest_key(entry)
    manifest = json.loads(s3.objects[key])
    manifest["jobs"] = [{**job, **fields} for job in manifest["jobs"]]
    s3.objects[key] = json.dumps(manifest).encode()


def _merge(s3: StubS3, entry: dict, scores: dict | None = None) -> None:
    body = json.dumps(scores) if scores else REFERENCE.read_bytes()
    s3.objects[run_state.merged_key(_manifest_key(entry), entry)] = body if isinstance(body, bytes) else body.encode()


def _end_watch(s3: StubS3, ending: str) -> None:
    s3.objects[f"{BASE}/{watch.WATCH_ENDED_FILE_NAME}"] = json.dumps({"owner": "github-1", "ending": ending}).encode()


def _beat(s3: StubS3, entry: dict, at: float) -> None:
    for job in entry["jobs"]:
        folder = edito_job.heartbeat_prefix(job["inputs"]["MODE"], job["inputs"]["OUTPUT_PREFIX"])
        s3.objects[f"{folder}/{edito_job.HEARTBEAT_MARKER}"] = b"{}"
        s3.times[f"{folder}/{edito_job.HEARTBEAT_MARKER}"] = at


def _fail(s3: StubS3, key: str, message: str, at: float = 0.0) -> None:
    s3.objects[key] = json.dumps({"message": message}).encode()
    s3.times[key] = at


def _shard_marker(entry: dict, index: int = 0) -> str:
    return f"{entry['jobs'][index]['inputs']['OUTPUT_PREFIX']}/{edito_job.FAILED_MARKER}"


def _merge_marker(entry: dict) -> str:
    return f"{entry['prefix']}/{edito_job.MERGE_FAILED}"


def _finish_shards(s3: StubS3, entry: dict) -> None:
    manifest = json.loads(s3.objects[_manifest_key(entry)])
    s3.objects.update({job["success_key"]: b"{}" for job in manifest["jobs"]})


# The manifest after the watch launched a merge job, with the setup failures of the merges before it.
def _add_merge_job(s3: StubS3, entry: dict, merge_setup_failures: list[str]) -> None:
    key = _manifest_key(entry)
    manifest = json.loads(s3.objects[key])
    shard = manifest["jobs"][0]
    merge = {
        "name": "ob-ci-merge",
        "inputs": planning.merge_job_inputs(shard["inputs"]),
        "success_key": run_state.merged_key(key, manifest),
        "launched_at": 1000.0,
    }
    manifest.update(jobs=[*manifest["jobs"], merge], merge_setup_failures=merge_setup_failures)
    s3.objects[key] = json.dumps(manifest).encode()


def _verdict(s3: StubS3) -> tuple[str, list[str]]:
    return year_check.verdict(s3, BASE, WAITING, REFERENCE)


def test_scores_equal_to_the_reference_pass():
    s3 = StubS3()
    entry = _year_run(s3)
    _merge(s3, entry)
    _end_watch(s3, "merged")
    assert _verdict(s3) == (year_check.PASSED, ["The full-year glo12 scores equal `glo12_year.global.scores.json`."])


def test_scores_that_differ_from_the_reference_fail():
    s3 = StubS3()
    entry = _year_run(s3)
    scores = json.loads(REFERENCE.read_text("utf-8"))
    scores["rows"][0]["value"] = scores["rows"][0]["value"] + 1.0
    _merge(s3, entry, scores)
    _end_watch(s3, "merged")
    result, reasons = _verdict(s3)
    assert result == year_check.FAILED and "differ" in reasons[0] and len(reasons) == 2


def test_a_reference_row_missing_from_the_scores_fails():
    s3 = StubS3()
    entry = _year_run(s3)
    scores = json.loads(REFERENCE.read_text("utf-8"))
    _merge(s3, entry, {**scores, "rows": scores["rows"][1:]})
    _end_watch(s3, "merged")
    assert _verdict(s3)[0] == year_check.FAILED


def test_a_failed_shard_fails_even_when_the_relaunch_merged():
    s3 = StubS3()
    entry = _year_run(s3)
    _merge(s3, entry)
    _end_watch(s3, "merged")
    shard = entry["jobs"][0]["inputs"]["OUTPUT_PREFIX"]
    s3.objects[f"{shard}/{edito_job.FAILED_MARKER}"] = json.dumps({"message": "MemoryError"}).encode()
    result, reasons = _verdict(s3)
    assert result == year_check.FAILED and reasons == [f"`{shard}/{edito_job.FAILED_MARKER}`: MemoryError"]


# A relaunch that counted but followed no setup failure is an attempt that died while computing: a crash, an out of
# memory kill or a lost node, maybe the code, so red even when a later attempt merged.
def test_a_job_that_died_while_computing_fails_even_when_the_relaunch_merged():
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, relaunches=1)
    _merge(s3, entry)
    _end_watch(s3, "merged")
    result, reasons = _verdict(s3)
    assert result == year_check.FAILED and "died 1 time(s) while computing" in reasons[0]


# A setup failure (an S3 or network error before computing) that a relaunch got past is not the code. The marker of
# the earlier attempt, which the new pod clears only once it starts, does not count against the new attempt.
def test_a_setup_failure_that_a_relaunch_got_past_passes():
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, relaunches=1, setup_failures=["setup: S3 read timed out"], launched_at=1500.0)
    _fail(s3, _shard_marker(entry), "setup: S3 read timed out", at=1200.0)
    _merge(s3, entry)
    _end_watch(s3, "merged")
    assert _verdict(s3)[0] == year_check.PASSED


# The same setup failure twice is deterministic (a broken install, a wrong commit): the watch stops the job, red.
def test_a_setup_failure_that_repeats_fails():
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, relaunches=1, setup_failures=["setup: pip conflict"], launched_at=1500.0)
    _fail(s3, _shard_marker(entry), "setup: pip conflict", at=1600.0)
    _end_watch(s3, "deadline")
    result, reasons = _verdict(s3)
    assert result == year_check.FAILED and reasons[0] == f"`{_shard_marker(entry)}`: setup: pip conflict"


def test_a_timeout_of_a_shard_fails():
    s3 = StubS3()
    entry = _year_run(s3)
    _fail(s3, _shard_marker(entry), f"{edito_job.TIMEOUT_FAILURE}stopped at MAX_RUNTIME_HOURS", at=2000.0)
    _end_watch(s3, "ended")
    assert _verdict(s3)[0] == year_check.FAILED


# The merge run by the last shard failed or timed out and no merge job followed: red. A merge relaunched as a merge
# job for any other reason than a setup failure (it stalled, it ran out of the time of the shard) is red even when it
# merged; one relaunched after a setup failure passes.
@pytest.mark.parametrize(
    "message, merge_setup_failures, merged, result",
    [
        ("Traceback: KeyError", None, False, year_check.FAILED),
        (f"{edito_job.TIMEOUT_FAILURE}stopped at MAX_RUNTIME_HOURS", None, False, year_check.FAILED),
        ("", [], True, year_check.FAILED),
        ("", ["setup: S3 read timed out"], True, year_check.PASSED),
    ],
)
def test_a_merge_fails_unless_it_only_had_a_setup_failure(message, merge_setup_failures, merged, result):
    s3 = StubS3()
    entry = _year_run(s3)
    _finish_shards(s3, entry)
    if message:
        _fail(s3, _merge_marker(entry), message, at=2000.0)
    if merge_setup_failures is not None:
        _add_merge_job(s3, entry, merge_setup_failures)
    if merged:
        _merge(s3, entry)
    _end_watch(s3, "merged" if merged else "ended")
    assert _verdict(s3)[0] == result


def test_no_launch_fails():
    assert _verdict(StubS3())[0] == year_check.FAILED


def test_a_watch_that_stopped_without_recording_its_end_fails():
    s3 = StubS3()
    _year_run(s3)
    assert _verdict(s3) == (
        year_check.FAILED,
        ["The watch stopped without recording its end: see the watch jobs of the run."],
    )


def test_a_watch_chain_that_ran_out_before_the_deadline_fails():
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, state=run_state.WAITING)
    _end_watch(s3, "time")
    result, reasons = _verdict(s3)
    assert result == year_check.FAILED and "ran out of parts" in reasons[0]


# Never put on EDITO: still waiting for room, refused for the quota or a launch error of EDITO.
@pytest.mark.parametrize("state", [run_state.WAITING, run_state.QUOTA_REFUSED, run_state.LAUNCH_FAILED])
def test_jobs_never_put_on_edito_are_not_tested(state):
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, state=state)
    _end_watch(s3, "deadline")
    result, reasons = _verdict(s3)
    assert (
        result == year_check.NOT_TESTED and reasons[0] == f"Jobs that did not run within {WAITING:g} h of the launch:"
    )
    assert reasons[1:] == [f"`{job['name']}`: {state}" for job in entry["jobs"]]


# Put but never computing: no node, attempts that died before computing (given up as never started), or the relaunch
# budget used up by setup failures that did not repeat (each a different S3 or network error).
@pytest.mark.parametrize(
    "fields, reason",
    [
        ({}, "never computed"),
        ({"start_deaths": 2}, "never computed, 2 attempt(s) died before computing"),
        (
            {"relaunches": 4, "setup_failures": [f"setup: S3 error {index}" for index in range(4)]},
            "never computed, 4 attempt(s) died before computing",
        ),
    ],
)
def test_a_job_put_but_never_computing_is_not_tested(fields, reason):
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, launched_at=1500.0, **fields)
    if fields.get("setup_failures"):
        _fail(s3, _shard_marker(entry), "setup: S3 error 4", at=1600.0)
    _end_watch(s3, "deadline")
    result, reasons = _verdict(s3)
    assert result == year_check.NOT_TESTED and reasons[1] == f"`{entry['jobs'][0]['name']}`: {reason}"


# A job that computed from within the waiting cap had the time to finish: not merging is a failure. Launched after the
# cap, it had no room in time.
@pytest.mark.parametrize("after_cap, result", [(0.0, year_check.FAILED), (1.0, year_check.NOT_TESTED)])
def test_the_waiting_cap_separates_a_slow_run_from_one_without_room(after_cap, result):
    s3 = StubS3()
    entry = _year_run(s3, launched_at=1000.0)
    started = 1000.0 + 3600 * WAITING + after_cap
    _update_jobs(s3, entry, launched_at=started)
    _beat(s3, entry, started + 60)
    _end_watch(s3, "deadline")
    assert _verdict(s3)[0] == result


def test_a_heartbeat_of_an_earlier_attempt_does_not_count_as_computing():
    s3 = StubS3()
    entry = _year_run(s3, launched_at=1000.0)
    _update_jobs(s3, entry, launched_at=2000.0)
    _beat(s3, entry, 1500.0)
    _end_watch(s3, "deadline")
    assert _verdict(s3)[0] == year_check.NOT_TESTED


@pytest.mark.parametrize(
    "event, pull_request, ref, prefix, deadline, parts",
    [
        ("pull_request", "12", "12/merge", "dev/benchmark/ci/pr-12/5-1", "26", "[1, 2, 3, 4, 5, 6]"),
        ("schedule", "", "main", "dev/benchmark/ci/main/5-1", "21", "[1, 2, 3, 4, 5]"),
        ("workflow_dispatch", "", "julien/test", "dev/benchmark/ci/julien-test/5-1", "21", "[1, 2, 3, 4, 5]"),
    ],
)
def test_the_plan_gives_the_prefix_the_deadline_and_the_parts_of_the_watch(
    capsys, event, pull_request, ref, prefix, deadline, parts
):
    arguments = ["plan", "--event", event, "--pull-request", pull_request, "--ref", ref, "--run-id", "5-1"]
    year_check._plan(year_check._parser().parse_args(arguments))
    assert capsys.readouterr().out.splitlines() == [
        f"output_prefix={prefix}",
        f"deadline_hours={deadline}",
        f"watch_parts={parts}",
    ]


# The parts, each counted for less than it watches, follow the run until the watch stops, an hour after the deadline.
@pytest.mark.parametrize("event", ["pull_request", "schedule", "workflow_dispatch"])
def test_the_watch_parts_cover_the_waiting_cap_and_the_compute_time(event):
    covered = len(year_check.watch_parts(event)) * year_check.WATCH_PART_COUNTED_MINUTES / 60
    assert covered >= year_check.waiting_hours(event) + year_check.COMPUTE_HOURS + year_check.WATCH_EXTRA_HOURS
    assert year_check.WATCH_PART_COUNTED_MINUTES < year_check.WATCH_PART_MINUTES


# Plan and launch (0.1 h), the deadline, the hour the watch adds and the verdict (0.5 h): the daily run ends before
# the next one with more than 1 h left for a late start.
def test_the_daily_run_ends_before_the_next_one():
    total = 0.1 + year_check.deadline_hours("schedule") + year_check.WATCH_EXTRA_HOURS + 0.5
    assert total < 24 - 1


def test_the_workflows_run_the_watch_in_the_parts_of_the_plan():
    workflows = REPOSITORY_DIRECTORY / ".github" / "workflows"
    watch_workflow = (workflows / "evaluate-on-edito.yml").read_text("utf-8")
    year_workflow = (workflows / "evaluate-year-on-edito.yml").read_text("utf-8")
    assert f"--for-minutes {year_check.WATCH_PART_MINUTES} " in watch_workflow
    assert "part: ${{ fromJSON(inputs.watch_parts || '[1, 2, 3]') }}" in watch_workflow
    assert "PARTS: ${{ strategy.job-total }}" in watch_workflow and '--parts "$PARTS"' in watch_workflow
    assert "watch_parts: ${{ needs.plan.outputs.watch_parts }}" in year_workflow
    assert f"'{year_check.NOT_TESTED_LINE}'" in year_workflow


def _run_verdict(monkeypatch, tmp_path, s3: StubS3) -> tuple[int, list[str], str]:
    monkeypatch.setattr(year_check, "s3_client", lambda: s3)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output.txt"))
    arguments = ["year_check.py", "verdict", "--output-prefix", BASE, "--event", "pull_request"]
    monkeypatch.setattr(sys, "argv", arguments)
    try:
        year_check.main()
        code = 0
    except SystemExit as error:
        code = int(error.code)
    summary = (tmp_path / "summary.md").read_text("utf-8").splitlines()
    return code, summary, (tmp_path / "output.txt").read_text("utf-8")


def test_not_tested_is_a_green_job_whose_summary_starts_with_not_tested(monkeypatch, tmp_path, capsys):
    s3 = StubS3()
    entry = _year_run(s3)
    _update_jobs(s3, entry, state=run_state.WAITING)
    _end_watch(s3, "deadline")
    code, summary, output = _run_verdict(monkeypatch, tmp_path, s3)
    assert code == 0 and summary[0] == year_check.NOT_TESTED_LINE and output == "result=not tested\n"
    assert f"::warning title=Year check::{year_check.NOT_TESTED_LINE}" in capsys.readouterr().out


def test_a_failure_is_a_red_job_with_an_error_annotation(monkeypatch, tmp_path, capsys):
    s3 = StubS3()
    _year_run(s3)
    code, summary, output = _run_verdict(monkeypatch, tmp_path, s3)
    assert code == 1 and summary[0].startswith("FAILED: ") and output == "result=failed\n"
    assert "::error title=Year check::FAILED: " in capsys.readouterr().out


def test_the_summary_gives_the_peak_memory_and_minutes_per_start_date(monkeypatch, tmp_path):
    s3 = StubS3()
    entry = _year_run(s3)
    _merge(s3, entry)
    _end_watch(s3, "merged")
    job = entry["jobs"][0]
    folder = edito_job.heartbeat_prefix(job["inputs"]["MODE"], job["inputs"]["OUTPUT_PREFIX"])
    first = datetime.datetime(2026, 12, 9, 10, 5)
    last = first + datetime.timedelta(minutes=7 * len(job["inputs"]["START_DATES"].split(",")))
    lines = [
        f"2026-12-09T10:00:00Z\t{job['name']}\tclone\t\t1.00 GB",
        f"{first:%Y-%m-%dT%H:%M:%SZ}\t{job['name']}\toceanbench evaluate shard\t\t14.13 GB",
        f"{last:%Y-%m-%dT%H:%M:%SZ}\t{job['name']}\toceanbench evaluate shard\t\t9.00 GB",
    ]
    s3.objects[f"{folder}/diagnostics/{job['name']}/heartbeat.txt"] = "\n".join(lines).encode()
    code, summary, _output = _run_verdict(monkeypatch, tmp_path, s3)
    assert code == 0 and summary[0].startswith("PASSED: ")
    assert f"| `{job['name']}` | 14.1 GB | 7.0 min |" in summary
    assert f"| `{entry['jobs'][1]['name']}` | not measured | not measured |" in summary


def test_a_button_run_does_not_count_a_waiting_year_check_but_a_year_check_counts_it():
    s3 = StubS3()
    run_state.post_waiting(s3, BASE, 7)
    run_state.post_waiting(s3, BUTTON_BASE, 3)
    now = time.time()
    s3.times.update({run_state._board_key(BASE): now, run_state._board_key(BUTTON_BASE): now})
    assert run_state.other_waiting_runs(s3, BUTTON_BASE) == 0
    assert run_state.other_waiting_runs(s3, BASE) == 1
    assert run_state.button_runs_waiting(s3, BASE) == 1


@pytest.mark.parametrize("button_waiting, launched", [(3, 0), (0, 7)])
def test_a_year_check_launches_nothing_while_a_button_run_waits(monkeypatch, button_waiting, launched):
    monkeypatch.setattr(job_launch, "say_once", lambda *_arguments: None)
    s3 = StubS3()
    run_state.post_waiting(s3, BUTTON_BASE, button_waiting)
    s3.times[run_state._board_key(BUTTON_BASE)] = time.time()
    assert job_launch.room_now(StubEdito(room=(17, 17)), s3, BASE, 7, 0) == launched


def test_a_year_check_is_never_published(monkeypatch):
    s3 = StubS3()
    entry = _year_run(s3)
    _merge(s3, entry)
    before = dict(s3.objects)
    monkeypatch.setattr(publish, "_update_site", lambda *_: pytest.fail("no site for a year check"))
    lines = publish.publish(s3, BASE)
    assert s3.objects == before and "never publishes them" in "\n".join(lines)
