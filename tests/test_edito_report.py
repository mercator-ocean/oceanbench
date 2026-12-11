# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of the launch summary, the report action and the failure sections."""

import argparse
import json
import sys
import time
from pathlib import Path

import pytest

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_client  # noqa: E402
import run_state  # noqa: E402
import report  # noqa: E402
from edito_fakes import (  # noqa: E402
    StubEdito,
    StubS3,
    failed_log_tail,
    failed_quick_test,
    launch_arguments,
    on_github_actions,
    patch_edito,
    resume_bucket,
)


def test_report_lists_the_merged_scores_and_names_failed_shards(monkeypatch, tmp_path):
    base = "dev/benchmark/test"
    s3 = StubS3(
        {
            f"{base}/glonet/merged/glonet.global.scores.json": b"{}",
            f"{base}/glonet/merged/diagnostics/x/glonet.global.scores.json": b"{}",
            f"{base}/glo12/shards/shard-2/_SHARD_FAILED": b"{}",
        }
    )
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    report.report(argparse.Namespace(output_prefix=base))
    text = summary.read_text()
    assert (
        "1 challengers merged" in text
        and f"- `s3://oceanbench-bucket/{base}/glonet/merged/glonet.global.scores.json`" in text
    )
    assert "merged/diagnostics/" not in text
    assert "glo12/shards/shard-2/_SHARD_FAILED" in text


def test_the_summary_shows_queued_jobs(monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    job = {"name": "ob-x", "state": run_state.WAITING, "inputs": {"MODE": "evaluate", "OUTPUT_PREFIX": "dev/x"}}
    report.write_launch_summary(launch_arguments(), [], [("glonet", job)], [])
    assert "1 job(s) wait for the project quota" in summary.read_text()


def test_report_lists_dead_shards_and_suggests_resume(monkeypatch, tmp_path):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito(services=[entry["jobs"][1]["name"]]))
    report.report(argparse.Namespace(output_prefix="dev/benchmark/test"))
    text = summary.read_text()
    assert entry["jobs"][1]["name"] in text and "last heartbeat 120 min ago" in text and "never touches" in text
    assert entry["jobs"][0]["name"] not in text
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    report.report(argparse.Namespace(output_prefix="dev/benchmark/test"))
    assert "ended without success" in summary.read_text() and "launches them again now" in summary.read_text()


def test_report_names_a_failed_merge(monkeypatch, tmp_path):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    s3.objects[f"{entry['prefix']}/_MERGE_FAILED"] = b"{}"
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    with pytest.raises(SystemExit):
        report.report(argparse.Namespace(output_prefix="dev/benchmark/test"))
    assert f"`{entry['prefix']}` (failed)" in summary.read_text()


def test_a_failure_shows_its_challenger_shard_step_and_log_without_secrets(monkeypatch, tmp_path):
    shard = "dev/benchmark/test/glonet/shards/shard-3"
    s3 = StubS3(
        {
            f"{shard}/_SHARD_FAILED": json.dumps({"message": "failed in stage rmsd_of_variables: ValueError"}).encode(),
            f"{shard}/diagnostics/ob-glonet-7-1-s3/log-tail.txt": b"old run\n",
            f"{shard}/diagnostics/ob-glonet-7-1-s3-r1/log-tail.txt": (
                b"Traceback (most recent call last):\nAWS_SECRET_ACCESS_KEY=abc123\n  using token xyz789\n"
                b"ValueError: shapes differ\n"
            ),
            "dev/benchmark/test/glo12/_MERGE_FAILED": json.dumps(
                {"message": "failed in stage merge: OSError"}
            ).encode(),
            "dev/benchmark/test/glo12/merged-heartbeat/diagnostics/ob-glo12-s2/log-tail.txt": b"OSError: merge\n",
            "dev/benchmark/test/glo12/shards/shard-2/diagnostics/ob-glo12-s2/log-tail.txt": b"shard log\n",
        },
        times={
            "dev/benchmark/test/glo12/merged-heartbeat/diagnostics/ob-glo12-s2/log-tail.txt": 1.0,
            "dev/benchmark/test/glo12/shards/shard-2/diagnostics/ob-glo12-s2/log-tail.txt": 3.0,
            f"{shard}/diagnostics/ob-glonet-7-1-s3/log-tail.txt": 1.0,
            f"{shard}/diagnostics/ob-glonet-7-1-s3-r1/log-tail.txt": 2.0,
        },
    )
    details = report.failure_details(s3, run_state.list_keys(s3, "dev/benchmark/test"))
    merge, shard_failure = details
    assert (shard_failure["challenger"], shard_failure["shard"], shard_failure["step"]) == (
        "glonet",
        "shard-3",
        "rmsd_of_variables",
    )
    assert shard_failure["log"][0].startswith("Traceback") and shard_failure["log"][-1] == "ValueError: shapes differ"
    assert (merge["challenger"], merge["shard"], merge["step"]) == ("glo12", "merge", "merge")
    assert merge["log"] == ["OSError: merge"]
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    report.watch_summary("dev/benchmark/test", [], "ended", report.failure_sections(details))
    summary = (tmp_path / "summary").read_text()
    assert "### Failures" in summary
    assert "**glonet shard-3 failed** in step `rmsd_of_variables`: ValueError: shapes differ" in summary
    assert "**glo12 merge failed** in step `merge`: failed in stage merge: OSError" in summary
    assert (shard_failure["job"], merge["job"]) == ("ob-glonet-7-1-s3-r1", "ob-glo12-s2")
    assert "abc123" not in summary and "xyz789" not in summary and edito_client._HIDDEN_LINE in summary
    assert "old run" not in summary


BLOSC_ERROR = "RuntimeError: error during blosc decompression: -1"
CHAINED_TRACEBACKS = [
    *("Traceback (most recent call last):", "  File 'x.py'", "KeyError: 'time'", "", "During handling", ""),
    *("Traceback (most recent call last):", "  File 'y.py'", "zarr.errors.ArrayNotFoundError: no array"),
]


@pytest.mark.parametrize(
    "lines, exception",
    [
        (failed_log_tail(BLOSC_ERROR).decode().splitlines(), BLOSC_ERROR),
        (CHAINED_TRACEBACKS, "zarr.errors.ArrayNotFoundError: no array"),
        (["OSError: merge"], ""),
        (["Traceback (most recent call last):", "  File 'x.py'"], ""),
    ],
)
def test_the_exception_line_is_the_end_of_the_last_traceback(lines, exception):
    assert report._exception_line(lines) == exception


@pytest.mark.parametrize("github", [False, True])
def test_a_failed_quick_test_shows_its_job_step_and_exception_like_a_failed_shard(
    monkeypatch, tmp_path, capsys, github
):
    log = failed_log_tail(BLOSC_ERROR) + b"AWS_SECRET_ACCESS_KEY=abc123\n"
    log += b"[2026-12-07T12:17:45Z] failed: CalledProcessError: exit status 1\n"
    _job, s3 = failed_quick_test(time.time(), log)
    listing = run_state.list_keys(s3, "dev/benchmark/test")
    (detail,) = report.failure_details(s3, listing)
    assert (detail["challenger"], detail["shard"], detail["job"]) == ("glonet", "evaluate job", "ob-glonet-7-all")
    assert detail["step"] == "oceanbench evaluate"
    assert detail["message"] == "failed in stage oceanbench evaluate: CalledProcessError"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    report.watch_summary("dev/benchmark/test", [], "ended", report.failure_sections([detail]))
    summary = (tmp_path / "summary").read_text()
    headline = "**glonet evaluate job failed** in step `oceanbench evaluate`: RuntimeError: error during blosc"
    assert headline in summary and "abc123" not in summary and edito_client._HIDDEN_LINE in summary
    error = on_github_actions(monkeypatch, github)
    monkeypatch.setattr(report, "_REPORTED_FAILURES", set())
    for _ in range(2):
        report.report_failures(s3, listing)
    errors = [line for line in capsys.readouterr().out.splitlines() if line.startswith(error)]
    assert errors == [f"{error}ob-glonet-7-all: glonet evaluate job failed in step oceanbench evaluate: {BLOSC_ERROR}"]


# A quick test that logged ``failed:`` but wrote no failed marker (its pod lost while it wrote it) is relaunched as a
# dead job, not reported as a failure.
# Each pod of a job writes its log tail under diagnostics/<job name>/<pod name>/: the failure names the job.
def test_a_failure_names_the_job_of_its_latest_pod():
    shard = "dev/benchmark/test/glonet/shards/shard-3"
    s3 = StubS3(
        {
            f"{shard}/_SHARD_FAILED": json.dumps({"message": "failed in stage x: ValueError"}).encode(),
            f"{shard}/diagnostics/ob-glonet-7-1-s3/ob-glonet-7-1-s3-aaaaa/log-tail.txt": b"first pod\n",
            f"{shard}/diagnostics/ob-glonet-7-1-s3/ob-glonet-7-1-s3-bbbbb/log-tail.txt": b"ValueError: x\n",
        },
        times={f"{shard}/diagnostics/ob-glonet-7-1-s3/ob-glonet-7-1-s3-bbbbb/log-tail.txt": 2.0},
    )
    (detail,) = report.failure_details(s3, run_state.list_keys(s3, "dev/benchmark/test"))
    assert (detail["job"], detail["log"]) == ("ob-glonet-7-1-s3", ["ValueError: x"])


def test_a_quick_test_is_not_a_failure_without_its_failed_marker():
    _job, s3 = failed_quick_test(time.time(), failed_log_tail("ValueError: x"), message="")
    assert report.failure_details(s3, run_state.list_keys(s3, "dev/benchmark/test")) == []


def test_the_report_lists_a_failed_quick_test_apart_from_the_failed_shards(monkeypatch, tmp_path):
    _job, s3 = failed_quick_test(time.time(), failed_log_tail("TimeoutError"), message="timeout: failed in stage x")
    s3.objects["dev/benchmark/test/glo12/shards/shard-2/_SHARD_FAILED"] = b"{}"
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    with pytest.raises(SystemExit):
        report.report(argparse.Namespace(output_prefix="dev/benchmark/test"))
    text = summary.read_text()
    assert "Failed shards: `dev/benchmark/test/glo12/shards/shard-2/_SHARD_FAILED`\n" in text
    assert (
        "Failed evaluate jobs (a quick test, or a run in one job): `dev/benchmark/test/glonet/merged-heartbeat/" in text
    )
    advice = "timeout: rerun with a larger max_runtime_hours, or split it with the shards input."
    assert advice in text and "more shards" not in text


@pytest.mark.parametrize("failed", [False, True])
def test_report_ends_red_only_when_the_run_ended_without_merging(monkeypatch, capsys, tmp_path, failed):
    now = time.time()
    entry, s3, _ = resume_bucket(now)
    job = entry["jobs"][1]
    if failed:
        del s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"]
        s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"] = json.dumps(
            {"message": "timeout: failed in stage x: TimeoutError"}
        ).encode()
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito() if failed else StubEdito(services=[job["name"]]))
    arguments = argparse.Namespace(output_prefix="dev/benchmark/test")
    if failed:
        with pytest.raises(SystemExit) as exit_:
            report.report(arguments)
        assert exit_.value.code == 1
    else:
        report.report(arguments)
    text = summary.read_text()
    ending = report._REPORT_ENDINGS["ended" if failed else "open"]
    assert capsys.readouterr().out.count(ending) == 1 and text.count(ending) == 1
    assert ("still in progress" in text) != failed and f"| `{entry['prefix'].rsplit('/', 1)[-1]}` |" in text


def test_a_single_job_trace_is_read_beside_its_merged_scores():
    job = {"name": "glonet-91-1-all", "inputs": {"MODE": "evaluate", "OUTPUT_PREFIX": "dev/run/glonet/merged"}}
    folder = "dev/run/glonet/merged-heartbeat/diagnostics/glonet-91-1-all"
    died_at_start = StubS3({f"{folder}/events.txt": b"pull failed\n"})
    assert run_state.job_trace(died_at_start, job) == f"no heartbeat written, see {folder}/"
    heartbeat = b"2026-12-07T10:30:00\tglonet-91-1-all\tevaluate\trmsd\t12.5\n"
    started = StubS3({f"{folder}/events.txt": b"pull failed\n", f"{folder}/heartbeat.txt": heartbeat})
    assert run_state.job_trace(started, job) == (
        "last trace: attempt glonet-91-1-all last at 2026-12-07T10:30:00, stage evaluate, step rmsd, peak memory 12.5"
    )


def test_a_trace_left_by_an_earlier_attempt_is_not_given_as_the_trace_of_the_current_one():
    job = {"name": "glonet-91-2-all", "inputs": {"MODE": "evaluate", "OUTPUT_PREFIX": "dev/run/glonet/merged"}}
    folder = "dev/run/glonet/merged-heartbeat/diagnostics/glonet-91-1-all"
    heartbeat = b"2026-12-07T10:30:00\tglonet-91-1-all\tevaluate\trmsd\t12.5\n"
    assert run_state.job_trace(StubS3({f"{folder}/heartbeat.txt": heartbeat}), job) == (
        "no heartbeat written by attempt glonet-91-2-all; last trace, of an earlier attempt: attempt glonet-91-1-all"
        " last at 2026-12-07T10:30:00, stage evaluate, step rmsd, peak memory 12.5"
    )
