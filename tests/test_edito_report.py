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
    launch_arguments,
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
    report.report(argparse.Namespace(output_prefix=base, project="p", region="r"))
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
    report.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    text = summary.read_text()
    assert entry["jobs"][1]["name"] in text and "last heartbeat 120 min ago" in text and "never touches" in text
    assert entry["jobs"][0]["name"] not in text
    patch_edito(monkeypatch, "Edito", lambda *_: StubEdito())
    report.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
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
        report.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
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
        },
        times={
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
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    report.watch_summary("dev/benchmark/test", [], "ended", report.failure_sections(details))
    summary = (tmp_path / "summary").read_text()
    assert "### Failures" in summary and "**glonet shard-3 failed** in step `rmsd_of_variables`" in summary
    assert "abc123" not in summary and "xyz789" not in summary and edito_client.HIDDEN_LINE in summary
    assert "old run" not in summary


@pytest.mark.parametrize("failed", [False, True])
def test_report_ends_red_only_when_the_run_ended_without_merging(monkeypatch, tmp_path, failed):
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
    arguments = argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r")
    if failed:
        with pytest.raises(SystemExit, match="has ended, but not every challenger merged"):
            report.report(arguments)
    else:
        report.report(arguments)
    text = summary.read_text()
    assert ("still in progress" in text) != failed and f"| `{entry['prefix']}` |" in text
