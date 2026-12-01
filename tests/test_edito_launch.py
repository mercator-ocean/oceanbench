# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import argparse
import sys
from pathlib import Path

import pytest
import yaml

from oceanbench.core.datetime_utils import generate_dates

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import launch  # noqa: E402


def _plan(**arguments):
    defaults = {"challengers": "glo12", "shards": "auto", "scope": "year", "output_prefix": "dev/benchmark/test"}
    return launch.plan(
        argparse.Namespace(
            **{**defaults, **arguments},
            run_id="7",
            job_prefix="ob-",
            max_runtime_hours="12",
        )
    )


def test_start_dates_are_those_of_the_challengers():
    assert list(launch.START_DATES) == [
        date.strftime("%Y-%m-%d") for date in generate_dates("2024-01-03", "2024-12-25", 7)
    ]


def test_workflow_offers_every_challenger():
    workflow = yaml.safe_load((REPOSITORY_DIRECTORY / ".github" / "workflows" / "evaluate-on-edito.yml").read_text())
    options = workflow[True]["workflow_dispatch"]["inputs"]["challenger"]["options"]
    assert options == ["all"] + launch.available_challengers()


def test_all_leaves_out_the_reference_rows():
    names = [entry["challenger"] for entry in _plan(challengers="all")]
    assert "glonet" in names and not set(names) & set(launch.REFERENCE_CHALLENGERS)


def test_a_twelfth_degree_year_runs_in_four_shards_and_a_merge():
    (entry,) = _plan()
    shards, merge = entry["jobs"][:-1], entry["jobs"][-1]
    assert [job["starts"] for job in shards] == [14, 14, 12, 12]
    assert ",".join(job["inputs"]["START_DATES"] for job in shards) == ",".join(launch.START_DATES)
    assert {job["inputs"]["LAGRANGIAN_SEEDING_START_DATE"] for job in shards} == {"2024-01-03"}
    assert {job["inputs"]["LAST_START_DATE"] for job in shards} == {"2024-12-25"}
    assert merge["inputs"]["MODE"] == "merge" and "START_COUNT" not in merge["inputs"]
    assert merge["inputs"]["COMPARE_WITH_MAIN"] == "true"


def test_a_quick_test_takes_the_first_four_start_dates():
    (entry,) = _plan(scope="quick", shards="2")
    assert [job["inputs"].get("START_DATES") for job in entry["jobs"][:2]] == [
        "2024-01-03,2024-01-10",
        "2024-01-17,2024-01-24",
    ]
    assert entry["jobs"][0]["inputs"]["LAST_START_DATE"] == "2024-01-24"
    assert entry["jobs"][-1]["inputs"]["START_COUNT"] == "4"


def test_a_one_degree_challenger_runs_in_one_job():
    (entry,) = _plan(challengers="glonet_1_degree", scope="quick")
    (job,) = entry["jobs"]
    assert (job["inputs"]["MODE"], job["inputs"]["START_COUNT"]) == ("evaluate", "4")


@pytest.mark.parametrize("prefix", ["public/x", "dev/../public", ""])
def test_outputs_stay_under_dev(prefix):
    with pytest.raises(SystemExit):
        _plan(output_prefix=prefix)


def _event(name, reason, message=""):
    return {"involvedObject": {"name": name}, "reason": reason, "message": message}


def test_a_job_counts_as_started_only_once_its_process_runs():
    clone = _event("ob-glo12-3-s1-ab1cd", "Started", "Started container clone-user-repository")
    process = _event("ob-glo12-3-s1-ab1cd", "Started", "Started container execute-process")
    other = _event("ob-glo12-3-s10-ab1cd", "Started", "Started container execute-process")
    assert launch.job_state([clone, other], "ob-glo12-3-s1") == "pending"
    assert launch.job_state([clone, process], "ob-glo12-3-s1") == "started"
    assert launch.job_state([clone, _event("ob-glo12-3-s1", "BackoffLimitExceeded")], "ob-glo12-3-s1") == "failed"


def test_cleanup_deletes_a_service_only_after_its_success_object():
    entry = _plan(challengers="glo12", shards="2", scope="quick")[0]
    keys = {job["name"]: launch._success_key(entry["prefix"], job) for job in entry["jobs"]}
    assert [key.rsplit("/", 1)[1] for key in keys.values()] == ["_SHARD_DONE", "_SHARD_DONE", "comparison-with-main.md"]


def test_a_relaunch_takes_a_new_name_within_the_length_limit():
    name = launch._service_name("ob-", "x" * 80, "12", "merge")
    retried = launch._retry_name(launch._retry_name(name, 1), 2)
    assert retried.endswith("-r2") and "-r1" not in retried and len(retried) <= launch.MAX_SERVICE_NAME_LENGTH


def test_a_job_that_dies_on_a_new_node_is_relaunched_after_a_wait(monkeypatch):
    sleeps, outcomes = [], iter(["failed", "failed", "started"])
    monkeypatch.setattr(launch.time, "sleep", sleeps.append)
    monkeypatch.setattr(launch, "_put_job", lambda *_: None)
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-glonet-1-shard-1"}
    assert launch._start_with_retries(None, [job], arguments) == []
    assert sleeps == [180, 180] and job["name"].endswith("-r2")
