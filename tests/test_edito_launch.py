# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import argparse
import json
import sys
from pathlib import Path

import pytest
import yaml

from oceanbench.core.datetime_utils import generate_dates

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_job  # noqa: E402
import launch  # noqa: E402


@pytest.fixture(autouse=True)
def _no_lease_settle(monkeypatch):
    monkeypatch.setattr(launch, "LEASE_SETTLE_SECONDS", 0)


def _plan(**arguments):
    defaults = {"challengers": "glo12", "shards": "auto", "scope": "year", "output_prefix": "dev/benchmark/test"}
    defaults["max_runtime_hours"] = "12"
    return launch.plan(
        argparse.Namespace(
            **{**defaults, **arguments},
            run_id="7",
            job_prefix="ob-",
        )
    )


def test_start_dates_are_those_of_the_challengers():
    assert list(launch.START_DATES) == [
        date.strftime("%Y-%m-%d") for date in generate_dates("2024-01-03", "2024-12-25", 7)
    ]


def test_workflow_offers_every_challenger():
    workflow = yaml.safe_load((REPOSITORY_DIRECTORY / ".github" / "workflows" / "evaluate-on-edito.yml").read_text())
    options = workflow[True]["workflow_dispatch"]["inputs"]["challenger"]["options"]
    assert options[0] == "glonet" and options[-1] == "all"
    assert sorted(options[:-1]) == sorted(launch.available_challengers())


def test_all_leaves_out_the_reference_rows():
    names = [entry["challenger"] for entry in _plan(challengers="all")]
    assert "glonet" in names


def test_a_twelfth_degree_year_runs_in_shards_that_merge_themselves():
    (entry,) = _plan()
    shards = entry["jobs"]
    assert [job["starts"] for job in shards] == [8] * 5 + [6, 6]
    assert {job["inputs"]["MODE"] for job in shards} == {"shard"}
    assert ",".join(job["inputs"]["START_DATES"] for job in shards) == ",".join(launch.START_DATES)
    assert {job["inputs"]["LAGRANGIAN_SEEDING_START_DATE"] for job in shards} == {"2024-01-03"}
    assert {job["inputs"]["LAST_START_DATE"] for job in shards} == {"2024-12-25"}
    for job in shards:
        inputs = job["inputs"]
        assert inputs["SHARD_PREFIXES"].split(",") == [other["inputs"]["OUTPUT_PREFIX"] for other in shards]
        assert inputs["MERGE_OUTPUT_PREFIX"] == f"{entry['prefix']}/merged"
        assert inputs["COMPARE_WITH_MAIN"] == "true" and "MERGE_START_COUNT" not in inputs
        assert "WAIT_FOR_SHARDS_HOURS" not in inputs and inputs["MAX_RUNTIME_HOURS"] == "12"


@pytest.mark.parametrize(
    "challenger, sizes",
    [
        ("glo12", [8] * 5 + [6, 6]),
        ("wenhai", [2] * 26),
        ("xihe", [2] * 26),
        ("langya", [2] * 26),
        ("glonet", [18, 18, 16]),
        ("hclimrep", [12, 10, 10, 10, 10]),
        ("glo12_1_degree", [6] * 8 + [4]),
        ("glonet_1_degree", [18, 18, 16]),
    ],
)
def test_auto_shards_last_about_an_hour(challenger, sizes):
    (entry,) = _plan(challengers=challenger)
    assert [len(job["inputs"]["START_DATES"].split(",")) for job in entry["jobs"]] == sizes
    assert all(size % 2 == 0 for size in sizes[:-1])
    # Whole start date pairs: a pair of the slowest 1/12 degree challengers alone is 76 to 78 minutes.
    assert max(sizes) * launch.minutes_per_start(challenger) <= 80


def test_every_challenger_of_the_workflow_has_its_own_minutes_per_start():
    workflow = yaml.safe_load((REPOSITORY_DIRECTORY / ".github/workflows/evaluate-on-edito.yml").read_text())
    options = workflow[True]["workflow_dispatch"]["inputs"]["challenger"]["options"]
    assert {option for option in options if option != "all"} == set(launch.MINUTES_PER_START)
    assert launch.minutes_per_start("unknown_model") == max(launch.MINUTES_PER_START.values())


@pytest.mark.parametrize(
    "challenger, measured_top", [("glo12", 8.0), ("langya", 39.0), ("wenhai", 38.0), ("xihe", 38.0), ("glonet", 2.5)]
)
def test_minutes_per_start_cover_the_t10_measured_range(challenger, measured_top):
    assert launch.minutes_per_start(challenger) >= measured_top


def test_the_runtime_guard_counts_setup_and_merge():
    with pytest.raises(SystemExit):
        _plan(challengers="glonet", shards="1", max_runtime_hours="2.6")
    (entry,) = _plan(challengers="glonet", shards="1", max_runtime_hours="2.7")
    assert len(entry["jobs"]) == 1


def test_an_explicit_shard_count_overrides_auto():
    (entry,) = _plan(challengers="glonet", shards="2")
    assert [job["starts"] for job in entry["jobs"]] == [26, 26]


def test_a_quick_test_is_one_job_with_auto_shards_unless_a_start_pair_takes_an_hour():
    for challenger in ("glo12", "glonet", "glo12_1_degree"):
        (entry,) = _plan(challengers=challenger, scope="quick")
        assert [job["inputs"]["MODE"] for job in entry["jobs"]] == ["evaluate"]
    # Two shards and a merge: the quick test of the slow challengers also runs the full-year path.
    (entry,) = _plan(challengers="wenhai", scope="quick")
    assert [job["inputs"]["MODE"] for job in entry["jobs"]] == ["shard", "shard"]


def test_a_quick_test_takes_the_first_four_start_dates():
    (entry,) = _plan(scope="quick", shards="2")
    assert [job["inputs"].get("START_DATES") for job in entry["jobs"][:2]] == [
        "2024-01-03,2024-01-10",
        "2024-01-17,2024-01-24",
    ]
    assert entry["jobs"][0]["inputs"]["LAST_START_DATE"] == "2024-01-24"
    assert len(entry["jobs"]) == 2 and entry["jobs"][-1]["inputs"]["MERGE_START_COUNT"] == "4"


def test_a_one_degree_challenger_runs_in_one_job():
    (entry,) = _plan(challengers="glonet_1_degree", scope="quick")
    (job,) = entry["jobs"]
    assert (job["inputs"]["MODE"], job["inputs"]["START_COUNT"]) == ("evaluate", "4")


@pytest.mark.parametrize("prefix", ["public/x", "dev/../public", ""])
def test_outputs_stay_under_dev(prefix):
    with pytest.raises(SystemExit):
        _plan(output_prefix=prefix)


def _event(name, reason, message="", kind="Pod"):
    return {"involvedObject": {"name": name, "kind": kind}, "reason": reason, "message": message}


def test_a_job_counts_as_started_only_once_its_process_runs():
    clone = _event("ob-glo12-3-s1-ab1cd", "Started", "Started container clone-user-repository")
    process = _event("ob-glo12-3-s1-ab1cd", "Started", "Started container execute-process")
    other = _event("ob-glo12-3-s10-ab1cd", "Started", "Started container execute-process")
    assert launch.job_state([clone, other], "ob-glo12-3-s1") == "pending"
    assert launch.job_state([clone, process], "ob-glo12-3-s1") == "started"
    assert launch.job_state([clone, _event("ob-glo12-3-s1", "BackoffLimitExceeded", kind="Job")], "ob-glo12-3-s1") == (
        "failed"
    )


def test_a_pod_failed_event_is_not_fatal():
    assert launch.job_state([_event("ob-x-ab1cd", "Failed", "Error: ErrImagePull")], "ob-x") == "pending"


@pytest.mark.parametrize(
    "phases, state",
    [
        ([], "pending"),
        (["Pending"], "pending"),
        (["Running"], "running"),
        (["Failed"], "failed"),
        (["Succeeded"], "succeeded"),
    ],
)
def test_the_service_state_comes_from_its_pods(phases, state):
    assert launch.pod_state({"tasks": [{"status": {"status": phase}} for phase in phases]}) == state


def test_a_long_challenger_name_keeps_the_run_id():
    first = launch._service_name("ob-", "x" * 80, "123-1", "s1")
    second = launch._service_name("ob-", "x" * 80, "123-2", "s1")
    assert first != second and first.endswith("-123-1-s1") and len(first) <= launch.MAX_SERVICE_NAME_LENGTH


def test_every_job_reads_the_mld_store_and_runs_the_launched_commit():
    (entry,) = launch.plan(_launch_arguments(challengers="glonet", scope="quick", commit="abc123"))
    inputs = entry["jobs"][0]["inputs"]
    assert inputs["OCEANBENCH_MLD_STORE"] == launch.DEFAULT_MLD_STORE and inputs["OCEANBENCH_MLD_STORE_VERIFY"] == "1"
    assert inputs["COMMIT"] == "abc123" and entry["jobs"][0]["branch"] == "b"


def test_the_mld_store_is_a_launch_setting():
    (entry,) = launch.plan(_launch_arguments(challengers="glonet", scope="quick", mld_store="s3://b/other"))
    assert entry["jobs"][0]["inputs"]["OCEANBENCH_MLD_STORE"] == "s3://b/other"
    (entry,) = launch.plan(_launch_arguments(challengers="glonet", scope="quick", mld_store=""))
    assert "OCEANBENCH_MLD_STORE" not in entry["jobs"][0]["inputs"]
    workflow = (REPOSITORY_DIRECTORY / ".github" / "workflows" / "evaluate-on-edito.yml").read_text()
    inputs = yaml.safe_load(workflow)[True]["workflow_dispatch"]["inputs"]
    assert inputs["mld_store"]["default"] == launch.DEFAULT_MLD_STORE and "--mld-store" in workflow


def test_cleanup_deletes_a_service_only_after_its_success_object():
    entry = _plan(challengers="glo12", shards="2", scope="quick")[0]
    keys = {job["name"]: launch._success_key(entry["prefix"], job) for job in entry["jobs"]}
    assert [key.rsplit("/", 1)[1] for key in keys.values()] == ["_SHARD_DONE", "_SHARD_DONE"]


def test_a_relaunch_takes_a_new_name_within_the_length_limit():
    name = launch._service_name("ob-", "x" * 80, "12", "merge")
    retried = launch._retry_name({"name": launch._retry_name({"name": name}, 1)}, 2)
    assert retried.endswith("-r2") and "-r1" not in retried and len(retried) <= launch.MAX_SERVICE_NAME_LENGTH


def test_a_job_that_dies_on_a_new_node_is_relaunched_after_a_wait(monkeypatch):
    sleeps, outcomes = [], iter(["failed", "failed", "started"])
    monkeypatch.setattr(launch.time, "sleep", sleeps.append)
    monkeypatch.setattr(launch, "_put_job", lambda *_: None)
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-glonet-1-shard-1", "inputs": {}}
    edito = _StubEdito(states={"ob-glonet-1-shard-1": "failed", "ob-glonet-1-shard-1-r1": "failed"})
    assert launch._start_with_retries(edito, [job], arguments) == []
    assert sleeps == [180, 180] and job["name"].endswith("-r2")
    assert edito.deleted == ["ob-glonet-1-shard-1", "ob-glonet-1-shard-1-r1"]


def test_a_start_check_delete_that_raises_leaves_that_job_and_relaunches_the_others(monkeypatch):
    monkeypatch.setattr(launch.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(launch, "_put_job", lambda *_: None)
    outcomes = {"a": "failed", "b": "failed", "b-r1": "started"}
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: outcomes[n] for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    jobs = [{"name": "a", "inputs": {}}, {"name": "b", "inputs": {}}]
    edito = _UninstallEdito(["a"], launch.urllib.error.URLError("reset"), states={"a": "failed", "b": "failed"})
    launch._start_with_retries(edito, jobs, arguments)
    assert edito.deleted == ["a", "b"] and jobs[0]["state"] == launch.UNKNOWN and jobs[1]["name"] == "b-r1"


def _relaunch_check(monkeypatch, pod_state):
    """One start check for a job whose service reads as ``pod_state`` (None: HTTP 500): the job and the relaunches."""
    launched = []
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(launch, "_put_job", lambda _edito, job: launched.append(job["name"]))
    event_state = "pending" if pod_state == "pending" else "failed"
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: event_state for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="0", max_start_minutes="45"
    )
    edito = _StubEdito(services=["ob-a"], states={"ob-a": pod_state} if pod_state else {})
    if pod_state is None:

        def unreadable(name):
            raise RuntimeError("Reading the service ob-a failed with HTTP 500")

        edito.service_state = unreadable
    job = {"name": "ob-a", "inputs": {}}
    arguments.max_relaunches = "1"
    failures = launch._start_with_retries(edito, [job], arguments)
    return job, launched, edito.deleted, failures


def test_a_status_500_never_relaunches(monkeypatch):
    job, launched, deleted, failures = _relaunch_check(monkeypatch, None)
    assert (job["state"], launched, deleted, failures) == (launch.UNKNOWN, [], [], [])


def test_a_pod_pending_on_nodes_never_relaunches(monkeypatch):
    job, launched, deleted, failures = _relaunch_check(monkeypatch, "pending")
    assert (job["state"], launched, deleted, failures) == ("pending", [], [], [])


def test_a_failed_clone_is_deleted_then_relaunched(monkeypatch):
    order = []
    monkeypatch.setattr(_StubEdito, "call", lambda self, m, p, b=None: order.append(m) or (200, {}))
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(launch, "_put_job", lambda _edito, job: order.append("PUT " + job["name"]))
    outcomes = iter(["failed", "started"])
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="1", max_start_minutes="45"
    )
    job = {"name": "ob-a", "inputs": {}}
    assert launch._start_with_retries(_StubEdito(states={"ob-a": "failed"}), [job], arguments) == []
    assert order == ["DELETE", "PUT ob-a-r1"] and job["dead_names"] == ["ob-a"]


def test_a_status_read_that_fails_on_the_server_is_tried_again(monkeypatch):
    sleeps, answers, calls = [], iter([(500, "error"), (0, "reset"), (200, {"status": "deployed"})]), []
    monkeypatch.setattr(launch.time, "sleep", sleeps.append)
    edito = launch.Edito.__new__(launch.Edito)
    monkeypatch.setattr(edito, "_call_once", lambda *args: calls.append(args) or next(answers), raising=False)
    assert edito.service_status("ob-a") == "deployed"
    assert sleeps == list(launch.GET_RETRY_SECONDS[:2]) and len(calls) == 3


def test_a_put_is_not_tried_again_on_a_server_error(monkeypatch):
    sleeps = []
    monkeypatch.setattr(launch.time, "sleep", sleeps.append)
    edito = launch.Edito.__new__(launch.Edito)
    monkeypatch.setattr(edito, "_call_once", lambda *args: (500, "error"), raising=False)
    assert edito.call("PUT", "/my-lab/app", {}) == (500, "error") and sleeps == []


def test_a_status_never_read_is_a_warning_not_a_failure(monkeypatch, capsys):
    class _Unreadable:
        def service_status(self, name):
            return "HTTP 500"

        def events(self, seconds):
            return []

    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    arguments = argparse.Namespace(
        verify_minutes="0", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-glonet-1-shard-1", "inputs": {}}
    assert launch._start_with_retries(_Unreadable(), [job], arguments) == []
    assert job["state"] == launch.UNKNOWN and "check it with action report" in capsys.readouterr().out


def test_a_status_read_later_in_the_check_replaces_unknown(monkeypatch):
    class _Late:
        answers = iter(["HTTP 503", "deployed"])

        def service_status(self, name):
            return next(self.answers)

        def events(self, seconds):
            return [{"involvedObject": {"name": "ob-a-x1y2z"}, "reason": "Started", "message": "process"}]

    assert launch.verify_started(_Late(), ["ob-a"], 1) == {"ob-a": "started"}


class _StubS3:
    """An in-memory bucket with the calls launch.py makes."""

    def __init__(self, objects=None, times=None):
        self.objects = dict(objects or {})
        self.times = dict(times or {})

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        import datetime

        keys = sorted(key for key in self.objects if key.startswith(Prefix))[:MaxKeys]
        stamp = lambda key: datetime.datetime.fromtimestamp(self.times.get(key, 0.0), datetime.timezone.utc)  # noqa
        return {"KeyCount": len(keys), "Contents": [{"Key": key, "LastModified": stamp(key)} for key in keys]}

    def get_paginator(self, _name):
        stub = self

        class _Paginator:
            def paginate(self, Bucket, Prefix):
                yield stub.list_objects_v2(Bucket, Prefix)

        return _Paginator()

    def get_object(self, Bucket, Key):
        import io

        return {"Body": io.BytesIO(self.objects[Key])}

    def delete_object(self, Bucket, Key, **_):
        self.objects.pop(Key, None)

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **_):
        if IfNoneMatch == "*" and Key in self.objects:
            raise RuntimeError("An error occurred (PreconditionFailed)")
        self.objects[Key] = Body


class _StubEdito:
    def __init__(self, services=(), quota=(128.0, 512.0), states=None, room=(1000, 1000)):
        self.deleted, self.launched, self.quota_spec = [], [], quota
        self._services = list(services)
        self.states = dict(states or {})
        self.free_room = room

    def room(self):
        return self.free_room

    def service_state(self, name):
        return self.states.get(name, "running" if name in self._services else "missing")

    def services(self):
        return [{"id": name} for name in self._services]

    def quota(self):
        return self.quota_spec

    def call(self, method, path, body=None):
        if method == "DELETE":
            self.deleted.append(path.rsplit("=", 1)[1])
        return 200, {}


def _cleanup_bucket(*extra):
    entry = _plan(challengers="glo12", shards="2", scope="quick")[0]
    s3 = _StubS3()
    launch._write_manifest(s3, entry)
    shard_1 = entry["jobs"][0]["inputs"]["OUTPUT_PREFIX"]
    s3.objects[f"{shard_1}/_SHARD_DONE"] = b"{}"
    for key in extra:
        s3.objects[f"{entry['prefix']}/{key}"] = b"{}"
    return entry, s3


def _cleanup(monkeypatch, entry, s3, state="succeeded"):
    names = [job["name"] for job in entry["jobs"]]
    edito = _StubEdito(services=names, states={name: state for name in names})
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: edito)
    launch.cleanup(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    return edito.deleted


def test_cleanup_deletes_the_services_only_once_the_merge_is_written(monkeypatch):
    entry, s3 = _cleanup_bucket()
    assert _cleanup(monkeypatch, entry, s3) == []
    entry, s3 = _cleanup_bucket("merged/comparison-with-main.md")
    assert _cleanup(monkeypatch, entry, s3) == [job["name"] for job in entry["jobs"]]


def test_cleanup_keeps_the_last_shard_while_it_merges(monkeypatch):
    entry, s3 = _cleanup_bucket()
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    assert _cleanup(monkeypatch, entry, s3, state="running") == []
    assert _cleanup(monkeypatch, entry, s3) == []


def test_cleanup_keeps_every_service_of_a_failed_merge(monkeypatch):
    entry, s3 = _cleanup_bucket("_MERGE_FAILED")
    assert _cleanup(monkeypatch, entry, s3) == []


def test_cleanup_of_a_cancelled_run_deletes_every_service_running_or_not(monkeypatch):
    entry, s3 = _cleanup_bucket()
    names = [job["name"] for job in entry["jobs"]]
    edito = _StubEdito(services=names, states={names[0]: "running", names[1]: "failed"})
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: edito)
    arguments = launch._parser().parse_args(
        ["cleanup", "--cancelled", "--output-prefix", "dev/benchmark/test", "--run-number", "7"]
    )
    launch.cleanup(arguments)
    assert edito.deleted == names


def _cancel(monkeypatch, s3, edito, run_number):
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: edito)
    command = ["cleanup", "--cancelled", "--output-prefix", "dev/benchmark/test"]
    launch.cleanup(launch._parser().parse_args([*command, "--run-number", run_number] if run_number else command))


def test_a_cancelled_run_deletes_only_its_own_services_and_leaves_the_waiting_board(monkeypatch):
    entry, s3 = _cleanup_bucket()
    names = [job["name"] for job in entry["jobs"]]
    board = launch._board_key("dev/benchmark/test")
    s3.objects[board] = b"{}"
    # Another run on the same output prefix (run 8) is cancelled: the services of run 7 stay, and its board entry.
    edito = _StubEdito(services=names)
    _cancel(monkeypatch, s3, edito, "8")
    assert edito.deleted == [] and board in s3.objects
    with pytest.raises(SystemExit):
        _cancel(monkeypatch, s3, edito, "")
    _cancel(monkeypatch, s3, edito, "7")
    assert edito.deleted == names and board not in s3.objects


def test_the_cleanup_on_cancel_uses_the_prefix_of_the_launch_and_its_run_number():
    workflow = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text())
    step = workflow["jobs"]["cleanup-on-cancel"]["steps"][-1]
    assert step["env"]["OUTPUT_PREFIX"].startswith("${{ needs.evaluate-on-edito.outputs.output_prefix ||")
    assert step["env"]["RUN_NUMBER"] == "${{ github.run_number }}" and '--run-number "$RUN_NUMBER"' in step["run"]


class _UninstallEdito(_StubEdito):
    """EDITO whose DELETE answers ``answer`` (a status and payload, or an exception) for the names in ``broken``."""

    def __init__(self, broken, answer, **kwargs):
        super().__init__(**kwargs)
        self.broken, self.answer = broken, answer

    def call(self, method, path, body=None):
        if method == "DELETE" and path.rsplit("=", 1)[1] in self.broken:
            self.deleted.append(path.rsplit("=", 1)[1])
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer
        return super().call(method, path, body)


@pytest.mark.parametrize("answer", [(200, {"success": False}), (500, {}), OSError("reset")])
def test_a_cancelled_cleanup_whose_delete_fails_goes_on_then_ends_red(monkeypatch, answer):
    entry, s3 = _cleanup_bucket()
    names = [job["name"] for job in entry["jobs"]]
    edito = _UninstallEdito([names[0]], answer, services=names)
    with pytest.raises(SystemExit, match=names[0]):
        _cancel(monkeypatch, s3, edito, "7")
    assert edito.deleted == names


def test_a_delete_answered_200_with_success_false_is_a_failed_uninstall():
    assert launch._delete_service(_UninstallEdito(["x"], (200, {"success": False})), "x") == launch.UNINSTALL_FAILED
    assert launch._delete_service(_UninstallEdito(["x"], (200, {"path": "x", "success": True})), "x") == 200
    assert launch._delete_service(_StubEdito(), "x") == 200


def test_report_gathers_comparisons_and_names_failed_shards(monkeypatch, tmp_path):
    base = "dev/benchmark/test"
    s3 = _StubS3(
        {
            f"{base}/glonet/merged/comparison-with-main.md": b"### glonet compared with main\n",
            f"{base}/glo12/shards/shard-2/_SHARD_FAILED": b"{}",
        }
    )
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    launch.report(argparse.Namespace(output_prefix=base, project="p", region="r"))
    text = summary.read_text()
    assert "1 challengers done" in text and "### glonet compared with main" in text
    assert "glo12/shards/shard-2/_SHARD_FAILED" in text


def _launch_arguments(**arguments):
    defaults = {
        "challengers": "all",
        "shards": "auto",
        "scope": "year",
        "output_prefix": "dev/benchmark/test",
        "run_id": "7-1",
        "job_prefix": "ob-",
        "max_runtime_hours": "12",
        "project": "p",
        "region": "r",
        "repository": "x",
        "branch": "b",
    }
    return argparse.Namespace(**{**defaults, **arguments})


def _run_launch(monkeypatch, edito, s3, **arguments):
    launched = []
    monkeypatch.setattr(launch, "Edito", lambda *_: edito)
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "_put_job", lambda _edito, job: launched.append(job["name"]))
    monkeypatch.setattr(launch, "_start_with_retries", lambda _edito, jobs, _arguments, _on_change=None, **_k: [])
    monkeypatch.setattr(launch, "_summary", lambda *_: None)
    launch.launch(_launch_arguments(**arguments))
    return launched


def test_all_launches_every_job_beyond_the_free_quota_and_succeeds(monkeypatch):
    s3 = _StubS3()
    launched = _run_launch(monkeypatch, _StubEdito(quota=(64.0, 512.0)), s3)
    planned = launch.plan(_launch_arguments())
    assert launched == [job["name"] for entry in planned for job in entry["jobs"]]
    assert len(launched) * launch.JOB_CPU_COUNT > 64
    assert all(key.endswith(("_LAUNCH_CLAIM", "_services.json", "_planned.json")) for key in s3.objects)


@pytest.mark.parametrize("quota", [(4.0, 512.0), (128.0, 20.0)])
def test_only_a_job_larger_than_the_whole_quota_is_refused(monkeypatch, quota):
    with pytest.raises(SystemExit, match="whole project quota"):
        _run_launch(monkeypatch, _StubEdito(quota=quota), _StubS3(), challengers="glonet")


START_ARGUMENTS = {"verify_minutes": "1", "relaunch_wait_minutes": "0", "max_relaunches": "1", "max_start_minutes": "5"}


def test_a_launch_failure_is_recorded_in_the_manifest_not_raised(monkeypatch):
    class _Broken(_StubEdito):
        def call(self, method, path, body=None):
            return 500, {"detail": "boom"}

    s3 = _StubS3()
    monkeypatch.setattr(launch, "Edito", lambda *_: _Broken())
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "verify_started", lambda *_: pytest.fail("a failed launch is not watched"))
    monkeypatch.setattr(launch, "_summary", lambda *_: None)
    monkeypatch.setattr(launch, "_launch_body", lambda *_: {})
    with pytest.raises(SystemExit, match="launch failed"):
        launch.launch(_launch_arguments(challengers="glonet", scope="quick", **START_ARGUMENTS))
    manifest = json.loads(s3.objects["dev/benchmark/test/glonet/_services.json"])
    assert [job["state"] for job in manifest["jobs"]] == [launch.LAUNCH_FAILED]


def test_a_connection_reset_on_a_launch_call_does_not_stop_the_other_challengers(monkeypatch):
    import urllib.error

    puts = []

    class _Resetting(_StubEdito):
        def call(self, method, path, body=None):
            if method == "PUT":
                puts.append(path)
                if len(puts) == 1:
                    raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
            return 200, {}

    checked = []
    s3 = _StubS3()
    monkeypatch.setattr(launch, "Edito", lambda *_: _Resetting())
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "_start_with_retries", lambda _e, jobs, *_a, **_k: checked.extend(jobs) or [])
    monkeypatch.setattr(launch, "_summary", lambda *_: None)
    monkeypatch.setattr(launch, "_launch_body", lambda *_: {})
    launch.launch(_launch_arguments(challengers="glonet,xihe", scope="quick", **START_ARGUMENTS))
    manifests = [json.loads(s3.objects[f"dev/benchmark/test/{c}/_services.json"]) for c in ("glonet", "xihe")]
    states = [job.get("state") for manifest in manifests for job in manifest["jobs"]]
    # The reset job stays unknown for the start check; every other job of both challengers was still launched.
    assert len(puts) == len(states) == len(checked) == 3
    assert states.count(launch.UNKNOWN) == 1, states


def test_a_job_refused_by_edito_for_the_quota_is_recorded_not_fatal(monkeypatch):
    class _Refusing(_StubEdito):
        def call(self, method, path, body=None):
            return 403, {"detail": 'pods "x" is forbidden: exceeded quota: project-quota'}

    s3 = _StubS3()
    monkeypatch.setattr(launch, "Edito", lambda *_: _Refusing())
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "verify_started", lambda *_: pytest.fail("a refused job is not watched"))
    monkeypatch.setattr(launch, "_summary", lambda *_: None)
    monkeypatch.setattr(launch, "_launch_body", lambda *_: {})
    launch.launch(_launch_arguments(challengers="glonet", scope="quick", **START_ARGUMENTS))
    manifest = json.loads(s3.objects["dev/benchmark/test/glonet/_services.json"])
    assert [job["state"] for job in manifest["jobs"]] == [launch.QUOTA_REFUSED]
    assert manifest["version"] == 2 and manifest["jobs"][0]["inputs"]["CHALLENGER"] == "glonet"


def test_a_job_waiting_for_quota_is_queued_not_failed(monkeypatch):
    blocked = _event("ob-x", "FailedCreate", 'Error creating: pods "ob-x-ab1cd" is forbidden: exceeded quota: q')
    assert launch.job_state([blocked], "ob-x") == "queued"
    assert launch.job_state([blocked, _event("ob-x-ab1cd", "Started", "container execute-process")], "ob-x") == (
        "started"
    )
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: "queued" for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-x"}
    assert launch._start_with_retries(None, [job], arguments) == [] and job["state"] == "queued"


def test_the_summary_shows_queued_jobs(monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    job = {"name": "ob-x", "state": "queued", "inputs": {"MODE": "evaluate", "OUTPUT_PREFIX": "dev/x"}}
    launch._summary(_launch_arguments(), [], [("glonet", job)], [])
    assert "queued (waiting for quota)" in summary.read_text()


def test_a_claimed_prefix_is_refused(monkeypatch):
    s3 = _StubS3({"dev/benchmark/test/glonet/_LAUNCH_CLAIM": b"run 6\n"})
    with pytest.raises(SystemExit):
        _run_launch(monkeypatch, _StubEdito(), s3, challengers="glonet")


def test_a_racing_launch_loses_the_conditional_claim():
    s3 = _StubS3()
    assert launch._claim(s3, "dev/x/glonet", "1")
    s3.objects.clear()
    s3.objects["dev/x/glonet/_LAUNCH_CLAIM"] = b"run 2\n"
    assert not launch._claim(s3, "dev/x/glonet", "1")


def test_a_twelfth_degree_year_in_one_job_is_refused():
    with pytest.raises(SystemExit, match="choose more shards"):
        _plan(challengers="langya", shards="1")


@pytest.mark.parametrize("prefix", ["ob_", "1ob-", "a-very-long-prefix-"])
def test_job_prefix_is_validated(prefix):
    assert launch.job_prefix(" OB- ") == "ob-"
    with pytest.raises(SystemExit):
        launch.job_prefix(prefix)


def test_relaunched_and_dead_names_are_in_the_manifest():
    entry = _plan(challengers="glonet", scope="quick")[0]
    entry["jobs"][0]["dead_names"] = ["ob-glonet-7-all"]
    entry["jobs"][0]["name"] = "ob-glonet-7-all-r1"
    s3 = _StubS3()
    launch._write_manifest(s3, entry)
    (job,) = launch.read_manifest(s3, "dev/benchmark/test/glonet/_services.json")["jobs"]
    assert (job["dead_names"], job["name"]) == (["ob-glonet-7-all"], "ob-glonet-7-all-r1")


def test_a_job_still_pending_is_a_warning_not_a_failure(monkeypatch, capsys):
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: "pending" for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    assert launch._start_with_retries(None, [{"name": "ob-x"}], arguments) == []
    assert "warning" in capsys.readouterr().out


def test_a_relaunch_at_start_overwrites_the_failed_marker_of_its_first_attempt(monkeypatch):
    states = iter([{"ob-x": "failed"}, {"ob-x-r1": "started"}])
    monkeypatch.setattr(launch, "verify_started", lambda _edito, _names, _minutes: next(states))
    monkeypatch.setattr(launch.time, "sleep", lambda _s: None)
    put = []
    monkeypatch.setattr(launch, "_put_job", lambda _e, job: put.append(dict(job["inputs"])))
    arguments = argparse.Namespace(
        verify_minutes="1", relaunch_wait_minutes="0", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-x", "inputs": {"MODE": "shard"}}
    assert launch._start_with_retries(_StubEdito(states={"ob-x": "failed"}), [job], arguments) == []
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
    monkeypatch.setattr(launch, "job_state", lambda events, _name: captured.append(len(events)) or "pending")
    clock = iter([0.0, 0.0, 10.0, 20.0, 999.0])
    monkeypatch.setattr(launch.time, "monotonic", lambda: next(clock))
    launch.verify_started(_Edito(), ["ob-x"], 1)
    assert captured and set(captured) == {1}


def test_quota_memory_units():
    assert launch._gibibytes("512Gi") == 512 and launch._gibibytes("1024Mi") == 1


def _resume_bucket(now):
    """A glo12 quick test in 2 shards launched 4 h ago: shard 1 done, shard 2 killed without a marker."""
    entry = _plan(challengers="glo12", shards="2", scope="quick")[0]
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="feature")
    s3 = _StubS3()
    entry["launched_at"] = now - 4 * 3600
    launch._write_manifest(s3, entry)
    manifest_key = f"{entry['prefix']}/_services.json"
    shard_1, shard_2 = (job["inputs"]["OUTPUT_PREFIX"] for job in entry["jobs"])
    s3.objects.update({f"{shard_1}/_SHARD_DONE": b"{}", f"{shard_2}/_SHARD_HEARTBEAT": b"{}"})
    s3.times.update({manifest_key: now - 4 * 3600, f"{shard_2}/_SHARD_HEARTBEAT": now - 2 * 3600})
    return entry, s3, manifest_key


def _resume(monkeypatch, s3, services=(), states=None):
    put = []
    edito = _StubEdito(services=services, states=states)
    monkeypatch.setattr(launch, "Edito", lambda *_: edito)
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "_put_job", lambda _e, job: put.append((dict(job), job["branch"])))
    monkeypatch.setattr(launch, "_start_with_retries", lambda _e, jobs, _a, _on_change=None, **_k: [])
    launch.resume(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    return put


def test_resume_relaunches_a_dead_shard_with_its_inputs_and_a_new_name(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    original = dict(entry["jobs"][1])
    ((job, branch),) = _resume(monkeypatch, s3, services=[original["name"]], states={original["name"]: "failed"})
    assert job["name"] == original["name"] + "-r1" and branch == "feature"
    assert job["inputs"] == {**original["inputs"], "OVERWRITE": "true"}
    _, resumed = launch.read_manifest(s3, manifest_key)["jobs"]
    assert resumed["name"] == job["name"] and resumed["dead_names"] == [original["name"]]


def test_resume_never_relaunches_a_pending_or_running_pod(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    name, prefix = entry["jobs"][1]["name"], entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    # Queued for hours with no heartbeat, or running with a heartbeat stopped 2 h ago: both may still write.
    assert _resume(monkeypatch, s3, services=[name], states={name: "pending"}) == []
    assert _resume(monkeypatch, s3, services=[name]) == []
    s3.objects[f"{prefix}/_SHARD_FAILED"] = b"{}"
    assert _resume(monkeypatch, s3, services=[name]) == []


def test_resume_relaunches_a_dead_shard_while_its_siblings_run(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    shard_1, shard_2 = entry["jobs"]
    s3.objects.pop(f"{shard_1['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE")
    ((job, _),) = _resume(monkeypatch, s3, services=[shard_1["name"]])
    assert job["name"] == shard_2["name"] + "-r1"


def test_resume_relaunches_a_failed_shard(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    name, prefix = entry["jobs"][1]["name"], entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    s3.objects[f"{prefix}/_SHARD_FAILED"] = b"{}"
    ((job, _),) = _resume(monkeypatch, s3, services=[name], states={name: "succeeded"})
    assert job["name"] == name + "-r1"


def test_a_heartbeat_older_than_the_launch_is_not_this_attempt():
    s3 = _StubS3({"p/_SHARD_HEARTBEAT": b"{}"}, {"p/_SHARD_HEARTBEAT": 100.0})
    assert launch.dead_shard_reason(s3, launch.BUCKET, "p", now=200.0, launched_at=150.0) == ""


def _merge_inputs_pass_the_job_runner(inputs):
    import job_runner

    environment = {**inputs, "AWS_S3_ENDPOINT": "s3.example.org", "AWS_ACCESS_KEY_ID": "key"}
    settings = job_runner.settings_from_environment(environment)
    job_runner.validate(settings, environment)
    return settings


@pytest.mark.parametrize("failed", [False, True])
def test_resume_relaunches_a_stalled_or_failed_merge(monkeypatch, failed):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    if failed:
        # Where job_runner.merge_if_last writes it: next to the merge claim, in the challenger prefix.
        s3.objects[f"{entry['prefix']}/_MERGE_FAILED"] = b"{}"
    ((job, _),) = _resume(monkeypatch, s3)
    assert job["inputs"]["MODE"] == "merge" and job["inputs"]["OVERWRITE"] == "true"
    assert job["success_key"] == f"{entry['prefix']}/merged/comparison-with-main.md"
    assert f"{entry['prefix']}/_MERGE_FAILED" not in s3.objects
    assert len(launch.read_manifest(s3, manifest_key)["jobs"]) == 3
    settings = _merge_inputs_pass_the_job_runner(job["inputs"])
    assert settings.mode == "merge" and settings.output_prefix == f"{entry['prefix']}/merged"
    assert settings.shard_prefixes == tuple(shard["inputs"]["OUTPUT_PREFIX"] for shard in entry["jobs"])


def test_the_merge_job_inputs_match_the_merge_of_the_last_shard():
    import job_runner

    (entry,) = _plan(challengers="glo12", shards="2", scope="quick")
    shard_inputs = entry["jobs"][0]["inputs"]
    environment = {**shard_inputs, "AWS_S3_ENDPOINT": "s3.example.org", "AWS_ACCESS_KEY_ID": "key"}
    from_shard = job_runner.merge_settings(job_runner.settings_from_environment(environment))
    resumed = _merge_inputs_pass_the_job_runner(launch.merge_job_inputs(shard_inputs))
    assert resumed.start_count == from_shard.start_count and resumed.start_dates == from_shard.start_dates
    assert (resumed.output_prefix, resumed.shard_prefixes) == (from_shard.output_prefix, from_shard.shard_prefixes)


def test_a_failed_merge_job_is_relaunched_as_any_job(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    _resume(monkeypatch, s3)
    ((job, _),) = _resume(monkeypatch, s3, services=[], states={})
    assert job["name"].endswith("-merge-r1") and len(launch.read_manifest(s3, manifest_key)["jobs"]) == 3


def test_resume_does_not_relaunch_a_merge_while_the_last_shard_runs(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    done = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.objects[done], s3.times[done] = b"{}", now - 60
    assert _resume(monkeypatch, s3) == []


@pytest.mark.parametrize("beat_age, relaunched", [(5, False), (45, True)])
def test_the_merge_is_judged_by_its_own_heartbeat_not_the_shard_services(monkeypatch, beat_age, relaunched):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    done = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.objects[done], s3.times[done] = b"{}", now - 3 * 3600
    s3.objects[f"{entry['prefix']}/_MERGE_CLAIM"] = b"{}"
    s3.times[f"{entry['prefix']}/_MERGE_CLAIM"] = now - 3 * 3600
    beat = f"{entry['prefix']}/merged-heartbeat/_SHARD_HEARTBEAT"
    s3.objects[beat], s3.times[beat] = b"{}", now - beat_age * 60
    # the shard services read as unread or podless forever: they no longer block the merge
    put = _resume(monkeypatch, s3, states={job["name"]: "pending" for job in entry["jobs"]})
    assert bool(put) == relaunched


def test_a_merge_claim_without_heartbeat_waits_for_the_job_runtime(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    done = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.objects[done], s3.times[done] = b"{}", now - 3 * 3600
    claim = f"{entry['prefix']}/_MERGE_CLAIM"
    s3.objects[claim], s3.times[claim] = b"{}", now - 3 * 3600
    assert _resume(monkeypatch, s3) == []
    s3.times[claim] = now - 14 * 3600
    assert len(_resume(monkeypatch, s3)) == 1


def test_a_setup_failure_marker_is_relaunched_under_the_start_budget(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": "setup: failed before job_runner.py"}).encode()
    _pass(monkeypatch, s3, _PutEdito())
    job = _shard_2(s3, manifest_key)
    assert job["name"].endswith("-r1") and job.get("start_relaunches") == 1
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": "evaluation error"}).encode()
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []


def test_a_timed_out_shard_is_reported_not_relaunched(monkeypatch, capsys):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": "timeout: failed in stage x: TimeoutError"}).encode()
    for watch_cap in (launch.MAX_WATCH_RELAUNCHES, None):
        edito = _PutEdito()
        _pass(monkeypatch, s3, edito, watch_cap)
        assert edito.put_names == [] and not _shard_2(s3, manifest_key)["name"].endswith("-r1")
        assert "timeout: rerun with more shards" in capsys.readouterr().out
    rows, state = launch.run_state(s3, _StubEdito(), "dev/benchmark/test")
    assert state == "ended" and "failed" in rows[0][1]


def _setup_marker(s3, prefix, message):
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": f"setup: {message}"}).encode()


def test_a_repeated_setup_failure_stops_at_once(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    _setup_marker(s3, prefix, "failed in stage pip install: CalledProcessError")
    _pass(monkeypatch, s3, _PutEdito())
    assert _shard_2(s3, manifest_key)["name"].endswith("-r1")
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    rows, state = launch.run_state(s3, _StubEdito(), "dev/benchmark/test")
    assert state == "ended"


def test_setup_failures_are_relaunched_twice_at_most(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    del s3.objects[f"{prefix}/_SHARD_HEARTBEAT"]
    for attempt in range(launch.MAX_SETUP_RELAUNCHES + 1):
        _setup_marker(s3, prefix, f"failed in stage clone: error {attempt}")
        edito = _PutEdito()
        _pass(monkeypatch, s3, edito)
        assert bool(edito.put_names) == (attempt < launch.MAX_SETUP_RELAUNCHES)
    assert len(_shard_2(s3, manifest_key)["setup_failures"]) == launch.MAX_SETUP_RELAUNCHES


@pytest.mark.parametrize(
    "message, relaunched",
    [("setup: failed in stage fetch shards: EndpointConnectionError", True), ("timeout: x", False)],
)
def test_a_merge_setup_failure_is_relaunched_and_a_timeout_reported(monkeypatch, message, relaunched):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    s3.objects[f"{entry['prefix']}/_MERGE_FAILED"] = json.dumps({"message": message}).encode()
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert bool(edito.put_names) == relaunched
    assert (f"{entry['prefix']}/_MERGE_FAILED" not in s3.objects) == relaunched
    if relaunched:
        assert launch.read_manifest(s3, manifest_key)["merge_setup_failures"] == [message]


def test_resume_of_a_merge_job_clears_its_stale_failed_marker(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    _resume(monkeypatch, s3)
    failed = f"{entry['prefix']}/_MERGE_FAILED"
    s3.objects[failed] = json.dumps({"message": "failed in stage merge: ValueError"}).encode()
    ((job, _),) = _resume(monkeypatch, s3)
    assert job["inputs"]["MODE"] == "merge" and job["name"].endswith("-r1")
    assert failed not in s3.objects


def test_went_stale_reads_the_heartbeat_time_as_utc(monkeypatch):
    s3 = _StubS3()
    job = {"name": "j", "inputs": {"MODE": "shard", "OUTPUT_PREFIX": "dev/x/shard-1"}}
    key = f"{launch.heartbeat_prefix('shard', 'dev/x/shard-1')}/diagnostics/j/heartbeat.txt"
    stamp = launch.time.strftime("%Y-%m-%dT%H:%M:%SZ", launch.time.gmtime(launch.time.time() - 60))
    s3.objects[key] = f"{stamp}\tbeat".encode()
    assert not launch._went_stale(s3, job)
    monkeypatch.setattr(
        launch.time,
        "time",
        lambda: launch.calendar.timegm(launch.time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")) + 3600 * 24,
    )
    assert launch._went_stale(s3, job)


def test_resume_saves_the_names_of_its_retries(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)

    def retried(_e, jobs, _a, on_change=None, **_k):
        jobs[0]["name"] += "-again"
        on_change()
        return []

    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito())
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "_put_job", lambda _e, job: None)
    monkeypatch.setattr(launch, "_start_with_retries", retried)
    launch.resume(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    assert launch.read_manifest(s3, manifest_key)["jobs"][1]["name"].endswith("-again")


def test_a_service_absent_from_the_list_is_missing(monkeypatch):
    edito = launch.Edito.__new__(launch.Edito)
    monkeypatch.setattr(edito, "call", lambda *_a, **_k: (500, {}), raising=False)
    monkeypatch.setattr(edito, "services", lambda: [{"id": "other"}], raising=False)
    assert edito.service_state("gone") == "missing"
    monkeypatch.setattr(edito, "services", lambda: [{"id": "gone"}], raising=False)
    with pytest.raises(RuntimeError):
        edito.service_state("gone")


def test_resume_takes_the_next_retry_number(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    _resume(monkeypatch, s3)
    s3.times[manifest_key] = now - 4 * 3600
    ((job, _),) = _resume(monkeypatch, s3)
    assert job["name"].endswith("-r2")
    assert len(launch.read_manifest(s3, manifest_key)["jobs"][1]["dead_names"]) == 2


def test_report_lists_dead_shards_and_suggests_resume(monkeypatch, tmp_path):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito(services=[entry["jobs"][1]["name"]]))
    launch.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    text = summary.read_text()
    assert entry["jobs"][1]["name"] in text and "last heartbeat 120 min ago" in text and "never touches" in text
    assert entry["jobs"][0]["name"] not in text
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito())
    launch.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    assert "ended without success" in summary.read_text() and "launches them again now" in summary.read_text()


def test_report_names_a_failed_merge(monkeypatch, tmp_path):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    s3.objects[f"{entry['prefix']}/_MERGE_FAILED"] = b"{}"
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito())
    with pytest.raises(SystemExit):
        launch.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    assert f"`{entry['prefix']}` (failed)" in summary.read_text()


def test_retries_of_long_names_do_not_collide():
    names = {
        launch._retry_name({"name": "x", "name_parts": ["ob-", "y" * 80, run_id, "s1"]}, 1)
        for run_id in ("123-1", "123-2")
    }
    assert len(names) == 2 and all(name.endswith("-s1-r1") for name in names)
    assert all(len(name) <= launch.MAX_SERVICE_NAME_LENGTH for name in names)


def test_an_expired_token_is_refreshed_once(monkeypatch):
    import io
    import urllib.error

    tokens, calls = iter(["t1", "t2"]), []

    def urlopen(request, timeout=None):
        if request.full_url == launch.AUTH_URL:
            return io.BytesIO(json.dumps({"access_token": next(tokens)}).encode())
        calls.append(request.headers["Authorization"])
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 401, "expired", {}, io.BytesIO(b""))
        response = io.BytesIO(b"{}")
        response.status = 200
        return response

    monkeypatch.setenv("EDITO_OFFLINE_TOKEN", "offline")
    monkeypatch.setattr(launch.urllib.request, "urlopen", urlopen)
    assert launch.Edito("p", "r").call("GET", "/my-lab/quota") == (200, {})
    assert calls == ["Bearer t1", "Bearer t2"]


def test_friendly_name_names_the_launcher():
    assert launch.friendly_name("ob-glonet-3-1-s2", "Murkyy") == "ob-glonet-3-1-s2 by Murkyy"
    assert launch.friendly_name("ob-glonet-3-1-s2", "a b<script>") == "ob-glonet-3-1-s2 by abscript"
    assert launch.friendly_name("ob-glonet-3-1-s2", "") == "ob-glonet-3-1-s2"


def test_a_region_reaches_every_job_and_gets_its_own_prefix():
    for region, folder in (("global", "dev/benchmark/test/glonet"), ("ibi", "dev/benchmark/test/ibi/glonet")):
        planned = launch.plan(_launch_arguments(challengers="glonet", evaluation_region=region))
        assert planned[0]["prefix"] == folder
        jobs = planned[0]["jobs"]
        assert len(jobs) > 1 and all(job["inputs"]["REGION"] == region for job in jobs)
        assert all(job["inputs"]["OUTPUT_PREFIX"].startswith(folder + "/shards/") for job in jobs)
        assert jobs[0]["inputs"]["MERGE_OUTPUT_PREFIX"] == folder + "/merged"


def test_report_shows_how_many_relaunches_each_job_needed(monkeypatch, tmp_path):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    name = entry["jobs"][1]["name"]
    entry["jobs"][1].update(name=name + "-r3", dead_names=[name, name + "-r1", name + "-r2"])
    launch._write_manifest(s3, entry)
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito(states={name + "-r3": "pending"}))
    launch.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    assert f"`{name}-r3` 3" in summary.read_text() and "still in progress" in summary.read_text()


def test_a_running_pod_is_never_relaunched_even_if_an_event_says_failed(monkeypatch):
    job, launched, deleted, failures = _relaunch_check(monkeypatch, "running")
    assert (job["state"], launched, deleted, failures) == ("started", [], [], [])


def test_a_relaunched_shard_starts_from_an_empty_prefix(monkeypatch):
    import edito_job

    s3 = _StubS3(
        {
            "dev/t/glo12/shards/shard-1/_SHARD_FAILED": b"{}",
            "dev/t/glo12/shards/shard-1/_SHARD_HEARTBEAT": b"",
            "dev/t/glo12/shards/shard-1/results/2024-01-03.json": b"partial",
            "dev/t/glo12/shards/shard-10/results/2024-01-03.json": b"other shard",
        }
    )
    monkeypatch.setattr(edito_job, "_s3_client", lambda: s3)
    edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-1")
    assert list(s3.objects) == ["dev/t/glo12/shards/shard-10/results/2024-01-03.json"]


@pytest.mark.parametrize("prefix", ["public", "public/x/shards/shard-1", "dev", "dev/t/glo12", "dev/../shards/shard-1"])
def test_clearing_refuses_a_prefix_that_is_not_a_dev_shard(monkeypatch, prefix):
    import edito_job

    s3 = _StubS3({f"{prefix}/file": b"x"})
    monkeypatch.setattr(edito_job, "_s3_client", lambda: s3)
    with pytest.raises(SystemExit, match="Refusing"):
        edito_job.clear_shard_output("bucket", prefix)
    assert f"{prefix}/file" in s3.objects


@pytest.mark.parametrize("marker", ["_SHARD_DONE", "_SHARD_HEARTBEAT"])
def test_clearing_refuses_a_done_shard_or_one_another_job_writes(monkeypatch, marker):
    import edito_job

    key = f"dev/t/glo12/shards/shard-1/{marker}"
    s3 = _StubS3({key: b"{}"}, times={key: launch.time.time() - 60})
    monkeypatch.setattr(edito_job, "_s3_client", lambda: s3)
    with pytest.raises(SystemExit, match="Refusing"):
        edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-1")
    assert key in s3.objects


def test_resume_leaves_a_shard_that_finished_since_the_listing(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    job = entry["jobs"][1]

    class _FinishesWhileRead(_StubEdito):
        def service_state(self, name):
            s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
            return "succeeded"

    put = []
    monkeypatch.setattr(launch, "Edito", lambda *_: _FinishesWhileRead(services=[job["name"]]))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "_put_job", lambda _e, relaunched: put.append(relaunched["name"]))
    monkeypatch.setattr(launch, "_start_with_retries", lambda _e, jobs, _a, _on_change=None, **_k: [])
    launch.resume(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    assert put == []


def test_launch_refuses_a_prefix_that_holds_a_previous_run():
    s3 = _StubS3({f"dev/t/glo12/{launch.SERVICES_FILE_NAME}": b"{}"})
    assert launch._claim(s3, "dev/t/glo12", "2") is False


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
    s3 = _StubS3({key: body}, times={key: launch.time.time() - 60})
    monkeypatch.setattr(edito_job, "_s3_client", lambda: s3)
    if cleared:
        edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-2", job_name)
        assert key not in s3.objects
    else:
        with pytest.raises(SystemExit, match="Refusing"):
            edito_job.clear_shard_output("bucket", "dev/t/glo12/shards/shard-2", job_name)
        assert key in s3.objects


def test_every_job_is_told_its_own_name(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT", "COPERNICUSMARINE_SERVICE_USERNAME"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "x")
    body = launch._launch_body("ob-a-r1", {"MODE": "shard"}, "https://x/repo.git", "b")
    inputs = {item["name"]: item["value"] for item in body["options"]["processInputs"]}
    assert inputs == {"MODE": "shard", "JOB_NAME": "ob-a-r1"}
    assert body["options"]["catalogType"] == "Process"


class _PutEdito(_StubEdito):
    """EDITO answering each PUT with the next status of ``puts`` (200 by default), or raising it."""

    def __init__(self, puts=(), **kwargs):
        super().__init__(**kwargs)
        self.puts, self.put_names = list(puts), []

    def call(self, method, path, body=None):
        if method != "PUT":
            return super().call(method, path, body)
        self.put_names.append(body["name"])
        answer = self.puts.pop(0) if self.puts else 200
        if isinstance(answer, Exception):
            raise answer
        return answer, ({"detail": "exceeded quota"} if answer == 403 else {})


def _pass(monkeypatch, s3, edito, watch_cap=launch.MAX_WATCH_RELAUNCHES):
    monkeypatch.setattr(launch, "_start_with_retries", lambda _e, jobs, _a, _on_change=None, **_k: [])
    monkeypatch.setattr(launch, "_launch_body", lambda name, *_: {"name": name})
    arguments = argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r")
    return launch._resume_pass(arguments, s3, edito, "dev/benchmark/test", watch_cap=watch_cap)


def _shard_2(s3, manifest_key):
    return launch.read_manifest(s3, manifest_key)["jobs"][1]


@pytest.mark.parametrize("refusal", [500, 403])
def test_a_refused_relaunch_is_not_counted_and_keeps_its_name(monkeypatch, refusal):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    original = entry["jobs"][1]["name"]
    for _ in range(6):
        _pass(monkeypatch, s3, _PutEdito(puts=[refusal]))
    job = _shard_2(s3, manifest_key)
    # One attempt that existed died (the original); every later PUT was refused: no relaunch counted.
    assert job["name"] == original + "-r1" and job["dead_names"] == [original]
    assert job.get("watch_relaunches", 0) == 0 and job["state"] in (launch.LAUNCH_FAILED, launch.QUOTA_REFUSED)
    _pass(monkeypatch, s3, _PutEdito())
    job = _shard_2(s3, manifest_key)
    assert job["name"] == original + "-r1" and job["dead_names"] == [original] and job.get("watch_relaunches", 0) == 0


def test_a_successful_relaunch_of_an_attempt_that_existed_counts(monkeypatch):
    monkeypatch.setattr(launch, "_attempt_started", lambda *_: True)
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    _pass(monkeypatch, s3, _PutEdito())
    _pass(monkeypatch, s3, _PutEdito())
    job = _shard_2(s3, manifest_key)
    assert job["name"].endswith("-r2") and job["watch_relaunches"] == 2


def test_the_watch_budget_is_separate_from_the_start_check(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    manifest = launch.read_manifest(s3, manifest_key)
    name = manifest["jobs"][1]["name"]
    monkeypatch.setattr(launch, "_attempt_started", lambda *_: True)
    # Four relaunches at start (the launch job) leave the watch its own four.
    manifest["jobs"][1].update(name=f"{name}-r4", dead_names=[name, f"{name}-r1", f"{name}-r2", f"{name}-r3"])
    s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == [f"{name}-r5"]
    for _ in range(5):
        _pass(monkeypatch, s3, _PutEdito())
    job = _shard_2(s3, manifest_key)
    assert job["watch_relaunches"] == 4 and job["name"].endswith("-r8")


def test_the_watch_does_not_relaunch_a_shard_that_failed_in_the_evaluation(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"] = b"{}"
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    rows, state = launch.run_state(s3, edito, "dev/benchmark/test")
    assert state == "ended" and rows[0][1].startswith("failed: ")


def test_the_watch_does_not_relaunch_a_failed_merge(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    s3.objects[f"{entry['prefix']}/{launch.MERGE_FAILED}"] = b"{}"
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    assert launch.run_state(s3, edito, "dev/benchmark/test")[1] == "ended"


def test_the_manifest_keeps_a_relaunch_when_a_later_put_raises(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects.pop(f"{entry['jobs'][0]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE")
    first, second = entry["jobs"][0]["name"], entry["jobs"][1]["name"]
    _pass(monkeypatch, s3, _PutEdito(puts=[200, OSError("connection reset")]))
    jobs = launch.read_manifest(s3, manifest_key)["jobs"]
    assert jobs[0]["name"] == first + "-r1" and jobs[0]["dead_names"] == [first]
    # The PUT that raised may have created the service: its new name is kept, as an attempt that exists.
    assert jobs[1]["name"] == second + "-r1" and jobs[1]["state"] == launch.UNKNOWN


def test_given_up_only_once_the_last_attempt_is_not_live(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    manifest = launch.read_manifest(s3, manifest_key)
    manifest["jobs"][1].update(name="ob-x-r8", watch_relaunches=4)
    s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    assert launch.run_state(s3, _StubEdito(states={"ob-x-r8": "running"}), "dev/benchmark/test")[1] == "open"
    rows, state = launch.run_state(s3, _StubEdito(states={"ob-x-r8": "failed"}), "dev/benchmark/test")
    assert (
        state == "ended" and rows[0][1] == "given up: ob-x-r8 (after 4 relaunches of attempts that started computing)"
    )


def test_attempts_that_die_before_starting_have_their_own_larger_budget(monkeypatch, capsys):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    # The heartbeat (2 h old) predates every relaunch, so none of them started: 10 relaunches, not 4.
    for _ in range(12):
        _pass(monkeypatch, s3, _PutEdito())
        job = _shard_2(s3, manifest_key)
        job_launched = job.get("launched_at")
        if job_launched:
            manifest = launch.read_manifest(s3, manifest_key)
            manifest["jobs"][1]["launched_at"] = now - 3600
            s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    job = _shard_2(s3, manifest_key)
    assert job["watch_relaunches"] == 1 and job["start_relaunches"] == launch.MAX_START_RELAUNCHES
    assert "given up after 10 relaunches of attempts that died before starting" in capsys.readouterr().out
    rows, state = launch.run_state(s3, _StubEdito(), "dev/benchmark/test")
    assert state == "ended" and "died before starting" in rows[0][1]


class _UnreadEdito(_PutEdito):
    """An EDITO whose app GET fails for every service, like the HTTP 500 of glo12 s1 on t10."""

    def __init__(self, delete_status=200, **kw):
        super().__init__(**kw)
        self.deleted, self.delete_status = [], delete_status

    def service_state(self, name):
        raise RuntimeError("HTTP 500")

    def events(self, **_):
        return []

    def call(self, method, path, *args, **kw):
        if method == "DELETE":
            self.deleted.append(path)
            if isinstance(self.delete_status, Exception):
                raise self.delete_status
            return self.delete_status, b""
        return super().call(method, path, *args, **kw)


def _shard_2_deletions(edito, entry) -> list[str]:
    """The services a pass deleted, but shard 1: done long ago with no merge claim, its service is deleted too."""
    return [deleted for deleted in edito.deleted if entry["jobs"][0]["name"] not in deleted]


@pytest.mark.parametrize("delete_status", [200, 404])
def test_an_unreadable_dead_shard_is_deleted_and_relaunched(monkeypatch, delete_status):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    name = entry["jobs"][1]["name"]
    edito = _UnreadEdito(delete_status=delete_status)
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == [f"{name}-r1"] and _shard_2_deletions(edito, entry) == [edito.deleted[-1]]
    assert name in edito.deleted[-1]


@pytest.mark.parametrize("history_age, relaunched", [(None, False), (10, False), (120, True)])
@pytest.mark.parametrize("delete_status", [500, RuntimeError("HTTP 500")])
def test_an_undeleted_unreadable_shard_needs_a_stale_history(monkeypatch, delete_status, history_age, relaunched):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    job = entry["jobs"][1]
    if history_age is not None:
        line = edito_job.heartbeat_line(now - history_age * 60, job["name"], "compute", "s", 1)
        s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{job['name']}/heartbeat.txt"] = line.encode()
    edito = _UnreadEdito(delete_status=delete_status)
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == ([f"{job['name']}-r1"] if relaunched else [])


def test_a_dead_podless_shard_is_deleted_before_its_relaunch(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 30)
    _pass(monkeypatch, s3, edito)
    assert _shard_2_deletions(edito, entry) == [entry["jobs"][1]["name"]] and edito.put_names == [
        entry["jobs"][1]["name"] + "-r1"
    ]


@pytest.mark.parametrize("case", ["young", "recent output", "fresh heartbeat"])
def test_an_unreadable_shard_that_may_live_is_left_alone(monkeypatch, case):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    prefix = entry["jobs"][1]["inputs"]["OUTPUT_PREFIX"]
    if case == "young":
        manifest = launch.read_manifest(s3, manifest_key)
        manifest["jobs"][1]["launched_at"] = now - 20 * 60
        s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    elif case == "recent output":
        s3.objects[f"{prefix}/part.zarr/0"] = b"x"
        s3.times[f"{prefix}/part.zarr/0"] = now - 5 * 60
    else:
        s3.times[f"{prefix}/_SHARD_HEARTBEAT"] = now - 5 * 60
    edito = _UnreadEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == [] and _shard_2_deletions(edito, entry) == []
    assert launch.run_state(s3, edito, "dev/benchmark/test")[1] == "open"


def test_the_deadline_is_separate_from_the_job_time_limit():
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    first = now - 4 * 3600
    assert launch._run_deadline(s3, "dev/benchmark/test") == first + 49 * 3600
    assert launch._run_deadline(s3, "dev/benchmark/test", "1") == first + 2 * 3600
    assert launch._run_deadline(s3, "dev/benchmark/test", "60") == first + 61 * 3600
    assert "larger deadline_hours" in launch.WATCH_ENDINGS["deadline"]


def test_the_workflow_leaves_both_time_limits_empty():
    workflow = (Path(__file__).parents[1] / ".github/workflows/evaluate-on-edito.yml").read_text()
    inputs = workflow.split("max_runtime_hours:", 1)[1]
    assert "default: ''" in inputs.split("mld_store:", 1)[0]
    assert "--max-runtime-hours" not in workflow.split("launch.py watch", 1)[1].split("\n", 1)[0]
    assert '--deadline-hours "$DEADLINE_HOURS"' in workflow


def test_the_merge_is_not_relaunched_once_it_has_merged_since_the_listing(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    s3.objects[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = b"{}"
    merged = f"{entry['prefix']}/merged/{launch.COMPARISON_FILE_NAME}"
    monkeypatch.setattr(launch, "_key_exists", lambda _c, _b, key: key == merged)
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito, watch_cap=None)
    assert edito.put_names == []


def test_one_watcher_at_a_time_on_a_prefix(monkeypatch):
    s3 = _StubS3()
    assert launch._take_lease(s3, "dev/p", "github-1", 600)
    assert not launch._take_lease(s3, "dev/p", "github-2", 600)
    assert launch._take_lease(s3, "dev/p", "github-1", 600)
    monkeypatch.setattr(launch.time, "time", lambda: 10**12)
    assert launch._take_lease(s3, "dev/p", "github-2", 600)
    launch._release_lease(s3, "dev/p", "github-1")
    assert "dev/p/_WATCH_LEASE" in s3.objects
    launch._release_lease(s3, "dev/p", "github-2")
    assert "dev/p/_WATCH_LEASE" not in s3.objects


def test_releasing_a_lease_already_gone_prints_nothing(capsys):
    class _MissingKey(Exception):
        response = {"Error": {"Code": "NoSuchKey"}}

    class _EmptyS3(_StubS3):
        def get_object(self, Bucket, Key):
            raise _MissingKey("An error occurred (NoSuchKey) when calling the GetObject operation")

    launch._release_lease(_EmptyS3(), "dev/p", "github-1")
    assert capsys.readouterr().out == ""


def test_resume_refuses_a_prefix_held_by_a_watch(monkeypatch):
    now = launch.time.time()
    _entry, s3, _ = _resume_bucket(now)
    launch._take_lease(s3, "dev/benchmark/test", "github-other", 600)
    monkeypatch.setenv("GITHUB_RUN_ID", "mine")
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito())
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    with pytest.raises(SystemExit, match="Another watch"):
        launch.resume(
            argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r", max_start_minutes="45")
        )


def _watch(monkeypatch, s3, tmp_path, passes, part="1", parts="1", edito=None):
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: edito or _StubEdito())
    monkeypatch.setattr(launch, "_resume_pass", lambda *_a, **_k: next(passes)())
    clock = [0.0]
    monkeypatch.setattr(launch.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(launch.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    arguments = argparse.Namespace(
        output_prefix="dev/benchmark/test",
        project="p",
        region="r",
        for_minutes="320",
        interval_minutes="10",
        max_start_minutes="15",
        part=part,
        parts=parts,
    )
    error = None
    try:
        launch.watch(arguments)
    except SystemExit as exit_:
        error = exit_
    return error, (tmp_path / "summary").read_text(), clock[0]


def test_watch_survives_errors_and_ends_green_once_every_challenger_has_merged(monkeypatch, tmp_path):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    merged = f"{entry['prefix']}/merged/{launch.COMPARISON_FILE_NAME}"

    def broken():
        raise RuntimeError("EDITO 503")

    def merges():
        s3.objects[merged] = b"{}"
        return []

    def exits():
        raise SystemExit("S3 down")

    error, summary, _ = _watch(monkeypatch, s3, tmp_path, iter([broken, exits, merges]))
    assert error is None and "Every challenger has merged" in summary
    assert f"s3://{launch.BUCKET}/{entry['prefix']}/merged/" in summary and "| merged |" in summary
    assert "dev/benchmark/test/_WATCH_LEASE" not in s3.objects


def test_watch_deletes_the_services_left_once_the_run_merged_but_keeps_a_live_pod(monkeypatch, tmp_path):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    s3.objects[f"{entry['prefix']}/merged/{launch.COMPARISON_FILE_NAME}"] = b"{}"
    first, second = (job["name"] for job in entry["jobs"])
    edito = _StubEdito(services=[first, second], states={first: "succeeded", second: "running"})
    error, summary, _ = _watch(monkeypatch, s3, tmp_path, iter([]), edito=edito)
    assert error is None and edito.deleted == [first]
    assert launch.read_manifest(s3, manifest_key)["jobs"][0]["service_deleted"] == first


def test_watch_ends_red_on_an_empty_prefix(monkeypatch, tmp_path):
    error, summary, _ = _watch(monkeypatch, _StubS3(), tmp_path, iter([]))
    assert error is not None and "No run under this output prefix" in summary


def test_watch_ends_red_when_a_challenger_is_given_up(monkeypatch, tmp_path):
    now = launch.time.time()
    _entry, s3, manifest_key = _resume_bucket(now)
    manifest = launch.read_manifest(s3, manifest_key)
    manifest["jobs"][1]["watch_relaunches"] = 4
    s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    error, summary, _ = _watch(monkeypatch, s3, tmp_path, iter([]))
    assert error is not None and "given up" in summary


def test_watch_ends_red_past_the_deadline(monkeypatch, tmp_path):
    now = launch.time.time()
    _entry, s3, manifest_key = _resume_bucket(now)
    manifest = launch.read_manifest(s3, manifest_key)
    manifest["launched_at"] = now - 50 * 3600
    s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    error, summary, _ = _watch(monkeypatch, s3, tmp_path, iter([]))
    assert error is not None and "past its deadline" in summary


@pytest.mark.parametrize("part, red", [("1", False), ("3", True)])
def test_watch_hands_over_or_ends_red_at_its_time_with_a_margin(monkeypatch, tmp_path, part, red):
    now = launch.time.time()
    _entry, s3, _ = _resume_bucket(now)
    starts = []
    clock_reader = []

    def one_pass():
        starts.append(clock_reader[0]())
        return []

    monkeypatch.setattr(launch.time, "monotonic", lambda: 0.0)
    clock_reader.append(lambda: launch.time.monotonic())
    error, summary, _ = _watch(monkeypatch, s3, tmp_path, iter([one_pass] * 100), part=part, parts="3")
    assert (error is not None) == red and "running, 1 of 2 jobs done" in summary
    # Every pass starts with its start check and a margin left before the 320 min.
    assert starts and max(starts) <= 60 * (320 - 15 - launch.WATCH_MARGIN_MINUTES)


def test_launch_pauses_between_waves(monkeypatch):
    pauses = []
    monkeypatch.setattr(launch.time, "sleep", pauses.append)
    arguments = argparse.Namespace(wave_size="2", wave_pause_seconds="30")
    for launched in range(5):
        launch._wave_pause(arguments, launched)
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
    s3 = _StubS3({"dev/benchmark/test/glonet/x": b"{}"} if busy else {})
    if busy:
        with pytest.raises(SystemExit):
            _run_launch(monkeypatch, _StubEdito(), s3, challengers="glonet", scope="quick")
    else:
        _run_launch(monkeypatch, _StubEdito(), s3, challengers="glonet", scope="quick")
    assert ("claimed=true" in (output.read_text() if output.exists() else "")) != busy


class _PodlessEdito(_PutEdito):
    """Onyxia listing shard 2 as deployed with no pod (``tasks`` empty) since ``minutes``; ``events`` None fails."""

    def __init__(self, minutes, events=(), **kwargs):
        super().__init__(**kwargs)
        self.minutes, self._events = minutes, events

    def service_state(self, name):
        return "pending" if self.minutes is not None or name in self.states else super().service_state(name)

    def podless_minutes(self, name):
        return self.minutes

    def events(self, seconds):
        if self._events is None:
            raise RuntimeError("Reading the EDITO events failed with HTTP 503")
        return list(self._events)


def _quota_event(name):
    return {
        "reason": "FailedCreate",
        "message": "pods is forbidden: exceeded quota",
        "involvedObject": {"kind": "Job", "name": name},
    }


@pytest.mark.parametrize("watch_cap", [launch.MAX_WATCH_RELAUNCHES, None])
def test_a_job_with_no_pod_long_after_its_start_is_dead(monkeypatch, watch_cap):
    entry, s3, manifest_key = _resume_bucket(launch.time.time())
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 30)
    _pass(monkeypatch, s3, edito, watch_cap=watch_cap)
    assert edito.put_names == [entry["jobs"][1]["name"] + "-r1"]


@pytest.mark.parametrize(
    "minutes, events, fresh_heartbeat",
    [
        (launch.NO_POD_DEAD_MINUTES - 5, (), False),  # too young
        (None, (), False),  # it has a pod
        (launch.NO_POD_DEAD_MINUTES + 30, "quota", False),  # queued for the quota
        (launch.NO_POD_DEAD_MINUTES + 30, None, False),  # events unread: cannot tell from a queued job
        (launch.NO_POD_DEAD_MINUTES + 30, (), True),  # an attempt still beats
    ],
)
def test_a_podless_job_that_may_still_start_is_left_alone(monkeypatch, minutes, events, fresh_heartbeat):
    entry, s3, _ = _resume_bucket(launch.time.time())
    name = entry["jobs"][1]["name"]
    if events == "quota":
        events = [_quota_event(name)]
    if fresh_heartbeat:
        s3.times[f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"] = launch.time.time() - 60
    edito = _PodlessEdito(minutes=minutes, events=events, states={name: "pending"})
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []


def test_a_job_that_gave_up_while_queued_for_the_quota_is_relaunched_without_using_its_budget(monkeypatch):
    entry, s3, manifest_key = _resume_bucket(launch.time.time())
    name = entry["jobs"][1]["name"]
    gave_up = _event(name, "DeadlineExceeded", kind="Job")
    assert launch.job_state([_quota_event(name), gave_up], name) == launch.QUOTA_EXPIRED
    assert launch.job_state([_quota_event(name), _event(f"{name}-ab1cd", "Scheduled"), gave_up], name) == "failed"
    manifest = json.loads(s3.objects[manifest_key])
    manifest["jobs"][1]["start_relaunches"] = launch.MAX_START_RELAUNCHES
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 75, events=[_quota_event(name), gave_up])
    _pass(monkeypatch, s3, edito, watch_cap=launch.MAX_WATCH_RELAUNCHES)
    assert edito.put_names == [name + "-r1"]
    assert _shard_2(s3, manifest_key)["start_relaunches"] == launch.MAX_START_RELAUNCHES


def test_podless_minutes_reads_tasks_and_start(monkeypatch):
    edito = launch.Edito.__new__(launch.Edito)
    started = (launch.time.time() - 3600) * 1000
    answers = {"a": {"tasks": [], "startedAt": started}, "b": {"tasks": [{"status": "Running"}], "startedAt": started}}
    edito.call = lambda _m, path: (200, answers[path.rsplit("=", 1)[1]])
    assert 59 < edito.podless_minutes("a") < 61 and edito.podless_minutes("b") is None


def test_watch_takes_over_a_run_launched_before_the_lease_and_the_watch_budget(monkeypatch):
    entry, s3, manifest_key = _resume_bucket(launch.time.time())
    old = json.loads(s3.objects[manifest_key])
    for job in old["jobs"]:
        for field in ("watch_relaunches", "dead_names", "name_parts", "state"):
            job.pop(field, None)
    s3.objects[manifest_key] = json.dumps(old).encode()
    assert launch._take_lease(s3, "dev/benchmark/test", "github-1", 60)
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 30)
    _pass(monkeypatch, s3, edito)
    job = _shard_2(s3, manifest_key)
    assert job["name"] == entry["jobs"][1]["name"] + "-r1" and job["watch_relaunches"] == 1


@pytest.mark.parametrize("mode", ["merge", "evaluate"])
def test_a_podless_merge_or_evaluate_job_is_dead_only_without_a_fresh_heartbeat(mode):
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 300)
    job = {"name": "j", "inputs": {"MODE": mode, "OUTPUT_PREFIX": "c/merged"}}
    s3 = _StubS3()
    assert launch._dead_without_pod(edito, s3, job, lambda: []).startswith("no pod")
    s3.objects["c/merged-heartbeat/_SHARD_HEARTBEAT"] = b"{}"
    s3.times["c/merged-heartbeat/_SHARD_HEARTBEAT"] = launch.time.time() - 60
    assert launch._dead_without_pod(edito, s3, job, lambda: []) == ""


def _diagnostics_settings(tmp_path):
    import job_runner

    settings = job_runner.settings_from_environment(
        {
            "MODE": "shard",
            "CHALLENGER": "glo12",
            "OUTPUT_BUCKET": "bucket",
            "OUTPUT_PREFIX": "dev/t/glo12/shards/shard-1",
            "JOB_NAME": "ob-glo12-s1-r2",
            "WORK_DIR": str(tmp_path),
        }
    )
    return job_runner, settings, job_runner.JobPaths(tmp_path)


def test_a_shard_uploads_its_diagnostics_with_its_heartbeat_history(monkeypatch, tmp_path):
    job_runner, settings, paths = _diagnostics_settings(tmp_path)
    paths.monitor.mkdir(parents=True)
    paths.memory_csv.write_text("epoch,current_bytes\n1,5\n")
    paths.step_markers.write_text("step 1\nstep 2 compute rmse\n")
    paths.pip_freeze.write_text("xarray==2025.1.2\n")
    s3 = _StubS3()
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
    trace = launch.last_trace(s3, "bucket", "dev/t/glo12/shards/shard-1")
    assert trace.startswith(f"attempt {name} last at ") and "step step 2 compute rmse, peak memory 4.00 GB" in trace


def test_a_failed_shard_uploads_its_log_tail_with_the_traceback_before_its_failed_marker(monkeypatch, tmp_path):
    job_runner, settings, paths = _diagnostics_settings(tmp_path)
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
    s3 = _StubS3({f"{prefix}/results/a.json": b"{}", f"{prefix}/_SHARD_HEARTBEAT": b"{}", kept: b"x"})
    s3.download_file = lambda bucket, key, path: Path(path).write_bytes(s3.objects[key])
    monkeypatch.setattr(edito_job, "_s3_client", lambda: s3)
    edito_job.download_shard("bucket", prefix, tmp_path)
    assert (tmp_path / "results/a.json").is_file() and not (tmp_path / "diagnostics").exists()
    edito_job.clear_shard_output("bucket", prefix, "ob-glo12-s1-r1")
    assert list(s3.objects) == [kept]


def test_the_watch_and_report_show_the_last_trace_of_a_dead_shard(monkeypatch, tmp_path, capsys):
    import edito_job

    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    job = entry["jobs"][1]
    line = edito_job.heartbeat_line(now - 7200, job["name"], "oceanbench evaluate shard", "step 4", 61_000_000_000)
    s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/ob-old/heartbeat.txt"] = b"old"
    s3.times[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/ob-old/heartbeat.txt"] = now - 9000
    s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{job['name']}/heartbeat.txt"] = line.encode()
    s3.times[f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{job['name']}/heartbeat.txt"] = now - 7200
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito())
    launch.report(argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r"))
    assert "step step 4, peak memory 61.00 GB" in summary.read_text()
    _pass(monkeypatch, s3, _PutEdito())
    assert f"{job['name']}: last trace: attempt {job['name']}" in capsys.readouterr().out


class _StoreError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _LeaseS3:
    """A store with no conditional delete; ``conditional_put`` False answers If-None-Match with NotImplemented."""

    def __init__(self, lease, conditional_put=True):
        self.lease, self.conditional_put, self.deleted = lease, conditional_put, []

    def get_object(self, Bucket, Key):
        if self.lease is None:
            raise KeyError(Key)
        return {"Body": _Body(json.dumps(self.lease).encode())}

    def delete_object(self, Bucket, Key, **conditions):
        if conditions:
            raise _StoreError("NotImplemented")
        self.deleted.append(Key)
        self.lease = None

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):
        if IfNoneMatch and not self.conditional_put:
            raise _StoreError("NotImplemented")
        if IfNoneMatch and self.lease is not None:
            raise _StoreError("PreconditionFailed")
        self.lease = json.loads(Body)


class _Body:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data


@pytest.mark.parametrize("conditional_put", [True, False])
def test_an_expired_lease_is_taken_without_a_conditional_delete(conditional_put):
    s3 = _LeaseS3({"owner": "other", "expires": 0}, conditional_put)
    assert launch._take_lease(s3, "b", "me", 60) and s3.lease["owner"] == "me"
    assert not launch._take_lease(s3, "b", "other", 60)


def test_a_lease_written_by_another_watcher_at_the_same_time_is_not_held():
    s3 = _LeaseS3({"owner": "other", "expires": 0}, conditional_put=False)
    original_put = s3.put_object

    def put_then_overwritten(**kwargs):
        original_put(**kwargs)
        s3.lease = {"owner": "third", "expires": launch.time.time() + 600}

    s3.put_object = put_then_overwritten
    assert not launch._take_lease(s3, "b", "me", 60) and s3.lease["owner"] == "third"


def test_a_lease_taken_first_by_a_conditional_put_elsewhere_is_not_held():
    s3 = _LeaseS3({"owner": "other", "expires": 0})
    original_delete = s3.delete_object

    def delete_then_taken(**kwargs):
        original_delete(**kwargs)
        s3.lease = {"owner": "third", "expires": launch.time.time() + 600}

    s3.delete_object = delete_then_taken
    assert not launch._take_lease(s3, "b", "me", 60) and s3.lease["owner"] == "third"


class _CountingEdito:
    def __init__(self):
        self.calls, self.retry_gets = [], True

    def service_state(self, name):
        self.calls.append(name)
        raise RuntimeError("HTTP 500")


def test_a_pass_reads_each_service_once_and_stops_retrying_after_an_error():
    edito = _CountingEdito()
    view = launch._PassView(edito)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            view.service_state("a")
    assert edito.calls == ["a"] and edito.retry_gets is False
    launch._PassView(edito)
    assert edito.retry_gets is True


def test_a_truncated_retry_name_is_still_an_earlier_attempt():
    parts = ["ob-", "glo12_persistence_1_degree", "20260101123456-7", "s3"]
    first = launch._service_name(*parts)
    retry = launch._retry_name({"name": first, "name_parts": parts}, 1)
    assert len(retry) == launch.MAX_SERVICE_NAME_LENGTH and first[:-3] != retry[:-6]
    assert edito_job._earlier_attempt(first, retry)
    assert not edito_job._earlier_attempt(first.replace("-s3", "-s4"), retry)
    assert not edito_job._earlier_attempt("ob-glonet-20260101123456-7-s3", retry)


def test_a_different_challenger_is_not_an_earlier_attempt():
    assert not edito_job._earlier_attempt("ob-glo12-persistence-run1-s3", "ob-glo12-run1-s3-r1")
    assert not edito_job._earlier_attempt("ob-glonet-1-degree-run1-s3", "ob-glonet-run1-s3-r1")
    assert edito_job._earlier_attempt("ob-glonet-run1-s3", "ob-glonet-run1-s3-r1")


def test_a_put_that_raises_leaves_the_unlaunched_jobs_as_launch_failures(monkeypatch):
    s3 = _StubS3()
    calls = []

    def put(_edito, job):
        calls.append(job["name"])
        if len(calls) == 2:
            raise OSError("timeout")

    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito())
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "_put_job", put)
    monkeypatch.setattr(launch, "_start_with_retries", lambda *_a, **_k: [])
    monkeypatch.setattr(launch, "_summary", lambda *_: None)
    with pytest.raises(OSError):
        launch.launch(_launch_arguments(challengers="glonet", shards="3"))
    manifest = next(json.loads(v) for k, v in s3.objects.items() if k.endswith("_services.json"))
    states = [job.get("state") for job in manifest["jobs"]]
    assert states[0] != launch.LAUNCH_FAILED and states[2] == launch.LAUNCH_FAILED


def test_a_planned_challenger_without_manifest_is_not_launched_and_red():
    s3 = _StubS3()
    launch._add_planned(s3, "dev/benchmark/test", ["dev/benchmark/test/glonet"])
    rows, state = launch.run_state(s3, _StubEdito(), "dev/benchmark/test")
    assert state != "empty" and any("not launched" in row[1] for row in rows)


def test_the_launch_start_dates_are_those_of_the_challengers():
    from oceanbench.core.challenger_datasets import _default_first_day_datetimes

    assert launch.START_DATES == tuple(date.strftime("%Y-%m-%d") for date in _default_first_day_datetimes())


def test_a_prefix_claimed_by_another_run_is_not_planned(monkeypatch):
    s3 = _StubS3()
    first = launch.plan(_launch_arguments(challengers="glonet"))[0]["prefix"]
    s3.objects[f"{first}/other-run.txt"] = b"x"
    with pytest.raises(SystemExit):
        _run_launch(monkeypatch, _StubEdito(quota=(64.0, 512.0)), s3, challengers="glonet,glo12")
    assert first not in launch._planned(s3, "dev/benchmark/test")
    assert len(launch._planned(s3, "dev/benchmark/test")) == 1


def test_attempts_in_all_are_capped_whatever_their_kind(monkeypatch, capsys):
    entry, s3, manifest_key = _resume_bucket(launch.time.time())
    name = entry["jobs"][1]["name"]
    gave_up = _event(name, "DeadlineExceeded", kind="Job")
    manifest = json.loads(s3.objects[manifest_key])
    # Budgets left (2 start, 2 watch) but MAX_ATTEMPTS names already used: given up, even for a free relaunch.
    dead = [name] + [f"{name}-r{index}" for index in range(1, launch.MAX_ATTEMPTS - 1)]
    manifest["jobs"][1].update(dead_names=dead, start_relaunches=8, watch_relaunches=2)
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 75, events=[_quota_event(name), gave_up])
    _pass(monkeypatch, s3, edito, watch_cap=launch.MAX_WATCH_RELAUNCHES)
    assert edito.put_names == []
    assert f"after {launch.MAX_ATTEMPTS} attempts in all" in capsys.readouterr().out
    rows, state = launch.run_state(s3, _StubEdito(), "dev/benchmark/test")
    assert state == "ended" and "attempts in all" in rows[0][1]
    # One name fewer: relaunched.
    manifest["jobs"][1].update(dead_names=dead[:-1])
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    edito = _PodlessEdito(minutes=launch.NO_POD_DEAD_MINUTES + 75, events=[_quota_event(name), gave_up])
    _pass(monkeypatch, s3, edito, watch_cap=launch.MAX_WATCH_RELAUNCHES)
    assert len(edito.put_names) == 1


def test_jobs_that_fit_count_the_cpus_the_memory_and_the_pods():
    spec = {"requests.cpu": "128", "requests.memory": "512Gi", "count/pods": "100"}
    assert launch.jobs_that_fit(spec) == 17
    assert launch.jobs_that_fit(spec, {"requests.cpu": "100800m", "requests.memory": "400Gi", "count/pods": "10"}) == 3
    assert launch.jobs_that_fit(spec, {"requests.cpu": "1", "requests.memory": "1Gi", "count/pods": "100"}) == 0
    assert launch.jobs_that_fit(spec, {"requests.cpu": "200"}) == 0
    assert launch.jobs_that_fit({}) == 10**6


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
    assert launch.jobs_to_launch(capacity, free, waiting, own_live, other_runs) == expected


def _paced_launch(monkeypatch, room, **arguments):
    s3 = _StubS3()
    launched = _run_launch(monkeypatch, _StubEdito(room=room), s3, **arguments)
    manifest_key = next(key for key in s3.objects if key.endswith("_services.json"))
    return s3, launched, manifest_key


def test_the_launch_starts_only_the_jobs_that_fit_and_the_others_wait(monkeypatch):
    s3, launched, manifest_key = _paced_launch(monkeypatch, (17, 5), challengers="glonet", shards="8")
    jobs = launch.read_manifest(s3, manifest_key)["jobs"]
    assert launched == [job["name"] for job in jobs[:5]] and len(jobs) > 5
    assert all(job["state"] == launch.WAITING and "launched_at" not in job for job in jobs[5:])
    assert all(job.get("state") != launch.WAITING and job["launched_at"] > 0 for job in jobs[:5])
    board = json.loads(s3.objects[launch._board_key("dev/benchmark/test")])
    assert board["waiting"] == len(jobs) - 5


def test_the_watch_launches_the_waiting_jobs_as_room_frees(monkeypatch):
    real_put = launch._put_job
    s3, launched, manifest_key = _paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    monkeypatch.setattr(launch, "_put_job", real_put)
    first, second, third = launch.read_manifest(s3, manifest_key)["jobs"]
    assert launched == [first["name"]]
    # Full: nothing launched, the waiting jobs keep their state and their names.
    edito = _PutEdito(services=[first["name"]], room=(17, 0))
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    assert [job["state"] for job in launch.read_manifest(s3, manifest_key)["jobs"][1:]] == [launch.WAITING] * 2
    # One job of room: the next waiting job starts under its first name, not as a relaunch.
    edito = _PutEdito(services=[first["name"]], room=(17, 1))
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == [second["name"]]
    jobs = launch.read_manifest(s3, manifest_key)["jobs"]
    assert jobs[1].get("state") != launch.WAITING and jobs[1]["dead_names"] == [] and jobs[1]["launched_at"] > 0
    assert jobs[2]["state"] == launch.WAITING
    edito = _PutEdito(services=[first["name"], second["name"]], room=(17, 4))
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == [third["name"]]
    assert launch._board_key("dev/benchmark/test") not in s3.objects


def test_a_waiting_job_is_no_attempt_and_never_dead(monkeypatch):
    s3, _, manifest_key = _paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    manifest = json.loads(s3.objects[manifest_key])
    waiting = manifest["jobs"][1]
    assert not launch._attempts_spent(waiting)
    rows, state = launch.run_state(s3, _StubEdito(services=[manifest["jobs"][0]["name"]]), "dev/benchmark/test")
    assert state == "open" and "2 waiting for room" in rows[0][1]
    # Its service is missing, as for a dead job, yet nothing is counted or relaunched.
    edito = _PutEdito(services=[manifest["jobs"][0]["name"]], room=(17, 0))
    _pass(monkeypatch, s3, edito)
    after = launch.read_manifest(s3, manifest_key)["jobs"][1]
    assert after["dead_names"] == [] and after.get("start_relaunches", 0) == 0 and after.get("watch_relaunches", 0) == 0


def test_a_dead_job_left_for_lack_of_room_costs_no_budget(monkeypatch):
    entry, s3, manifest_key = _resume_bucket(launch.time.time())
    name = entry["jobs"][1]["name"]
    edito = _PutEdito(services=[name], states={name: "failed"}, room=(17, 0))
    _pass(monkeypatch, s3, edito)
    job = launch.read_manifest(s3, manifest_key)["jobs"][1]
    assert edito.put_names == [] and job["name"] == name and job["dead_names"] == []
    assert job.get("start_relaunches", 0) == 0 and job.get("watch_relaunches", 0) == 0
    edito = _PutEdito(services=[name], states={name: "failed"}, room=(17, 1))
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == [name + "-r1"]


def test_no_waiting_shard_is_launched_once_a_shard_of_its_challenger_failed_for_good(monkeypatch):
    real_put = launch._put_job
    s3, launched, manifest_key = _paced_launch(monkeypatch, (17, 1), challengers="glo12", shards="3")
    monkeypatch.setattr(launch, "_put_job", real_put)
    first = launch.read_manifest(s3, manifest_key)["jobs"][0]
    failed = f"{first['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[failed] = b"{}"
    s3.times[failed] = launch.time.time()
    edito = _PutEdito(services=[], room=(17, 10))
    _pass(monkeypatch, s3, edito)
    assert edito.put_names == []
    assert launch.run_state(s3, edito, "dev/benchmark/test")[1] == "ended"


def test_a_job_whose_launch_edito_refuses_three_times_is_given_up(monkeypatch):
    entry, s3, manifest_key = _resume_bucket(launch.time.time())
    edito = _PutEdito(puts=[500] * 10)
    for _ in range(6):
        _pass(monkeypatch, s3, edito)
    job = _shard_2(s3, manifest_key)
    assert len(edito.put_names) == launch.MAX_LAUNCH_FAILURES and job["launch_failures"] == launch.MAX_LAUNCH_FAILURES
    rows, state = launch.run_state(s3, _StubEdito(), "dev/benchmark/test")
    assert state == "ended" and "launches refused by EDITO" in rows[0][1]


def test_the_waiting_board_counts_only_the_other_fresh_runs():
    s3 = _StubS3()
    launch._post_waiting(s3, "dev/benchmark/a", 10)
    launch._post_waiting(s3, "dev/benchmark/b", 3)
    launch._post_waiting(s3, "dev/benchmark/c", 3)
    now = launch.time.time()
    s3.times.update({launch._board_key("dev/benchmark/a"): now, launch._board_key("dev/benchmark/b"): now})
    s3.times[launch._board_key("dev/benchmark/c")] = now - 60 * (launch.WAITING_BOARD_FRESH_MINUTES + 1)
    assert launch.other_waiting_runs(s3, "dev/benchmark/a") == 1
    assert launch.other_waiting_runs(s3, "dev/benchmark/z") == 2
    launch._post_waiting(s3, "dev/benchmark/b", 0)
    assert launch.other_waiting_runs(s3, "dev/benchmark/a") == 0


def _simulate(runs: dict[str, tuple[int, int]], capacity=17, job_passes=6, pass_limit=48 * 6):
    """Watch passes every 10 min of runs {name: (jobs, first pass)} with jobs of ``job_passes`` passes sharing
    ``capacity``: the pass each run ends at, and each run's live jobs at each pass."""
    waiting = {name: jobs for name, (jobs, _) in runs.items()}
    live: dict[str, list[int]] = {name: [] for name in runs}
    ended, history = {}, {name: [] for name in runs}
    for step in range(pass_limit):
        for name in sorted(runs, key=lambda run: (step + list(runs).index(run)) % len(runs)):
            if step < runs[name][1] or name in ended:
                continue
            live[name] = [end for end in live[name] if end > step]
            others = sum(1 for other in runs if other != name and waiting[other] and step >= runs[other][1])
            free = capacity - sum(len(ends) for ends in live.values())
            count = launch.jobs_to_launch(capacity, free, waiting[name], len(live[name]), others)
            waiting[name] -= count
            live[name] += [step + job_passes] * count
            if not waiting[name] and not live[name]:
                ended[name] = step
        for name in runs:
            history[name].append(len(live[name]))
        if len(ended) == len(runs):
            break
    return ended, history


def test_two_runs_of_every_challenger_share_the_quota_and_end_within_the_deadline():
    jobs = sum(len(entry["jobs"]) for entry in launch.plan(_launch_arguments()))
    ended, history = _simulate({"first": (jobs, 0), "second": (jobs, 3)})
    assert set(ended) == {"first", "second"} and max(ended.values()) < 48 * 6
    # Once both wait, neither runs with less than a third of the quota nor goes a whole job length with nothing live.
    both = range(12, min(ended.values()) - 6)
    assert all(min(history["first"][step], history["second"][step]) >= 17 // 3 for step in both)
    for name in ("first", "second"):
        idle = [step for step in range(3, ended[name]) if history[name][step] == 0]
        assert len(idle) <= 6


def test_a_failure_shows_its_challenger_shard_step_and_log_without_secrets(monkeypatch, tmp_path):
    shard = "dev/benchmark/test/glonet/shards/shard-3"
    s3 = _StubS3(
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
    details = launch.failure_details(s3, launch._list(s3, "dev/benchmark/test"))
    merge, shard_failure = details
    assert (shard_failure["challenger"], shard_failure["shard"], shard_failure["step"]) == (
        "glonet",
        "shard-3",
        "rmsd_of_variables",
    )
    assert shard_failure["log"][0].startswith("Traceback") and shard_failure["log"][-1] == "ValueError: shapes differ"
    assert (merge["challenger"], merge["shard"], merge["step"]) == ("glo12", "merge", "merge")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    launch._watch_summary("dev/benchmark/test", [], "ended", launch.failure_sections(details))
    summary = (tmp_path / "summary").read_text()
    assert "### Failures" in summary and "**glonet shard-3 failed** in step `rmsd_of_variables`" in summary
    assert "abc123" not in summary and "xyz789" not in summary and launch.HIDDEN_LINE in summary
    assert "old run" not in summary


def test_the_events_of_each_job_are_appended_without_repeats_or_secrets():
    entry, s3, _ = _resume_bucket(launch.time.time())
    job = entry["jobs"][1]
    name = job["name"]
    first = {**_event(f"{name}-ab1cd", "Scheduled", "assigned to node-1"), "lastTimestamp": "2026-12-03T10:00:00Z"}
    secret = {**_event(f"{name}-ab1cd", "Failed", "bad token abc"), "lastTimestamp": "2026-12-03T10:01:00Z"}
    other = _event("ob-other-s1-ab1cd", "Scheduled", "elsewhere")
    launch._save_events(s3, lambda: [first, other], [job])
    launch._save_events(s3, lambda: [first, secret, other], [job])
    key = f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{name}/events.txt"
    lines = s3.objects[key].decode().splitlines()
    assert lines == [
        f"2026-12-03T10:00:00Z\tPod/{name}-ab1cd\tScheduled\tassigned to node-1",
        launch.HIDDEN_LINE,
    ]


def test_the_start_check_saves_the_events_of_a_job_that_died_before_its_relaunch(monkeypatch):
    entry, s3, _ = _resume_bucket(launch.time.time())
    job = {**entry["jobs"][1], "state": "launched"}
    name = job["name"]
    mount = {**_event(f"{name}-ab1cd", "FailedMount", "kube-root-ca.crt not registered"), "lastTimestamp": "t1"}
    gave_up = {
        **_event(name, "BackoffLimitExceeded", "Job has reached the backoff limit", "Job"),
        "lastTimestamp": "t2",
    }
    saved_before_relaunch = []

    class _Edito(_StubEdito):
        def events(self, seconds):
            return [mount, gave_up, _event("ob-other-s1-ab1cd", "Scheduled")]

    def relaunch(_edito, relaunched):
        saved_before_relaunch.append(f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{name}/events.txt" in s3.objects)
        relaunched["name"] += "-r1"
        return True

    outcomes = iter(["failed", "started"])
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    monkeypatch.setattr(launch, "_relaunch", relaunch)
    monkeypatch.setattr(launch, "verify_started", lambda _edito, names, _minutes: {n: next(outcomes) for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    edito = _Edito(states={name: "failed"})
    assert launch._start_with_retries(edito, [job], arguments, client=s3) == []
    key = f"{job['inputs']['OUTPUT_PREFIX']}/diagnostics/{name}/events.txt"
    assert saved_before_relaunch == [True]
    assert s3.objects[key].decode().splitlines() == [
        f"t1\tPod/{name}-ab1cd\tFailedMount\tkube-root-ca.crt not registered",
        f"t2\tJob/{name}\tBackoffLimitExceeded\tJob has reached the backoff limit",
    ]


class _EventsEdito(_PutEdito):
    """EDITO with an event stream; records the order of the events read and the DELETE calls."""

    def __init__(self, events=(), **kwargs):
        super().__init__(**kwargs)
        self._events, self.calls = list(events), []

    def events(self, seconds):
        self.calls.append("events")
        return list(self._events)

    def call(self, method, path, body=None):
        if method == "DELETE":
            self.calls.append("delete")
        return super().call(method, path, body)


def _done_shard_1(s3, entry, minutes_ago, now):
    done = f"{entry['jobs'][0]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.times[done] = now - minutes_ago * 60


def test_a_done_shard_keeps_its_service_within_the_grace(monkeypatch):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    _done_shard_1(s3, entry, launch.SERVICE_DELETE_GRACE_MINUTES / 2, now)
    s3.objects[f"{entry['prefix']}/merged/{launch.COMPARISON_FILE_NAME}"] = b"x"
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert entry["jobs"][0]["name"] not in edito.deleted


@pytest.mark.parametrize("marker", [f"merged/{launch.COMPARISON_FILE_NAME}", launch.MERGE_FAILED])
def test_a_done_shard_is_deleted_once_its_challenger_merged_or_the_merge_ended(monkeypatch, marker):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    _done_shard_1(s3, entry, 10, now)
    s3.objects[f"{entry['prefix']}/{marker}"] = b"{}"
    name = entry["jobs"][0]["name"]
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert edito.deleted.count(name) == 1
    assert launch.read_manifest(s3, manifest_key)["jobs"][0]["service_deleted"] == name
    _pass(monkeypatch, s3, edito)
    assert edito.deleted.count(name) == 1


@pytest.mark.parametrize("holder, deleted", [(1, False), (2, True)])
def test_a_done_shard_holding_the_merge_claim_keeps_its_service(monkeypatch, holder, deleted):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    _done_shard_1(s3, entry, launch.STALE_HEARTBEAT_MINUTES + 10, now)
    prefix = entry["jobs"][holder - 1]["inputs"]["OUTPUT_PREFIX"].strip("/")
    s3.objects[f"{entry['prefix']}/{launch.MERGE_CLAIM}"] = f"{prefix}\n".encode()
    s3.times[f"{entry['prefix']}/{launch.MERGE_CLAIM}"] = now - 60
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert (entry["jobs"][0]["name"] in edito.deleted) == deleted


@pytest.mark.parametrize("minutes_ago, deleted", [(10, False), (launch.STALE_HEARTBEAT_MINUTES + 10, True)])
def test_a_done_shard_with_no_merge_claim_is_deleted_once_it_stopped(monkeypatch, minutes_ago, deleted):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    _done_shard_1(s3, entry, minutes_ago, now)
    edito = _PutEdito()
    _pass(monkeypatch, s3, edito)
    assert (entry["jobs"][0]["name"] in edito.deleted) == deleted


def test_a_shard_failed_for_good_is_deleted_after_its_events_and_ends_the_run(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    shard_1, shard_2 = entry["jobs"]
    s3.times[f"{shard_1['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = now - 60
    failed = f"{shard_2['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[failed] = json.dumps({"message": "failed in stage compute: ValueError"}).encode()
    s3.times[failed] = now - 60
    edito = _EventsEdito(events=[_quota_event(shard_2["name"])], services=[shard_2["name"]], states={})
    _pass(monkeypatch, s3, edito)
    assert edito.deleted == [shard_2["name"]] and edito.calls[:2] == ["events", "delete"]
    folder = f"{shard_2['inputs']['OUTPUT_PREFIX']}/diagnostics/{shard_2['name']}/events.txt"
    assert "exceeded quota" in s3.objects[folder].decode()
    assert launch.read_manifest(s3, manifest_key)["jobs"][1]["service_deleted"] == shard_2["name"]
    assert edito.put_names == []
    s3.times[f"{shard_1['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"] = now - 3600
    assert launch.run_state(s3, edito, "dev/benchmark/test")[1] == "ended"


def test_a_failed_marker_from_an_earlier_attempt_does_not_delete_the_current_one(monkeypatch):
    now = launch.time.time()
    entry, s3, manifest_key = _resume_bucket(now)
    manifest = launch.read_manifest(s3, manifest_key)
    manifest["jobs"][1]["launched_at"] = now - 10 * 60
    s3.objects[manifest_key] = launch.json.dumps(manifest).encode()
    failed = f"{entry['jobs'][1]['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"
    s3.objects[failed], s3.times[failed] = b"{}", now - 3600
    edito = _PutEdito(services=[entry["jobs"][1]["name"]])
    _pass(monkeypatch, s3, edito)
    assert entry["jobs"][1]["name"] not in edito.deleted


def test_the_room_comes_from_the_quota_usage_finished_pods_included():
    quota = {
        "spec": {"requests.cpu": "128", "requests.memory": "512Gi", "count/pods": "100"},
        "usage": {"requests.cpu": "7900m", "requests.memory": "20Gi", "count/pods": "100"},
    }
    edito = launch.Edito.__new__(launch.Edito)
    edito.call = lambda method, path, body=None: (200, quota)
    assert edito.room()[1] == 0


@pytest.mark.parametrize("failed", [False, True])
def test_report_ends_red_only_when_the_run_ended_without_merging(monkeypatch, tmp_path, failed):
    now = launch.time.time()
    entry, s3, _ = _resume_bucket(now)
    job = entry["jobs"][1]
    if failed:
        del s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/_SHARD_HEARTBEAT"]
        s3.objects[f"{job['inputs']['OUTPUT_PREFIX']}/_SHARD_FAILED"] = json.dumps(
            {"message": "timeout: failed in stage x: TimeoutError"}
        ).encode()
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(launch, "_s3_client", lambda: s3)
    monkeypatch.setattr(launch, "Edito", lambda *_: _StubEdito() if failed else _StubEdito(services=[job["name"]]))
    arguments = argparse.Namespace(output_prefix="dev/benchmark/test", project="p", region="r")
    if failed:
        with pytest.raises(SystemExit, match="has ended, but not every challenger merged"):
            launch.report(arguments)
    else:
        launch.report(arguments)
    text = summary.read_text()
    assert ("still in progress" in text) != failed and f"| `{entry['prefix']}` |" in text
