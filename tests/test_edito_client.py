# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of the EDITO client: token, calls, pod states and quota."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_client  # noqa: E402
import job_launch  # noqa: E402
from edito_fakes import (  # noqa: E402
    CountingEdito,
    StubEdito,
    UninstallEdito,
    event,
    patch_edito,
)


def test_a_job_counts_as_started_only_once_its_process_runs():
    clone = event("ob-glo12-3-s1-ab1cd", "Started", "Started container clone-user-repository")
    process = event("ob-glo12-3-s1-ab1cd", "Started", "Started container execute-process")
    other = event("ob-glo12-3-s10-ab1cd", "Started", "Started container execute-process")
    assert edito_client.job_state([clone, other], "ob-glo12-3-s1") == "pending"
    assert edito_client.job_state([clone, process], "ob-glo12-3-s1") == "started"
    assert edito_client.job_state(
        [clone, event("ob-glo12-3-s1", "BackoffLimitExceeded", kind="Job")], "ob-glo12-3-s1"
    ) == ("failed")


def test_a_pod_failed_event_is_not_fatal():
    assert edito_client.job_state([event("ob-x-ab1cd", "Failed", "Error: ErrImagePull")], "ob-x") == "pending"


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
    assert edito_client.pod_state({"tasks": [{"status": {"status": phase}} for phase in phases]}) == state


def test_a_status_read_that_fails_on_the_server_is_tried_again(monkeypatch):
    sleeps, answers, calls = [], iter([(500, "error"), (0, "reset"), (200, {"status": "deployed"})]), []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    edito = edito_client.Edito.__new__(edito_client.Edito)
    monkeypatch.setattr(edito, "_call_once", lambda *args: calls.append(args) or next(answers), raising=False)
    assert edito.service_status("ob-a") == "deployed"
    assert sleeps == list(edito_client.GET_RETRY_SECONDS[:2]) and len(calls) == 3


def test_a_put_is_not_tried_again_on_a_server_error(monkeypatch):
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    edito = edito_client.Edito.__new__(edito_client.Edito)
    monkeypatch.setattr(edito, "_call_once", lambda *args: (500, "error"), raising=False)
    assert edito.call("PUT", "/my-lab/app", {}) == (500, "error") and sleeps == []


def test_a_delete_answered_200_with_success_false_is_a_failed_uninstall():
    assert (
        edito_client.delete_service(UninstallEdito(["x"], (200, {"success": False})), "x")
        == edito_client.UNINSTALL_FAILED
    )
    assert edito_client.delete_service(UninstallEdito(["x"], (200, {"path": "x", "success": True})), "x") == 200
    assert edito_client.delete_service(StubEdito(), "x") == 200


def test_a_job_waiting_for_quota_is_queued_not_failed(monkeypatch):
    blocked = event("ob-x", "FailedCreate", 'Error creating: pods "ob-x-ab1cd" is forbidden: exceeded quota: q')
    assert edito_client.job_state([blocked], "ob-x") == "queued"
    assert edito_client.job_state([blocked, event("ob-x-ab1cd", "Started", "container execute-process")], "ob-x") == (
        "started"
    )
    patch_edito(monkeypatch, "verify_started", lambda _edito, names, _minutes: {n: "queued" for n in names})
    arguments = argparse.Namespace(
        verify_minutes="20", relaunch_wait_minutes="3", max_relaunches="4", max_start_minutes="45"
    )
    job = {"name": "ob-x"}
    assert job_launch.start_with_retries(None, [job], arguments) == [] and job["state"] == "queued"


def test_quota_memory_units():
    assert edito_client._gibibytes("512Gi") == 512 and edito_client._gibibytes("1024Mi") == 1


def test_a_service_absent_from_the_list_is_missing(monkeypatch):
    edito = edito_client.Edito.__new__(edito_client.Edito)
    monkeypatch.setattr(edito, "call", lambda *_a, **_k: (500, {}), raising=False)
    monkeypatch.setattr(edito, "services", lambda: [{"id": "other"}], raising=False)
    assert edito.service_state("gone") == "missing"
    monkeypatch.setattr(edito, "services", lambda: [{"id": "gone"}], raising=False)
    with pytest.raises(RuntimeError):
        edito.service_state("gone")


def test_an_expired_token_is_refreshed_once(monkeypatch):
    import io

    tokens, calls = iter(["t1", "t2"]), []

    def urlopen(request, timeout=None):
        if request.full_url == edito_client.AUTH_URL:
            return io.BytesIO(json.dumps({"access_token": next(tokens)}).encode())
        calls.append(request.headers["Authorization"])
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 401, "expired", {}, io.BytesIO(b""))
        response = io.BytesIO(b"{}")
        response.status = 200
        return response

    monkeypatch.setenv("EDITO_OFFLINE_TOKEN", "offline")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert edito_client.Edito("p", "r").call("GET", "/my-lab/quota") == (200, {})
    assert calls == ["Bearer t1", "Bearer t2"]


def test_podless_minutes_reads_tasks_and_start(monkeypatch):
    edito = edito_client.Edito.__new__(edito_client.Edito)
    started = (time.time() - 3600) * 1000
    answers = {"a": {"tasks": [], "startedAt": started}, "b": {"tasks": [{"status": "Running"}], "startedAt": started}}
    edito.call = lambda _m, path: (200, answers[path.rsplit("=", 1)[1]])
    assert 59 < edito.podless_minutes("a") < 61 and edito.podless_minutes("b") is None


def test_a_pass_reads_each_service_once_and_stops_retrying_after_an_error():
    edito = CountingEdito()
    view = edito_client.PassView(edito)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            view.service_state("a")
    assert edito.calls == ["a"] and edito.retry_gets is False
    edito_client.PassView(edito)
    assert edito.retry_gets is True


def test_jobs_that_fit_count_the_cpus_the_memory_and_the_pods():
    spec = {"requests.cpu": "128", "requests.memory": "512Gi", "count/pods": "100"}
    assert edito_client.jobs_that_fit(spec) == 17
    assert (
        edito_client.jobs_that_fit(spec, {"requests.cpu": "100800m", "requests.memory": "400Gi", "count/pods": "10"})
        == 3
    )
    assert edito_client.jobs_that_fit(spec, {"requests.cpu": "1", "requests.memory": "1Gi", "count/pods": "100"}) == 0
    assert edito_client.jobs_that_fit(spec, {"requests.cpu": "200"}) == 0
    assert edito_client.jobs_that_fit({}) == 10**6


def test_the_room_comes_from_the_quota_usage_finished_pods_included():
    quota = {
        "spec": {"requests.cpu": "128", "requests.memory": "512Gi", "count/pods": "100"},
        "usage": {"requests.cpu": "7900m", "requests.memory": "20Gi", "count/pods": "100"},
    }
    edito = edito_client.Edito.__new__(edito_client.Edito)
    edito.call = lambda method, path, body=None: (200, quota)
    assert edito.room()[1] == 0
