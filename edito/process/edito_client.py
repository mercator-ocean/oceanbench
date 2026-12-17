# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The EDITO (Onyxia) API as the launch and the watch use it: token, calls, pod states, quota."""

import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any


_AUTH_URL = "https://auth.dive.edito.eu/auth/realms/datalab/protocol/openid-connect/token"
API_URL = "https://datalab.dive.edito.eu/api"
PROJECT = "project-oceanbench"
REGION = "WAW3-1"
JOB_CPU = "7200m"
JOB_MEMORY = "28Gi"
JOB_CPU_COUNT = 7.2
JOB_MEMORY_GIB = 28.0
JOB_PREFIX = "ob-"
JOB_BACKOFF_LIMIT = 2
JOB_PODS_AT_MOST = JOB_BACKOFF_LIMIT + 1
_POD_QUOTA_SHARE = 0.5
POD_QUOTA_NEAR_FULL = 0.8
_HELM_UNINSTALL_FAILED = "helm uninstall failed"
SERVICE_GONE_STATUSES = (200, 204, 404)
_TOKEN_REFRESH_AGE_SECONDS = 240
_GET_RETRY_WAITS_SECONDS = (5, 10, 20, 40)
LIVE_STATES = ("pending", "running", "unread")
QUOTA_EXPIRED = "quota expired"
_LINE_THAT_MAY_HOLD_A_SECRET = re.compile(
    r"^\s*(export\s+)?[A-Za-z_][A-Za-z0-9_]*=|secret|token|password|passwd|credential|access[_-]?key|api[_ -]?key"
    r"|authorization|bearer",
    re.IGNORECASE,
)
_HIDDEN_LINE = "[line hidden: it may hold a secret]"


def on_github() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def mask(value: str) -> None:
    if value and on_github():
        print(f"::add-mask::{value}", flush=True)


class Edito:
    def __init__(self, project: str = PROJECT, region: str = REGION) -> None:
        self.project = project
        self.region = region
        self.retry_failed_gets = True
        self.printed_lines = PrintedLines()
        self._offline_token = os.environ.get("EDITO_OFFLINE_TOKEN", "")
        if not self._offline_token:
            sys.exit("EDITO_OFFLINE_TOKEN is not set")
        self._refresh()

    def _refresh(self) -> None:
        data = urllib.parse.urlencode(
            {
                "grant_type": "refresh_token",
                "client_id": "edito",
                "scope": "openid",
                "refresh_token": self._offline_token,
            }
        ).encode()
        try:
            with urllib.request.urlopen(
                urllib.request.Request(_AUTH_URL, data=data, method="POST"), timeout=30
            ) as response:
                self._token = json.load(response)["access_token"]
        except urllib.error.HTTPError as error:
            if error.code >= 500:
                raise RuntimeError(f"EDITO token exchange failed with HTTP {error.code}") from error
            sys.exit(f"EDITO token exchange failed with HTTP {error.code}")
        self._token_time = time.monotonic()
        mask(self._token)

    def _headers(self, accept: str) -> dict:
        if time.monotonic() - self._token_time > _TOKEN_REFRESH_AGE_SECONDS:
            self._refresh()
        return {
            "Authorization": f"Bearer {self._token}",
            "ONYXIA-PROJECT": self.project,
            "ONYXIA-REGION": self.region,
            "Accept": accept,
        }

    def call(self, method: str, path: str, body=None, _retried: bool = False):
        waits = list(_GET_RETRY_WAITS_SECONDS) if method == "GET" and self.retry_failed_gets else []
        while True:
            status, payload = self._call_once(method, path, body, _retried)
            if (status == 0 or status >= 500) and waits:
                time.sleep(waits.pop(0))
                continue
            return status, payload

    def _call_once(self, method: str, path: str, body=None, _retried: bool = False):
        headers = self._headers("application/json")
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(API_URL + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status, text = response.status, response.read().decode(errors="replace")
        except urllib.error.HTTPError as error:
            status, text = error.code, error.read().decode(errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            if method != "GET":
                raise
            status, text = 0, str(error)
        if status == 401 and not _retried:
            self._refresh()
            return self._call_once(method, path, body, _retried=True)
        try:
            return status, json.loads(text) if text else None
        except json.JSONDecodeError:
            return status, text

    def events(self, seconds: float, _retried: bool = False) -> list[dict]:
        request = urllib.request.Request(API_URL + "/my-lab/events", headers=self._headers("text/event-stream"))
        deadline = time.monotonic() + seconds
        events = []
        try:
            response = urllib.request.urlopen(request, timeout=max(seconds, 1))
        except urllib.error.HTTPError as error:
            if error.code == 401 and not _retried:
                self._refresh()
                return self.events(seconds, _retried=True)
            raise RuntimeError(f"Reading the EDITO events failed with HTTP {error.code}") from error
        except (urllib.error.URLError, OSError) as error:
            raise RuntimeError(f"Reading the EDITO events failed: {type(error).__name__}") from error
        try:
            with response:
                for raw_line in response:
                    line = raw_line.decode(errors="replace").strip()
                    if line.startswith("data:"):
                        try:
                            events.append(json.loads(line[5:]))
                        except json.JSONDecodeError:
                            pass
                    if time.monotonic() > deadline:
                        break
        except TimeoutError:
            pass
        except OSError as error:
            raise RuntimeError(f"The EDITO event stream broke: {type(error).__name__}") from error
        return events

    def service_state(self, name: str) -> str:
        status, payload = self.call("GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name))
        if status != 200 and name not in {service.get("id") for service in self.services()}:
            return "missing"
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"Reading the service {name} failed with HTTP {status}")
        return _pod_state(payload)

    def podless_minutes(self, name: str) -> float | None:
        status, payload = self.call("GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name))
        if status != 200 or not isinstance(payload, dict) or payload.get("tasks"):
            return None
        started = payload.get("startedAt")
        if not isinstance(started, (int, float)) or started <= 0:
            return None
        return (time.time() - started / 1000) / 60

    def quota(self) -> tuple[float, float]:
        status, quota = self.call("GET", "/my-lab/quota")
        if status != 200 or not isinstance(quota, dict):
            sys.exit(f"Cannot read the project quota (HTTP {status})")
        spec = quota["spec"]
        memory = _memory_quantity_in_gibibytes(spec["requests.memory"]) if "requests.memory" in spec else float("inf")
        return _cpu_quantity_in_cores(spec["requests.cpu"]), memory

    def room(self) -> tuple[int, int, str, bool]:
        status, quota = self.call("GET", "/my-lab/quota")
        if status != 200 or not isinstance(quota, dict) or not isinstance(quota.get("spec"), dict):
            raise RuntimeError(f"Cannot read the project quota (HTTP {status})")
        spec, usage = quota["spec"], quota.get("usage") or {}
        capacity, free = _jobs_that_fit(spec), _jobs_that_fit(spec, usage)
        wording = _limiting_resource_wording(spec, usage)
        if "count/pods" not in spec:
            return capacity, free, wording, False
        pods, pods_used = float(spec["count/pods"]), float(usage.get("count/pods", 0))
        if pods_used >= POD_QUOTA_NEAR_FULL * pods:
            return capacity, 0, f"pod count: {pods_used:.0f} of {pods:g} pods", True
        share = math.floor(_POD_QUOTA_SHARE * pods / JOB_PODS_AT_MOST)
        ours = sum(str(service.get("id", "")).startswith(JOB_PREFIX) for service in self.services())
        if share - ours < free:
            free, wording = max(0, share - ours), f"pod share: {ours} OceanBench jobs of {share}"
        return min(capacity, share), free, wording, False

    def services(self) -> list[dict]:
        status, payload = self.call("GET", "/my-lab/services")
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"Cannot list the services (HTTP {status})")
        return payload.get("apps", [])


def _pod_state(service: dict) -> str:
    phases = set()
    for task in service.get("tasks") or []:
        status = task.get("status") if isinstance(task, dict) else None
        phase = status.get("status") if isinstance(status, dict) else status
        phases.add(str(phase or "").lower())
    if phases & {"failed", "error"}:
        return "failed"
    if phases & {"succeeded", "completed"}:
        return "succeeded"
    if "running" in phases:
        return "running"
    return "pending"


def _cpu_quantity_in_cores(value) -> float:
    text = str(value)
    return float(text[:-1]) / 1000 if text.endswith("m") else float(text)


_MEMORY_UNITS = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def _memory_quantity_in_gibibytes(value) -> float:
    text = str(value)
    for unit, factor in sorted(_MEMORY_UNITS.items(), key=lambda item: -len(item[0])):
        if text.endswith(unit):
            return float(text[: -len(unit)]) * factor / 2**30
    return float(text) / 2**30


_QUOTA_RESOURCES = (
    ("requests.cpu", _cpu_quantity_in_cores, JOB_CPU_COUNT, "CPU quota: {used:.1f} of {total:g} CPUs requested"),
    (
        "requests.memory",
        _memory_quantity_in_gibibytes,
        JOB_MEMORY_GIB,
        "memory quota: {used:.0f} of {total:g} GiB requested",
    ),
    ("count/pods", float, JOB_PODS_AT_MOST, "pod count: {used:.0f} of {total:g} pods"),
)


def _jobs_left_per_resource(spec: dict, usage: dict) -> list[tuple[float, str]]:
    return [
        ((total - used) / quota_per_job, wording.format(used=used, total=total))
        for key, parse_quantity, quota_per_job, wording in _QUOTA_RESOURCES
        if key in spec
        for total, used in [(parse_quantity(spec[key]), parse_quantity(usage.get(key, 0)))]
    ]


def _jobs_that_fit(spec: dict, usage: dict | None = None) -> int:
    left = _jobs_left_per_resource(spec, usage or {})
    return max(0, math.floor(min(jobs for jobs, _wording in left) + 1e-9)) if left else 10**6


def _limiting_resource_wording(spec: dict, usage: dict) -> str:
    left = _jobs_left_per_resource(spec, usage)
    return min(left, key=lambda item: item[0])[1] if left else ""


def without_secrets(lines: list[str]) -> list[str]:
    return [_HIDDEN_LINE if _LINE_THAT_MAY_HOLD_A_SECRET.search(line) else line for line in lines]


def warn(text: str) -> None:
    print(f"::warning::{text}" if on_github() else f"warning: {text}", flush=True)


class PrintedLines:

    def __init__(self) -> None:
        self._last_text: dict[tuple[str, str], str] = {}

    def print_when_changed(self, subject: str, cause: str, text: str, print_line: Callable[[str], None] = warn) -> None:
        if self._last_text.get((subject, cause)) != text:
            self._last_text[(subject, cause)] = text
            print_line(text)

    def forget(self, subject: str, cause: str) -> bool:
        return self._last_text.pop((subject, cause), None) is not None


def job_state(events: list[dict], name: str) -> str:
    job_events = own_events(events, name)
    # A pod "Failed" event can be a container restart or an image pull retry: only the Job gives up for good.
    gave_up = any(
        event.get("reason") in ("BackoffLimitExceeded", "DeadlineExceeded")
        and (event.get("involvedObject") or {}).get("kind") == "Job"
        for event in job_events
    )
    any_started = pod_started(events, name)
    queued = any(
        event.get("reason") == "FailedCreate" and "exceeded quota" in str(event.get("message", ""))
        for event in job_events
    )
    if gave_up:
        return QUOTA_EXPIRED if queued and not any_started else "failed"
    if process_started(events, name):
        return "started"
    return "queued" if queued else "pending"


def process_started(events: list[dict], name: str) -> bool:
    return any(
        event.get("reason") == "Started" and "clone-user-repository" not in str(event.get("message", ""))
        for event in own_events(events, name)
    )


def pods_created(events: list[dict], name: str) -> int:
    return sum(event.get("reason") == "SuccessfulCreate" for event in own_events(events, name))


def pod_started(events: list[dict], name: str) -> bool:
    return any(event.get("reason") in _POD_START_REASONS for event in own_events(events, name))


def pod_end_reasons(events: list[dict], name: str) -> list[str]:
    reasons = dict.fromkeys(
        str(event.get("reason", "")) for event in own_events(events, name) if not is_harmless_mount_warning(event)
    )
    return without_secrets(
        [reason for reason in reasons if reason and reason not in (*_NORMAL_REASONS, *_WAIT_FOR_NODE_REASONS)]
    )


def clone_started(events: list[dict], name: str) -> bool:
    return any(
        event.get("reason") == "Started" and "clone-user-repository" in str(event.get("message", ""))
        for event in own_events(events, name)
    )


def is_harmless_mount_warning(event: dict) -> bool:
    return event.get("reason") == "FailedMount" and "kube-root-ca.crt" in str(event.get("message", ""))


_POD_START_REASONS = ("Started", "Scheduled", "Pulling", "Created")
_NORMAL_REASONS = (
    *_POD_START_REASONS,
    "Pulled",
    "SuccessfulCreate",
    "SuccessfulDelete",
    "Completed",
    "BackoffLimitExceeded",
    "DeadlineExceeded",
    "FailedCreate",
)
_WAIT_FOR_NODE_REASONS = ("FailedScheduling", "TriggeredScaleUp", "NotTriggerScaleUp")


def own_events(events: list[dict], name: str) -> list[dict]:
    return [
        event
        for event in events
        if (event.get("involvedObject") or {}).get("name", "") == name
        or re.fullmatch(re.escape(name) + r"-[a-z0-9]{5}", (event.get("involvedObject") or {}).get("name", ""))
    ]


def delete_service(edito, name: str):
    status, payload = edito.call("DELETE", "/my-lab/app?path=" + urllib.parse.quote(name))
    if status == 200 and isinstance(payload, dict) and payload.get("success") is False:
        return _HELM_UNINSTALL_FAILED
    return status


def read_service_state(edito, name: str, pass_reads: dict | None = None) -> str:
    try:
        state = read_once_per_pass(edito, pass_reads, "service_state", name)
    except RuntimeError as error:
        edito.printed_lines.print_when_changed(
            name, "unread", f"{name}: {error}; counted as live unless its shard shows it dead", print
        )
        return "unread"
    if edito.printed_lines.forget(name, "unread"):
        print(f"{name}: its service reads again")
    return state


def start_pass(edito) -> dict:
    edito.retry_failed_gets = True
    return {}


def read_once_per_pass(edito, pass_reads: dict | None, read_name: str, service_name: str) -> Any:
    read = getattr(edito, read_name)
    if pass_reads is None:
        return read(service_name)
    key = (read_name, service_name)
    if key not in pass_reads:
        try:
            pass_reads[key] = (read(service_name), None)
        except RuntimeError as error:
            pass_reads[key] = (None, error)
            edito.retry_failed_gets = False
    value, error = pass_reads[key]
    if error is not None:
        raise error
    return value


def pass_events(edito):
    cache: list = []

    def read() -> list[dict] | None:
        if not cache:
            try:
                cache.append(edito.events(seconds=30))
            except (RuntimeError, AttributeError) as error:
                print(f"events not read: {error}")
                cache.append(None)
        return cache[0]

    return read
