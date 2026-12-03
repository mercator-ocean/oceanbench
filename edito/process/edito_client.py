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


AUTH_URL = "https://auth.dive.edito.eu/auth/realms/datalab/protocol/openid-connect/token"
API_URL = "https://datalab.dive.edito.eu/api"
JOB_CPU = "7200m"
JOB_MEMORY = "28Gi"
JOB_CPU_COUNT = 7.2
JOB_MEMORY_GIB = 28.0
# Edito.delete when Onyxia answers HTTP 200 but its helm uninstall failed.
UNINSTALL_FAILED = "helm uninstall failed"
# The statuses of a delete that removed the service, or found it gone.
DELETED = (200, 204, 404)
# Access tokens live a few minutes: refresh before this age, and on any 401.
TOKEN_REFRESH_SECONDS = 240
# A read (GET) that fails with a server error or a connection error is tried again after each of these waits.
GET_RETRY_SECONDS = (5, 10, 20, 40)
# Pod states of a service that may still write: resume never relaunches them, whatever the heartbeat says.
LIVE_STATES = ("pending", "running", "unread")
# A job whose Kubernetes Job gave up while its pod still waited for the quota: it never ran, so its relaunch uses
# no relaunch budget.
QUOTA_EXPIRED = "quota expired"
# A line of a log tail or an event that may hold a secret: an environment assignment, or a word of the kind.
SECRET_LINE = re.compile(
    r"^\s*(export\s+)?[A-Za-z_][A-Za-z0-9_]*=|secret|token|password|passwd|credential|access[_-]?key|api[_ -]?key"
    r"|authorization|bearer",
    re.IGNORECASE,
)
HIDDEN_LINE = "[line hidden: it may hold a secret]"


def on_github() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def mask(value: str) -> None:
    if value and on_github():
        print(f"::add-mask::{value}", flush=True)


class Edito:
    def __init__(self, project: str, region: str) -> None:
        self.project = project
        self.region = region
        # A watch pass turns this off after its first unreadable service, so 500s cost one request each.
        self.retry_gets = True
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
            with urllib.request.urlopen(urllib.request.Request(AUTH_URL, data=data, method="POST"), timeout=30) as r:
                self._token = json.load(r)["access_token"]
        except urllib.error.HTTPError as error:
            if error.code >= 500:
                raise RuntimeError(f"EDITO token exchange failed with HTTP {error.code}") from error
            sys.exit(f"EDITO token exchange failed with HTTP {error.code}")
        self._token_time = time.monotonic()
        mask(self._token)

    def _headers(self, accept: str) -> dict:
        if time.monotonic() - self._token_time > TOKEN_REFRESH_SECONDS:
            self._refresh()
        return {
            "Authorization": f"Bearer {self._token}",
            "ONYXIA-PROJECT": self.project,
            "ONYXIA-REGION": self.region,
            "Accept": accept,
        }

    def call(self, method: str, path: str, body=None, _retried: bool = False):
        """(HTTP status, payload); a GET is tried again on a server error or a connection error (status 0)."""
        waits = list(GET_RETRY_SECONDS) if method == "GET" and getattr(self, "retry_gets", True) else []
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
        """The namespace Kubernetes events, read from the event stream for at most ``seconds`` of wall-clock time.
        A stream that goes quiet until its timeout ends the read normally; a stream that cannot be opened, or breaks
        otherwise, raises RuntimeError: an empty list then always means a successful read with no event."""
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

    def service_status(self, name: str) -> str:
        status, payload = self.call("GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name))
        return str(payload.get("status", "")) if status == 200 and isinstance(payload, dict) else f"HTTP {status}"

    def service_state(self, name: str) -> str:
        """The state of a service from its pods: ``missing``, ``failed``, ``succeeded``, ``running`` or ``pending``
        (no pod yet, which is also a job queued for the quota, or a pod waiting for a node)."""
        status, payload = self.call("GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name))
        if status != 200 and name not in {service.get("id") for service in self.services()}:
            return "missing"
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"Reading the service {name} failed with HTTP {status}")
        return pod_state(payload)

    def podless_minutes(self, name: str) -> float | None:
        """Minutes since the service started when it has no pod at all (``tasks`` empty), else None."""
        status, payload = self.call("GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name))
        if status != 200 or not isinstance(payload, dict) or payload.get("tasks"):
            return None
        started = payload.get("startedAt")
        if not isinstance(started, (int, float)) or started <= 0:
            return None
        return (time.time() - started / 1000) / 60

    def quota(self) -> tuple[float, float]:
        """The CPUs and the memory (GiB) of the whole project quota (not what is free now)."""
        status, quota = self.call("GET", "/my-lab/quota")
        if status != 200 or not isinstance(quota, dict):
            sys.exit(f"Cannot read the project quota (HTTP {status})")
        spec = quota["spec"]
        memory = _gibibytes(spec["requests.memory"]) if "requests.memory" in spec else float("inf")
        return _cpu(spec["requests.cpu"]), memory

    def room(self) -> tuple[int, int]:
        """How many jobs the whole project quota holds, and how many fit in what is free now: the requests of every
        pod of the project count, other people's too. RuntimeError when the quota cannot be read."""
        status, quota = self.call("GET", "/my-lab/quota")
        if status != 200 or not isinstance(quota, dict) or not isinstance(quota.get("spec"), dict):
            raise RuntimeError(f"Cannot read the project quota (HTTP {status})")
        return jobs_that_fit(quota["spec"]), jobs_that_fit(quota["spec"], quota.get("usage") or {})

    def services(self) -> list[dict]:
        """The services of the project; RuntimeError when they cannot be listed."""
        status, payload = self.call("GET", "/my-lab/services")
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"Cannot list the services (HTTP {status})")
        return payload.get("apps", [])


def pod_state(service: dict) -> str:
    """The state of an Onyxia service from the phases of its pods (``tasks``): a failed or succeeded pod ends it."""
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


def _cpu(value) -> float:
    text = str(value)
    return float(text[:-1]) / 1000 if text.endswith("m") else float(text)


_MEMORY_UNITS = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def _gibibytes(value) -> float:
    """A Kubernetes memory quantity in GiB."""
    text = str(value)
    for unit, factor in sorted(_MEMORY_UNITS.items(), key=lambda item: -len(item[0])):
        if text.endswith(unit):
            return float(text[: -len(unit)]) * factor / 2**30
    return float(text) / 2**30


def jobs_that_fit(spec: dict, usage: dict | None = None) -> int:
    """How many jobs fit in the quota ``spec`` once ``usage`` is taken: the CPUs, the memory and the pod count."""
    usage = usage or {}
    left = [
        (parse(spec[key]) - parse(usage.get(key, 0))) / need
        for key, parse, need in (
            ("requests.cpu", _cpu, JOB_CPU_COUNT),
            ("requests.memory", _gibibytes, JOB_MEMORY_GIB),
            ("count/pods", float, 1.0),
        )
        if key in spec
    ]
    return max(0, math.floor(min(left) + 1e-9)) if left else 10**6


def without_secrets(lines: list[str]) -> list[str]:
    """``lines`` with every line that may hold a secret replaced by a notice."""
    return [HIDDEN_LINE if SECRET_LINE.search(line) else line for line in lines]


def warn(text: str) -> None:
    print(f"::warning::{text}" if on_github() else f"warning: {text}", flush=True)


def job_state(events: list[dict], name: str) -> str:
    """'started' once the process container of the job runs, 'failed' when the job gave up, 'queued' when Kubernetes
    cannot create its pod for the project quota (the Job controller retries until the quota frees), 'quota expired'
    when the job gave up while it was still waiting for the quota (no pod ever started), else 'pending'.
    """
    own = own_events(events, name)
    # Only the Job gives up for good: a pod "Failed" event can be a container restart or an image pull retry.
    gave_up = any(
        event.get("reason") in ("BackoffLimitExceeded", "DeadlineExceeded")
        and (event.get("involvedObject") or {}).get("kind") == "Job"
        for event in own
    )
    any_started = any(event.get("reason") in ("Started", "Scheduled", "Pulling", "Created") for event in own)
    queued = any(
        event.get("reason") == "FailedCreate" and "exceeded quota" in str(event.get("message", "")) for event in own
    )
    if gave_up:
        return QUOTA_EXPIRED if queued and not any_started else "failed"
    if any(
        event.get("reason") == "Started" and "clone-user-repository" not in str(event.get("message", ""))
        for event in own
    ):
        return "started"
    return "queued" if queued else "pending"


def own_events(events: list[dict], name: str) -> list[dict]:
    """The events of the Job of the service ``name`` and of its pods."""
    return [
        event
        for event in events
        if (event.get("involvedObject") or {}).get("name", "") == name
        or re.fullmatch(re.escape(name) + r"-[a-z0-9]{5}", (event.get("involvedObject") or {}).get("name", ""))
    ]


def delete_service(edito, name: str):
    """Delete a service: its HTTP status, or ``UNINSTALL_FAILED`` when Onyxia answers 200 with ``success: false``
    (its ``helm uninstall`` failed: the service may be gone from the listing while Kubernetes objects stay)."""
    status, payload = edito.call("DELETE", "/my-lab/app?path=" + urllib.parse.quote(name))
    if status == 200 and isinstance(payload, dict) and payload.get("success") is False:
        return UNINSTALL_FAILED
    return status


def read_service_state(edito, name: str) -> str:
    """The pod state of the service, or ``unread`` (counted as live) when EDITO cannot tell."""
    try:
        return edito.service_state(name)
    except RuntimeError as error:
        print(f"{name}: {error}; counted as live unless its shard shows it dead")
        return "unread"


class PassView:
    """EDITO as seen by one watch or resume pass: each service is read once (its error too), and after the first
    service that cannot be read, GETs are no longer retried, so a pass of many 500s stays short."""

    def __init__(self, edito) -> None:
        self._edito = edito
        self._cache: dict = {}
        edito.retry_gets = True

    def __getattr__(self, name: str):
        return getattr(self._edito, name)

    def _cached(self, method: str, name: str):
        key = (method, name)
        if key not in self._cache:
            try:
                self._cache[key] = (getattr(self._edito, method)(name), None)
            except RuntimeError as error:
                self._cache[key] = (None, error)
                self._edito.retry_gets = False
        value, error = self._cache[key]
        if error is not None:
            raise error
        return value

    def service_state(self, name: str) -> str:
        return self._cached("service_state", name)

    def podless_minutes(self, name: str) -> float | None:
        return self._cached("podless_minutes", name) if hasattr(self._edito, "podless_minutes") else None


def pass_events(edito):
    """A reader of the event stream that reads it at most once (None when it cannot be read)."""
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
