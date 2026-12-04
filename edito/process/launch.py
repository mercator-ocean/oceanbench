# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Launch OceanBench evaluations as EDITO "generic process" jobs, for the "Evaluate on EDITO" workflow.

For each challenger: one ``MODE=shard`` job per shard of start dates. Each shard writes its done marker, then reads
those of its siblings: the last one to finish wins the merge claim, merges the shards and compares the scores with
those published by main, in the same job. A challenger in one shard runs as one ``MODE=evaluate`` job. Nothing has to
wait on the GitHub side: this script launches the jobs and returns.

``report`` gathers the comparisons with main of an output prefix and lists the dead jobs; ``resume`` launches again
every job of an output prefix that has no success object and whose service has ended or is gone (the chart's Job has
``backoffLimit: 0``, so Kubernetes never retries one), even while its siblings run, and a merge as a ``MODE=merge``
job once every shard is done and no job of the challenger is live. A pending or running pod is never relaunched,
whatever its heartbeat. ``cleanup`` deletes the services of an output prefix that succeeded, and keeps the failed
ones so their logs stay visible.

Environment: ``EDITO_OFFLINE_TOKEN`` (EDITO account of project-oceanbench), ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, ``AWS_S3_ENDPOINT``, ``AWS_DEFAULT_REGION`` (of the bucket: the jobs write with these),
``COPERNICUSMARINE_SERVICE_USERNAME`` and ``COPERNICUSMARINE_SERVICE_PASSWORD``. No secret is ever printed: on
GitHub Actions the access token is masked as soon as it is received.
"""

import argparse
import calendar
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edito_job import (  # noqa: E402
    COMPARISON_FILE_NAME,
    NOT_COMPARED,
    DONE_MARKER,
    FAILED_MARKER,
    HEARTBEAT_MARKER,
    MERGE_CLAIM,
    MAX_SERVICE_NAME_LENGTH,
    MERGE_FAILED,
    SETUP_FAILURE,
    STALE_HEARTBEAT_MINUTES,
    TIMEOUT_FAILURE,
    _key_exists,
    _last_modified,
    _s3_client,
    claim_once,
    dead_shard_reason,
    heartbeat_prefix,
    is_setup_failure,
    is_timeout_failure,
    last_trace,
    marker_message,
    shard_sizes,
)

AUTH_URL = (
    "https://auth.dive.edito.eu/auth/realms/datalab/protocol/openid-connect/token"
)
API_URL = "https://datalab.dive.edito.eu/api"
CATALOG_ID = "core-processes"
PACKAGE_NAME = "generic"
PACKAGE_VERSION = "1.3.1"
BUCKET = "oceanbench-bucket"
SERVICES_FILE_NAME = "_services.json"
CLAIM_FILE_NAME = "_LAUNCH_CLAIM"
PLANNED_FILE_NAME = "_planned.json"
# The run deadline when deadline_hours is not given: first launch plus this, plus 1 h. It is separate from the
# per-job time limit (max_runtime_hours, 12 h when empty), so queues for quota leave room to relaunch.
DEFAULT_DEADLINE_HOURS = 48.0
# The per-job time limit when max_runtime_hours is empty.
DEFAULT_JOB_HOURS = 12
# Wait before re-reading a lease just written, so that of two watchers writing it at once only the last one holds it.
LEASE_SETTLE_SECONDS = 2.0
JOB_CPU = "7200m"
JOB_MEMORY = "28Gi"
JOB_CPU_COUNT = 7.2
JOB_MEMORY_GIB = 28.0
START_DATES = tuple(
    f"2024-{month:02d}-{day:02d}"
    for month, day in (
        (1, 3),
        (1, 10),
        (1, 17),
        (1, 24),
        (1, 31),
        (2, 7),
        (2, 14),
        (2, 21),
        (2, 28),
        (3, 6),
        (3, 13),
        (3, 20),
        (3, 27),
        (4, 3),
        (4, 10),
        (4, 17),
        (4, 24),
        (5, 1),
        (5, 8),
        (5, 15),
        (5, 22),
        (5, 29),
        (6, 5),
        (6, 12),
        (6, 19),
        (6, 26),
        (7, 3),
        (7, 10),
        (7, 17),
        (7, 24),
        (7, 31),
        (8, 7),
        (8, 14),
        (8, 21),
        (8, 28),
        (9, 4),
        (9, 11),
        (9, 18),
        (9, 25),
        (10, 2),
        (10, 9),
        (10, 16),
        (10, 23),
        (10, 30),
        (11, 6),
        (11, 13),
        (11, 20),
        (11, 27),
        (12, 4),
        (12, 11),
        (12, 18),
        (12, 25),
    )
)
QUICK_TEST_START_COUNT = 4
MAX_JOB_PREFIX_LENGTH = 12
# Minutes of evaluation per start date in one 7.2 CPU job, global region, read from S3 without staging. Measured from
# the step markers of the full-year t10 run of 2026-12-01 (range over its shards): glo12 5.5 to 8.0, langya 26 to 39,
# wenhai 22 to 38, xihe 23 to 38, glonet 1.9 to 2.5, 1 degree challengers 0.9 (hclimrep_1_degree) to 10.3
# (xihe_1_degree). Each value is the top of its range, a margin so that auto shards stay near one hour. The 1 degree
# variants read their full-resolution parent and interpolate it, so they cost like the parent's reads: the three
# 1/12 degree ones take xihe_1_degree's 10.3. Not measured: glo12_persistence (taken as glo12, same grid and size),
# hclimrep (conservative 5.0, about twice glonet), the other 1 degree variants, and every IBI run (IBI uses the
# global values, an upper bound for a smaller region). A challenger not listed takes the largest value.
MINUTES_PER_START = {
    "glo12": 8.0,
    "glo12_persistence": 8.0,  # not measured
    "wenhai": 38.0,
    "xihe": 38.0,
    "langya": 39.0,
    "glonet": 2.5,
    "hclimrep": 5.0,  # not measured
    "glo12_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "glo12_persistence_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "wenhai_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "xihe_1_degree": 10.3,
    "langya_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "glonet_1_degree": 3.0,  # not measured, conservative (hclimrep_1_degree measured 0.9)
    "hclimrep_1_degree": 3.0,  # measured 0.9, conservative like glonet_1_degree
}
# Setup before the evaluation and the merge of the last shard, counted in the max_runtime_hours guard.
SHARD_OVERHEAD_HOURS = 0.5
# auto: shards of about this many minutes of evaluation, so the 2 to 3 min of fixed setup stay near 5%.
TARGET_SHARD_MINUTES = 60.0
REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[2]
QUOTA_REFUSED = "refused for the quota"
LAUNCH_FAILED = "launch failed"
# The reference mixed layer depths of the full year, built once by a MODE=mld-store job: every job reads them, and
# checks one date against a fresh computation (VERIFY), never writes them.
DEFAULT_REPOSITORY = "https://github.com/mercator-ocean/oceanbench.git"
DEFAULT_MLD_STORE = "s3://oceanbench-bucket/public/benchmark/mld-store"
# Access tokens live a few minutes: refresh before this age, and on any 401.
TOKEN_REFRESH_SECONDS = 240
# A read (GET) that fails with a server error or a connection error is tried again after each of these waits.
GET_RETRY_SECONDS = (5, 10, 20, 40)
UNKNOWN = "unknown"
# A job that the launch or a pass left for later because the project quota had no room for it: it was never put on
# EDITO, so it has no service, is no attempt and uses no budget. The watch launches it once room frees.
WAITING = "waiting for room"
# The states of a job that never reached EDITO.
NOT_PUT = (QUOTA_REFUSED, LAUNCH_FAILED, WAITING)
# The watch runs a resume pass this often until every challenger has merged or the run is past its runtime.
WATCH_INTERVAL_MINUTES = 10.0
# Relaunches of one job by the watch, on top of those of the start check: a job hit hard at start still gets them.
MAX_WATCH_RELAUNCHES = 4
# Relaunches by the watch of a job whose attempt died before it started computing (no heartbeat since its launch):
# EDITO-side failures (sandbox, mount, DNS, OutOfcpu on a new node) that cost nothing but a pod, so a larger budget,
# bounded anyway by the run deadline.
MAX_START_RELAUNCHES = 10
# Relaunches of a job whose failed marker records a setup failure (network or S3 before the computation). The same
# message twice means a deterministic cause (wrong commit, pip conflict): the watch stops at once and reports it.
MAX_SETUP_RELAUNCHES = 2
# Attempts of one job in all, whatever their kind: the launch start check, the watch, relaunches that used no budget
# (quota expired, quota refused) and every name the job ever had (its dead names plus the current one). A hard cap,
# so the free relaunches and the uncounted ones cannot add up past the first attempt plus both budgets.
MAX_ATTEMPTS = 1 + MAX_START_RELAUNCHES + MAX_WATCH_RELAUNCHES
WATCH_LEASE_FILE_NAME = "_WATCH_LEASE"
# A watch pass starts only if this margin plus --max-start-minutes is left before --for-minutes ends.
WATCH_MARGIN_MINUTES = 5.0
STATE_LABELS = {
    "queued": "queued (waiting for quota)",
    "pending": "not started yet, no quota event seen (check with report)",
    QUOTA_REFUSED: "not launched (quota), run resume",
    WAITING: "waiting for room in the project quota, the watch launches it",
    UNKNOWN: "status unknown, check with report",
}
# Pod states of a service that may still write: resume never relaunches them, whatever the heartbeat says.
LIVE_STATES = ("pending", "running", "unread")
# A shard service this long after its start with no pod listed, no fresh heartbeat and no quota or start event is a Job
# that died and whose pod and events Kubernetes has since removed (events last about 1 hour): Onyxia still lists it
# as deployed, and its app GET lists no pod (``tasks`` empty) for running jobs too, so the heartbeat decides.
NO_POD_DEAD_MINUTES = 45.0
# A pass deletes the service of a finished job this long after its success object, so that the last upload of its
# diagnostics, which follows the results, is not cut. Kubernetes counts a finished pod in the quota until then.
SERVICE_DELETE_GRACE_MINUTES = 3.0
# A job whose Kubernetes Job gave up while its pod still waited for the quota: it never ran, so its relaunch uses
# no relaunch budget.
QUOTA_EXPIRED = "quota expired"
QUOTA_EXPIRED_REASON = "gave up while waiting for the quota, never ran"
# Each run with jobs waiting for room writes one object here on every pass, so that concurrent runs split the quota
# evenly (jobs_to_launch). An object older than WAITING_BOARD_FRESH_MINUTES is a run no longer watched.
WAITING_BOARD_PREFIX = "dev/benchmark/edito-waiting"
WAITING_BOARD_FRESH_MINUTES = 45.0
# Lines of the log tail of a failed shard or merge written to the summary and the log.
FAILURE_LOG_LINES = 20
# A line of a log tail or an event that may hold a secret: an environment assignment, or a word of the kind.
SECRET_LINE = re.compile(
    r"^\s*(export\s+)?[A-Za-z_][A-Za-z0-9_]*=|secret|token|password|passwd|credential|access[_-]?key|api[_ -]?key"
    r"|authorization|bearer",
    re.IGNORECASE,
)
HIDDEN_LINE = "[line hidden: it may hold a secret]"
CODE_FENCE = "`" * 3


def _on_github() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def _mask(value: str) -> None:
    if value and _on_github():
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
            with urllib.request.urlopen(
                urllib.request.Request(AUTH_URL, data=data, method="POST"), timeout=30
            ) as r:
                self._token = json.load(r)["access_token"]
        except urllib.error.HTTPError as error:
            sys.exit(f"EDITO token exchange failed with HTTP {error.code}")
        self._token_time = time.monotonic()
        _mask(self._token)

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
        waits = (
            list(GET_RETRY_SECONDS)
            if method == "GET" and getattr(self, "retry_gets", True)
            else []
        )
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
        request = urllib.request.Request(
            API_URL + path, data=data, method=method, headers=headers
        )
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
        otherwise, raises RuntimeError: an empty list then always means a successful read with no event.
        """
        request = urllib.request.Request(
            API_URL + "/my-lab/events", headers=self._headers("text/event-stream")
        )
        deadline = time.monotonic() + seconds
        events = []
        try:
            response = urllib.request.urlopen(request, timeout=max(seconds, 1))
        except urllib.error.HTTPError as error:
            if error.code == 401 and not _retried:
                self._refresh()
                return self.events(seconds, _retried=True)
            raise RuntimeError(
                f"Reading the EDITO events failed with HTTP {error.code}"
            ) from error
        except (urllib.error.URLError, OSError) as error:
            raise RuntimeError(
                f"Reading the EDITO events failed: {type(error).__name__}"
            ) from error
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
            raise RuntimeError(
                f"The EDITO event stream broke: {type(error).__name__}"
            ) from error
        return events

    def service_status(self, name: str) -> str:
        status, payload = self.call(
            "GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name)
        )
        return (
            str(payload.get("status", ""))
            if status == 200 and isinstance(payload, dict)
            else f"HTTP {status}"
        )

    def service_state(self, name: str) -> str:
        """The state of a service from its pods: ``missing``, ``failed``, ``succeeded``, ``running`` or ``pending``
        (no pod yet, which is also a job queued for the quota, or a pod waiting for a node).
        """
        status, payload = self.call(
            "GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name)
        )
        if status != 200 and name not in {
            service.get("id") for service in self.services()
        }:
            return "missing"
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"Reading the service {name} failed with HTTP {status}")
        return pod_state(payload)

    def podless_minutes(self, name: str) -> float | None:
        """Minutes since the service started when it has no pod at all (``tasks`` empty), else None."""
        status, payload = self.call(
            "GET", "/my-lab/app?serviceId=" + urllib.parse.quote(name)
        )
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
        memory = (
            _gibibytes(spec["requests.memory"])
            if "requests.memory" in spec
            else float("inf")
        )
        return _cpu(spec["requests.cpu"]), memory

    def room(self) -> tuple[int, int]:
        """How many jobs the whole project quota holds, and how many fit in what is free now: the requests of every
        pod of the project count, other people's too. RuntimeError when the quota cannot be read.
        """
        status, quota = self.call("GET", "/my-lab/quota")
        if (
            status != 200
            or not isinstance(quota, dict)
            or not isinstance(quota.get("spec"), dict)
        ):
            raise RuntimeError(f"Cannot read the project quota (HTTP {status})")
        return jobs_that_fit(quota["spec"]), jobs_that_fit(
            quota["spec"], quota.get("usage") or {}
        )

    def services(self) -> list[dict]:
        status, payload = self.call("GET", "/my-lab/services")
        if status != 200 or not isinstance(payload, dict):
            sys.exit(f"Cannot list the services (HTTP {status})")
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


_MEMORY_UNITS = {
    "Ki": 2**10,
    "Mi": 2**20,
    "Gi": 2**30,
    "Ti": 2**40,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
}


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


def jobs_to_launch(
    capacity: int, free: int, waiting: int, own_live: int, other_runs: int
) -> int:
    """How many of its ``waiting`` jobs a run launches now: at most the ``free`` room, and at most its share of the
    whole quota (``capacity`` jobs split evenly between it and the ``other_runs`` that wait for room) minus its
    ``own_live`` jobs. A run with nothing live gets one job whenever one fits, so that no run starves.
    """
    share = math.ceil(capacity / (1 + other_runs))
    allowed = max(share - own_live, 1 if own_live == 0 else 0)
    return max(0, min(free, waiting, allowed))


def _board_key(base: str) -> str:
    return f"{WAITING_BOARD_PREFIX}/{base.replace('/', '_')}.json"


def other_waiting_runs(client, base: str) -> int:
    """The other runs that wrote on the waiting board in the last ``WAITING_BOARD_FRESH_MINUTES``."""
    try:
        board = _list(client, WAITING_BOARD_PREFIX)
    except (
        Exception
    ) as error:  # noqa: BLE001 (unread: this run takes the whole quota as its share)
        print(f"waiting board not read: {type(error).__name__}")
        return 0
    now = time.time()
    return sum(
        1
        for key, when in board.items()
        if key != _board_key(base) and now - when < 60 * WAITING_BOARD_FRESH_MINUTES
    )


def _post_waiting(client, base: str, count: int) -> None:
    """Write how many jobs of the run wait for room on the board, or take the run off it when none does."""
    try:
        if count:
            body = json.dumps(
                {"output_prefix": base, "waiting": count, "time": time.time()}
            ).encode()
            client.put_object(Bucket=BUCKET, Key=_board_key(base), Body=body)
        else:
            client.delete_object(Bucket=BUCKET, Key=_board_key(base))
    except Exception as error:  # noqa: BLE001 (the board only balances concurrent runs)
        print(f"waiting board not written: {type(error).__name__}")


def _room_now(edito, client, base: str, wanted: int, own_live: int) -> int:
    """How many of ``wanted`` launches fit now (``jobs_to_launch``); 0 when the quota cannot be read."""
    try:
        capacity, free = edito.room()
    except RuntimeError as error:
        _warn(f"{error}: nothing launched in this pass")
        return 0
    others = other_waiting_runs(client, base)
    count = jobs_to_launch(capacity, free, wanted, own_live, others)
    print(
        f"project quota: room for {free} of {capacity} jobs, {own_live} of this run live, {others} other run(s)"
        f" waiting: launching {count} of {wanted}"
    )
    return count


def without_secrets(lines: list[str]) -> list[str]:
    """``lines`` with every line that may hold a secret replaced by a notice."""
    return [HIDDEN_LINE if SECRET_LINE.search(line) else line for line in lines]


def job_prefix(text: str) -> str:
    """The service name prefix: lowercase letters, digits and dashes, starting with a letter, at most 12 characters."""
    prefix = text.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,%d}" % (MAX_JOB_PREFIX_LENGTH - 1), prefix):
        sys.exit(
            f"The job prefix {text!r} must start with a letter and hold at most {MAX_JOB_PREFIX_LENGTH}"
            " lowercase letters, digits and dashes"
        )
    return prefix


def _service_name(job_prefix: str, challenger: str, run_id: str, suffix: str) -> str:
    """``<prefix><challenger>-<run id>-<suffix>``: only the challenger is shortened to fit, so that two runs never
    share a name."""
    tail = re.sub(r"[^a-z0-9-]+", "-", f"{run_id}-{suffix}".lower()).strip("-")
    stem = re.sub(r"[^a-z0-9-]+", "-", challenger.lower()).strip("-")
    room = MAX_SERVICE_NAME_LENGTH - len(job_prefix) - len(tail) - 1
    if room < 1:
        sys.exit(
            f"The run id {run_id!r} is too long for a service name of {MAX_SERVICE_NAME_LENGTH} characters"
        )
    return f"{job_prefix}{stem[:room].strip('-')}-{tail}"


def minutes_per_start(challenger: str) -> float:
    return MINUTES_PER_START.get(challenger, max(MINUTES_PER_START.values()))


def auto_shard_count(challenger: str, start_count: int) -> int:
    """Shards of about TARGET_SHARD_MINUTES: a whole number of start date pairs per shard (shard_sizes)."""
    pairs_per_shard = max(
        1, round(TARGET_SHARD_MINUTES / (2 * minutes_per_start(challenger)))
    )
    pair_count = (start_count + 1) // 2
    return max(1, -(-pair_count // pairs_per_shard))


def available_challengers() -> list[str]:
    """The challenger files."""
    return sorted(
        path.stem
        for path in (REPOSITORY_DIRECTORY / "challenger_datasets").glob("*.py")
    )


def _challengers(text: str) -> list[str]:
    available = available_challengers()
    if text.strip() == "all":
        return available
    names = [
        name.strip().removesuffix(".py") for name in text.split(",") if name.strip()
    ]
    unknown = [name for name in names if name not in available]
    if unknown or not names:
        sys.exit(
            f"Unknown challengers {unknown}: choose among {', '.join(available)} or all"
        )
    return names


def _start_groups(
    start_dates: tuple[str, ...], sizes: list[int]
) -> list[tuple[str, ...]]:
    ends = [sum(sizes[: index + 1]) for index in range(len(sizes))]
    return [start_dates[end - size : end] for size, end in zip(sizes, ends)]


def selected_start_dates(scope: str) -> tuple[str, ...]:
    if scope == "year":
        return START_DATES
    if scope == "quick":
        return START_DATES[:QUICK_TEST_START_COUNT]
    sys.exit(f"The scope is year or quick, not {scope!r}")


def _dev_prefix(text: str) -> str:
    base = text.strip().strip("/")
    if not base.startswith("dev/") or ".." in base.split("/"):
        sys.exit(f"The output prefix must be under dev/, not {base!r}")
    return base


def plan(arguments: argparse.Namespace) -> list[dict]:
    """The jobs of every challenger, challengers with most jobs first; the last shard to finish merges."""
    start_dates = selected_start_dates(arguments.scope)
    start_count = None if arguments.scope == "year" else len(start_dates)
    base = _dev_prefix(arguments.output_prefix)
    name_prefix = job_prefix(arguments.job_prefix)
    challengers = []
    for challenger in _challengers(arguments.challengers):
        auto_count = auto_shard_count(challenger, len(start_dates))
        text = arguments.shards.strip()
        if text not in ("", "auto") and not (text.isdigit() and int(text) > 0):
            sys.exit(f"shards is auto or a positive number, not {arguments.shards!r}")
        shard_count = int(text) if text not in ("", "auto") else auto_count
        sizes = shard_sizes(len(start_dates), shard_count)
        hours = max(sizes) * minutes_per_start(challenger) / 60 + SHARD_OVERHEAD_HOURS
        if hours > float(arguments.max_runtime_hours or DEFAULT_JOB_HOURS):
            sys.exit(
                f"{challenger} in {len(sizes)} shard(s) needs about {hours:.0f} h per job, over"
                f" max_runtime_hours={arguments.max_runtime_hours}: choose more shards (auto gives {auto_count})"
            )
        region = getattr(arguments, "evaluation_region", "global")
        prefix = (
            f"{base}/{challenger}"
            if region == "global"
            else f"{base}/{region}/{challenger}"
        )
        common = {
            "CHALLENGER": challenger,
            "REGION": region,
            "OUTPUT_BUCKET": BUCKET,
            "MAX_RUNTIME_HOURS": arguments.max_runtime_hours or str(DEFAULT_JOB_HOURS),
            **(
                {"COMMIT": arguments.commit} if getattr(arguments, "commit", "") else {}
            ),
        }
        mld_store = getattr(arguments, "mld_store", DEFAULT_MLD_STORE).strip()
        if mld_store:
            common.update(
                OCEANBENCH_MLD_STORE=mld_store, OCEANBENCH_MLD_STORE_VERIFY="1"
            )
        jobs = []
        if len(sizes) == 1:
            inputs = {
                **common,
                "MODE": "evaluate",
                "OUTPUT_PREFIX": f"{prefix}/merged",
                "COMPARE_WITH_MAIN": "true",
            }
            if start_count:
                inputs["START_COUNT"] = str(start_count)
            jobs.append(
                {
                    "name_parts": [name_prefix, challenger, arguments.run_id, "all"],
                    "inputs": inputs,
                }
            )
        else:
            shard_prefixes = [
                f"{prefix}/shards/shard-{index + 1}" for index in range(len(sizes))
            ]
            merge_inputs = {
                "SHARD_PREFIXES": ",".join(shard_prefixes),
                "MERGE_OUTPUT_PREFIX": f"{prefix}/merged",
                "COMPARE_WITH_MAIN": "true",
            }
            if start_count:
                merge_inputs["MERGE_START_COUNT"] = str(start_count)
            for index, group in enumerate(_start_groups(start_dates, sizes)):
                jobs.append(
                    {
                        "name_parts": [
                            name_prefix,
                            challenger,
                            arguments.run_id,
                            f"s{index + 1}",
                        ],
                        "starts": len(group),
                        "inputs": {
                            **common,
                            "MODE": "shard",
                            "START_DATES": ",".join(group),
                            "LAGRANGIAN_SEEDING_START_DATE": start_dates[0],
                            "LAST_START_DATE": start_dates[-1],
                            "OUTPUT_PREFIX": shard_prefixes[index],
                            **merge_inputs,
                        },
                    }
                )
        for job in jobs:
            job.update(
                name=_service_name(*job["name_parts"]),
                repository=getattr(arguments, "repository", DEFAULT_REPOSITORY),
                branch=getattr(arguments, "branch", "main"),
                dead_names=[],
            )
        challengers.append({"challenger": challenger, "prefix": prefix, "jobs": jobs})
    challengers.sort(key=lambda entry: -len(entry["jobs"]))
    return challengers


def friendly_name(name: str, actor: str) -> str:
    """The Datalab name of a job: its service name and the GitHub user who launched it (letters, digits, - and _)."""
    actor = re.sub(r"[^A-Za-z0-9_-]", "", actor)[:39]
    return f"{name} by {actor}" if actor else name


def _launch_body(name: str, inputs: dict, repository: str, branch: str) -> dict:
    """The generic process clones ``branch``; run-evaluation.sh then checks out ``COMMIT`` when given."""
    options = {
        "configuration": {
            "source": "My code is based on a Python or Shell script",
            "script": {
                "entrypointPath": "edito/process/run-evaluation.sh",
                "environmentPath": "edito/process/environment.yaml",
            },
            "git": {"repository": repository, "branch": branch},
        },
        "target": {
            "type": "My process should execute on EDITO Cloud",
            "edito": {
                "requests": {"cpu": JOB_CPU, "memory": JOB_MEMORY},
                "limits": {"cpu": JOB_CPU, "memory": JOB_MEMORY},
            },
        },
        # JOB_NAME lets a shard tell the heartbeat of its own earlier attempt from that of another job.
        "processInputs": [
            {"name": key, "value": value}
            for key, value in {**inputs, "JOB_NAME": name}.items()
        ],
        "s3": {
            "enabled": True,
            "accessKeyId": os.environ["AWS_ACCESS_KEY_ID"],
            "secretAccessKey": os.environ["AWS_SECRET_ACCESS_KEY"],
            "sessionToken": "",
            "endpoint": os.environ["AWS_S3_ENDPOINT"],
            "defaultRegion": os.environ.get("AWS_DEFAULT_REGION", ""),
        },
        "copernicusMarine": {
            "enabled": True,
            "username": os.environ["COPERNICUSMARINE_SERVICE_USERNAME"],
            "password": os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"],
        },
    }
    return {
        "catalogId": CATALOG_ID,
        "packageName": PACKAGE_NAME,
        "packageVersion": PACKAGE_VERSION,
        "name": name,
        "friendlyName": friendly_name(name, os.environ.get("GITHUB_ACTOR", "")),
        # Shared so every project member sees the job in the Datalab, whoever launched it.
        "share": True,
        "options": options,
    }


def _prefix_holds_objects(client, prefix: str) -> bool:
    return bool(
        client.list_objects_v2(
            Bucket=BUCKET, Prefix=prefix.rstrip("/") + "/", MaxKeys=1
        ).get("KeyCount")
    )


def _claim(client, prefix: str, run_id: str) -> bool:
    """Write the claim object of a challenger prefix; False when another launch holds it or the prefix has files.
    The write is conditional (``If-None-Match: *``, honoured by CloudFerro: 412 on the second writer).
    """
    if _prefix_holds_objects(client, prefix):
        return False
    return claim_once(client, BUCKET, f"{prefix}/{CLAIM_FILE_NAME}", f"run {run_id}")


def _planned(client, base: str) -> list[str]:
    try:
        return list(
            json.loads(
                client.get_object(Bucket=BUCKET, Key=f"{base}/{PLANNED_FILE_NAME}")[
                    "Body"
                ].read()
            )
        )
    except Exception:  # noqa: BLE001 (none yet)
        return []


def _add_planned(client, base: str, prefixes: list[str]) -> None:
    """Record the challenger prefixes a launch plans under the run, so the watch reports one never launched."""
    merged = sorted(set(_planned(client, base)) | set(prefixes))
    client.put_object(
        Bucket=BUCKET,
        Key=f"{base}/{PLANNED_FILE_NAME}",
        Body=json.dumps(merged).encode(),
    )


def launch(arguments: argparse.Namespace) -> None:
    challengers = plan(arguments)
    edito = Edito(arguments.project, arguments.region)
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "COPERNICUSMARINE_SERVICE_PASSWORD",
    ):
        _mask(os.environ.get(name, ""))
    client = _s3_client()
    quota_cpu, quota_memory = edito.quota()
    if JOB_CPU_COUNT > quota_cpu + 1e-9 or JOB_MEMORY_GIB > quota_memory + 1e-9:
        sys.exit(
            f"One job needs {JOB_CPU_COUNT} CPU and {JOB_MEMORY_GIB:.0f} GiB, more than the whole project quota"
            f" ({quota_cpu:g} CPU, {quota_memory:.0f} GiB): it could never start"
        )
    existing = {service.get("id") for service in edito.services()}
    base = _dev_prefix(arguments.output_prefix)
    room = _room_now(
        edito, client, base, sum(len(entry["jobs"]) for entry in challengers), 0
    )
    launched, waiting, refused, claimed = [], [], [], []

    def write_manifests() -> None:
        for entry in claimed:
            _write_manifest(client, entry)

    try:
        for entry in challengers:
            clashes = [job["name"] for job in entry["jobs"] if job["name"] in existing]
            if clashes:
                refused.append(
                    (
                        entry["challenger"],
                        f"services already exist: {', '.join(clashes)}",
                    )
                )
                continue
            if not _claim(client, entry["prefix"], arguments.run_id):
                refused.append(
                    (
                        entry["challenger"],
                        f"s3://{BUCKET}/{entry['prefix']}/ is not empty or claimed",
                    )
                )
                continue
            # Planned once claimed: a prefix that another run holds never enters this run's list.
            _add_planned(
                client, _dev_prefix(arguments.output_prefix), [entry["prefix"]]
            )
            # Until its PUT, a job never reached EDITO: if the launch stops, the watch launches it under its own name.
            for job in entry["jobs"]:
                job["state"] = LAUNCH_FAILED
            claimed.append(entry)
            # The watch job acts only on a prefix that this launch claimed.
            _set_output("claimed", "true")
            for job in entry["jobs"]:
                if len(launched) >= room:
                    # No room in the project quota: the watch launches it once jobs end, ours or others'.
                    job["state"] = WAITING
                    waiting.append((entry["challenger"], job))
                    continue
                _wave_pause(arguments, len(launched))
                # A PUT that raises may still have created the service: counted as an attempt that exists.
                job["state"] = UNKNOWN
                job["launched_at"] = time.time()
                _put_job(edito, job)
                launched.append((entry["challenger"], job))
            _write_manifest(client, entry)
        _post_waiting(client, base, len(waiting))
        failures = _start_with_retries(
            edito,
            [job for _, job in launched],
            arguments,
            write_manifests,
            client=client,
        )
    finally:
        write_manifests()
    _summary(arguments, challengers, [*launched, *waiting], refused)
    if failures:
        sys.exit("Jobs that did not start:\n" + "\n".join(failures))
    if refused or not (launched or waiting):
        sys.exit(1)


def is_quota_refusal(status: int, payload) -> bool:
    """Whether Onyxia refused a launch for the project quota (not tested live: the wording is Kubernetes')."""
    return status != 200 and "quota" in str(payload).lower()


def _put_job(edito: Edito, job: dict) -> None:
    """Launch one job with its own repository and branch. A refusal is recorded on the job, never raised: a quota
    refusal waits for resume, any other is listed as a launch failure. A connection error is not retried, since the
    service may exist: the job stays unknown and the start check reads its status, so the other jobs still launch.
    """
    try:
        status, payload = edito.call(
            "PUT",
            "/my-lab/app",
            _launch_body(job["name"], job["inputs"], job["repository"], job["branch"]),
        )
    except OSError as error:
        job["state"] = UNKNOWN
        _warn(
            f"{job['name']}: the launch call failed ({error}); the service may exist, its status is checked next"
        )
        return
    if is_quota_refusal(status, payload):
        job["state"] = QUOTA_REFUSED
        print(
            f"{job['name']}: refused by EDITO for the quota (HTTP {status}); run action resume once jobs end"
        )
        return
    if status != 200:
        detail = (
            (payload.get("detail") or payload.get("error") or "")
            if isinstance(payload, dict)
            else ""
        )
        job["state"] = LAUNCH_FAILED
        print(f"Launching {job['name']} failed with HTTP {status} {detail}", flush=True)
        return
    job.pop("state", None)
    print(
        f"launched {job['name']}: {job['inputs']['MODE']} {_starts_label(job['inputs'])}",
        flush=True,
    )


def _start_with_retries(
    edito: Edito,
    jobs: list[dict],
    arguments: argparse.Namespace,
    on_change=None,
    client=None,
) -> list[str]:
    """A pod on a node that the cluster just added can die in its git clone: launch such a job again under a new name.

    DNS does not work on a new node for its first minutes, so wait before each relaunch. All the checks and waits
    together stay within --max-start-minutes. The failed service stays on EDITO with its events. The job dicts are
    updated with the name that runs, and ``on_change`` saves them after each relaunch. With ``client``, the events of
    each job that died are saved to its ``events.txt`` before anything else, as its service and events go away with
    the relaunch. Jobs refused for the quota are not checked and are no failure: resume launches them.
    """
    deadline = time.monotonic() + 60 * float(arguments.max_start_minutes)
    wait_minutes = float(arguments.relaunch_wait_minutes)
    to_check = [job for job in jobs if job.get("state") not in NOT_PUT]
    for attempt in range(1, int(arguments.max_relaunches) + 2):
        if not to_check:
            break
        remaining = (deadline - time.monotonic()) / 60
        states = verify_started(
            edito,
            [job["name"] for job in to_check],
            min(float(arguments.verify_minutes), remaining),
        )
        for job in to_check:
            job["state"] = states[job["name"]]
            if job["state"] == "failed":
                job["state"] = _confirmed_failure(edito, job["name"])
        died = [job for job in to_check if job["state"] == "failed"]
        if died and client is not None:
            _save_events(client, _pass_events(edito), died)
        if not died or attempt > int(arguments.max_relaunches):
            break
        if (deadline - time.monotonic()) / 60 < wait_minutes + 1:
            print(
                f"Not relaunching {len(died)} dead job(s): the {arguments.max_start_minutes} min start budget is spent"
            )
            break
        print(
            f"{len(died)} job(s) died before their process started, probably DNS not ready on a new node:"
            f" waiting {wait_minutes:g} min before relaunch {attempt} of {arguments.max_relaunches}",
            flush=True,
        )
        time.sleep(60 * wait_minutes)
        for index, job in enumerate(list(died)):
            original = job["name"]
            # Never two copies of a shard: the dead service goes first; a job whose deletion fails is not relaunched.
            status, _ = edito.call(
                "DELETE", "/my-lab/app?path=" + urllib.parse.quote(original)
            )
            if status >= 300 and status != 404:
                job["state"] = UNKNOWN
                died.remove(job)
                _warn(
                    f"{original}: deleting the dead service failed (HTTP {status}), so it is not relaunched"
                )
                continue
            print(f"{original} died before its process started: launching it again")
            _wave_pause(arguments, index)
            _relaunch(edito, job)
        if on_change:
            on_change()
        to_check = [job for job in died if job.get("state") not in NOT_PUT]
    for job in jobs:
        if job.get("state") == UNKNOWN:
            _warn(
                f"{job['name']}: EDITO did not return its status during the start check: check it with action report"
            )
    # A pending job is most likely queued for the quota without an event seen yet: Kubernetes starts it later.
    for job in jobs:
        if job.get("state") == "pending":
            _warn(
                f"{job['name']}: not started after the {arguments.verify_minutes} min check and no quota event seen;"
                " it stays queued in Kubernetes, check it later with action report"
            )
    return [
        f"{job['name']}: {job.get('state', 'not checked')}"
        for job in jobs
        if job.get("state")
        not in ("started", "queued", "pending", UNKNOWN, QUOTA_REFUSED, WAITING)
    ]


def _confirmed_failure(edito: Edito, name: str) -> str:
    """Check a job the events call failed against its service before relaunching it: a shard must never run twice."""
    try:
        state = edito.service_state(name)
    except RuntimeError:
        return UNKNOWN
    # A Job past its backoff limit may have no pod left: only a live pod or an unreadable status stops the relaunch.
    return "started" if state in ("running", "succeeded") else "failed"


def _warn(text: str) -> None:
    print(f"::warning::{text}" if _on_github() else f"warning: {text}", flush=True)


def _retry_name(job: dict, attempt: int) -> str:
    """The name of a relaunch: the run id and suffix stay whole, only the challenger is shortened to fit."""
    suffix = f"-r{attempt}"
    if job.get("name_parts"):
        prefix, challenger, run_id, job_suffix = job["name_parts"]
        return _service_name(prefix, challenger, run_id, f"{job_suffix}{suffix}")
    stem = re.sub(r"-r[0-9]+$", "", job["name"])
    return f"{stem[: MAX_SERVICE_NAME_LENGTH - len(suffix)].rstrip('-')}{suffix}"


def job_state(events: list[dict], name: str) -> str:
    """'started' once the process container of the job runs, 'failed' when the job gave up, 'queued' when Kubernetes
    cannot create its pod for the project quota (the Job controller retries until the quota frees), 'quota expired'
    when the job gave up while it was still waiting for the quota (no pod ever started), else 'pending'.
    """
    own = _own_events(events, name)
    # Only the Job gives up for good: a pod "Failed" event can be a container restart or an image pull retry.
    gave_up = any(
        event.get("reason") in ("BackoffLimitExceeded", "DeadlineExceeded")
        and (event.get("involvedObject") or {}).get("kind") == "Job"
        for event in own
    )
    any_started = any(
        event.get("reason") in ("Started", "Scheduled", "Pulling", "Created")
        for event in own
    )
    queued = any(
        event.get("reason") == "FailedCreate"
        and "exceeded quota" in str(event.get("message", ""))
        for event in own
    )
    if gave_up:
        return QUOTA_EXPIRED if queued and not any_started else "failed"
    if any(
        event.get("reason") == "Started"
        and "clone-user-repository" not in str(event.get("message", ""))
        for event in own
    ):
        return "started"
    return "queued" if queued else "pending"


def _own_events(events: list[dict], name: str) -> list[dict]:
    """The events of the Job of the service ``name`` and of its pods."""
    return [
        event
        for event in events
        if (event.get("involvedObject") or {}).get("name", "") == name
        or re.fullmatch(
            re.escape(name) + r"-[a-z0-9]{5}",
            (event.get("involvedObject") or {}).get("name", ""),
        )
    ]


def verify_started(edito: Edito, names: list[str], minutes: float) -> dict[str, str]:
    """The state of each launched service: started, pending (no node yet), failed before its process, missing, or
    unknown when its status could not be read until the end of the check."""

    def from_status(status: str) -> str:
        if status == "deployed":
            return "pending"
        unread = status == "HTTP 0" or re.fullmatch(r"HTTP 5[0-9][0-9]", status)
        return UNKNOWN if unread else f"service status {status}"

    states = {name: from_status(edito.service_status(name)) for name in names}
    deadline = time.monotonic() + 60 * minutes
    # The event stream replays recent events on each connection: keep each event once.
    seen: dict[str, dict] = {}
    while (
        any(state in ("pending", UNKNOWN) for state in states.values())
        and time.monotonic() < deadline
    ):
        states = {
            name: from_status(edito.service_status(name)) if state == UNKNOWN else state
            for name, state in states.items()
        }
        try:
            read = edito.events(seconds=30)
        except RuntimeError as error:
            # The check goes on to its deadline; a failed read waits as long as a read would have taken.
            print(f"events not read: {error}")
            time.sleep(max(0.0, min(30.0, deadline - time.monotonic())))
            read = []
        for event in read:
            seen.setdefault(_event_key(event), event)
        events = list(seen.values())
        states = {
            name: job_state(events, name) if state == "pending" else state
            for name, state in states.items()
        }
    for name, state in states.items():
        print(f"{name}: {STATE_LABELS.get(state, state)}")
    return states


def _event_key(event: dict) -> str:
    uid = (event.get("metadata") or {}).get("uid")
    return uid or json.dumps(event, sort_keys=True)


def _manifest_key(prefix: str) -> str:
    return f"{prefix}/{SERVICES_FILE_NAME}"


def _success_key(prefix: str, job: dict) -> str:
    if job["inputs"]["MODE"] == "shard":
        return f"{job['inputs']['OUTPUT_PREFIX']}/{DONE_MARKER}"
    return f"{prefix}/merged/{COMPARISON_FILE_NAME}"


def _write_manifest(client, entry: dict) -> None:
    """The jobs of a challenger: their service names (dead ones too), inputs (no secret is an input), repository,
    branch and commit, the object each writes on success and their launch state. Cleanup and resume read it.
    """
    manifest = {
        "version": 2,
        "launched_at": entry.setdefault("launched_at", time.time()),
        "jobs": [
            {
                "name": job["name"],
                "name_parts": job.get("name_parts", []),
                "dead_names": job.get("dead_names", []),
                "inputs": job["inputs"],
                "repository": job["repository"],
                "branch": job["branch"],
                "commit": job["inputs"].get("COMMIT", ""),
                "success_key": _success_key(entry["prefix"], job),
                "state": job.get("state", ""),
                **({"launched_at": job["launched_at"]} if "launched_at" in job else {}),
            }
            for job in entry["jobs"]
        ],
    }
    client.put_object(
        Bucket=BUCKET,
        Key=_manifest_key(entry["prefix"]),
        Body=json.dumps(manifest, indent=2).encode(),
    )


def read_manifest(client, key: str) -> dict:
    manifest = json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    for job in manifest["jobs"]:
        job.setdefault("dead_names", [])
    return manifest


def _starts_label(inputs: dict) -> str:
    dates = inputs.get("START_DATES", "")
    if dates:
        first, *_, last = dates.split(",") if "," in dates else (dates, dates)
        return f"{len(dates.split(','))} from {first} to {last}"
    return f"first {inputs['START_COUNT']}" if "START_COUNT" in inputs else "all"


def _write_summary(text: str) -> None:
    print(text)
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as file:
            file.write(text)


def _summary(arguments, challengers, launched, refused) -> None:
    lines = [
        "## Evaluate on EDITO",
        "",
        f"Branch `{arguments.branch}`, project `{arguments.project}`, bucket `{BUCKET}`.",
        "",
        "| Challenger | Service | Mode | Start dates | State | Output prefix |",
        "|---|---|---|---|---|---|",
    ]
    for challenger, job in launched:
        inputs = job["inputs"]
        state = job.get("state", "not checked")
        lines.append(
            f"| {challenger} | `{job['name']}` | {inputs['MODE']} | {_starts_label(inputs)} "
            f"| {STATE_LABELS.get(state, state)} | `s3://{BUCKET}/{inputs['OUTPUT_PREFIX']}/` |"
        )
    for challenger, reason in refused:
        lines.append(f"| {challenger} | not launched: {reason} | | | | |")
    waiting = [
        job["name"]
        for _, job in launched
        if job.get("state") in ("queued", QUOTA_REFUSED, WAITING)
    ]
    if waiting:
        lines += [
            "",
            f"**{len(waiting)} job(s) wait for the project quota.** The launch starts only the jobs that fit in the"
            " room free in the project quota (other people's jobs count); the watch launches the others as room frees,"
            " sharing it evenly with the other runs that wait.",
        ]
    lines += [
        "",
        "The scores file and `comparison-with-main.md` of each challenger end up under"
        " `<output prefix>/<challenger>/merged/`.",
        f"Once the jobs are done, run this workflow with action `report` and output prefix `{arguments.output_prefix}`"
        " to gather the comparisons with main, then with action `cleanup` to delete the services that succeeded.",
    ]
    _write_summary("\n".join(lines) + "\n")


def report(arguments: argparse.Namespace) -> None:
    """Gather the comparisons with main written under the output prefix into the step summary, and list the jobs
    and merges that resume would launch again. The bucket is listed once."""
    base = _dev_prefix(arguments.output_prefix)
    client = _s3_client()
    listing = _list(client, base)
    keys = sorted(
        key for key in listing if key.endswith(f"/merged/{COMPARISON_FILE_NAME}")
    )
    sections = [
        client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode()
        for key in keys
    ]
    header = f"## Evaluate on EDITO: comparison with main\n\n`s3://{BUCKET}/{base}/`, {len(keys)} challengers done.\n\n"
    failed = sorted(key for key in listing if key.endswith("/" + FAILED_MARKER))
    if failed:
        timed_out = [key for key in failed if _timed_out(client, key)]
        header += "Failed shards: " + ", ".join(f"`{key}`" for key in failed) + "\n\n"
        if timed_out:
            header += (
                "**Timed out at MAX_RUNTIME_HOURS** (not an evaluation failure, not relaunched at the same size): "
                + ", ".join(f"`{key}`" for key in timed_out)
                + ". timeout: rerun with more shards.\n\n"
            )
    not_compared = [
        key for key, section in zip(keys, sections) if NOT_COMPARED in section
    ]
    if not_compared:
        header += (
            f"**{NOT_COMPARED}** (no published scores of main found): "
            + ", ".join(f"`{key.split('/merged/')[0]}`" for key in not_compared)
            + "\n\n"
        )
    manifests = _manifests(client, listing)
    edito = (
        Edito(arguments.project, arguments.region)
        if manifests or f"{base}/{PLANNED_FILE_NAME}" in listing
        else None
    )
    now = time.time()
    dead, beating_late, merges, relaunches, waiting = [], [], [], [], []
    for key, manifest, launched_at in manifests:
        relaunches += [
            f"`{job['name']}` {len(job['dead_names'])}"
            for job in manifest["jobs"]
            if job["dead_names"]
        ]
        for job in _unfinished(listing, manifest):
            if job.get("state") == WAITING:
                waiting.append(f"`{job['name']}`")
                continue
            state = _state(edito, job["name"])
            if state not in LIVE_STATES:
                trace = _trace(client, job)
                dead.append(
                    f"`{job['name']}` (service {state}, no success object"
                    + (f"; {trace})" if trace else ")")
                )
            elif state == "running" and job["inputs"].get("MODE") == "shard":
                reason = dead_shard_reason(
                    client, BUCKET, job["inputs"]["OUTPUT_PREFIX"], now, launched_at
                )
                if reason:
                    beating_late.append(f"`{job['name']}` ({reason})")
        merge = _merge_to_resume(listing, client, manifest, key)
        if merge:
            merges.append(f"`{key.rsplit('/', 1)[0]}` ({merge})")
    if dead:
        header += (
            "Jobs that ended without success: "
            + ", ".join(dead)
            + f". Run action `resume` with output prefix `{base}`: it launches them again now, even while their"
            " siblings run.\n\n"
        )
    if beating_late:
        header += (
            "Running pods with a stopped heartbeat: "
            + ", ".join(beating_late)
            + ". Resume never touches a pending or running pod; delete the service on EDITO to have resume launch"
            " it again.\n\n"
        )
    if waiting:
        header += (
            "Jobs waiting for room in the project quota (the watch launches them): "
            + ", ".join(waiting)
            + "\n\n"
        )
    failures = failure_sections(failure_details(client, listing))
    if failures:
        header += "\n".join(failures) + "\n\n"
    if relaunches:
        header += (
            "Relaunches per job (at start or by resume): "
            + ", ".join(relaunches)
            + "\n\n"
        )
    if merges:
        header += (
            "Merges to run again: "
            + ", ".join(merges)
            + f". Run action `resume` with output prefix `{base}`: it launches a `MODE=merge` job.\n\n"
        )
    rows, state = run_state(client, edito, base) if edito is not None else ([], "empty")
    _write_summary(header + _report_state(rows, state) + "\n".join(sections))
    ending = REPORT_ENDINGS[state]
    if state == "ended" or (state == "empty" and not keys):
        sys.exit(ending)
    print(ending)


REPORT_ENDINGS = {
    "merged": "Every challenger has merged: the comparisons with main are below.",
    "open": "The run is still in progress: the table says what is merged and what still runs. Run `report` again"
    " once the watch has ended.",
    "ended": "The run has ended, but not every challenger merged: see the table and the failures. Action `resume`"
    " relaunches by hand the jobs the watch gave up or that failed.",
    "empty": "No run under this output prefix (no `_services.json`): check the output prefix, or the launch log.",
}


def _report_state(rows: list[tuple[str, str, str]], state: str) -> str:
    """The state of the run for the report: one line, then each challenger with its state (``run_state``)."""
    table = ["| Challenger | State | Results |", "|---|---|---|"] if rows else []
    table += [
        f"| `{challenger}` | {text} | `{path}` |" for challenger, text, path in rows
    ]
    return "\n".join([REPORT_ENDINGS[state], "", *table, "", ""])


def _list(client, base: str) -> dict[str, float]:
    """Every key under ``base`` with its time, from one listing."""
    return {
        entry["Key"]: (
            entry["LastModified"].timestamp()
            if hasattr(entry.get("LastModified"), "timestamp")
            else 0.0
        )
        for page in client.get_paginator("list_objects_v2").paginate(
            Bucket=BUCKET, Prefix=base + "/"
        )
        for entry in page.get("Contents", [])
    }


def _manifests(client, listing: dict[str, float]) -> list[tuple[str, dict, float]]:
    """Each manifest key, its content and its time (the last launch or resume of its jobs)."""
    return [
        (key, read_manifest(client, key), listing[key])
        for key in sorted(listing)
        if key.endswith("/" + SERVICES_FILE_NAME)
    ]


def _unfinished(listing: dict[str, float], manifest: dict) -> list[dict]:
    return [job for job in manifest["jobs"] if job["success_key"] not in listing]


def _state(edito, name: str) -> str:
    """The pod state of the service, or ``unread`` (counted as live) when EDITO cannot tell."""
    try:
        return edito.service_state(name)
    except RuntimeError as error:
        print(f"{name}: {error}; counted as live unless its shard shows it dead")
        return "unread"


def _attempt_launched_at(job: dict, manifest: dict, default: float = 0.0) -> float:
    """When the current attempt of the job was launched: its own time, else (manifests written before it was
    recorded) the launch of the challenger."""
    return float(job.get("launched_at") or manifest.get("launched_at") or default)


def _attempt_started(client, job: dict, manifest: dict) -> bool:
    """Whether the current attempt reached its computation: it wrote its heartbeat since the attempt launched (a
    merge or evaluate job writes it beside its output folder, see ``heartbeat_prefix``).
    """
    folder = heartbeat_prefix(
        job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"]
    )
    heartbeat = _last_modified(client, BUCKET, f"{folder}/{HEARTBEAT_MARKER}")
    return heartbeat is not None and heartbeat >= _attempt_launched_at(job, manifest)


def _dead_without_pod(
    edito,
    client,
    job: dict,
    events,
    state: str = "pending",
    manifest: dict | None = None,
) -> str:
    """Why a shard that EDITO lists with no pod (``pending``), or whose service cannot be read (``unread``), is dead,
    or '' while it may still start: ``NO_POD_DEAD_MINUTES`` after the service started (for an unread service: after
    the attempt was launched, from the manifest), no object written under the shard in the last
    ``STALE_HEARTBEAT_MINUTES`` (heartbeat included, from any attempt), and no event that it waits for the quota or
    runs. ``events`` reads the event stream once per pass; when it cannot be read, nothing is counted dead. A merge
    or evaluate job counts too: its heartbeat goes to ``<output prefix>-heartbeat``, and its output is listed as well.
    """
    if state == "unread":
        launched = _attempt_launched_at(job, manifest or {})
        minutes = (time.time() - launched) / 60 if launched else None
    else:
        podless = getattr(edito, "podless_minutes", None)
        minutes = podless(job["name"]) if podless else None
    if minutes is None or minutes < NO_POD_DEAD_MINUTES:
        return ""
    mode, output = job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"].strip(
        "/"
    )
    written = _list(client, heartbeat_prefix(mode, output))
    if mode != "shard":
        written.update(_list(client, output))
    if written and time.time() - max(written.values()) < STALE_HEARTBEAT_MINUTES * 60:
        return ""
    read = events()
    # Without the events a job queued for the quota cannot be told from a dead one: it is left alone.
    if read is None:
        return ""
    event_state = job_state(read, job["name"])
    if event_state in ("queued", "started"):
        return ""
    where = "service unreadable" if state == "unread" else "no pod"
    if event_state == QUOTA_EXPIRED:
        return f"{where} {round(minutes)} min after its start, {QUOTA_EXPIRED_REASON}"
    return (
        f"{where} {round(minutes)} min after its start and nothing written under its shard since"
        + (" (job gave up)" if event_state == "failed" else "")
    )


def _trace(client, job: dict) -> str:
    """The last step and peak memory a job wrote to its diagnostics before it died, or ''."""
    try:
        trace = last_trace(
            client,
            BUCKET,
            heartbeat_prefix(
                job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"]
            ),
        )
    except Exception as error:  # noqa: BLE001 (a missing trace never blocks a relaunch)
        return f"last trace not read ({type(error).__name__})"
    return f"last trace: {trace}" if trace else "no trace in diagnostics/"


def _went_stale(client, job: dict) -> bool:
    """Whether the heartbeat history of the current attempt shows that it started computing and then stopped beating
    for ``STALE_HEARTBEAT_MINUTES``: positive evidence that no pod of it still computes.
    """
    folder = heartbeat_prefix(
        job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"]
    )
    key = f"{folder}/diagnostics/{job['name']}/heartbeat.txt"
    try:
        lines = (
            client.get_object(Bucket=BUCKET, Key=key)["Body"]
            .read()
            .decode(errors="replace")
            .splitlines()
        )
        when = calendar.timegm(
            time.strptime(lines[-1].split("\t")[0], "%Y-%m-%dT%H:%M:%SZ")
        )
    except Exception:  # noqa: BLE001 (no history read: no evidence)
        return False
    return time.time() - when > STALE_HEARTBEAT_MINUTES * 60


def _delete_old(edito, client, job: dict, state: str) -> bool:
    """Delete the service of the current attempt before its job is relaunched under the next name; whether the
    relaunch may go ahead. A name EDITO refused never existed. When the delete fails, the relaunch goes ahead only for
    a service whose pod ended (failed, succeeded, gone), or one that cannot be read whose heartbeat history shows it
    started and went stale; otherwise the job waits for a later pass, so two pods never write the same prefix.
    """
    if job.get("state") in NOT_PUT:
        return True
    name = job["name"]
    try:
        status, _ = edito.call("DELETE", "/my-lab/app?path=" + urllib.parse.quote(name))
    except Exception as error:  # noqa: BLE001 (reported below)
        status = type(error).__name__
    if status in (200, 204, 404):
        return True
    if state in ("failed", "succeeded", "missing"):
        _warn(
            f"{name}: old service not deleted ({status}); its pod ended, relaunched under the next name"
        )
        return True
    if state == "unread" and _went_stale(client, job):
        _warn(
            f"{name}: unreadable service not deleted ({status}); its heartbeat went stale, relaunched"
        )
        return True
    _warn(f"{name}: old service not deleted ({status}); not relaunched in this pass")
    return False


def _job_state(edito, job: dict) -> str:
    """The pod state of the current attempt; ``missing`` once a pass deleted its service (``service_deleted``)."""
    return (
        "missing"
        if job.get("service_deleted") == job["name"]
        else _state(edito, job["name"])
    )


def _claim_holder(client, key: str) -> str:
    try:
        return (
            client.get_object(Bucket=BUCKET, Key=key)["Body"]
            .read()
            .decode(errors="replace")
            .strip()
            .strip("/")
        )
    except Exception:  # noqa: BLE001 (unread: the holder is unknown)
        return ""


def service_to_delete(
    client, listing: dict[str, float], manifest_key: str, manifest: dict, job: dict
) -> str:
    """Why the service of the current attempt of a job can be deleted now, or '' while it may still compute.

    A job that failed for good (``_shard_failed``, its marker written by this attempt: it uploads its diagnostics
    before), or whose success object is ``SERVICE_DELETE_GRACE_MINUTES`` old. A done shard may still merge in its own
    pod, so it goes only once the challenger merged or its merge ended, another shard holds the merge claim, or no
    claim came ``STALE_HEARTBEAT_MINUTES`` after its done marker (it checked its siblings and stopped).
    """
    if job.get("state") in NOT_PUT or job.get("service_deleted") == job["name"]:
        return ""
    now = time.time()
    failed_key = _failed_key(job)
    failed_at = listing.get(failed_key) if failed_key else None
    if (
        failed_at is not None
        and failed_at >= _attempt_launched_at(job, manifest)
        and _shard_failed(listing, job, client)
    ):
        return "failed for good"
    done_at = listing.get(job["success_key"])
    if done_at is None or now - done_at < 60 * SERVICE_DELETE_GRACE_MINUTES:
        return ""
    if job["inputs"].get("MODE") != "shard":
        return "finished"
    challenger = manifest_key.rsplit("/", 1)[0]
    if (
        f"{challenger}/merged/{COMPARISON_FILE_NAME}" in listing
        or f"{challenger}/{MERGE_FAILED}" in listing
    ):
        return "done, its challenger merged or the merge ended"
    claim = f"{challenger}/{MERGE_CLAIM}"
    if claim in listing:
        holder = _claim_holder(client, claim)
        return (
            "done, another shard merges"
            if holder and holder != job["inputs"]["OUTPUT_PREFIX"].strip("/")
            else ""
        )
    return (
        "done, no merge in its pod"
        if now - done_at >= 60 * STALE_HEARTBEAT_MINUTES
        else ""
    )


def _delete_finished_services(client, edito, events, listing, manifests, save) -> None:
    """Delete the service of each job that finished or failed for good, after saving its events, and record it in the
    manifest (``service_deleted``): Kubernetes counts its pod in the project quota until its service is deleted.
    ``cleanup`` stays the safety net at the end of the run."""
    ready = [
        (key, manifest, job, why)
        for key, manifest, _launched_at in manifests
        for job in manifest["jobs"]
        for why in [service_to_delete(client, listing, key, manifest, job)]
        if why
    ]
    _save_events(client, events, [job for _key, _manifest, job, _why in ready])
    for key, manifest, job, why in ready:
        name = job["name"]
        try:
            status, _ = edito.call(
                "DELETE", "/my-lab/app?path=" + urllib.parse.quote(name)
            )
        except Exception as error:  # noqa: BLE001 (tried again on the next pass)
            status = type(error).__name__
        if status in (200, 204, 404):
            job["service_deleted"] = name
            save(key, manifest)
            print(f"{name}: {why}, service deleted after its events were saved")
        else:
            _warn(
                f"{name}: {why}, service not deleted ({status}); the next pass tries again"
            )


def _live(edito, client, job: dict, events, manifest: dict | None = None) -> bool:
    state = _job_state(edito, job)
    return state == "running" or (
        state in ("pending", "unread")
        and not _dead_without_pod(edito, client, job, events, state, manifest)
    )


def _attempts_spent(job: dict) -> str:
    attempts = len(job.get("dead_names", [])) + 1
    return (
        f"after {attempts} attempts in all (cap {MAX_ATTEMPTS})"
        if attempts >= MAX_ATTEMPTS
        else ""
    )


def _budget_spent(
    client, job: dict, manifest: dict, watch_cap: int, start_cap: int
) -> str:
    """Why the watch gives up the job, or '': it had ``MAX_ATTEMPTS`` attempts in all, or its current attempt started
    computing and it used its ``watch_cap`` relaunches of started attempts, or it died before starting and used its
    ``start_cap`` relaunches of those."""
    if _attempts_spent(job):
        return _attempts_spent(job)
    if _attempt_started(client, job, manifest):
        if job.get("watch_relaunches", 0) >= watch_cap:
            return f"after {watch_cap} relaunches of attempts that started computing"
    elif job.get("start_relaunches", 0) >= start_cap:
        return f"after {start_cap} relaunches of attempts that died before starting"
    return ""


class _PassView:
    """EDITO as seen by one watch or resume pass: each service is read once (its error too), and after the first
    service that cannot be read, GETs are no longer retried, so a pass of many 500s stays short.
    """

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
        return (
            self._cached("podless_minutes", name)
            if hasattr(self._edito, "podless_minutes")
            else None
        )


def _pass_events(edito):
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


def _next_retry_name(job: dict) -> str:
    attempts = [
        int(match.group(1))
        for name in [*job.get("dead_names", []), job["name"]]
        for match in [re.search(r"-r([0-9]+)$", name)]
        if match
    ]
    return _retry_name(job, max(attempts, default=0) + 1)


def _setup_failed(client, key: str) -> bool:
    """Whether the failed marker at ``key`` records a setup failure (relaunched under the start budget)."""
    if client is None:
        return False
    try:
        return is_setup_failure(
            client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        )
    except (
        Exception
    ):  # noqa: BLE001 (unread: counted as a failure inside the evaluation)
        return False


def _timed_out(client, key: str) -> bool:
    """Whether the failed marker at ``key`` records a stop at MAX_RUNTIME_HOURS."""
    if client is None:
        return False
    try:
        return is_timeout_failure(
            client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        )
    except Exception:  # noqa: BLE001 (unread: no timeout warning)
        return False


def _marker_text(client, key: str) -> str:
    """The message of the failed marker at ``key`` ('' when unread)."""
    if client is None:
        return ""
    try:
        return marker_message(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 (unread)
        return ""


def _setup_stop(message: str, seen: list[str]) -> str:
    """Why a setup failure with ``message`` is not relaunched given the messages of those already relaunched, or ''."""
    if message in seen:
        return f"the same setup failure again, deterministic (wrong commit, pip conflict?): {message}"
    if len(seen) >= MAX_SETUP_RELAUNCHES:
        return f"after {MAX_SETUP_RELAUNCHES} relaunches of setup failures, last: {message}"
    return ""


def _failed_key(job: dict) -> str:
    """Where the job writes its failed marker: a shard in its prefix, a merge job next to the merge claim."""
    mode = job["inputs"].get("MODE")
    if mode == "shard":
        return f"{job['inputs']['OUTPUT_PREFIX']}/{FAILED_MARKER}"
    if mode == "merge":
        return f"{job['success_key'].rsplit('/merged/', 1)[0]}/{MERGE_FAILED}"
    return ""


def _merge_to_resume(
    listing: dict[str, float], client, manifest: dict, manifest_key: str
) -> str:
    """Why the merge of a sharded challenger must run again ('stalled' or 'failed'), or '' when it must not: every
    shard is done, there is no merged comparison, no merge job is in the manifest (resume relaunches that one as any
    other job), and the merge itself shows it stopped, from its own markers, not from the shard services: its failed
    marker, or its claim with a heartbeat stale for ``STALE_HEARTBEAT_MINUTES`` (with no heartbeat: a claim older
    than the job runtime plus 1 h), or no claim that long after the last shard finished.
    """
    shards = [job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard"]
    if not shards or any(
        job["inputs"].get("MODE") == "merge" for job in manifest["jobs"]
    ):
        return ""
    if not all(job["success_key"] in listing for job in shards):
        return ""
    challenger = manifest_key.rsplit("/", 1)[0]
    if f"{challenger}/merged/{COMPARISON_FILE_NAME}" in listing:
        return ""
    # The job runner writes the merge failed marker next to the merge claim, in the challenger prefix.
    failed = f"{challenger}/{MERGE_FAILED}"
    if failed in listing:
        message = _marker_text(client, failed)
        if message.startswith(TIMEOUT_FAILURE):
            return "timeout"
        if message.startswith(SETUP_FAILURE) and not _setup_stop(
            message, manifest.get("merge_setup_failures", [])
        ):
            return "setup"
        return "failed"
    now, stale = time.time(), STALE_HEARTBEAT_MINUTES * 60
    claim = listing.get(f"{challenger}/{MERGE_CLAIM}")
    if claim is not None:
        beat = listing.get(
            f"{heartbeat_prefix('merge', f'{challenger}/merged')}/{HEARTBEAT_MARKER}"
        )
        if beat is not None:
            return "" if now - beat < stale else "stalled"
        hours = max(
            float(job["inputs"].get("MAX_RUNTIME_HOURS") or 12) for job in shards
        )
        return "" if now - claim < 3600 * (hours + 1) else "stalled"
    return (
        ""
        if now - max(listing[job["success_key"]] for job in shards) < stale
        else "stalled"
    )


def merge_job_inputs(shard_inputs: dict) -> dict:
    """The inputs of a ``MODE=merge`` job over the shards of a challenger, built as ``job_runner.merge_settings``
    builds those of the merge that the last shard runs, with OVERWRITE for the partial output of a failed merge.
    """
    shard_only = (
        "START_DATES",
        "LAGRANGIAN_SEEDING_START_DATE",
        "LAST_START_DATE",
        "START_COUNT",
    )
    inputs = {
        key: value
        for key, value in shard_inputs.items()
        if key not in (*shard_only, "MERGE_OUTPUT_PREFIX", "MERGE_START_COUNT")
    }
    inputs.update(
        MODE="merge",
        OUTPUT_PREFIX=shard_inputs["MERGE_OUTPUT_PREFIX"],
        OVERWRITE="true",
    )
    if shard_inputs.get("MERGE_START_COUNT"):
        inputs["START_COUNT"] = shard_inputs["MERGE_START_COUNT"]
    return inputs


def _relaunch(edito, job: dict) -> bool:
    """Launch a job again with OVERWRITE=true; True when this is a relaunch: the PUT succeeded and the attempt it
    replaces existed. A name that EDITO refused (quota or another error) never existed, so it is launched again under
    the same name and counts for nothing."""
    existed = job.get("state") not in NOT_PUT
    if existed:
        original = job["name"]
        job["name"] = _next_retry_name(job)
        job["dead_names"] = [*job.get("dead_names", []), original]
    # The first attempt may have written its failed marker: without OVERWRITE the relaunch would stop at once.
    job["inputs"] = {**job["inputs"], "OVERWRITE": "true"}
    # A PUT that raises may still have created the service: the job then keeps the new name, as an attempt that exists.
    job["state"] = UNKNOWN
    job["launched_at"] = time.time()
    _put_job(edito, job)
    return existed and job.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED)


def resume(arguments: argparse.Namespace) -> None:
    """Launch again, under a new name recorded in the manifest and with OVERWRITE=true, every job with no success
    object whose service has ended or is gone, even while its siblings run, and a stalled or failed merge as a
    ``MODE=merge`` job once every shard is done and nothing of the challenger is live. A pending or running pod is
    never relaunched, whatever its heartbeat, so two pods never write the same prefix.

    Relaunching one shard beside live siblings is safe for the merge: the merge claim is taken only when every shard
    is done, so the shard that finishes last, the relaunched one or a sibling, merges.
    """
    base = _dev_prefix(arguments.output_prefix)
    client = _s3_client()
    edito = Edito(arguments.project, arguments.region)
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "COPERNICUSMARINE_SERVICE_PASSWORD",
    ):
        _mask(os.environ.get(name, ""))
    owner = _watcher_id()
    if not _take_lease(
        client,
        base,
        owner,
        60 * (float(getattr(arguments, "max_start_minutes", 45)) + 10),
    ):
        sys.exit(
            f"Another watch or resume acts on {base}/ (lease {WATCH_LEASE_FILE_NAME}): not resumed"
        )
    try:
        failures = _resume_pass(arguments, client, _PassView(edito), base)
    finally:
        _release_lease(client, base, owner)
    if failures:
        sys.exit("Jobs that did not start:\n" + "\n".join(failures))


def _shard_failed(listing: dict[str, float], job: dict, client=None) -> bool:
    """Whether the job failed for good: a shard with its failed marker, or a merge job whose merge failed, a timeout
    included (the same size would time out again). A job that died before its process (or was killed) has no marker,
    and a marker that records a setup failure (read with ``client``) does not count until ``_setup_stop`` stops it.
    """
    key = _failed_key(job)
    if not key or key not in listing:
        return False
    message = _marker_text(client, key) if client is not None else ""
    return not message.startswith(SETUP_FAILURE) or bool(
        _setup_stop(message, job.get("setup_failures", []))
    )


def failure_details(client, listing: dict[str, float]) -> list[dict]:
    """Each failed shard or merge of the listing: its challenger, its shard (``merge`` for a merge), the step it
    failed in, its marker message and the last ``FAILURE_LOG_LINES`` lines of its latest log tail, lines that may hold
    a secret hidden."""
    details = []
    for key in sorted(listing):
        folder = key.rsplit("/", 1)[0]
        if key.endswith("/" + FAILED_MARKER) and "/shards/" in folder:
            challenger, shard, logs = (
                folder.split("/shards/")[0],
                folder.rsplit("/", 1)[1],
                f"{folder}/diagnostics/",
            )
        elif key.endswith("/" + MERGE_FAILED):
            challenger, shard, logs = folder, "merge", f"{folder}/"
        else:
            continue
        message = _marker_text(client, key)
        step = re.search(r"failed in stage (.+?):", message)
        tails = [
            tail
            for tail in listing
            if tail.startswith(logs) and tail.endswith("/log-tail.txt")
        ]
        lines: list[str] = []
        if tails:
            latest = max(tails, key=lambda tail: listing[tail])
            try:
                text = (
                    client.get_object(Bucket=BUCKET, Key=latest)["Body"]
                    .read()
                    .decode(errors="replace")
                )
                lines = text.splitlines()[-FAILURE_LOG_LINES:]
            except (
                Exception
            ) as error:  # noqa: BLE001 (the marker is reported without its log)
                lines = [f"log tail not read: {type(error).__name__}"]
        details.append(
            {
                "key": key,
                "challenger": challenger.rsplit("/", 1)[-1],
                "shard": shard,
                "step": step.group(1) if step else "unknown",
                "message": (
                    without_secrets([message])[0] if message else "marker unread"
                ),
                "log": without_secrets(lines),
            }
        )
    return details


def failure_sections(details: list[dict]) -> list[str]:
    """Markdown lines that show each failure of ``failure_details``."""
    lines = []
    for detail in details:
        log = [line.replace(CODE_FENCE, "' ' '") for line in detail["log"]] or [
            "no log tail in diagnostics/"
        ]
        lines += [
            "",
            f"**{detail['challenger']} {detail['shard']} failed** in step `{detail['step']}`: {detail['message']}",
            "",
            CODE_FENCE + "text",
            *log,
            CODE_FENCE,
        ]
    return ["", "### Failures", *lines] if lines else []


_REPORTED_FAILURES: set[str] = set()


def _report_failures(client, listing: dict[str, float]) -> None:
    """Print each failure of the listing to the log once per process, as an error annotation on GitHub."""
    for detail in failure_details(client, listing):
        if detail["key"] in _REPORTED_FAILURES:
            continue
        _REPORTED_FAILURES.add(detail["key"])
        title = f"{detail['challenger']} {detail['shard']} failed in step {detail['step']}: {detail['message']}"
        print(f"::error::{title}" if _on_github() else f"error: {title}", flush=True)
        print("\n".join(f"    {line}" for line in detail["log"]), flush=True)


def _event_line(event: dict) -> str:
    involved = event.get("involvedObject") or {}
    when = (
        event.get("lastTimestamp")
        or event.get("eventTime")
        or event.get("firstTimestamp")
        or ""
    )
    message = " ".join(str(event.get("message", "")).split())
    return "\t".join(
        (
            str(when),
            f"{involved.get('kind', '')}/{involved.get('name', '')}",
            str(event.get("reason", "")),
            message,
        )
    )


def _save_events(client, events, jobs: list[dict]) -> None:
    """Append the new Kubernetes events of each job (time, object, reason, message, secrets hidden) to
    ``events.txt`` in the diagnostics folder of its current attempt."""
    read = events() if jobs else None
    if not read:
        return
    for job in jobs:
        lines = list(
            dict.fromkeys(
                without_secrets(
                    [_event_line(event) for event in _own_events(read, job["name"])]
                )
            )
        )
        if not lines:
            continue
        folder = heartbeat_prefix(
            job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"]
        )
        key = f"{folder}/diagnostics/{job['name']}/events.txt"
        try:
            try:
                saved = (
                    client.get_object(Bucket=BUCKET, Key=key)["Body"]
                    .read()
                    .decode(errors="replace")
                    .splitlines()
                )
            except Exception:  # noqa: BLE001 (none yet)
                saved = []
            new = [line for line in lines if line not in set(saved)]
            if new:
                client.put_object(
                    Bucket=BUCKET,
                    Key=key,
                    Body=("\n".join([*saved, *new]) + "\n").encode(),
                )
        except Exception as error:  # noqa: BLE001 (events are diagnostics only)
            _warn(f"{job['name']}: events not saved ({type(error).__name__})")


def _resume_pass(
    arguments: argparse.Namespace,
    client,
    edito,
    base: str,
    watch_cap: int | None = None,
    start_cap: int = MAX_START_RELAUNCHES,
) -> list[str]:
    """One resume over the output prefix; the jobs that did not start.

    With ``watch_cap`` (the watch), a job whose attempts started computing is relaunched at most ``watch_cap`` times
    by the watch, one whose attempts died before starting at most ``start_cap`` times, and a job that failed inside
    the evaluation (failed marker) is reported, not relaunched. The pass first reads every job, then launches as many
    as the free room of the project quota holds (``jobs_to_launch``): dead jobs first, then merges, then the jobs
    waiting for room in their order. A launch left out for lack of room costs no budget and waits for a later pass.
    Each manifest is written right after each launch, so an error in the middle of the pass loses no name.
    """
    listing = _list(client, base)
    relaunched: list[dict] = []
    touched: dict[str, dict] = {}

    def save(manifest_key: str, manifest: dict) -> None:
        touched[manifest_key] = manifest
        client.put_object(
            Bucket=BUCKET,
            Key=manifest_key,
            Body=json.dumps(manifest, indent=2).encode(),
        )

    def save_manifests() -> None:
        for manifest_key, manifest in touched.items():
            client.put_object(
                Bucket=BUCKET,
                Key=manifest_key,
                Body=json.dumps(manifest, indent=2).encode(),
            )

    events = _pass_events(edito)
    _report_failures(client, listing)
    try:
        manifests = _manifests(client, listing)
        _delete_finished_services(client, edito, events, listing, manifests, save)
        dead, merges, waiting, watched, own_live = [], [], [], [], 0
        for key, manifest, _launched_at in manifests:
            queued = False
            for job in _unfinished(listing, manifest):
                if job.get("state") == WAITING:
                    waiting.append((key, manifest, job))
                    continue
                watched.append(job)
                action = _dead_job_action(
                    client,
                    edito,
                    events,
                    listing,
                    key,
                    manifest,
                    job,
                    watch_cap,
                    start_cap,
                )
                if action is None:
                    own_live += 1
                elif action:
                    dead.append(action)
                    queued = True
            merge = (
                None
                if queued
                else _merge_action(client, edito, listing, key, manifest, watch_cap)
            )
            if merge:
                merges.append(merge)
        _save_events(client, events, watched)
        actions = [
            *dead,
            *merges,
            *(
                _waiting_action(edito, key, manifest, job)
                for key, manifest, job in waiting
            ),
        ]
        room = _room_now(edito, client, base, len(actions), own_live) if actions else 0
        launched = 0
        for action in actions:
            if launched >= room:
                break
            _wave_pause(arguments, len(relaunched))
            job = action(save)
            if job is not None:
                launched += 1
                if job.get("state") not in NOT_PUT:
                    relaunched.append(job)
        if launched < len(actions):
            print(
                f"{len(actions) - launched} launch(es) left for a later pass: no room in the project quota"
            )
        _post_waiting(
            client,
            base,
            sum(1 for _key, _manifest, job in waiting if job.get("state") == WAITING),
        )
        # The watch relaunches a job that died at start on its next pass, from its own budget: here it only checks.
        start_arguments = (
            arguments
            if watch_cap is None
            else argparse.Namespace(**{**vars(arguments), "max_relaunches": "0"})
        )
        failures = (
            _start_with_retries(
                edito, relaunched, start_arguments, save_manifests, client=client
            )
            if relaunched
            else []
        )
    finally:
        save_manifests()
    print(f"{len(relaunched)} job(s) launched under {base}/")
    return failures


def _dead_job_action(
    client,
    edito,
    events,
    listing,
    key: str,
    manifest: dict,
    job: dict,
    watch_cap,
    start_cap: int,
):
    """None while the job is live, False when it is left alone (finished, failed for good, given up), else the action
    that relaunches it: it takes ``save`` and returns the job, or None when the old service could not be deleted.
    """
    state = observed = _job_state(edito, job)
    free = False
    if state in ("pending", "unread"):
        reason = _dead_without_pod(edito, client, job, events, state, manifest)
        if reason:
            free = reason.endswith(QUOTA_EXPIRED_REASON)
            print(
                f"{job['name']}: {reason}, "
                + ("relaunched without using its budget" if free else "counted as dead")
            )
            state = "gone"
    if state in LIVE_STATES:
        print(f"{job['name']}: {state}, left alone")
        return None
    # The listing is from the start of the pass: a job may have finished since; its relaunch would clear it.
    if _key_exists(client, BUCKET, job["success_key"]):
        print(f"{job['name']}: finished since the listing, left alone")
        return False
    trace = _trace(client, job)
    if trace:
        print(f"{job['name']}: {trace}")
    failed_key = _failed_key(job)
    message = _marker_text(client, failed_key) if failed_key in listing else ""
    if message.startswith(TIMEOUT_FAILURE):
        _warn(
            f"{job['name']}: timeout: rerun with more shards (stopped at MAX_RUNTIME_HOURS), not relaunched"
        )
        return False
    if watch_cap is not None and _shard_failed(listing, job, client):
        stop = (
            _setup_stop(message, job.get("setup_failures", []))
            if message.startswith(SETUP_FAILURE)
            else ""
        )
        _warn(
            f"{job['name']}: {stop or 'failed inside the evaluation (failed marker)'}, not relaunched"
        )
        return False
    started = _attempt_started(client, job, manifest)
    spent = ""
    if watch_cap is not None:
        # A free relaunch skips the start and watch budgets, never the cap on attempts in all.
        spent = (
            _attempts_spent(job)
            if free
            else _budget_spent(client, job, manifest, watch_cap, start_cap)
        )
    if spent:
        _warn(
            f"{job['name']}: ended without success, given up {spent}"
            + (f"; {trace}" if trace else "")
        )
        return False

    def relaunch(save) -> dict | None:
        if not _delete_old(edito, client, job, observed):
            return None
        if message.startswith(SETUP_FAILURE):
            job["setup_failures"] = [*job.get("setup_failures", []), message]
        if job["inputs"].get("MODE") == "merge" and failed_key in listing:
            # A stale merge failed marker would end the run while the relaunched merge computes.
            client.delete_object(Bucket=BUCKET, Key=failed_key)
        try:
            if _relaunch(edito, job) and watch_cap is not None and not free:
                field = "watch_relaunches" if started else "start_relaunches"
                job[field] = job.get(field, 0) + 1
        finally:
            save(key, manifest)
        return job

    return relaunch


def _merge_action(client, edito, listing, key: str, manifest: dict, watch_cap):
    """The action that launches a ``MODE=merge`` job for a stalled or failed merge (``_merge_to_resume``), or None."""
    why = _merge_to_resume(listing, client, manifest, key)
    challenger = key.rsplit("/", 1)[0]
    if why == "timeout":
        _warn(
            f"{challenger}: timeout: rerun with more shards (the merge stopped at MAX_RUNTIME_HOURS)"
        )
        return None
    if why == "failed" and watch_cap is not None:
        message = _marker_text(client, f"{challenger}/{MERGE_FAILED}")
        stop = _setup_stop(message, manifest.get("merge_setup_failures", []))
        detail = (
            stop
            if message.startswith(SETUP_FAILURE)
            else "the merge failed (failed marker)"
        )
        _warn(f"{challenger}: {detail}, not relaunched by the watch")
        return None
    if not why:
        return None
    if _key_exists(client, BUCKET, f"{challenger}/merged/{COMPARISON_FILE_NAME}"):
        print(f"{challenger}: merged since the listing, left alone")
        return None

    def launch_merge(save) -> dict:
        if why == "setup":
            message = _marker_text(client, f"{challenger}/{MERGE_FAILED}")
            manifest["merge_setup_failures"] = [
                *manifest.get("merge_setup_failures", []),
                message,
            ]
        if why in ("failed", "setup"):
            client.delete_object(Bucket=BUCKET, Key=f"{challenger}/{MERGE_FAILED}")
        shard = next(
            job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard"
        )
        prefix, name, run_id, _suffix = shard.get("name_parts") or ["", "", "", ""]
        merge = {
            **{
                field: shard[field]
                for field in ("repository", "branch")
                if field in shard
            },
            "name": (
                _service_name(prefix, name, run_id, "merge")
                if prefix
                else shard["name"].rsplit("-", 1)[0] + "-merge"
            ),
            "name_parts": [prefix, name, run_id, "merge"] if prefix else [],
            "dead_names": [],
            "inputs": merge_job_inputs(shard["inputs"]),
            "success_key": f"{challenger}/merged/{COMPARISON_FILE_NAME}",
            "launched_at": time.time(),
        }
        print(f"{challenger}: merge {why}, launching {merge['name']}")
        manifest["jobs"].append(merge)
        try:
            _put_job(edito, merge)
        finally:
            save(key, manifest)
        return merge

    return launch_merge


def _waiting_action(edito, key: str, manifest: dict, job: dict):
    """The action that launches, for the first time, a job that waited for room."""

    def launch_waiting(save) -> dict:
        print(f"{job['name']}: room in the project quota, launching it")
        # A PUT that raises may still have created the service: counted as an attempt that exists.
        job["state"] = UNKNOWN
        job["launched_at"] = time.time()
        try:
            _put_job(edito, job)
        finally:
            save(key, manifest)
        return job

    return launch_waiting


def run_state(
    client,
    edito,
    base: str,
    watch_cap: int = MAX_WATCH_RELAUNCHES,
    start_cap: int = MAX_START_RELAUNCHES,
) -> tuple[list[tuple[str, str, str]], str]:
    """Each challenger of the run with its state and result path, and the state of the run: ``merged`` (every
    challenger merged), ``ended`` (nothing left that a pass could launch, some challenger failed or given up),
    ``open`` (something still runs or can be relaunched) or ``empty`` (no manifest under the prefix). A job is
    given up only when its last attempt is not live."""
    listing = _list(client, base)
    manifests = _manifests(client, listing)
    planned = _planned(client, base) if f"{base}/{PLANNED_FILE_NAME}" in listing else []
    if not manifests and not planned:
        return [], "empty"
    rows, open_, bad = [], False, False
    # A challenger planned but never launched (refused, or the launch stopped before it) is not merged.
    for prefix in planned:
        if _manifest_key(prefix) not in listing:
            bad = True
            rows.append((prefix, "not launched", f"s3://{BUCKET}/{prefix}/"))
    events = _pass_events(edito)
    for key, manifest, _launched_at in manifests:
        challenger = key.rsplit("/", 1)[0]
        sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
        merged = f"{challenger}/merged/{COMPARISON_FILE_NAME}"
        unfinished = _unfinished(listing, manifest)
        if merged in listing or (not sharded and not unfinished):
            rows.append((challenger, "merged", f"s3://{BUCKET}/{challenger}/merged/"))
            continue
        waiting = [job for job in unfinished if job.get("state") == WAITING]
        failed = [
            job["name"]
            for job in unfinished
            if job not in waiting and _shard_failed(listing, job, client)
        ]
        spent = [
            f"{job['name']} ({reason})"
            for job in unfinished
            if job["name"] not in failed and job not in waiting
            for reason in [_budget_spent(client, job, manifest, watch_cap, start_cap)]
            if reason
        ]
        spent_names = {
            job["name"]
            for job in unfinished
            if any(text.startswith(job["name"] + " (") for text in spent)
        }
        ended = [*failed, *spent_names]
        merge_failed = (
            sharded
            and not unfinished
            and f"{challenger}/{MERGE_FAILED}" in listing
            and _merge_to_resume(listing, client, manifest, key)
            in ("failed", "timeout")
        )
        if merge_failed or (
            unfinished
            and len(ended) == len(unfinished)
            and not any(
                _live(edito, client, job, events, manifest)
                for job in unfinished
                if job["name"] in ended
            )
        ):
            bad = True
            state = "; ".join(
                text
                for text in (
                    "merge failed" if merge_failed else "",
                    "failed: " + ", ".join(failed) if failed else "",
                    "given up: " + ", ".join(spent) if spent else "",
                )
                if text
            )
            rows.append((challenger, state, f"s3://{BUCKET}/{challenger}/"))
            continue
        open_ = True
        done = len(manifest["jobs"]) - len(unfinished)
        text = f"running, {done} of {len(manifest['jobs'])} jobs done" + (
            f", {len(waiting)} waiting for room" if waiting else ""
        )
        rows.append((challenger, text, f"s3://{BUCKET}/{challenger}/"))
    return rows, "open" if open_ else "ended" if bad else "merged"


WATCH_ENDINGS = {
    "merged": "Every challenger has merged.",
    "ended": "The run has ended, but not every challenger merged: see the table. Action `resume` relaunches by hand"
    " the jobs the watch gave up or that failed.",
    "empty": "No run under this output prefix (no `_services.json`): check the output prefix, or the launch log.",
    "deadline": "The run is past its deadline (first launch plus deadline_hours, 48 h by default, plus 1 h) with jobs"
    " unfinished: see the table. To go on, run action `watch` on this output prefix with a larger deadline_hours.",
    "handover": "This part of the watch reached its time: the next part goes on.",
    "time": "The last part of the watch reached its time with jobs unfinished: run action `watch` on this output"
    " prefix to go on.",
}


def _watch_summary(
    base: str, rows: list[tuple[str, str, str]], ending: str, failures: list[str] = ()
) -> None:
    lines = [
        "## Evaluate on EDITO: watch",
        "",
        WATCH_ENDINGS[ending],
        "",
        "| Challenger | State | Results |",
        "|---|---|---|",
        *(
            f"| `{challenger}` | {state} | `{path}` |"
            for challenger, state, path in rows
        ),
        *failures,
        "",
        f"Action `report` with output prefix `{base}` gathers the comparisons with main; `cleanup` then deletes the"
        " services.",
    ]
    _write_summary("\n".join(lines) + "\n")


def _set_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as output:
            output.write(f"{name}={value}\n")


def _run_deadline(client, base: str, deadline_hours: str | float = "") -> float | None:
    """The time after which the watch stops: the first launch of the run plus ``deadline_hours`` (else
    ``DEFAULT_DEADLINE_HOURS``) and one hour; None with no manifest. The per-job time limit does not set it.
    """
    manifests = _manifests(client, _list(client, base))
    if not manifests:
        return None
    first = min(
        float(manifest.get("launched_at") or launched_at)
        for _key, manifest, launched_at in manifests
    )
    hours = float(deadline_hours) if deadline_hours else DEFAULT_DEADLINE_HOURS
    return first + 3600 * (hours + 1)


def _watcher_id() -> str:
    """The parts of one GitHub run share their id, so a later part takes over the lease of an earlier one."""
    run = os.environ.get("GITHUB_RUN_ID")
    return f"github-{run}" if run else f"local-{os.getpid()}-{time.time():.0f}"


def _precondition_failed(error: Exception) -> bool:
    """Whether a put failed because its condition did not hold (another writer was first), not because the store
    does not support the condition."""
    code = str(getattr(error, "response", {}).get("Error", {}).get("Code", ""))
    return code in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409")


def _take_lease(client, base: str, owner: str, seconds: float) -> bool:
    """Take or renew the lease of the output prefix: only the holder relaunches jobs there. The lease records its
    owner and expiry; a lease held by another watcher is taken only once expired. It relies on no conditional
    delete: an expired lease is overwritten, with ``If-None-Match: *`` after a delete when the store supports it,
    with a plain put otherwise, and the watcher holds the lease only if a read after ``LEASE_SETTLE_SECONDS`` still
    shows it as owner. Two watchers racing on an expired lease end with one owner (the last write), and an expired
    lease can always be taken, so no lease is held forever."""
    key = f"{base}/{WATCH_LEASE_FILE_NAME}"
    body = json.dumps({"owner": owner, "expires": time.time() + seconds}).encode()
    lease = _read_lease(client, key)
    if (
        lease
        and lease.get("owner") != owner
        and float(lease.get("expires", 0)) > time.time()
    ):
        return False
    if lease and lease.get("owner") != owner:
        try:
            client.delete_object(Bucket=BUCKET, Key=key)
        except (
            Exception
        ):  # noqa: BLE001 (already gone, or replaced: the put below settles it)
            pass
    if lease and lease.get("owner") == owner:
        client.put_object(Bucket=BUCKET, Key=key, Body=body)
        return True
    try:
        client.put_object(Bucket=BUCKET, Key=key, Body=body, IfNoneMatch="*")
    except Exception as error:  # noqa: BLE001
        if _precondition_failed(error):
            return False
        # The store does not support the condition: plain put, then the read below decides.
        client.put_object(Bucket=BUCKET, Key=key, Body=body)
    if LEASE_SETTLE_SECONDS:
        time.sleep(LEASE_SETTLE_SECONDS)
    current = _read_lease(client, key)
    return bool(current) and current.get("owner") == owner


def _read_lease(client, key: str) -> dict | None:
    try:
        return json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 (no lease, or unreadable: treated as free)
        return None


def _release_lease(client, base: str, owner: str) -> None:
    key = f"{base}/{WATCH_LEASE_FILE_NAME}"
    try:
        if (
            json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read()).get(
                "owner"
            )
            == owner
        ):
            client.delete_object(Bucket=BUCKET, Key=key)
    except Exception as error:  # noqa: BLE001 (the lease expires by itself)
        # No lease left (expired and taken over, or deleted): nothing to release.
        code = ((getattr(error, "response", None) or {}).get("Error") or {}).get(
            "Code", ""
        )
        if code in ("NoSuchKey", "404") or type(error).__name__ == "NoSuchKey":
            return
        print(f"lease not released: {error}")


def watch(arguments: argparse.Namespace) -> None:
    """Run a resume pass every few minutes, while holding the lease of the prefix, until every challenger has
    merged, the run has ended or is past its deadline, or this call has run ``--for-minutes``. EDITO and S3 errors
    only skip a pass. Ends with an error unless every challenger merged, or unless this part hands over to the next
    one (``--part`` below ``--parts``). Writes the state of each challenger to the summary.
    """
    base = _dev_prefix(arguments.output_prefix)
    for name in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "COPERNICUSMARINE_SERVICE_PASSWORD",
    ):
        _mask(os.environ.get(name, ""))
    interval, budget = 60 * float(arguments.interval_minutes), 60 * float(
        arguments.for_minutes
    )
    # A pass may take the start check and its PUTs: start one only if it ends before --for-minutes.
    pass_seconds = 60 * (float(arguments.max_start_minutes) + WATCH_MARGIN_MINUTES)
    stop = time.monotonic() + budget
    cap = int(getattr(arguments, "watch_relaunches", MAX_WATCH_RELAUNCHES))
    start_cap = int(getattr(arguments, "start_relaunches", MAX_START_RELAUNCHES))
    owner = _watcher_id()
    client, edito, deadline, rows, state, ending = None, None, None, [], "open", None
    while ending is None:
        try:
            client = client or _s3_client()
            edito = edito or Edito(arguments.project, arguments.region)
            deadline = deadline or _run_deadline(
                client, base, getattr(arguments, "deadline_hours", "")
            )
            view = _PassView(edito)
            rows, state = run_state(client, view, base, cap, start_cap)
            if state != "open":
                ending = state
            elif time.time() > deadline:
                ending = "deadline"
            elif stop - time.monotonic() < pass_seconds:
                pass
            elif _take_lease(client, base, owner, interval + pass_seconds):
                failures = _resume_pass(
                    arguments, client, view, base, watch_cap=cap, start_cap=start_cap
                )
                if failures:
                    _warn(
                        "not started yet, the next pass checks them again: "
                        + "; ".join(failures)
                    )
            else:
                _warn(
                    f"another watcher holds the lease of {base}/: this pass does nothing"
                )
        except (
            Exception,
            SystemExit,
        ) as error:  # noqa: BLE001 (a transient EDITO or S3 error only skips a pass)
            _warn(f"watch pass skipped: {type(error).__name__}: {error}")
        if ending is None and stop - time.monotonic() < max(interval, pass_seconds):
            ending = (
                "handover" if int(arguments.part) < int(arguments.parts) else "time"
            )
        if ending is None:
            time.sleep(interval)
    failures = []
    if client is not None:
        _release_lease(client, base, owner)
        if ending != "handover":
            _post_waiting(client, base, 0)
        try:
            failures = failure_sections(failure_details(client, _list(client, base)))
        except Exception as error:  # noqa: BLE001 (the table is written without them)
            _warn(f"failures not read: {type(error).__name__}")
    _watch_summary(base, rows, ending, failures)
    print(f"watch: {WATCH_ENDINGS[ending]}")
    if ending not in ("merged", "handover"):
        sys.exit(WATCH_ENDINGS[ending])


def cleanup(arguments: argparse.Namespace) -> None:
    """Delete the services of a challenger once its merged comparison exists; keep every service otherwise, with
    its logs."""
    base = _dev_prefix(arguments.output_prefix)
    edito = Edito(arguments.project, arguments.region)
    client = _s3_client()
    existing = {service.get("id") for service in edito.services()}
    for key, manifest, _launched_at in _manifests(client, _list(client, base)):
        sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
        done = (
            _key_exists(
                client,
                BUCKET,
                key.rsplit("/", 1)[0] + f"/merged/{COMPARISON_FILE_NAME}",
            )
            if sharded
            else all(
                _key_exists(client, BUCKET, job["success_key"])
                for job in manifest["jobs"]
            )
        )
        for job in manifest["jobs"]:
            for name in [*job.get("dead_names", []), job["name"]]:
                if name not in existing:
                    continue
                if done and _state(edito, name) == "running":
                    print(f"kept service {name}: its pod still runs")
                elif done:
                    status, _ = edito.call(
                        "DELETE", "/my-lab/app?path=" + urllib.parse.quote(name)
                    )
                    print(f"deleted service {name} (HTTP {status})")
                else:
                    print(f"kept service {name}: no merged comparison yet")


def _wave_pause(arguments: argparse.Namespace, launched: int) -> None:
    """Pause after each wave of launches: the nodes the cluster adds then take their pods a few at a time, which
    avoids the OutOfcpu of pods placed on a node still starting."""
    wave, pause = int(getattr(arguments, "wave_size", 10)), float(
        getattr(arguments, "wave_pause_seconds", 0)
    )
    if pause and launched and launched % wave == 0:
        print(f"{launched} jobs launched: pausing {pause:.0f} s", flush=True)
        time.sleep(pause)


def _start_arguments(
    command: argparse.ArgumentParser, verify_minutes="20", max_start_minutes="45"
) -> None:
    command.add_argument(
        "--verify-minutes",
        default=verify_minutes,
        help="how long to watch that the jobs start",
    )
    command.add_argument(
        "--relaunch-wait-minutes",
        default="3",
        help="wait before relaunching a job that died",
    )
    command.add_argument(
        "--max-relaunches",
        default="4",
        help="relaunches of a job that died before its process, in one start check",
    )
    command.add_argument(
        "--wave-size", default="10", help="jobs launched before each pause"
    )
    command.add_argument(
        "--wave-pause-seconds", default="45", help="pause between two waves of launches"
    )
    command.add_argument(
        "--max-start-minutes",
        default=max_start_minutes,
        help="bound on the start checks and waits",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launch")
    parser.add_argument("--project", default="project-oceanbench")
    parser.add_argument("--region", default="WAW3-1")
    parser.add_argument(
        "--job-prefix",
        default="ob-",
        help="service name prefix, at most 12 of [a-z0-9-]",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "launch"):
        command = commands.add_parser(name)
        command.add_argument("--challengers", required=True)
        command.add_argument("--shards", default="auto")
        command.add_argument("--scope", choices=("year", "quick"), default="year")
        command.add_argument(
            "--evaluation-region", choices=("global", "ibi"), default="global"
        )
        command.add_argument("--output-prefix", required=True)
        command.add_argument("--run-id", required=True)
        command.add_argument(
            "--max-runtime-hours",
            default="",
            help="per-job time limit in hours (empty: 12)",
        )
        command.add_argument("--repository", default=DEFAULT_REPOSITORY)
        command.add_argument("--branch", default="main")
        command.add_argument(
            "--commit",
            default="",
            help="the commit the jobs check out (default: branch head)",
        )
        command.add_argument(
            "--mld-store",
            default=DEFAULT_MLD_STORE,
            help="S3 prefix of the stored reference mixed layer depth fields (empty: compute them in each job)",
        )
        _start_arguments(command)
    command = commands.add_parser("resume")
    command.add_argument("--output-prefix", required=True)
    _start_arguments(command)
    command = commands.add_parser("watch")
    command.add_argument("--output-prefix", required=True)
    command.add_argument(
        "--for-minutes",
        default="340",
        help="how long this call watches (a GitHub job: 6 h at most)",
    )
    command.add_argument(
        "--interval-minutes",
        default=str(WATCH_INTERVAL_MINUTES),
        help="minutes between passes",
    )
    command.add_argument(
        "--watch-relaunches",
        default=str(MAX_WATCH_RELAUNCHES),
        help="relaunches by the watch of a job whose attempts started computing",
    )
    command.add_argument(
        "--start-relaunches",
        default=str(MAX_START_RELAUNCHES),
        help="relaunches by the watch of a job whose attempts died before starting",
    )
    command.add_argument(
        "--deadline-hours",
        default="",
        help="run deadline after the first launch (empty: DEFAULT_DEADLINE_HOURS)",
    )
    command.add_argument(
        "--part", default="1", help="part of the watch (a GitHub job stops at 6 h)"
    )
    command.add_argument(
        "--parts",
        default="1",
        help="number of parts; only the last one ends red on its time",
    )
    _start_arguments(command, verify_minutes="5", max_start_minutes="15")
    for name in ("report", "cleanup"):
        commands.add_parser(name).add_argument("--output-prefix", required=True)
    return parser


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    arguments = _parser().parse_args()
    if arguments.command == "plan":
        print(json.dumps(plan(arguments), indent=2))
    elif arguments.command == "launch":
        launch(arguments)
    elif arguments.command == "report":
        report(arguments)
    elif arguments.command == "resume":
        resume(arguments)
    elif arguments.command == "watch":
        watch(arguments)
    else:
        cleanup(arguments)


if __name__ == "__main__":
    main()
