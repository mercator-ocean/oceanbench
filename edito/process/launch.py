# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Launch OceanBench evaluations as EDITO "generic process" jobs, for the "Evaluate on EDITO" workflow.

For each challenger: one ``MODE=shard`` job per shard of start dates. Each shard writes its done marker, then reads
those of its siblings: the last one to finish wins the merge claim, merges the shards and compares the scores with
those published by main, in the same job. A challenger in one shard runs as one ``MODE=evaluate`` job. Nothing has to
wait on the GitHub side: this script launches the jobs and returns.

``report`` gathers the comparisons with main of an output prefix and lists the dead shards; ``resume`` launches again
every job of an output prefix that has no done marker, no failed marker and no live service (the chart's Job has
``backoffLimit: 0``, so Kubernetes never retries one); ``cleanup`` deletes the services of an output prefix that
succeeded, and keeps the failed ones so their logs stay visible.

Environment: ``EDITO_OFFLINE_TOKEN`` (EDITO account of project-oceanbench), ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, ``AWS_S3_ENDPOINT``, ``AWS_DEFAULT_REGION`` (of the bucket: the jobs write with these),
``COPERNICUSMARINE_SERVICE_USERNAME`` and ``COPERNICUSMARINE_SERVICE_PASSWORD``. No secret is ever printed: on
GitHub Actions the access token is masked as soon as it is received.
"""

import argparse
import json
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
    DONE_MARKER,
    FAILED_MARKER,
    MERGE_FAILED,
    _key_exists,
    _last_modified,
    _s3_client,
    claim_once,
    dead_shard_reason,
    shard_sizes,
)

AUTH_URL = "https://auth.dive.edito.eu/auth/realms/datalab/protocol/openid-connect/token"
API_URL = "https://datalab.dive.edito.eu/api"
CATALOG_ID = "core-processes"
PACKAGE_NAME = "generic"
PACKAGE_VERSION = "1.2.1"
BUCKET = "oceanbench-bucket"
SERVICES_FILE_NAME = "_services.json"
CLAIM_FILE_NAME = "_LAUNCH_CLAIM"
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
MAX_SERVICE_NAME_LENGTH = 50
MAX_JOB_PREFIX_LENGTH = 12
# Minutes of evaluation per start date in one 7.2 CPU job. Measured from the step markers of the clean shard test:
# about 16 min for glo12 at 1/12 degree (1983 s and 1664 s for 2 starts), about 4 min for glonet at 1/4 degree
# (477 s and 438 s). wenhai, xihe and langya are scaled from glo12 by their CI run times; hclimrep is taken as
# glonet; every 1 degree challenger as 2 min.
MINUTES_PER_START = {
    "glo12": 16.0,
    "glo12_persistence": 16.0,
    "wenhai": 11.4,
    "xihe": 9.5,
    "langya": 8.0,
    "glonet": 4.0,
    "hclimrep": 4.0,
}
ONE_DEGREE_MINUTES_PER_START = 2.0
# auto: shards of about this many minutes of evaluation, so the 2 to 3 min of fixed setup stay near 5%.
TARGET_SHARD_MINUTES = 60.0
REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[2]
QUOTA_REFUSED = "refused for the quota"
LAUNCH_FAILED = "launch failed"
# The reference mixed layer depths of the full year, built once by a MODE=mld-store job: every job reads them, and
# checks one date against a fresh computation (VERIFY), never writes them.
DEFAULT_REPOSITORY = "https://github.com/mercator-ocean/oceanbench.git"
MLD_STORE = "s3://oceanbench-bucket/dev/benchmark/ai-199/opt-mld/ref-mld"
# Access tokens live a few minutes: refresh before this age, and on any 401.
TOKEN_REFRESH_SECONDS = 240
STATE_LABELS = {"queued": "queued (waiting for quota)", QUOTA_REFUSED: "not launched (quota), run resume"}


def _on_github() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def _mask(value: str) -> None:
    if value and _on_github():
        print(f"::add-mask::{value}", flush=True)


class Edito:
    def __init__(self, project: str, region: str) -> None:
        self.project = project
        self.region = region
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
        if status == 401 and not _retried:
            self._refresh()
            return self.call(method, path, body, _retried=True)
        try:
            return status, json.loads(text) if text else None
        except json.JSONDecodeError:
            return status, text

    def events(self, seconds: float, _retried: bool = False) -> list[dict]:
        """The namespace Kubernetes events, read from the event stream for at most ``seconds`` of wall-clock time."""
        request = urllib.request.Request(API_URL + "/my-lab/events", headers=self._headers("text/event-stream"))
        deadline = time.monotonic() + seconds
        events = []
        try:
            with urllib.request.urlopen(request, timeout=max(seconds, 1)) as response:
                for raw_line in response:
                    line = raw_line.decode(errors="replace").strip()
                    if line.startswith("data:"):
                        try:
                            events.append(json.loads(line[5:]))
                        except json.JSONDecodeError:
                            pass
                    if time.monotonic() > deadline:
                        break
        except urllib.error.HTTPError as error:
            if error.code == 401 and not _retried:
                self._refresh()
                return self.events(seconds, _retried=True)
            raise RuntimeError(f"Reading the EDITO events failed with HTTP {error.code}") from error
        except (TimeoutError, OSError):
            pass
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

    def quota(self) -> tuple[float, float]:
        """The CPUs and the memory (GiB) of the whole project quota (not what is free now)."""
        status, quota = self.call("GET", "/my-lab/quota")
        if status != 200 or not isinstance(quota, dict):
            sys.exit(f"Cannot read the project quota (HTTP {status})")
        spec = quota["spec"]
        memory = _gibibytes(spec["requests.memory"]) if "requests.memory" in spec else float("inf")
        return _cpu(spec["requests.cpu"]), memory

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


_MEMORY_UNITS = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def _gibibytes(value) -> float:
    """A Kubernetes memory quantity in GiB."""
    text = str(value)
    for unit, factor in sorted(_MEMORY_UNITS.items(), key=lambda item: -len(item[0])):
        if text.endswith(unit):
            return float(text[: -len(unit)]) * factor / 2**30
    return float(text) / 2**30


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
        sys.exit(f"The run id {run_id!r} is too long for a service name of {MAX_SERVICE_NAME_LENGTH} characters")
    return f"{job_prefix}{stem[:room].strip('-')}-{tail}"


def minutes_per_start(challenger: str) -> float:
    if challenger.endswith("_1_degree"):
        return ONE_DEGREE_MINUTES_PER_START
    return MINUTES_PER_START.get(challenger, MINUTES_PER_START["glo12"])


def auto_shard_count(challenger: str, start_count: int) -> int:
    """Shards of about TARGET_SHARD_MINUTES: a whole number of start date pairs per shard (shard_sizes)."""
    pairs_per_shard = max(1, round(TARGET_SHARD_MINUTES / (2 * minutes_per_start(challenger))))
    pair_count = (start_count + 1) // 2
    return max(1, -(-pair_count // pairs_per_shard))


def available_challengers() -> list[str]:
    """The challenger files."""
    return sorted(path.stem for path in (REPOSITORY_DIRECTORY / "challenger_datasets").glob("*.py"))


def _challengers(text: str) -> list[str]:
    available = available_challengers()
    if text.strip() == "all":
        return available
    names = [name.strip().removesuffix(".py") for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in available]
    if unknown or not names:
        sys.exit(f"Unknown challengers {unknown}: choose among {', '.join(available)} or all")
    return names


def _start_groups(start_dates: tuple[str, ...], sizes: list[int]) -> list[tuple[str, ...]]:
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
        hours = max(sizes) * minutes_per_start(challenger) / 60
        if hours > float(arguments.max_runtime_hours):
            sys.exit(
                f"{challenger} in {len(sizes)} shard(s) needs about {hours:.0f} h per job, over"
                f" max_runtime_hours={arguments.max_runtime_hours}: choose more shards (auto gives {auto_count})"
            )
        region = getattr(arguments, "evaluation_region", "global")
        prefix = f"{base}/{challenger}" if region == "global" else f"{base}/{region}/{challenger}"
        common = {
            "CHALLENGER": challenger,
            "REGION": region,
            "OUTPUT_BUCKET": BUCKET,
            "MAX_RUNTIME_HOURS": arguments.max_runtime_hours,
            "OCEANBENCH_MLD_STORE": MLD_STORE,
            "OCEANBENCH_MLD_STORE_VERIFY": "1",
            **({"COMMIT": arguments.commit} if getattr(arguments, "commit", "") else {}),
        }
        jobs = []
        if len(sizes) == 1:
            inputs = {**common, "MODE": "evaluate", "OUTPUT_PREFIX": f"{prefix}/merged", "COMPARE_WITH_MAIN": "true"}
            if start_count:
                inputs["START_COUNT"] = str(start_count)
            jobs.append({"name": _service_name(name_prefix, challenger, arguments.run_id, "all"), "inputs": inputs})
        else:
            shard_prefixes = [f"{prefix}/shards/shard-{index + 1}" for index in range(len(sizes))]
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
                        "name": _service_name(name_prefix, challenger, arguments.run_id, f"s{index + 1}"),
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
        "processInputs": [{"name": key, "value": value} for key, value in inputs.items()],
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
    return bool(client.list_objects_v2(Bucket=BUCKET, Prefix=prefix.rstrip("/") + "/", MaxKeys=1).get("KeyCount"))


def _claim(client, prefix: str, run_id: str) -> bool:
    """Write the claim object of a challenger prefix; False when another launch holds it or the prefix has files.
    The write is conditional (``If-None-Match: *``, honoured by CloudFerro: 412 on the second writer)."""
    if _prefix_holds_objects(client, prefix):
        return False
    return claim_once(client, BUCKET, f"{prefix}/{CLAIM_FILE_NAME}", f"run {run_id}")


def launch(arguments: argparse.Namespace) -> None:
    challengers = plan(arguments)
    edito = Edito(arguments.project, arguments.region)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        _mask(os.environ.get(name, ""))
    client = _s3_client()
    quota_cpu, quota_memory = edito.quota()
    if JOB_CPU_COUNT > quota_cpu + 1e-9 or JOB_MEMORY_GIB > quota_memory + 1e-9:
        sys.exit(
            f"One job needs {JOB_CPU_COUNT} CPU and {JOB_MEMORY_GIB:.0f} GiB, more than the whole project quota"
            f" ({quota_cpu:g} CPU, {quota_memory:.0f} GiB): it could never start"
        )
    existing = {service.get("id") for service in edito.services()}
    launched, refused, claimed = [], [], []

    def write_manifests() -> None:
        for entry in claimed:
            _write_manifest(client, entry)

    try:
        for entry in challengers:
            clashes = [job["name"] for job in entry["jobs"] if job["name"] in existing]
            if clashes:
                refused.append((entry["challenger"], f"services already exist: {', '.join(clashes)}"))
                continue
            if not _claim(client, entry["prefix"], arguments.run_id):
                refused.append((entry["challenger"], f"s3://{BUCKET}/{entry['prefix']}/ is not empty or claimed"))
                continue
            claimed.append(entry)
            for job in entry["jobs"]:
                _put_job(edito, job)
                launched.append((entry["challenger"], job))
            _write_manifest(client, entry)
        failures = _start_with_retries(edito, [job for _, job in launched], arguments, write_manifests)
    finally:
        write_manifests()
    _summary(arguments, challengers, launched, refused)
    if failures:
        sys.exit("Jobs that did not start:\n" + "\n".join(failures))
    if refused or not launched:
        sys.exit(1)


def is_quota_refusal(status: int, payload) -> bool:
    """Whether Onyxia refused a launch for the project quota (not tested live: the wording is Kubernetes')."""
    return status != 200 and "quota" in str(payload).lower()


def _put_job(edito: Edito, job: dict) -> None:
    """Launch one job with its own repository and branch. A refusal is recorded on the job, never raised: a quota
    refusal waits for resume, any other is listed as a launch failure."""
    status, payload = edito.call(
        "PUT", "/my-lab/app", _launch_body(job["name"], job["inputs"], job["repository"], job["branch"])
    )
    if is_quota_refusal(status, payload):
        job["state"] = QUOTA_REFUSED
        print(f"{job['name']}: refused by EDITO for the quota (HTTP {status}); run action resume once jobs end")
        return
    if status != 200:
        detail = (payload.get("detail") or payload.get("error") or "") if isinstance(payload, dict) else ""
        job["state"] = LAUNCH_FAILED
        print(f"Launching {job['name']} failed with HTTP {status} {detail}", flush=True)
        return
    job.pop("state", None)
    print(f"launched {job['name']}: {job['inputs']['MODE']} {_starts_label(job['inputs'])}", flush=True)


def _start_with_retries(edito: Edito, jobs: list[dict], arguments: argparse.Namespace, on_change=None) -> list[str]:
    """A pod on a node that the cluster just added can die in its git clone: launch such a job again under a new name.

    DNS does not work on a new node for its first minutes, so wait before each relaunch. All the checks and waits
    together stay within --max-start-minutes. The failed service stays on EDITO with its events. The job dicts are
    updated with the name that runs, and ``on_change`` saves them after each relaunch. Jobs refused for the quota
    are not checked and are no failure: resume launches them.
    """
    deadline = time.monotonic() + 60 * float(arguments.max_start_minutes)
    wait_minutes = float(arguments.relaunch_wait_minutes)
    to_check = [job for job in jobs if job.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED)]
    for attempt in range(1, int(arguments.max_relaunches) + 2):
        if not to_check:
            break
        remaining = (deadline - time.monotonic()) / 60
        states = verify_started(
            edito, [job["name"] for job in to_check], min(float(arguments.verify_minutes), remaining)
        )
        for job in to_check:
            job["state"] = states[job["name"]]
        died = [job for job in to_check if job["state"] == "failed"]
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
        for job in died:
            original = job["name"]
            job["name"] = _next_retry_name(job)
            job["dead_names"] = [*job.get("dead_names", []), original]
            print(f"{original} died before its process started: launching it again as {job['name']}")
            _put_job(edito, job)
        if on_change:
            on_change()
        to_check = [job for job in died if job.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED)]
    return [
        (
            f"{job['name']}: not started after the {arguments.verify_minutes} min check"
            " (still pending, no node or quota)"
            if job.get("state") == "pending"
            else f"{job['name']}: {job.get('state', 'not checked')}"
        )
        for job in jobs
        if job.get("state") not in ("started", "queued", QUOTA_REFUSED)
    ]


def _retry_name(name: str, attempt: int) -> str:
    stem = re.sub(r"-r[0-9]+$", "", name)
    suffix = f"-r{attempt}"
    return f"{stem[: MAX_SERVICE_NAME_LENGTH - len(suffix)].rstrip('-')}{suffix}"


def job_state(events: list[dict], name: str) -> str:
    """'started' once the process container of the job runs, 'failed' when the job gave up, 'queued' when Kubernetes
    cannot create its pod for the project quota (the Job controller retries until the quota frees), else 'pending'.
    """
    own = [
        event
        for event in events
        if (event.get("involvedObject") or {}).get("name", "") in (name,)
        or re.fullmatch(re.escape(name) + r"-[a-z0-9]{5}", (event.get("involvedObject") or {}).get("name", ""))
    ]
    # Only the Job gives up for good: a pod "Failed" event can be a container restart or an image pull retry.
    if any(
        event.get("reason") in ("BackoffLimitExceeded", "DeadlineExceeded")
        and (event.get("involvedObject") or {}).get("kind") == "Job"
        for event in own
    ):
        return "failed"
    if any(
        event.get("reason") == "Started" and "clone-user-repository" not in str(event.get("message", ""))
        for event in own
    ):
        return "started"
    if any(
        event.get("reason") == "FailedCreate" and "exceeded quota" in str(event.get("message", "")) for event in own
    ):
        return "queued"
    return "pending"


def verify_started(edito: Edito, names: list[str], minutes: float) -> dict[str, str]:
    """The state of each launched service: started, pending (no node yet), failed before its process, or missing."""
    states = {
        name: ("pending" if status == "deployed" else f"service status {status}")
        for name in names
        for status in (edito.service_status(name),)
    }
    deadline = time.monotonic() + 60 * minutes
    events: list[dict] = []
    while any(state == "pending" for state in states.values()) and time.monotonic() < deadline:
        events += edito.events(seconds=30)
        states = {name: job_state(events, name) if state == "pending" else state for name, state in states.items()}
    for name, state in states.items():
        print(f"{name}: {STATE_LABELS.get(state, state)}")
    return states


def _manifest_key(prefix: str) -> str:
    return f"{prefix}/{SERVICES_FILE_NAME}"


def _success_key(prefix: str, job: dict) -> str:
    if job["inputs"]["MODE"] == "shard":
        return f"{job['inputs']['OUTPUT_PREFIX']}/{DONE_MARKER}"
    return f"{prefix}/merged/{COMPARISON_FILE_NAME}"


def _write_manifest(client, entry: dict) -> None:
    """The jobs of a challenger: their service names (dead ones too), inputs (no secret is an input), repository,
    branch and commit, the object each writes on success and their launch state. Cleanup and resume read it."""
    manifest = {
        "version": 2,
        "launched_at": entry.setdefault("launched_at", time.time()),
        "jobs": [
            {
                "name": job["name"],
                "dead_names": job.get("dead_names", []),
                "inputs": job["inputs"],
                "repository": job["repository"],
                "branch": job["branch"],
                "commit": job["inputs"].get("COMMIT", ""),
                "success_key": _success_key(entry["prefix"], job),
                "state": job.get("state", ""),
            }
            for job in entry["jobs"]
        ],
    }
    client.put_object(Bucket=BUCKET, Key=_manifest_key(entry["prefix"]), Body=json.dumps(manifest, indent=2).encode())


def read_manifest(client, key: str) -> dict:
    """A manifest in version 2; the first version only mapped each service name to its success key."""
    manifest = json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    if manifest.get("version") == 2:
        for job in manifest["jobs"]:
            job.setdefault("repository", manifest.get("repository", ""))
            job.setdefault("branch", manifest.get("branch", ""))
            job.setdefault("dead_names", [])
        return manifest
    return {"version": 1, "jobs": [{"name": n, "dead_names": [], "success_key": k} for n, k in manifest.items()]}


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
    waiting = [job["name"] for _, job in launched if job.get("state") in ("queued", QUOTA_REFUSED)]
    if waiting:
        lines += [
            "",
            f"**{len(waiting)} job(s) wait for the project quota.** Kubernetes starts a queued job when quota frees;"
            " a job refused at launch needs action `resume` with the same output prefix once other jobs end.",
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
    """Gather the comparisons with main written under the output prefix into the step summary."""
    base = _dev_prefix(arguments.output_prefix)
    client = _s3_client()
    keys = sorted(
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=base + "/")
        for entry in page.get("Contents", [])
        if entry["Key"].endswith(f"/merged/{COMPARISON_FILE_NAME}")
    )
    sections = [client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode() for key in keys]
    header = f"## Evaluate on EDITO: comparison with main\n\n`s3://{BUCKET}/{base}/`, {len(keys)} challengers done.\n\n"
    failed = sorted(
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=base + "/")
        for entry in page.get("Contents", [])
        if entry["Key"].endswith("/" + FAILED_MARKER)
    )
    if failed:
        header += "Failed shards: " + ", ".join(f"`{key}`" for key in failed) + "\n\n"
    merge_failed = _keys_ending(client, base, "/" + MERGE_FAILED)
    if merge_failed:
        header += (
            "Failed merges (rerun with a `MODE=merge` job by hand): "
            + ", ".join(f"`{key}`" for key in merge_failed)
            + "\n\n"
        )
    has_manifests = bool(_keys_ending(client, base, "/" + SERVICES_FILE_NAME))
    edito = Edito(arguments.project, arguments.region) if has_manifests else None
    dead = dead_jobs(client, edito, base, time.time()) if has_manifests else []
    if dead:
        header += (
            "Dead shards, without a marker and no longer beating: "
            + ", ".join(f"`{name}` ({reason})" for name, reason in dead)
            + f". Run action `resume` with output prefix `{base}` to launch them again.\n\n"
        )
    stalled = [key for key, manifest, _ in _manifests(client, base) if _merge_stalled(client, edito, manifest)]
    if stalled:
        header += "Stalled merges (all shards done, no comparison): " + ", ".join(f"`{key}`" for key in stalled)
        header += f". Run action `resume` with output prefix `{base}`.\n\n"
    _write_summary(header + "\n".join(sections))
    if not keys:
        sys.exit("No comparison yet: the jobs are still running or failed (see their logs on EDITO)")


def _keys_ending(client, base: str, suffix: str) -> list[str]:
    return sorted(
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=base + "/")
        for entry in page.get("Contents", [])
        if entry["Key"].endswith(suffix)
    )


def _manifests(client, base: str) -> list[tuple[str, dict, float]]:
    """Each manifest key under ``base``, its content and its time (the last launch or resume of its jobs)."""
    return [
        (key, read_manifest(client, key), _last_modified(client, BUCKET, key) or 0.0)
        for key in _keys_ending(client, base, "/" + SERVICES_FILE_NAME)
    ]


def _job_ended(client, job: dict) -> bool:
    """A failed marker (a shard), or the success object (any job)."""
    if _key_exists(client, BUCKET, job["success_key"]):
        return True
    prefix = job.get("inputs", {}).get("OUTPUT_PREFIX", "")
    return (
        bool(prefix)
        and job["inputs"].get("MODE") == "shard"
        and _key_exists(client, BUCKET, f"{prefix}/{FAILED_MARKER}")
    )


def _shard_failed(client, job: dict) -> bool:
    prefix = job.get("inputs", {}).get("OUTPUT_PREFIX", "")
    return job.get("inputs", {}).get("MODE") == "shard" and _key_exists(client, BUCKET, f"{prefix}/{FAILED_MARKER}")


def _state(edito, name: str) -> str:
    try:
        return edito.service_state(name)
    except RuntimeError as error:
        print(f"{name}: {error}; counted as live")
        return "pending"


def dead_jobs(client, edito, base: str, now: float) -> list[tuple[str, str]]:
    """The shards with no marker whose service is gone or failed, or whose pod runs with a stopped heartbeat. A
    pending service (queued for the quota or waiting for a node) is never dead."""
    dead = []
    for _key, manifest, launched_at in _manifests(client, base):
        for job in manifest["jobs"]:
            inputs = job.get("inputs", {})
            if inputs.get("MODE") != "shard" or _job_ended(client, job):
                continue
            state = _state(edito, job["name"])
            if state in ("missing", "failed", "succeeded"):
                dead.append((job["name"], f"service {state} without a marker"))
            elif state == "running":
                reason = dead_shard_reason(client, BUCKET, inputs["OUTPUT_PREFIX"], now, launched_at)
                if reason:
                    dead.append((job["name"], reason))
    return dead


def _is_live(client, job: dict, state: str, now: float, launched_at: float) -> bool:
    """Pending is live; a running shard is live while its heartbeat is fresh (or not due yet); a running job with no
    heartbeat (an evaluate or merge job) counts on its pod alone."""
    if state == "pending":
        return True
    if state != "running":
        return False
    if job["inputs"].get("MODE") != "shard":
        return True
    return not dead_shard_reason(client, BUCKET, job["inputs"]["OUTPUT_PREFIX"], now, launched_at)


def _next_retry_name(job: dict) -> str:
    attempts = [
        int(match.group(1))
        for name in [*job.get("dead_names", []), job["name"]]
        for match in [re.search(r"-r([0-9]+)$", name)]
        if match
    ]
    return _retry_name(job["name"], max(attempts, default=0) + 1)


def _merge_stalled(client, edito, manifest: dict) -> bool:
    """Every shard done, no merged comparison, no merge failure and no service of the challenger still pending or
    running (the last shard merges after its done marker): the merge died."""
    shards = [job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard"]
    if not shards or not all(_key_exists(client, BUCKET, job["success_key"]) for job in shards):
        return False
    if any(_state(edito, job["name"]) in ("pending", "running") for job in manifest["jobs"]):
        return False
    merged = _merged_prefix(shards[0])
    return not _key_exists(client, BUCKET, f"{merged}/{COMPARISON_FILE_NAME}") and not _key_exists(
        client, BUCKET, f"{merged}/{MERGE_FAILED}"
    )


def _merged_prefix(shard: dict) -> str:
    return shard["inputs"]["OUTPUT_PREFIX"].rsplit("/", 1)[0].rsplit("/", 1)[0] + "/merged"


def _relaunch(edito, job: dict, inputs: dict) -> None:
    new_name = _next_retry_name(job)
    job["dead_names"] = [*job.get("dead_names", []), job["name"]]
    job["name"], job["inputs"] = new_name, inputs
    _put_job(edito, job)


def resume(arguments: argparse.Namespace) -> None:
    """Launch again, under a new name recorded in the manifest and with OVERWRITE=true, every job with no success
    object whose service is gone or failed or whose shard failed, and a stalled merge as a MODE=merge job. A
    challenger with any live job is left alone. Nothing is deleted."""
    base = _dev_prefix(arguments.output_prefix)
    client = _s3_client()
    edito = Edito(arguments.project, arguments.region)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        _mask(os.environ.get(name, ""))
    now = time.time()
    relaunched = []
    touched: list[tuple[str, dict]] = []

    def save_manifests() -> None:
        for manifest_key, entry in touched:
            client.put_object(Bucket=BUCKET, Key=manifest_key, Body=json.dumps(entry, indent=2).encode())

    for key, manifest, launched_at in _manifests(client, base):
        if manifest["version"] != 2:
            print(f"{key}: written before resume existed (no job inputs), relaunch by hand")
            continue
        pending = [job for job in manifest["jobs"] if not _key_exists(client, BUCKET, job["success_key"])]
        states = {job["name"]: _state(edito, job["name"]) for job in pending}
        live = [
            job["name"]
            for job in pending
            if not _shard_failed(client, job) and _is_live(client, job, states[job["name"]], now, launched_at)
        ]
        if live:
            print(f"{key}: {', '.join(live)} still live, challenger left alone")
            continue
        changed = False
        for job in pending:
            _relaunch(edito, job, {**job["inputs"], "OVERWRITE": "true"})
            changed = True
            if job.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED):
                relaunched.append(job)
        if not pending and _merge_stalled(client, edito, manifest):
            shard = next(job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard")
            merge = {
                **shard,
                "name": _next_retry_name({"name": shard["name"].rsplit("-", 1)[0] + "-merge", "dead_names": []}),
                "dead_names": [],
                "inputs": {**shard["inputs"], "MODE": "merge", "OVERWRITE": "true"},
                "success_key": f"{_merged_prefix(shard)}/{COMPARISON_FILE_NAME}",
            }
            _put_job(edito, merge)
            manifest["jobs"].append(merge)
            changed = True
            if merge.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED):
                relaunched.append(merge)
        if changed:
            touched.append((key, manifest))
            client.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(manifest, indent=2).encode())
    try:
        failures = _start_with_retries(edito, relaunched, arguments, save_manifests) if relaunched else []
    finally:
        save_manifests()
    print(f"{len(relaunched)} job(s) launched again under {base}/")
    if failures:
        sys.exit("Jobs that did not start:\n" + "\n".join(failures))


def cleanup(arguments: argparse.Namespace) -> None:
    """Delete the services of a challenger once its merged comparison exists; keep every service otherwise, with
    its logs."""
    base = _dev_prefix(arguments.output_prefix)
    edito = Edito(arguments.project, arguments.region)
    client = _s3_client()
    existing = {service.get("id") for service in edito.services()}
    for key, manifest, _launched_at in _manifests(client, base):
        sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
        done = (
            _key_exists(client, BUCKET, key.rsplit("/", 1)[0] + f"/merged/{COMPARISON_FILE_NAME}")
            if sharded
            else all(_key_exists(client, BUCKET, job["success_key"]) for job in manifest["jobs"])
        )
        for job in manifest["jobs"]:
            for name in [*job.get("dead_names", []), job["name"]]:
                if name not in existing:
                    continue
                if done and _state(edito, name) == "running":
                    print(f"kept service {name}: its pod still runs")
                elif done:
                    status, _ = edito.call("DELETE", "/my-lab/app?path=" + urllib.parse.quote(name))
                    print(f"deleted service {name} (HTTP {status})")
                else:
                    print(f"kept service {name}: no merged comparison yet")


def _start_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--verify-minutes", default="20", help="how long to watch that the jobs start")
    command.add_argument("--relaunch-wait-minutes", default="3", help="wait before relaunching a job that died")
    command.add_argument("--max-relaunches", default="4", help="relaunches of a job that died before its process")
    command.add_argument("--max-start-minutes", default="45", help="bound on all start checks and waits together")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launch")
    parser.add_argument("--project", default="project-oceanbench")
    parser.add_argument("--region", default="WAW3-1")
    parser.add_argument("--job-prefix", default="ob-", help="service name prefix, at most 12 of [a-z0-9-]")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "launch"):
        command = commands.add_parser(name)
        command.add_argument("--challengers", required=True)
        command.add_argument("--shards", default="auto")
        command.add_argument("--scope", choices=("year", "quick"), default="year")
        command.add_argument("--evaluation-region", choices=("global", "ibi"), default="global")
        command.add_argument("--output-prefix", required=True)
        command.add_argument("--run-id", required=True)
        command.add_argument("--max-runtime-hours", default="12")
        command.add_argument("--repository", default=DEFAULT_REPOSITORY)
        command.add_argument("--branch", default="main")
        command.add_argument("--commit", default="", help="the commit the jobs check out (default: branch head)")
        _start_arguments(command)
    command = commands.add_parser("resume")
    command.add_argument("--output-prefix", required=True)
    _start_arguments(command)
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
    else:
        cleanup(arguments)


if __name__ == "__main__":
    main()
