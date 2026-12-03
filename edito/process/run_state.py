# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""What the bucket records of a run: claims, manifests, the waiting board, markers, and the state of each
job and of the run read from them and from EDITO."""

import json
import time

from edito_job import (
    COMPARISON_FILE_NAME,
    DONE_MARKER,
    FAILED_MARKER,
    HEARTBEAT_MARKER,
    MERGE_CLAIM,
    MERGE_FAILED,
    SETUP_FAILURE,
    STALE_HEARTBEAT_MINUTES,
    TIMEOUT_FAILURE,
    claim_once,
    heartbeat_prefix,
    is_setup_failure,
    is_timeout_failure,
    last_modified,
    last_trace,
    marker_message,
)
from edito_client import (
    QUOTA_EXPIRED,
    job_state,
    pass_events,
    read_service_state,
)
from planning import (
    BUCKET,
)


SERVICES_FILE_NAME = "_services.json"
CLAIM_FILE_NAME = "_LAUNCH_CLAIM"
PLANNED_FILE_NAME = "_planned.json"
QUOTA_REFUSED = "refused for the quota"
LAUNCH_FAILED = "launch failed"
UNKNOWN = "unknown"
# A job that the launch or a pass left for later because the project quota had no room for it: it was never put on
# EDITO, so it has no service, is no attempt and uses no budget. The watch launches it once room frees.
WAITING = "waiting for room"
# The states of a job that never reached EDITO.
NOT_PUT = (QUOTA_REFUSED, LAUNCH_FAILED, WAITING)
# Relaunches of one job by the watch, on top of those of the start check: a job hit hard at start still gets them.
MAX_WATCH_RELAUNCHES = 4
# Relaunches by the watch of a job whose attempt died before it started computing (no heartbeat since its launch):
# EDITO-side failures (the repository clone failing on DNS on a node that just joined, OutOfcpu on a new node) that
# cost nothing but a pod, so a budget of their own, apart from that of attempts that computed, larger and
# bounded anyway by the run deadline.
MAX_START_RELAUNCHES = 10
# Relaunches of a job whose failed marker records a setup failure (network or S3 before the computation). The same
# message twice means a deterministic cause (wrong commit, pip conflict): the watch stops at once and reports it.
MAX_SETUP_RELAUNCHES = 2
# Attempts of one job in all, whatever their kind: the launch start check, the watch, relaunches that used no budget
# (quota expired, quota refused) and every name the job ever had (its dead names plus the current one). A hard cap,
# so the free relaunches and the uncounted ones cannot add up past the first attempt plus both budgets.
MAX_ATTEMPTS = 1 + MAX_START_RELAUNCHES + MAX_WATCH_RELAUNCHES
# A shard service this long after its start with no pod listed, no fresh heartbeat and no quota or start event is a Job
# that died and whose pod and events Kubernetes has since removed (events last about 1 hour): Onyxia still lists it
# as deployed, and its app GET lists no pod (``tasks`` empty) for running jobs too, so the heartbeat decides.
NO_POD_DEAD_MINUTES = 45.0
QUOTA_EXPIRED_REASON = "gave up while waiting for the quota, never ran"
# Each run with jobs waiting for room writes one object here on every pass, so that concurrent runs split the quota
# evenly (jobs_to_launch). An object older than WAITING_BOARD_FRESH_MINUTES is a run no longer watched.
WAITING_BOARD_PREFIX = "dev/benchmark/edito-waiting"
WAITING_BOARD_FRESH_MINUTES = 45.0


def _board_key(base: str) -> str:
    return f"{WAITING_BOARD_PREFIX}/{base.replace('/', '_')}.json"


def other_waiting_runs(client, base: str) -> int:
    """The other runs that wrote on the waiting board in the last ``WAITING_BOARD_FRESH_MINUTES``."""
    try:
        board = list_keys(client, WAITING_BOARD_PREFIX)
    except Exception as error:  # noqa: BLE001 (unread: this run takes the whole quota as its share)
        print(f"waiting board not read: {type(error).__name__}")
        return 0
    now = time.time()
    return sum(
        1 for key, when in board.items() if key != _board_key(base) and now - when < 60 * WAITING_BOARD_FRESH_MINUTES
    )


def post_waiting(client, base: str, count: int) -> None:
    """Write how many jobs of the run wait for room on the board, or take the run off it when none does."""
    try:
        if count:
            body = json.dumps({"output_prefix": base, "waiting": count, "time": time.time()}).encode()
            client.put_object(Bucket=BUCKET, Key=_board_key(base), Body=body)
        else:
            client.delete_object(Bucket=BUCKET, Key=_board_key(base))
    except Exception as error:  # noqa: BLE001 (the board only balances concurrent runs)
        print(f"waiting board not written: {type(error).__name__}")


def _prefix_holds_objects(client, prefix: str) -> bool:
    return bool(client.list_objects_v2(Bucket=BUCKET, Prefix=prefix.rstrip("/") + "/", MaxKeys=1).get("KeyCount"))


def claim_prefix(client, prefix: str, run_id: str) -> bool:
    """Write the claim object of a challenger prefix; False when another launch holds it or the prefix has files.
    The write is conditional (``If-None-Match: *``, honoured by CloudFerro: 412 on the second writer)."""
    if _prefix_holds_objects(client, prefix):
        return False
    return claim_once(client, BUCKET, f"{prefix}/{CLAIM_FILE_NAME}", f"run {run_id}")


def planned_prefixes(client, base: str) -> list[str]:
    try:
        return list(json.loads(client.get_object(Bucket=BUCKET, Key=f"{base}/{PLANNED_FILE_NAME}")["Body"].read()))
    except Exception:  # noqa: BLE001 (none yet)
        return []


def add_planned(client, base: str, prefixes: list[str]) -> None:
    """Record the challenger prefixes a launch plans under the run, so the watch reports one never launched."""
    merged = sorted(set(planned_prefixes(client, base)) | set(prefixes))
    client.put_object(Bucket=BUCKET, Key=f"{base}/{PLANNED_FILE_NAME}", Body=json.dumps(merged).encode())


def _manifest_key(prefix: str) -> str:
    return f"{prefix}/{SERVICES_FILE_NAME}"


def _success_key(prefix: str, job: dict) -> str:
    if job["inputs"]["MODE"] == "shard":
        return f"{job['inputs']['OUTPUT_PREFIX']}/{DONE_MARKER}"
    return f"{prefix}/merged/{COMPARISON_FILE_NAME}"


def write_manifest(client, entry: dict) -> None:
    """The jobs of a challenger: their service names (dead ones too), inputs (no secret is an input), repository,
    branch and commit, the object each writes on success and their launch state. Cleanup and resume read it."""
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
    client.put_object(Bucket=BUCKET, Key=_manifest_key(entry["prefix"]), Body=json.dumps(manifest, indent=2).encode())


def read_manifest(client, key: str) -> dict:
    manifest = json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    for job in manifest["jobs"]:
        job.setdefault("dead_names", [])
    return manifest


def list_keys(client, base: str) -> dict[str, float]:
    """Every key under ``base`` with its time, from one listing."""
    return {
        entry["Key"]: entry["LastModified"].timestamp() if hasattr(entry.get("LastModified"), "timestamp") else 0.0
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=base + "/")
        for entry in page.get("Contents", [])
    }


def read_manifests(client, listing: dict[str, float]) -> list[tuple[str, dict, float]]:
    """Each manifest key, its content and its time (the last launch or resume of its jobs)."""
    return [
        (key, read_manifest(client, key), listing[key])
        for key in sorted(listing)
        if key.endswith("/" + SERVICES_FILE_NAME)
    ]


def unfinished_jobs(listing: dict[str, float], manifest: dict) -> list[dict]:
    return [job for job in manifest["jobs"] if job["success_key"] not in listing]


def attempt_launched_at(job: dict, manifest: dict, default: float = 0.0) -> float:
    """When the current attempt of the job was launched: its own time, else (manifests written before it was
    recorded) the launch of the challenger."""
    return float(job.get("launched_at") or manifest.get("launched_at") or default)


def attempt_started(client, job: dict, manifest: dict) -> bool:
    """Whether the current attempt reached its computation: it wrote its heartbeat since the attempt launched (a
    merge or evaluate job writes it beside its output folder, see ``heartbeat_prefix``)."""
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    heartbeat = last_modified(client, BUCKET, f"{folder}/{HEARTBEAT_MARKER}")
    return heartbeat is not None and heartbeat >= attempt_launched_at(job, manifest)


def dead_without_pod(edito, client, job: dict, events, state: str = "pending", manifest: dict | None = None) -> str:
    """Why a shard that EDITO lists with no pod (``pending``), or whose service cannot be read (``unread``), is dead,
    or '' while it may still start: ``NO_POD_DEAD_MINUTES`` after the service started (for an unread service: after
    the attempt was launched, from the manifest), no object written under the shard in the last
    ``STALE_HEARTBEAT_MINUTES`` (heartbeat included, from any attempt), and no event that it waits for the quota or
    runs. ``events`` reads the event stream once per pass; when it cannot be read, nothing is counted dead. A merge
    or evaluate job counts too: its heartbeat goes to ``<output prefix>-heartbeat``, and its output is listed as well.
    """
    if state == "unread":
        launched = attempt_launched_at(job, manifest or {})
        minutes = (time.time() - launched) / 60 if launched else None
    else:
        podless = getattr(edito, "podless_minutes", None)
        minutes = podless(job["name"]) if podless else None
    if minutes is None or minutes < NO_POD_DEAD_MINUTES:
        return ""
    mode, output = job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"].strip("/")
    written = list_keys(client, heartbeat_prefix(mode, output))
    if mode != "shard":
        written.update(list_keys(client, output))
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
    return f"{where} {round(minutes)} min after its start and nothing written under its shard since" + (
        " (job gave up)" if event_state == "failed" else ""
    )


def job_trace(client, job: dict) -> str:
    """The last step and peak memory a job wrote to its diagnostics before it died, or ''."""
    try:
        trace = last_trace(
            client, BUCKET, heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
        )
    except Exception as error:  # noqa: BLE001 (a missing trace never blocks a relaunch)
        return f"last trace not read ({type(error).__name__})"
    return f"last trace: {trace}" if trace else "no trace in diagnostics/"


def current_attempt_state(edito, job: dict) -> str:
    """The pod state of the current attempt; ``missing`` once a pass deleted its service (``service_deleted``)."""
    return "missing" if job.get("service_deleted") == job["name"] else read_service_state(edito, job["name"])


def is_live(edito, client, job: dict, events, manifest: dict | None = None) -> bool:
    state = current_attempt_state(edito, job)
    return state == "running" or (
        state in ("pending", "unread") and not dead_without_pod(edito, client, job, events, state, manifest)
    )


def attempts_spent(job: dict) -> str:
    attempts = len(job.get("dead_names", [])) + 1
    return f"after {attempts} attempts in all (cap {MAX_ATTEMPTS})" if attempts >= MAX_ATTEMPTS else ""


def budget_spent(client, job: dict, manifest: dict, watch_cap: int, start_cap: int) -> str:
    """Why the watch gives up the job, or '': it had ``MAX_ATTEMPTS`` attempts in all, or its current attempt started
    computing and it used its ``watch_cap`` relaunches of started attempts, or it died before starting and used its
    ``start_cap`` relaunches of those."""
    if attempts_spent(job):
        return attempts_spent(job)
    if attempt_started(client, job, manifest):
        if job.get("watch_relaunches", 0) >= watch_cap:
            return f"after {watch_cap} relaunches of attempts that started computing"
    elif job.get("start_relaunches", 0) >= start_cap:
        return f"after {start_cap} relaunches of attempts that died before starting"
    return ""


def _setup_failed(client, key: str) -> bool:
    """Whether the failed marker at ``key`` records a setup failure (relaunched under the start budget)."""
    if client is None:
        return False
    try:
        return is_setup_failure(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 (unread: counted as a failure inside the evaluation)
        return False


def stopped_at_time_limit(client, key: str) -> bool:
    """Whether the failed marker at ``key`` records a stop at MAX_RUNTIME_HOURS."""
    if client is None:
        return False
    try:
        return is_timeout_failure(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 (unread: no timeout warning)
        return False


def marker_text(client, key: str) -> str:
    """The message of the failed marker at ``key`` ('' when unread)."""
    if client is None:
        return ""
    try:
        return marker_message(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 (unread)
        return ""


def setup_stop(message: str, seen: list[str]) -> str:
    """Why a setup failure with ``message`` is not relaunched given the messages of those already relaunched, or ''."""
    if message in seen:
        return f"the same setup failure again, deterministic (wrong commit, pip conflict?): {message}"
    if len(seen) >= MAX_SETUP_RELAUNCHES:
        return f"after {MAX_SETUP_RELAUNCHES} relaunches of setup failures, last: {message}"
    return ""


def failed_marker_key(job: dict) -> str:
    """Where the job writes its failed marker: a shard in its prefix, a merge job next to the merge claim."""
    mode = job["inputs"].get("MODE")
    if mode == "shard":
        return f"{job['inputs']['OUTPUT_PREFIX']}/{FAILED_MARKER}"
    if mode == "merge":
        return f"{job['success_key'].rsplit('/merged/', 1)[0]}/{MERGE_FAILED}"
    return ""


def merge_to_resume(listing: dict[str, float], client, manifest: dict, manifest_key: str) -> str:
    """Why the merge of a sharded challenger must run again ('stalled' or 'failed'), or '' when it must not: every
    shard is done, there is no merged comparison, no merge job is in the manifest (resume relaunches that one as any
    other job), and the merge itself shows it stopped, from its own markers, not from the shard services: its failed
    marker, or its claim with a heartbeat stale for ``STALE_HEARTBEAT_MINUTES`` (with no heartbeat: a claim older
    than the job runtime plus 1 h), or no claim that long after the last shard finished."""
    shards = [job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard"]
    if not shards or any(job["inputs"].get("MODE") == "merge" for job in manifest["jobs"]):
        return ""
    if not all(job["success_key"] in listing for job in shards):
        return ""
    challenger = manifest_key.rsplit("/", 1)[0]
    if f"{challenger}/merged/{COMPARISON_FILE_NAME}" in listing:
        return ""
    # The job runner writes the merge failed marker next to the merge claim, in the challenger prefix.
    failed = f"{challenger}/{MERGE_FAILED}"
    if failed in listing:
        message = marker_text(client, failed)
        if message.startswith(TIMEOUT_FAILURE):
            return "timeout"
        if message.startswith(SETUP_FAILURE) and not setup_stop(message, manifest.get("merge_setup_failures", [])):
            return "setup"
        return "failed"
    now, stale = time.time(), STALE_HEARTBEAT_MINUTES * 60
    claim = listing.get(f"{challenger}/{MERGE_CLAIM}")
    if claim is not None:
        beat = listing.get(f"{heartbeat_prefix('merge', f'{challenger}/merged')}/{HEARTBEAT_MARKER}")
        if beat is not None:
            return "" if now - beat < stale else "stalled"
        hours = max(float(job["inputs"].get("MAX_RUNTIME_HOURS") or 12) for job in shards)
        return "" if now - claim < 3600 * (hours + 1) else "stalled"
    return "" if now - max(listing[job["success_key"]] for job in shards) < stale else "stalled"


def shard_failed(listing: dict[str, float], job: dict, client=None) -> bool:
    """Whether the job failed for good: a shard with its failed marker, or a merge job whose merge failed, a timeout
    included (the same size would time out again). A job that died before its process (or was killed) has no marker,
    and a marker that records a setup failure (read with ``client``) does not count until ``setup_stop`` stops it."""
    key = failed_marker_key(job)
    if not key or key not in listing:
        return False
    message = marker_text(client, key) if client is not None else ""
    return not message.startswith(SETUP_FAILURE) or bool(setup_stop(message, job.get("setup_failures", [])))


def has_failed_shard(client, listing, manifest: dict) -> bool:
    """Whether a launched shard of the challenger failed for good: it can no longer merge."""
    return any(
        job["inputs"].get("MODE") == "shard" and job.get("state") != WAITING and shard_failed(listing, job, client)
        for job in unfinished_jobs(listing, manifest)
    )


def run_state(
    client, edito, base: str, watch_cap: int = MAX_WATCH_RELAUNCHES, start_cap: int = MAX_START_RELAUNCHES
) -> tuple[list[tuple[str, str, str]], str]:
    """Each challenger of the run with its state and result path, and the state of the run: ``merged`` (every
    challenger merged), ``ended`` (nothing left that a pass could launch, some challenger failed or given up),
    ``open`` (something still runs or can be relaunched) or ``empty`` (no manifest under the prefix). A job is
    given up only when its last attempt is not live."""
    listing = list_keys(client, base)
    manifests = read_manifests(client, listing)
    planned = planned_prefixes(client, base) if f"{base}/{PLANNED_FILE_NAME}" in listing else []
    if not manifests and not planned:
        return [], "empty"
    rows, open_, bad = [], False, False
    # A challenger planned but never launched (refused, or the launch stopped before it) is not merged.
    for prefix in planned:
        if _manifest_key(prefix) not in listing:
            bad = True
            rows.append((prefix, "not launched", f"s3://{BUCKET}/{prefix}/"))
    events = pass_events(edito)
    for key, manifest, _launched_at in manifests:
        challenger = key.rsplit("/", 1)[0]
        sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
        merged = f"{challenger}/merged/{COMPARISON_FILE_NAME}"
        unfinished = unfinished_jobs(listing, manifest)
        if merged in listing or (not sharded and not unfinished):
            rows.append((challenger, "merged", f"s3://{BUCKET}/{challenger}/merged/"))
            continue
        waiting = [job for job in unfinished if job.get("state") == WAITING]
        failed = [job["name"] for job in unfinished if job not in waiting and shard_failed(listing, job, client)]
        spent = [
            f"{job['name']} ({reason})"
            for job in unfinished
            if job["name"] not in failed and job not in waiting
            for reason in [budget_spent(client, job, manifest, watch_cap, start_cap)]
            if reason
        ]
        spent_names = {job["name"] for job in unfinished if any(text.startswith(job["name"] + " (") for text in spent)}
        # A sharded challenger with a shard failed for good cannot merge: its waiting shards are never launched.
        never = [job["name"] for job in waiting] if sharded and failed else []
        ended = [*failed, *spent_names, *never]
        merge_failed = (
            sharded
            and not unfinished
            and f"{challenger}/{MERGE_FAILED}" in listing
            and merge_to_resume(listing, client, manifest, key) in ("failed", "timeout")
        )
        if merge_failed or (
            unfinished
            and len(ended) == len(unfinished)
            and not any(is_live(edito, client, job, events, manifest) for job in unfinished if job["name"] in ended)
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
