# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""What the bucket records of a run: claims, manifests, the waiting board, markers, and the state of each
job and of the run read from them and from EDITO."""

import json
import time

import botocore.exceptions

from edito_job import (
    DONE_MARKER,
    FAILED_MARKER,
    HEARTBEAT_MARKER,
    MERGE_CLAIM,
    MERGE_FAILED,
    SETUP_FAILURE,
    SHARD_TIME_FAILURE,
    STALE_HEARTBEAT_MINUTES,
    TIMEOUT_FAILURE,
    claim_once,
    heartbeat_histories,
    heartbeat_prefix,
    is_timeout_failure,
    last_modified,
    last_trace,
    marker_message,
    merged_scores_key,
)
from edito_client import (
    QUOTA_EXPIRED,
    clone_started,
    job_state,
    pass_events,
    pod_end_reasons,
    pod_started,
    process_started,
    read_once_per_pass,
    read_service_state,
    without_secrets,
)
from planning import (
    BUCKET,
    DEFAULT_JOB_HOURS,
)


_SERVICES_FILE_NAME = "_services.json"
STORE_ERRORS = (OSError, botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError)
TRANSIENT_ERRORS = (RuntimeError, *STORE_ERRORS)
_CLAIM_FILE_NAME = "_LAUNCH_CLAIM"
PLANNED_FILE_NAME = "_planned.json"
QUOTA_REFUSED = "refused for the quota"
LAUNCH_FAILED = "launch failed"
UNKNOWN = "unknown"
WAITING = "waiting for room"
NOT_PUT = (QUOTA_REFUSED, LAUNCH_FAILED, WAITING)
MAX_RELAUNCHES = 4
MAX_START_DEATHS = 2
_NO_POD_DEAD_MINUTES = 45.0
_QUOTA_EXPIRED_REASON = "gave up while waiting for the quota, never ran"
WAITING_BOARD_PREFIX = "dev/benchmark/edito-waiting"
_WAITING_BOARD_FRESH_MINUTES = 45.0


def _board_key(base: str) -> str:
    return f"{WAITING_BOARD_PREFIX}/{base.replace('/', '_')}.json"


def other_waiting_runs(client, base: str) -> int:
    try:
        board = list_keys(client, WAITING_BOARD_PREFIX)
    except STORE_ERRORS as error:
        print(f"waiting board not read: {type(error).__name__}")
        return 0
    now = time.time()
    return sum(
        1
        for key, posted_at in board.items()
        if key != _board_key(base) and now - posted_at < 60 * _WAITING_BOARD_FRESH_MINUTES
    )


def post_waiting(client, base: str, count: int) -> None:
    try:
        if count:
            body = json.dumps({"output_prefix": base, "waiting": count, "time": time.time()}).encode()
            client.put_object(Bucket=BUCKET, Key=_board_key(base), Body=body)
        else:
            client.delete_object(Bucket=BUCKET, Key=_board_key(base))
    except STORE_ERRORS as error:
        print(f"waiting board not written: {type(error).__name__}")


def _prefix_holds_objects(client, prefix: str) -> bool:
    return bool(client.list_objects_v2(Bucket=BUCKET, Prefix=prefix.rstrip("/") + "/", MaxKeys=1).get("KeyCount"))


def claim_prefix(client, prefix: str, run_id: str) -> bool:
    if _prefix_holds_objects(client, prefix):
        return False
    return claim_once(client, BUCKET, f"{prefix}/{_CLAIM_FILE_NAME}", f"run {run_id}")


def _planned_prefixes(client, base: str) -> list[str]:
    try:
        return list(json.loads(client.get_object(Bucket=BUCKET, Key=f"{base}/{PLANNED_FILE_NAME}")["Body"].read()))
    except (*STORE_ERRORS, ValueError):
        return []


def add_planned(client, base: str, prefixes: list[str]) -> None:
    merged = sorted(set(_planned_prefixes(client, base)) | set(prefixes))
    client.put_object(Bucket=BUCKET, Key=f"{base}/{PLANNED_FILE_NAME}", Body=json.dumps(merged).encode())


def _manifest_key(prefix: str) -> str:
    return f"{prefix}/{_SERVICES_FILE_NAME}"


def _success_key(prefix: str, job: dict) -> str:
    if job["inputs"]["MODE"] == "shard":
        return f"{job['inputs']['OUTPUT_PREFIX']}/{DONE_MARKER}"
    return merged_scores_key(prefix, job["inputs"])


def merged_key(manifest_key: str, manifest: dict) -> str:
    return merged_scores_key(manifest_key.rsplit("/", 1)[0], manifest["jobs"][0]["inputs"])


def write_manifest(client, entry: dict) -> None:
    manifest = {
        "version": 2,
        "launched_at": entry.setdefault("launched_at", time.time()),
        "main_scores": entry.get("main_scores", False),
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


def _read_manifest(client, key: str) -> dict:
    manifest = json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    return {**manifest, "jobs": [{"dead_names": [], **job} for job in manifest["jobs"]]}


def list_keys(client, base: str) -> dict[str, float]:
    return {
        entry["Key"]: entry["LastModified"].timestamp() if hasattr(entry.get("LastModified"), "timestamp") else 0.0
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=base + "/")
        for entry in page.get("Contents", [])
    }


def read_manifests(client, listing: dict[str, float]) -> list[tuple[str, dict, float]]:
    return [
        (key, _read_manifest(client, key), listing[key])
        for key in sorted(listing)
        if key.endswith("/" + _SERVICES_FILE_NAME)
    ]


def unfinished_jobs(listing: dict[str, float], manifest: dict) -> list[dict]:
    return [job for job in manifest["jobs"] if job["success_key"] not in listing]


def attempt_launched_at(job: dict, manifest: dict, default: float = 0.0) -> float:
    return float(job.get("launched_at") or manifest.get("launched_at") or default)


def _attempt_started(client, job: dict, manifest: dict) -> bool:
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    heartbeat = last_modified(client, BUCKET, f"{folder}/{HEARTBEAT_MARKER}")
    return heartbeat is not None and heartbeat >= attempt_launched_at(job, manifest)


def dead_without_pod(
    edito,
    client,
    job: dict,
    events,
    state: str = "pending",
    manifest: dict | None = None,
    pass_reads: dict | None = None,
) -> str:
    if state == "unread":
        launched = attempt_launched_at(job, manifest or {})
        minutes = (time.time() - launched) / 60 if launched else None
    else:
        minutes = read_once_per_pass(edito, pass_reads, "podless_minutes", job["name"])
    if minutes is None:
        return ""
    read = events()
    if read is None:
        return ""
    event_state = job_state(read, job["name"])
    if event_state == QUOTA_EXPIRED:
        missing_pod_wording = "service unreadable" if state == "unread" else "no pod"
        return f"{missing_pod_wording} {round(minutes)} min after its launch, {_QUOTA_EXPIRED_REASON}"
    missing_pod_wording = "service unreadable" if state == "unread" else "no pod left"
    if event_state == "failed":
        return _gave_up_reason(
            client, job, read, manifest, f"{missing_pod_wording} {round(minutes)} min after its launch"
        )
    if minutes < _NO_POD_DEAD_MINUTES or event_state in ("queued", "started"):
        return ""
    mode, output = job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"].strip("/")
    written = list_keys(client, heartbeat_prefix(mode, output))
    if mode != "shard":
        written.update(list_keys(client, output))
    if written and time.time() - max(written.values()) < STALE_HEARTBEAT_MINUTES * 60:
        return ""
    return (
        f"{missing_pod_wording} {round(minutes)} min after its launch, nothing written under its output in the last"
        f" {STALE_HEARTBEAT_MINUTES} min"
    )


def _gave_up_reason(client, job: dict, events: list[dict], manifest: dict | None, missing_pod_wording: str) -> str:
    known_launch = bool(manifest) and attempt_launched_at(job, manifest) > 0
    reasons = ", ".join(pod_end_reasons(events, job["name"])) or "no event read says why"
    if process_started(events, job["name"]) or (known_launch and _attempt_started(client, job, manifest)):
        pods = _pods_that_computed(client, job)
        if pods > 1:
            return (
                f"its process started in {pods} pods, each ended without success ({reasons}),"
                f" job gave up; {missing_pod_wording}"
            )
        return (
            f"its process started, then its pod ended without success ({reasons}), job gave up; {missing_pod_wording}"
        )
    if clone_started(events, job["name"]):
        return (
            f"its repository clone or another init container failed, its process never started ({reasons}),"
            f" job gave up; {missing_pod_wording}"
        )
    if pod_started(events, job["name"]):
        return (
            f"its pod was scheduled, but nothing shows its process starting ({reasons}),"
            f" job gave up; {missing_pod_wording}"
        )
    return f"{missing_pod_wording}, job gave up; no event read shows a pod of it starting"


def _pods_that_computed(client, job: dict) -> int:
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    try:
        return len(heartbeat_histories(client, BUCKET, f"{folder}/diagnostics/{job['name']}/"))
    except STORE_ERRORS:
        return 0


def job_trace(client, job: dict) -> str:
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    try:
        trace = last_trace(client, BUCKET, folder)
    except (*STORE_ERRORS, ValueError) as error:
        return f"last trace not read ({type(error).__name__})"
    if not trace:
        return f"no heartbeat written, see {folder}/diagnostics/{job['name']}/"
    (line,) = without_secrets(
        [
            (
                f"last trace: {trace}"
                if trace.startswith(f"attempt {job['name']} ")
                else f"no heartbeat written by attempt {job['name']}; last trace, of an earlier attempt: {trace}"
            )
        ]
    )
    return line


def current_attempt_state(edito, job: dict, pass_reads: dict | None = None) -> str:
    if job.get("service_deleted") == job["name"]:
        return "missing"
    return read_service_state(edito, job["name"], pass_reads)


def _is_live(edito, client, job: dict, events, manifest: dict, pass_reads: dict | None) -> bool:
    state = current_attempt_state(edito, job, pass_reads)
    return state == "running" or (
        state in ("pending", "unread") and not dead_without_pod(edito, client, job, events, state, manifest, pass_reads)
    )


def counts_against_budget(client, job: dict, manifest: dict) -> bool:
    if _attempt_started(client, job, manifest):
        return True
    key = failed_marker_key(job)
    written = last_modified(client, BUCKET, key) if key else None
    return written is not None and written >= attempt_launched_at(job, manifest)


def budget_spent(client, job: dict, manifest: dict, relaunch_limit: int = MAX_RELAUNCHES) -> str:
    counted = counts_against_budget(client, job, manifest)
    if job.get("relaunches", 0) >= relaunch_limit and counted:
        return f"after {relaunch_limit} relaunches"
    if job.get("start_deaths", 0) >= MAX_START_DEATHS and not counted:
        return f"the job never started, {MAX_START_DEATHS + 1} attempts in a row died before computing"
    return ""


def stopped_at_time_limit(client, key: str) -> bool:
    try:
        return is_timeout_failure(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except STORE_ERRORS:
        return False


def marker_text(client, key: str) -> str:
    try:
        return marker_message(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except STORE_ERRORS:
        return ""


def setup_stop(message: str, seen: list[str]) -> str:
    if message in seen:
        return f"the same setup failure again, deterministic (wrong commit, pip conflict?): {message}"
    return ""


def failed_marker_key(job: dict) -> str:
    mode = job["inputs"].get("MODE")
    if mode in ("shard", "evaluate"):
        return f"{heartbeat_prefix(mode, job['inputs']['OUTPUT_PREFIX'])}/{FAILED_MARKER}"
    if mode == "merge":
        return f"{job['success_key'].rsplit('/merged/', 1)[0]}/{MERGE_FAILED}"
    return ""


def failed_marker_of_attempt(listing: dict[str, float], job: dict) -> str:
    key = failed_marker_key(job)
    return key if key and listing.get(key, -1.0) >= float(job.get("launched_at") or 0) else ""


def merge_to_resume(listing: dict[str, float], client, manifest: dict, manifest_key: str) -> str:
    shards = [job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard"]
    if not shards or any(job["inputs"].get("MODE") == "merge" for job in manifest["jobs"]):
        return ""
    if not all(job["success_key"] in listing for job in shards):
        return ""
    challenger = manifest_key.rsplit("/", 1)[0]
    if merged_key(manifest_key, manifest) in listing:
        return ""
    failed = f"{challenger}/{MERGE_FAILED}"
    if failed in listing:
        message = marker_text(client, failed)
        if message.startswith(TIMEOUT_FAILURE):
            return "timeout"
        if message.startswith(SHARD_TIME_FAILURE):
            return "out of shard time"
        if message.startswith(SETUP_FAILURE) and not setup_stop(message, manifest.get("merge_setup_failures", [])):
            return "setup"
        return "failed"
    now, stale = time.time(), STALE_HEARTBEAT_MINUTES * 60
    claim = listing.get(f"{challenger}/{MERGE_CLAIM}")
    if claim is not None:
        merge_heartbeat_time = listing.get(f"{heartbeat_prefix('merge', f'{challenger}/merged')}/{HEARTBEAT_MARKER}")
        if merge_heartbeat_time is not None:
            return "" if now - merge_heartbeat_time < stale else "stalled"
        hours = max(float(job["inputs"].get("MAX_RUNTIME_HOURS") or DEFAULT_JOB_HOURS) for job in shards)
        return "" if now - claim < 3600 * (hours + 1) else "stalled"
    return "" if now - max(listing[job["success_key"]] for job in shards) < stale else "stalled"


def shard_failed(listing: dict[str, float], job: dict, client) -> bool:
    key = failed_marker_of_attempt(listing, job)
    if not key:
        return False
    message = marker_text(client, key)
    return not message.startswith(SETUP_FAILURE) or bool(setup_stop(message, job.get("setup_failures", [])))


def has_failed_shard(client, listing, manifest: dict) -> bool:
    return any(
        job["inputs"].get("MODE") == "shard" and job.get("state") != WAITING and shard_failed(listing, job, client)
        for job in unfinished_jobs(listing, manifest)
    )


def _ended_state(
    client,
    edito,
    listing,
    events,
    key: str,
    manifest: dict,
    unfinished: list[dict],
    relaunch_limit: int,
    pass_reads: dict | None,
) -> str:
    challenger = key.rsplit("/", 1)[0]
    sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
    waiting = [job for job in unfinished if job.get("state") == WAITING]
    failed = [job["name"] for job in unfinished if job not in waiting and shard_failed(listing, job, client)]
    reasons = {
        job["name"]: reason
        for job in unfinished
        if job["name"] not in failed and job not in waiting
        for reason in [budget_spent(client, job, manifest, relaunch_limit)]
        if reason
    }
    spent = [f"{name} ({reason})" for name, reason in reasons.items()]
    never = [job["name"] for job in waiting] if sharded and failed else []
    ended = [*failed, *reasons, *never]
    merge_failed = (
        sharded
        and not unfinished
        and f"{challenger}/{MERGE_FAILED}" in listing
        and merge_to_resume(listing, client, manifest, key) in ("failed", "timeout")
    )
    if not merge_failed and not (
        unfinished
        and len(ended) == len(unfinished)
        and not any(
            _is_live(edito, client, job, events, manifest, pass_reads) for job in unfinished if job["name"] in ended
        )
    ):
        return ""
    texts = (
        "merge failed" if merge_failed else "",
        "failed: " + ", ".join(failed) if failed else "",
        "given up: " + ", ".join(spent) if spent else "",
    )
    return "; ".join(text for text in texts if text)


def _challenger_row(
    client, edito, listing, events, key: str, manifest: dict, relaunch_limit: int, pass_reads: dict | None
) -> tuple[tuple, str]:
    challenger = key.rsplit("/", 1)[0]
    sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
    unfinished = unfinished_jobs(listing, manifest)
    if merged_key(key, manifest) in listing or (not sharded and not unfinished):
        return (challenger, "merged", f"s3://{BUCKET}/{challenger}/merged/"), "merged"
    ended = _ended_state(client, edito, listing, events, key, manifest, unfinished, relaunch_limit, pass_reads)
    if ended:
        return (challenger, ended, f"s3://{BUCKET}/{challenger}/"), "ended"
    waiting = sum(1 for job in unfinished if job.get("state") == WAITING)
    done = len(manifest["jobs"]) - len(unfinished)
    text = f"running, {done} of {len(manifest['jobs'])} jobs done" + (
        f", {waiting} waiting for room" if waiting else ""
    )
    return (challenger, text, f"s3://{BUCKET}/{challenger}/"), "open"


def run_state(
    client, edito, base: str, relaunch_limit: int = MAX_RELAUNCHES, pass_reads: dict | None = None
) -> tuple[list[tuple[str, str, str]], str]:
    listing = list_keys(client, base)
    manifests = read_manifests(client, listing)
    planned = _planned_prefixes(client, base) if f"{base}/{PLANNED_FILE_NAME}" in listing else []
    if not manifests and not planned:
        return [], "empty"
    not_launched = [
        ((prefix, "not launched", f"s3://{BUCKET}/{prefix}/"), "ended")
        for prefix in planned
        if _manifest_key(prefix) not in listing
    ]
    events = pass_events(edito)
    launched = [
        _challenger_row(client, edito, listing, events, key, manifest, relaunch_limit, pass_reads)
        for key, manifest, _launched_at in manifests
    ]
    states = {state for _row, state in [*not_launched, *launched]}
    return [row for row, _state in [*not_launched, *launched]], (
        "open" if "open" in states else "ended" if "ended" in states else "merged"
    )
