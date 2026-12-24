# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Put jobs on EDITO, relaunch them, and save their events."""

import argparse
import math
import time

from edito_job import (
    heartbeat_prefix,
)
from edito_client import (
    Edito,
    own_events,
    warn,
    without_secrets,
)
from planning import (
    BUCKET,
    launch_body,
    job_label,
    next_retry_name,
)
from run_state import (
    STORE_ERRORS,
    LAUNCH_FAILED,
    NOT_PUT,
    QUOTA_REFUSED,
    UNKNOWN,
    other_waiting_runs,
)

_JOBS_WHEN_QUOTA_UNREAD = 4


def _jobs_to_launch(capacity: int, free: int, waiting: int, own_live: int, other_runs: int) -> int:
    share = math.ceil(capacity / (1 + other_runs))
    allowed = max(share - own_live, 1 if own_live == 0 else 0)
    return max(0, min(free, waiting, allowed))


def room_now(edito, client, base: str, wanted: int, own_live: int) -> tuple[int, bool]:
    try:
        capacity, free, limit, near_full = edito.room()
    except RuntimeError as error:
        capacity = free = _JOBS_WHEN_QUOTA_UNREAD
        limit, near_full = f"{error}, so at most {_JOBS_WHEN_QUOTA_UNREAD} jobs", False
    if near_full:
        line = f"{limit}, near the project limit: nothing launched, jobs of this run failing before computing deleted"
        edito.printed_lines.print_when_changed(base, "room", line)
        return 0, True
    if not wanted:
        edito.printed_lines.forget(base, "room")
        return 0, False
    others = other_waiting_runs(client, base)
    count = _jobs_to_launch(capacity, free, wanted, own_live, others)
    held = f" ({limit})" if limit else ""
    line = (
        f"project quota: room for {free} of {capacity} jobs{held}, {own_live} of this run live, {others} other"
        f" run(s) waiting: launching {count} of {wanted}"
    )
    edito.printed_lines.print_when_changed(base, "room", line, print)
    return count, False


def _is_quota_refusal(status: int, payload) -> bool:
    return status != 200 and "quota" in str(payload).lower()


def put_job(edito: Edito, job: dict) -> None:
    try:
        body = launch_body(edito, job["name"], job["inputs"], job["repository"], job["branch"])
    except (RuntimeError, OSError) as error:
        job["state"] = LAUNCH_FAILED
        print(f"Launching {job['name']} failed: {error}", flush=True)
        return
    try:
        status, payload = edito.call("PUT", "/my-lab/app", body)
    except OSError as error:
        job["state"] = UNKNOWN
        warn(f"{job['name']}: the launch call failed ({error}); the service may exist, the watch reads its status")
        return
    if _is_quota_refusal(status, payload):
        job["state"] = QUOTA_REFUSED
        print(f"{job['name']}: refused by EDITO for the quota (HTTP {status}); the watch launches it again")
        return
    if status != 200:
        detail = (payload.get("detail") or payload.get("error") or "") if isinstance(payload, dict) else ""
        (detail,) = without_secrets([str(detail)])
        job["state"] = LAUNCH_FAILED
        print(f"Launching {job['name']} failed with HTTP {status} {detail}", flush=True)
        return
    job.pop("state", None)
    print(f"launched {job['name']}: {job_label(job['inputs'])}", flush=True)


def relaunch_job(edito, job: dict) -> bool:
    existed = job.get("state") not in NOT_PUT
    if existed:
        original = job["name"]
        job["name"] = next_retry_name(job)
        job["dead_names"] = [*job.get("dead_names", []), original]
    earlier_jobs = {"EARLIER_JOBS": ",".join(job["dead_names"])} if job.get("dead_names") else {}
    job["inputs"] = {**job["inputs"], "OVERWRITE": "true", **earlier_jobs}
    job["state"] = UNKNOWN
    job["launched_at"] = time.time()
    put_job(edito, job)
    return existed and job.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED)


def _event_line(event: dict) -> str:
    involved = event.get("involvedObject") or {}
    event_time = event.get("lastTimestamp") or event.get("eventTime") or event.get("firstTimestamp") or ""
    message = " ".join(str(event.get("message", "")).split())
    return "\t".join(
        (
            str(event_time),
            f"{involved.get('kind', '')}/{involved.get('name', '')}",
            str(event.get("reason", "")),
            message,
        )
    )


def save_events(client, events, jobs: list[dict]) -> None:
    read = events() if jobs else None
    if not read:
        return
    for job in jobs:
        lines = list(dict.fromkeys(without_secrets([_event_line(event) for event in own_events(read, job["name"])])))
        if not lines:
            continue
        folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
        key = f"{folder}/diagnostics/{job['name']}/events.txt"
        try:
            try:
                saved = client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode(errors="replace").splitlines()
            except STORE_ERRORS:
                saved = []
            new = [line for line in lines if line not in set(saved)]
            if new:
                client.put_object(Bucket=BUCKET, Key=key, Body=("\n".join([*saved, *new]) + "\n").encode())
        except STORE_ERRORS as error:
            warn(f"{job['name']}: events not saved ({type(error).__name__})")


def wave_pause(arguments: argparse.Namespace, launched: int) -> None:
    wave_size, pause_seconds = int(arguments.wave_size), float(arguments.wave_pause_seconds)
    if pause_seconds and launched and launched % wave_size == 0:
        print(f"{launched} jobs launched: pausing {pause_seconds:.0f} s", flush=True)
        time.sleep(pause_seconds)
