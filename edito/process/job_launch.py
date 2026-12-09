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
    say_once,
    warn,
    without_secrets,
)
from planning import (
    BUCKET,
    launch_body,
    job_label,
    next_retry_name,
    year_check_run,
)
from run_state import (
    STORE_ERRORS,
    LAUNCH_FAILED,
    NOT_PUT,
    QUOTA_REFUSED,
    UNKNOWN,
    button_runs_waiting,
    other_waiting_runs,
)


# How many of its ``waiting`` jobs a run launches now: at most the ``free`` room, and at most its share of the
# whole quota (``capacity`` jobs split evenly between it and the ``other_runs`` that wait for room) minus its
# ``own_live`` jobs. A run with nothing live gets one job whenever one fits, so that no run starves.
def jobs_to_launch(capacity: int, free: int, waiting: int, own_live: int, other_runs: int) -> int:
    share = math.ceil(capacity / (1 + other_runs))
    allowed = max(share - own_live, 1 if own_live == 0 else 0)
    return max(0, min(free, waiting, allowed))


# How many of ``wanted`` launches fit now (``jobs_to_launch``); 0 when the quota cannot be read, and for a year check
# while a button run waits for room. The quota line is said again only when it changes, not on every pass of a watch.
def room_now(edito, client, base: str, wanted: int, own_live: int) -> int:
    try:
        capacity, free, limit = edito.room()
    except RuntimeError as error:
        warn(f"{error}: nothing launched in this pass")
        return 0
    others = other_waiting_runs(client, base)
    yielding = year_check_run(base) and button_runs_waiting(client, base) > 0
    count = 0 if yielding else jobs_to_launch(capacity, free, wanted, own_live, others)
    held = f" ({limit})" if limit else ""
    yielded = ", this year check yields to the button runs" if yielding else ""
    line = (
        f"project quota: room for {free} of {capacity} jobs{held}, {own_live} of this run live, {others} other"
        f" run(s) waiting{yielded}: launching {count} of {wanted}"
    )
    say_once(base, "room", line, print)
    return count


# Whether Onyxia refused a launch for the project quota (not tested live: the wording is Kubernetes').
def _is_quota_refusal(status: int, payload) -> bool:
    return status != 200 and "quota" in str(payload).lower()


# Launch one job with its own repository and branch. A refusal is recorded on the job, never raised: the watch
# launches a refused job again. A connection error is not retried, since the service may exist: the job stays
# unknown and the watch reads its status, so the other jobs still launch.
def put_job(edito: Edito, job: dict) -> None:
    try:
        status, payload = edito.call(
            "PUT", "/my-lab/app", launch_body(job["name"], job["inputs"], job["repository"], job["branch"])
        )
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
        job["state"] = LAUNCH_FAILED
        print(f"Launching {job['name']} failed with HTTP {status} {detail}", flush=True)
        return
    job.pop("state", None)
    print(f"launched {job['name']}: {job_label(job['inputs'])}", flush=True)


# Launch a job again with OVERWRITE=true; True when this is a relaunch: the PUT succeeded and the attempt it
# replaces existed. A name that EDITO refused (quota or another error) never existed, so it is launched again under
# the same name and counts for nothing.
def relaunch_job(edito, job: dict) -> bool:
    existed = job.get("state") not in NOT_PUT
    if existed:
        original = job["name"]
        job["name"] = next_retry_name(job)
        job["dead_names"] = [*job.get("dead_names", []), original]
    # The first attempt may have written its failed marker: without OVERWRITE the relaunch would stop at once.
    job["inputs"] = {**job["inputs"], "OVERWRITE": "true"}
    # A PUT that raises may still have created the service: the job then keeps the new name, as an attempt that exists.
    job["state"] = UNKNOWN
    job["launched_at"] = time.time()
    put_job(edito, job)
    return existed and job.get("state") not in (QUOTA_REFUSED, LAUNCH_FAILED)


def _event_line(event: dict) -> str:
    involved = event.get("involvedObject") or {}
    when = event.get("lastTimestamp") or event.get("eventTime") or event.get("firstTimestamp") or ""
    message = " ".join(str(event.get("message", "")).split())
    return "\t".join(
        (str(when), f"{involved.get('kind', '')}/{involved.get('name', '')}", str(event.get("reason", "")), message)
    )


# Append the new Kubernetes events of each job (time, object, reason, message, secrets hidden) to
# ``events.txt`` in the diagnostics folder of its current attempt.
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
            except STORE_ERRORS:  # none yet
                saved = []
            new = [line for line in lines if line not in set(saved)]
            if new:
                client.put_object(Bucket=BUCKET, Key=key, Body=("\n".join([*saved, *new]) + "\n").encode())
        except STORE_ERRORS as error:  # events are diagnostics only
            warn(f"{job['name']}: events not saved ({type(error).__name__})")


# Pause after each wave of launches: the nodes the cluster adds then take their pods a few at a time, which
# avoids the OutOfcpu of pods placed on a node still starting.
def wave_pause(arguments: argparse.Namespace, launched: int) -> None:
    wave, pause = int(arguments.wave_size), float(arguments.wave_pause_seconds)
    if pause and launched and launched % wave == 0:
        print(f"{launched} jobs launched: pausing {pause:.0f} s", flush=True)
        time.sleep(pause)
