# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Put jobs on EDITO, check that they start, relaunch them, and save their events."""

import argparse
import json
import math
import re
import time
import urllib.parse

from edito_job import (
    heartbeat_prefix,
)
from edito_client import (
    Edito,
    job_state,
    own_events,
    pass_events,
    warn,
    without_secrets,
)
from planning import (
    BUCKET,
    launch_body,
    next_retry_name,
    starts_label,
)
from run_state import (
    LAUNCH_FAILED,
    NOT_PUT,
    QUOTA_REFUSED,
    UNKNOWN,
    WAITING,
    other_waiting_runs,
)


STATE_LABELS = {
    "queued": "queued (waiting for quota)",
    "pending": "not started yet, no quota event seen (check with report)",
    QUOTA_REFUSED: "not launched (quota), run resume",
    WAITING: "waiting for room in the project quota, the watch launches it",
    UNKNOWN: "status unknown, check with report",
}


def jobs_to_launch(capacity: int, free: int, waiting: int, own_live: int, other_runs: int) -> int:
    """How many of its ``waiting`` jobs a run launches now: at most the ``free`` room, and at most its share of the
    whole quota (``capacity`` jobs split evenly between it and the ``other_runs`` that wait for room) minus its
    ``own_live`` jobs. A run with nothing live gets one job whenever one fits, so that no run starves."""
    share = math.ceil(capacity / (1 + other_runs))
    allowed = max(share - own_live, 1 if own_live == 0 else 0)
    return max(0, min(free, waiting, allowed))


def room_now(edito, client, base: str, wanted: int, own_live: int) -> int:
    """How many of ``wanted`` launches fit now (``jobs_to_launch``); 0 when the quota cannot be read."""
    try:
        capacity, free = edito.room()
    except RuntimeError as error:
        warn(f"{error}: nothing launched in this pass")
        return 0
    others = other_waiting_runs(client, base)
    count = jobs_to_launch(capacity, free, wanted, own_live, others)
    print(
        f"project quota: room for {free} of {capacity} jobs, {own_live} of this run live, {others} other run(s)"
        f" waiting: launching {count} of {wanted}"
    )
    return count


def is_quota_refusal(status: int, payload) -> bool:
    """Whether Onyxia refused a launch for the project quota (not tested live: the wording is Kubernetes')."""
    return status != 200 and "quota" in str(payload).lower()


def put_job(edito: Edito, job: dict) -> None:
    """Launch one job with its own repository and branch. A refusal is recorded on the job, never raised: a quota
    refusal waits for resume, any other is listed as a launch failure. A connection error is not retried, since the
    service may exist: the job stays unknown and the start check reads its status, so the other jobs still launch."""
    try:
        status, payload = edito.call(
            "PUT", "/my-lab/app", launch_body(job["name"], job["inputs"], job["repository"], job["branch"])
        )
    except OSError as error:
        job["state"] = UNKNOWN
        warn(f"{job['name']}: the launch call failed ({error}); the service may exist, its status is checked next")
        return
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
    print(f"launched {job['name']}: {job['inputs']['MODE']} {starts_label(job['inputs'])}", flush=True)


def start_with_retries(
    edito: Edito, jobs: list[dict], arguments: argparse.Namespace, on_change=None, client=None
) -> list[str]:
    """A pod can die before its process starts, mostly when its repository clone fails because DNS cannot resolve
    github.com on a node that the cluster just added: launch such a job again under a new name.

    Such deaths come in bursts, so wait before each relaunch. All the checks and waits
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
            edito, [job["name"] for job in to_check], min(float(arguments.verify_minutes), remaining)
        )
        for job in to_check:
            job["state"] = states[job["name"]]
            if job["state"] == "failed":
                job["state"] = _confirmed_failure(edito, job["name"])
        died = [job for job in to_check if job["state"] == "failed"]
        if died and client is not None:
            save_events(client, pass_events(edito), died)
        if not died or attempt > int(arguments.max_relaunches):
            break
        if (deadline - time.monotonic()) / 60 < wait_minutes + 1:
            print(
                f"Not relaunching {len(died)} dead job(s): the {arguments.max_start_minutes} min start budget is spent"
            )
            break
        print(
            f"{len(died)} job(s) died before their process started (usually the repository clone failed at start:"
            " DNS could not resolve github.com on a node that just joined; the events are in events.txt):"
            f" waiting {wait_minutes:g} min before relaunch {attempt} of {arguments.max_relaunches}",
            flush=True,
        )
        time.sleep(60 * wait_minutes)
        for index, job in enumerate(list(died)):
            original = job["name"]
            # Never two copies of a shard: the dead service goes first; a job whose deletion fails is not relaunched.
            status, _ = edito.call("DELETE", "/my-lab/app?path=" + urllib.parse.quote(original))
            if status >= 300 and status != 404:
                job["state"] = UNKNOWN
                died.remove(job)
                warn(f"{original}: deleting the dead service failed (HTTP {status}), so it is not relaunched")
                continue
            print(f"{original} died before its process started: launching it again")
            wave_pause(arguments, index)
            relaunch_job(edito, job)
        if on_change:
            on_change()
        to_check = [job for job in died if job.get("state") not in NOT_PUT]
    for job in jobs:
        if job.get("state") == UNKNOWN:
            warn(f"{job['name']}: EDITO did not return its status during the start check: check it with action report")
    # A pending job is most likely queued for the quota without an event seen yet: Kubernetes starts it later.
    for job in jobs:
        if job.get("state") == "pending":
            warn(
                f"{job['name']}: not started after the {arguments.verify_minutes} min check and no quota event seen;"
                " it stays queued in Kubernetes, check it later with action report"
            )
    return [
        f"{job['name']}: {job.get('state', 'not checked')}"
        for job in jobs
        if job.get("state") not in ("started", "queued", "pending", UNKNOWN, QUOTA_REFUSED, WAITING)
    ]


def _confirmed_failure(edito: Edito, name: str) -> str:
    """Check a job the events call failed against its service before relaunching it: a shard must never run twice."""
    try:
        state = edito.service_state(name)
    except RuntimeError:
        return UNKNOWN
    # A Job past its backoff limit may have no pod left: only a live pod or an unreadable status stops the relaunch.
    return "started" if state in ("running", "succeeded") else "failed"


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
    while any(state in ("pending", UNKNOWN) for state in states.values()) and time.monotonic() < deadline:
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
        states = {name: job_state(events, name) if state == "pending" else state for name, state in states.items()}
    for name, state in states.items():
        print(f"{name}: {STATE_LABELS.get(state, state)}")
    return states


def _event_key(event: dict) -> str:
    uid = (event.get("metadata") or {}).get("uid")
    return uid or json.dumps(event, sort_keys=True)


def relaunch_job(edito, job: dict) -> bool:
    """Launch a job again with OVERWRITE=true; True when this is a relaunch: the PUT succeeded and the attempt it
    replaces existed. A name that EDITO refused (quota or another error) never existed, so it is launched again under
    the same name and counts for nothing."""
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


def save_events(client, events, jobs: list[dict]) -> None:
    """Append the new Kubernetes events of each job (time, object, reason, message, secrets hidden) to
    ``events.txt`` in the diagnostics folder of its current attempt."""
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
            except Exception:  # noqa: BLE001 (none yet)
                saved = []
            new = [line for line in lines if line not in set(saved)]
            if new:
                client.put_object(Bucket=BUCKET, Key=key, Body=("\n".join([*saved, *new]) + "\n").encode())
        except Exception as error:  # noqa: BLE001 (events are diagnostics only)
            warn(f"{job['name']}: events not saved ({type(error).__name__})")


def wave_pause(arguments: argparse.Namespace, launched: int) -> None:
    """Pause after each wave of launches: the nodes the cluster adds then take their pods a few at a time, which
    avoids the OutOfcpu of pods placed on a node still starting."""
    wave, pause = int(getattr(arguments, "wave_size", 10)), float(getattr(arguments, "wave_pause_seconds", 0))
    if pause and launched and launched % wave == 0:
        print(f"{launched} jobs launched: pausing {pause:.0f} s", flush=True)
        time.sleep(pause)
