# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The watch of a run and the resume action: one pass relaunches dead jobs, launches merges and waiting jobs,
and deletes the services of finished jobs, under a lease of the output prefix."""

import argparse
import calendar
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from edito_job import (
    EVALUATE_TIMEOUT_ADVICE,
    HEARTBEAT_MARKER,
    MERGE_CLAIM,
    MERGE_FAILED,
    SETUP_FAILURE,
    STALE_HEARTBEAT_MINUTES,
    TIMEOUT_FAILURE,
    heartbeat_histories,
    heartbeat_prefix,
    key_exists,
    read_lines,
    s3_client,
)
from edito_client import (
    SERVICE_GONE_STATUSES,
    LIVE_STATES,
    Edito,
    delete_service,
    is_harmless_event,
    job_state,
    mask,
    own_events,
    pass_events,
    pods_created,
    read_service_state,
    start_pass,
    warn,
    without_secrets,
)
from planning import (
    BUCKET,
    dev_prefix,
    merge_job_inputs,
    service_name,
)
from run_state import (
    STORE_ERRORS,
    TRANSIENT_ERRORS,
    MAX_RELAUNCHES,
    MAX_START_DEATHS,
    NOT_PUT,
    UNKNOWN,
    WAITING,
    attempt_launched_at,
    budget_spent,
    counts_against_budget,
    current_attempt_state,
    dead_without_pod,
    failed_marker_key,
    failed_marker_of_attempt,
    has_failed_shard,
    job_trace,
    list_keys,
    marker_text,
    merge_to_resume,
    merged_key,
    post_waiting,
    read_manifests,
    run_state,
    setup_stop,
    shard_failed,
    unfinished_jobs,
)
from job_launch import (
    put_job,
    relaunch_job,
    room_now,
    save_events,
    wave_pause,
)
from publish import DEPLOY_TIMEOUT_SECONDS, publish
from report import (
    failed_in_step,
    failure_details,
    failure_sections,
    report_failures,
    watch_summary,
    write_text_summary,
)


DEFAULT_DEADLINE_HOURS = 48.0
_LEASE_SETTLE_SECONDS = 2.0
_WATCH_INTERVAL_MINUTES = 10.0
_START_RECHECK_MINUTES = 3.0
_WATCH_LEASE_FILE_NAME = "_WATCH_LEASE"
_WATCH_ENDED_FILE_NAME = "_WATCH_ENDED"
_PASS_MINUTES = 15.0
_SERVICE_DELETE_GRACE_MINUTES = 3.0
_START_DEATH_FIRST_DELAY_MINUTES = 4.0
_START_DEATH_MAX_DELAY_MINUTES = 60.0
DONE = "done"


@dataclass(frozen=True)
class _WatchPass:
    client: Any
    edito: Edito
    base: str
    listing: dict[str, float]
    events: Callable[[], list[dict] | None]
    relaunch_limit: int | None
    pass_reads: dict | None


@dataclass(frozen=True)
class _WatchEnd:
    client: Any
    edito: Edito | None
    base: str
    owner: str
    part: int


@dataclass(frozen=True)
class _Relaunch:
    key: str
    manifest: dict
    job: dict
    observed: str
    attempt_marker: str | None
    message: str
    counted: bool
    failed_key: str | None
    start_deaths: int


@dataclass(frozen=True)
class _MergeLaunch:
    key: str
    manifest: dict
    reason: str


@dataclass(frozen=True)
class _WaitingLaunch:
    key: str
    manifest: dict
    job: dict
    held: bool


def _went_stale(client, job: dict) -> bool:
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    try:
        histories = heartbeat_histories(client, BUCKET, f"{folder}/diagnostics/{job['name']}/")
        lines = read_lines(client, BUCKET, histories[-1])
        last_beat_time = calendar.timegm(time.strptime(lines[-1].split("\t")[0], "%Y-%m-%dT%H:%M:%SZ"))
    except (*STORE_ERRORS, ValueError, IndexError):
        return False
    return time.time() - last_beat_time > STALE_HEARTBEAT_MINUTES * 60


def _delete_old(edito, client, job: dict, state: str) -> bool:
    if job.get("state") in NOT_PUT:
        return True
    name = job["name"]
    try:
        status = delete_service(edito, name)
    except TRANSIENT_ERRORS as error:
        status = type(error).__name__
    if status in SERVICE_GONE_STATUSES:
        return True
    if state in ("failed", "succeeded", "missing"):
        warn(f"{name}: old service not deleted ({status}); its pod ended, relaunched under the next name")
        return True
    if state == "unread" and _went_stale(client, job):
        warn(f"{name}: unreadable service not deleted ({status}); its heartbeat went stale, relaunched")
        return True
    edito.printed_lines.print_when_changed(
        name, "not deleted", f"{name}: old service not deleted ({status}); not relaunched in this pass"
    )
    return False


def _claim_holder(client, key: str) -> str:
    try:
        return client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode(errors="replace").strip().strip("/")
    except STORE_ERRORS:
        return ""


def _service_to_delete(client, listing: dict[str, float], manifest_key: str, manifest: dict, job: dict) -> str:
    if job.get("state") in NOT_PUT or job.get("service_deleted") == job["name"]:
        return ""
    now = time.time()
    failed_key = failed_marker_key(job)
    failed_at = listing.get(failed_key) if failed_key else None
    if failed_at is not None and failed_at >= attempt_launched_at(job, manifest) and shard_failed(listing, job, client):
        return "its attempt wrote a failed marker"
    done_at = listing.get(job["success_key"])
    if done_at is None or now - done_at < 60 * _SERVICE_DELETE_GRACE_MINUTES:
        return ""
    if job["inputs"].get("MODE") != "shard":
        return DONE
    challenger = manifest_key.rsplit("/", 1)[0]
    if merged_key(manifest_key, manifest) in listing or f"{challenger}/{MERGE_FAILED}" in listing:
        return DONE
    claim = f"{challenger}/{MERGE_CLAIM}"
    if claim in listing:
        holder = _claim_holder(client, claim)
        return DONE if holder and holder != job["inputs"]["OUTPUT_PREFIX"].strip("/") else ""
    return DONE if now - done_at >= 60 * STALE_HEARTBEAT_MINUTES else ""


def _delete_finished_services(watch_pass: _WatchPass, manifests: list, save) -> None:
    client, edito = watch_pass.client, watch_pass.edito
    ready = [
        (key, manifest, job, delete_reason)
        for key, manifest, _launched_at in manifests
        for job in manifest["jobs"]
        for delete_reason in [_service_to_delete(client, watch_pass.listing, key, manifest, job)]
        if delete_reason
    ]
    save_events(client, watch_pass.events, [job for _key, _manifest, job, _delete_reason in ready])
    for key, manifest, job, delete_reason in ready:
        name = job["name"]
        try:
            status = delete_service(edito, name)
        except TRANSIENT_ERRORS as error:
            status = type(error).__name__
        if status in SERVICE_GONE_STATUSES:
            job["service_deleted"] = name
            save(key, manifest)
            print(f"{name}: {delete_reason}, service deleted after its events were saved")
        else:
            edito.printed_lines.print_when_changed(
                name,
                "not deleted",
                f"{name}: {delete_reason}, service not deleted ({status}); the next pass tries again",
            )


def resume(arguments: argparse.Namespace) -> None:
    base = dev_prefix(arguments.output_prefix)
    client = s3_client()
    edito = Edito()
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        mask(os.environ.get(name, ""))
    owner = _watcher_id()
    if not _take_lease(client, base, owner, 60 * _PASS_MINUTES):
        sys.exit(f"Another watch or resume acts on {base}/ (lease {_WATCH_LEASE_FILE_NAME}): not resumed")
    try:
        _resume_pass(arguments, client, edito, base, pass_reads=start_pass(edito))
    finally:
        _release_lease(client, base, owner)


def _resume_pass(
    arguments: argparse.Namespace,
    client,
    edito,
    base: str,
    relaunch_limit: int | None = None,
    pass_reads: dict | None = None,
) -> int:
    listing = list_keys(client, base)
    relaunched: list[dict] = []
    touched: dict[str, dict] = {}

    def save(manifest_key: str, manifest: dict) -> None:
        touched[manifest_key] = manifest
        client.put_object(Bucket=BUCKET, Key=manifest_key, Body=json.dumps(manifest, indent=2).encode())

    def save_manifests() -> None:
        for manifest_key, manifest in touched.items():
            client.put_object(Bucket=BUCKET, Key=manifest_key, Body=json.dumps(manifest, indent=2).encode())

    watch_pass = _WatchPass(client, edito, base, listing, pass_events(edito), relaunch_limit, pass_reads)
    try:
        manifests = read_manifests(client, listing)
        if relaunch_limit is not None:
            report_failures(client, listing)
        _delete_finished_services(watch_pass, manifests, save)
        launches, waiting, live = _decide_launches(watch_pass, manifests)
        held = [_held_start_death(watch_pass, launch, save) for launch in launches]
        launches = [launch for launch, is_held in zip(launches, held) if not is_held]
        room, near_full = room_now(edito, client, base, len(launches), len(live))
        if near_full:
            _delete_jobs_not_computing(watch_pass, live, save)
        relaunched += _carry_out_launches(arguments, watch_pass, launches, room, save)
        post_waiting(client, base, sum(1 for launch in waiting if launch.job.get("state") == WAITING))
    finally:
        save_manifests()
    if relaunched or relaunch_limit is None:
        print(f"{len(relaunched)} job(s) launched under {base}/")
    return len(relaunched) + sum(held)


def _decide_launches(
    watch_pass: _WatchPass, manifests: list
) -> tuple[list[_Relaunch | _MergeLaunch | _WaitingLaunch], list[_WaitingLaunch], list[tuple[str, dict, dict]]]:
    dead, merges, waiting, watched, live = [], [], [], [], []
    for key, manifest, _launched_at in manifests:
        queued = False
        doomed = has_failed_shard(watch_pass.client, watch_pass.listing, manifest)
        for job in unfinished_jobs(watch_pass.listing, manifest):
            if job.get("state") == WAITING:
                if doomed and watch_pass.relaunch_limit is not None:
                    text = f"{job['name']}: not launched, a shard of its challenger failed for good"
                    watch_pass.edito.printed_lines.print_when_changed(job["name"], "verdict", text, print)
                else:
                    waiting.append(_WaitingLaunch(key, manifest, job, doomed))
                continue
            watched.append(job)
            relaunch = _decide_dead_job(watch_pass, key, manifest, job)
            if relaunch is None:
                live.append((key, manifest, job))
            elif relaunch:
                dead.append(relaunch)
                queued = True
        merge = None if queued else _decide_merge(watch_pass, key, manifest)
        if merge:
            merges.append(merge)
    save_events(watch_pass.client, watch_pass.events, watched)
    return [*dead, *merges, *waiting], waiting, live


def _held_start_death(watch_pass: _WatchPass, launch, save) -> bool:
    if not isinstance(launch, _Relaunch) or launch.counted or watch_pass.relaunch_limit is None:
        return False
    job = launch.job
    if job.get("state") in NOT_PUT:
        return False
    if job.get("service_deleted") != job["name"]:
        if not _delete_old(watch_pass.edito, watch_pass.client, job, launch.observed):
            return True
        job["service_deleted"] = job["name"]
        gave_up_at = _gave_up_at(watch_pass.events() or [], job["name"])
        if gave_up_at is not None:
            job["died_at"] = gave_up_at
        save(launch.key, launch.manifest)
    delay = min(_START_DEATH_MAX_DELAY_MINUTES, _START_DEATH_FIRST_DELAY_MINUTES * 2**launch.start_deaths)
    retry_at = max(job.get("died_at", 0.0), attempt_launched_at(job, launch.manifest)) + 60 * delay
    if time.time() >= retry_at:
        return False
    at = time.strftime("%H:%M", time.gmtime(retry_at))
    text = f"{job['name']}: died before computing, service deleted, relaunched from {at} UTC"
    watch_pass.edito.printed_lines.print_when_changed(job["name"], "held", text, print)
    return True


def _gave_up_at(events: list[dict], name: str) -> float | None:
    for event in own_events(events, name):
        if event.get("reason") == "BackoffLimitExceeded":
            try:
                return calendar.timegm(time.strptime(str(event.get("lastTimestamp")), "%Y-%m-%dT%H:%M:%SZ"))
            except ValueError:
                return None
    return None


def _delete_jobs_not_computing(watch_pass: _WatchPass, live: list[tuple[str, dict, dict]], save) -> None:
    for key, manifest, job in live:
        if job.get("state") in NOT_PUT or counts_against_budget(watch_pass.client, job, manifest):
            continue
        if current_attempt_state(watch_pass.edito, job, watch_pass.pass_reads) == "running":
            continue
        try:
            status = delete_service(watch_pass.edito, job["name"])
        except TRANSIENT_ERRORS as error:
            status = type(error).__name__
        if status in SERVICE_GONE_STATUSES:
            job["service_deleted"] = job["name"]
            save(key, manifest)
            print(f"{job['name']}: deleted to free pods, relaunched later")


def _carry_out(watch_pass: _WatchPass, launch: _Relaunch | _MergeLaunch | _WaitingLaunch, save) -> dict | None:
    if isinstance(launch, _Relaunch):
        return _relaunch(watch_pass, launch, save)
    if isinstance(launch, _MergeLaunch):
        return _launch_merge(watch_pass, launch, save)
    return _launch_waiting(watch_pass.edito, launch, save)


def _carry_out_launches(
    arguments: argparse.Namespace,
    watch_pass: _WatchPass,
    launches: list[_Relaunch | _MergeLaunch | _WaitingLaunch],
    room: int,
    save,
) -> list[dict]:
    relaunched, launched = [], 0
    for launch in launches:
        if launched >= room:
            break
        wave_pause(arguments, len(relaunched))
        job = _carry_out(watch_pass, launch, save)
        if job is not None:
            launched += 1
            if job.get("state") not in NOT_PUT:
                relaunched.append(job)
    if launched < len(launches):
        left = f"{len(launches) - launched} launch(es) left for a later pass: no room in the project quota"
        watch_pass.edito.printed_lines.print_when_changed("launches", "left", left, print)
    else:
        watch_pass.edito.printed_lines.forget("launches", "left")
    return relaunched


def _live_job_line(watch_pass: _WatchPass, manifest: dict, job: dict, state: str) -> str:
    heartbeat = f"{heartbeat_prefix(job['inputs'].get('MODE', ''), job['inputs']['OUTPUT_PREFIX'])}/{HEARTBEAT_MARKER}"
    heartbeat_time = watch_pass.listing.get(heartbeat)
    if heartbeat_time is not None and heartbeat_time >= attempt_launched_at(job, manifest):
        if time.time() - heartbeat_time < 60 * STALE_HEARTBEAT_MINUTES:
            return "computing"
        return f"started computing, no heartbeat for over {STALE_HEARTBEAT_MINUTES} minutes"
    if state == "running":
        return "pod running, computation not started yet"
    read = watch_pass.events()
    if read is not None and job_state(read, job["name"]) == "queued":
        return "waiting for room in the project quota"
    created = pods_created(read or [], job["name"])
    if created >= 2:
        return f"{created} pods created, none computing yet"
    if state == "unread":
        return "service unreadable, no heartbeat yet, counted as live"
    return "not started yet (no pod listed, no heartbeat)"


def _decide_dead_job(watch_pass: _WatchPass, key: str, manifest: dict, job: dict) -> _Relaunch | bool | None:
    client, printed_lines = watch_pass.client, watch_pass.edito.printed_lines
    observed = current_attempt_state(watch_pass.edito, job, watch_pass.pass_reads)
    state = _attempt_state(watch_pass, manifest, job, observed)
    if state in LIVE_STATES:
        line = _live_job_line(watch_pass, manifest, job, state)
        printed_lines.print_when_changed(job["name"], "live", f"{job['name']}: {line}, left alone", print)
        return None
    printed_lines.forget(job["name"], "live")
    if key_exists(client, BUCKET, job["success_key"]):
        print(f"{job['name']}: finished since the listing, left alone")
        return False
    trace = job_trace(client, job)
    if trace:
        printed_lines.print_when_changed(job["name"], "trace", f"{job['name']}: {trace}", print)
    attempt_marker = failed_marker_of_attempt(watch_pass.listing, job)
    message = marker_text(client, attempt_marker) if attempt_marker else ""
    verdict = _failure_verdict(watch_pass, job, message)
    if verdict:
        printed_lines.print_when_changed(job["name"], "verdict", verdict)
        return False
    counted = watch_pass.relaunch_limit is not None and counts_against_budget(client, job, manifest)
    verdict = _given_up_verdict(watch_pass, manifest, job, counted, trace)
    if verdict:
        printed_lines.print_when_changed(job["name"], "verdict", verdict)
        return False
    return _Relaunch(
        key,
        manifest,
        job,
        observed,
        attempt_marker,
        message,
        counted,
        failed_marker_key(job),
        job.get("start_deaths", 0),
    )


def _attempt_state(watch_pass: _WatchPass, manifest: dict, job: dict, observed: str) -> str:
    if observed in ("pending", "unread"):
        reason = dead_without_pod(
            watch_pass.edito, watch_pass.client, job, watch_pass.events, observed, manifest, watch_pass.pass_reads
        )
        if reason:
            print(f"{job['name']}: {reason}, counted as dead")
            return "gone"
    return observed


def _failure_verdict(watch_pass: _WatchPass, job: dict, message: str) -> str:
    if message.startswith(TIMEOUT_FAILURE):
        advice = EVALUATE_TIMEOUT_ADVICE if job["inputs"].get("MODE") == "evaluate" else "rerun with more shards"
        return f"{job['name']}: timeout: {advice} (stopped at MAX_RUNTIME_HOURS), not relaunched"
    if watch_pass.relaunch_limit is not None and shard_failed(watch_pass.listing, job, watch_pass.client):
        stop = setup_stop(message, job.get("setup_failures", [])) if message.startswith(SETUP_FAILURE) else ""
        verdict = stop or "failed inside the evaluation (failed marker)"
        return f"{job['name']}: {verdict}, not relaunched"
    return ""


def _given_up_verdict(watch_pass: _WatchPass, manifest: dict, job: dict, counted: bool, trace: str) -> str:
    spent = budget_spent(watch_pass.client, job, manifest, watch_pass.relaunch_limit) if counted else ""
    if spent:
        return f"{job['name']}: ended without success, given up {spent}" + (f"; {trace}" if trace else "")
    start_deaths = job.get("start_deaths", 0)
    if watch_pass.relaunch_limit is not None and not counted and start_deaths >= MAX_START_DEATHS:
        return (
            f"{job['name']}: the job never started ({start_deaths + 1} attempts in a row died before computing),"
            f" given up: {_last_events(watch_pass.events, job)}"
        )
    return ""


def _relaunch(watch_pass: _WatchPass, relaunch: _Relaunch, save) -> dict | None:
    client, edito, listing, job = watch_pass.client, watch_pass.edito, watch_pass.listing, relaunch.job
    if job.get("service_deleted") != job["name"] and not _delete_old(edito, client, job, relaunch.observed):
        return None
    if relaunch.message.startswith(SETUP_FAILURE):
        job["setup_failures"] = [*job.get("setup_failures", []), relaunch.message]
    if watch_pass.relaunch_limit is None:
        reason = _resume_reason(client, listing, relaunch.attempt_marker, relaunch.observed)
        print(f"{job['name']}: relaunched by resume; {reason}")
    if job["inputs"].get("MODE") in ("merge", "evaluate") and relaunch.failed_key in listing:
        client.delete_object(Bucket=BUCKET, Key=relaunch.failed_key)
    try:
        if relaunch_job(edito, job):
            job["relaunches"] = job.get("relaunches", 0) + (1 if relaunch.counted else 0)
            job["start_deaths"] = 0 if relaunch.counted else relaunch.start_deaths + 1
    finally:
        save(relaunch.key, relaunch.manifest)
    return job


def _resume_reason(client, listing: dict[str, float], marker: str, observed: str) -> str:
    if not marker:
        return f"its last attempt ended without success (service {observed}, no failed marker)"
    folder = marker.rsplit("/", 1)[0] + "/"
    details = failure_details(client, {key: time for key, time in listing.items() if key.startswith(folder)})
    detail = next((detail for detail in details if detail["key"] == marker), None)
    return f"its last attempt {failed_in_step(detail)}" if detail else "its last attempt wrote a failed marker"


def _last_events(events, job: dict, count: int = 3) -> str:
    read = events()
    if not read:
        return "no events read"
    lines = [
        f"{event.get('reason', '')} {' '.join(str(event.get('message', '')).split())}".strip()
        for event in own_events(read, job["name"])
        if not is_harmless_event(event)
    ]
    return "; ".join(without_secrets(lines[-count:])) or "no events of this attempt (see events.txt in diagnostics/)"


def _decide_merge(watch_pass: _WatchPass, key: str, manifest: dict) -> _MergeLaunch | None:
    client, printed_lines = watch_pass.client, watch_pass.edito.printed_lines
    merge_resume_reason = merge_to_resume(watch_pass.listing, client, manifest, key)
    challenger = key.rsplit("/", 1)[0]
    if merge_resume_reason == "timeout":
        printed_lines.print_when_changed(
            challenger,
            "merge",
            f"{challenger}: timeout: rerun with more shards (the merge stopped at MAX_RUNTIME_HOURS)",
        )
        return None
    if merge_resume_reason == "failed" and watch_pass.relaunch_limit is not None:
        message = marker_text(client, f"{challenger}/{MERGE_FAILED}")
        stop = setup_stop(message, manifest.get("merge_setup_failures", []))
        detail = stop if message.startswith(SETUP_FAILURE) else "the merge failed (failed marker)"
        printed_lines.print_when_changed(challenger, "merge", f"{challenger}: {detail}, not relaunched by the watch")
        return None
    if not merge_resume_reason:
        return None
    if key_exists(client, BUCKET, merged_key(key, manifest)):
        print(f"{challenger}: merged since the listing, left alone")
        return None
    return _MergeLaunch(key, manifest, merge_resume_reason)


def _launch_merge(watch_pass: _WatchPass, merge: _MergeLaunch, save) -> dict:
    client, key, manifest = watch_pass.client, merge.key, merge.manifest
    challenger = key.rsplit("/", 1)[0]
    if merge.reason == "setup":
        message = marker_text(client, f"{challenger}/{MERGE_FAILED}")
        manifest["merge_setup_failures"] = [*manifest.get("merge_setup_failures", []), message]
    if merge.reason in ("failed", "setup", "out of shard time"):
        client.delete_object(Bucket=BUCKET, Key=f"{challenger}/{MERGE_FAILED}")
    shard = next(job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard")
    name_parts = [*shard["name_parts"][:3], "merge"]
    merge_job = {
        **{field: shard[field] for field in ("repository", "branch") if field in shard},
        "name": service_name(*name_parts),
        "name_parts": name_parts,
        "dead_names": [],
        "inputs": merge_job_inputs(shard["inputs"]),
        "success_key": merged_key(key, manifest),
        "launched_at": time.time(),
    }
    print(f"{challenger}: merge {merge.reason}, launching {merge_job['name']}")
    manifest["jobs"].append(merge_job)
    try:
        put_job(watch_pass.edito, merge_job)
    finally:
        save(key, manifest)
    return merge_job


def _launch_waiting(edito, waiting: _WaitingLaunch, save) -> dict:
    job = waiting.job
    if waiting.held:
        print(f"{job['name']}: launched by resume; it was never launched, as a shard of its challenger had failed")
    else:
        print(f"{job['name']}: room in the project quota, launching it")
    job["state"] = UNKNOWN
    job["launched_at"] = time.time()
    try:
        put_job(edito, job)
    finally:
        save(waiting.key, waiting.manifest)
    return job


def _run_deadline(client, base: str, deadline_hours: str | float = "") -> float | None:
    manifests = read_manifests(client, list_keys(client, base))
    if not manifests:
        return None
    newest = max(
        attempt_launched_at(job, manifest, launched_at)
        for _key, manifest, launched_at in manifests
        for job in manifest["jobs"]
    )
    hours = float(deadline_hours) if deadline_hours else DEFAULT_DEADLINE_HOURS
    return newest + 3600 * (hours + 1)


def _watcher_id() -> str:
    run = os.environ.get("GITHUB_RUN_ID")
    return f"github-{run}" if run else f"local-{os.getpid()}-{time.time():.0f}"


def _error_code(error: Exception) -> str:
    return str(((getattr(error, "response", None) or {}).get("Error") or {}).get("Code", ""))


def _precondition_failed(error: Exception) -> bool:
    return _error_code(error) in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409", "NoSuchKey", "404")


def _condition_not_supported(error: Exception) -> bool:
    return _error_code(error) in ("NotImplemented", "501")


def _take_lease(client, base: str, owner: str, seconds: float) -> bool:
    key = f"{base}/{_WATCH_LEASE_FILE_NAME}"
    body = json.dumps({"owner": owner, "expires": time.time() + seconds}).encode()
    lease, version = _read_lease_version(client, key)
    if lease and lease.get("owner") != owner and float(lease.get("expires", 0)) > time.time():
        return False
    condition = {"IfMatch": version} if version else {"IfNoneMatch": "*"}
    try:
        client.put_object(Bucket=BUCKET, Key=key, Body=body, **condition)
        return True
    except STORE_ERRORS as error:
        if _precondition_failed(error):
            return False
        if not _condition_not_supported(error):
            raise
    client.put_object(Bucket=BUCKET, Key=key, Body=body)
    if _LEASE_SETTLE_SECONDS:
        time.sleep(_LEASE_SETTLE_SECONDS)
    current = _read_lease(client, key)
    return bool(current) and current.get("owner") == owner


def _read_lease_version(client, key: str) -> tuple[dict | None, str | None]:
    try:
        response = client.get_object(Bucket=BUCKET, Key=key)
    except STORE_ERRORS:
        return None, None
    try:
        return json.loads(response["Body"].read()), response.get("ETag")
    except ValueError:
        return None, response.get("ETag")


def _read_lease(client, key: str) -> dict | None:
    try:
        return json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except (*STORE_ERRORS, ValueError):
        return None


def _release_lease(client, base: str, owner: str) -> None:
    key = f"{base}/{_WATCH_LEASE_FILE_NAME}"
    try:
        if json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read()).get("owner") == owner:
            client.delete_object(Bucket=BUCKET, Key=key)
    except (*STORE_ERRORS, ValueError) as error:
        code = ((getattr(error, "response", None) or {}).get("Error") or {}).get("Code", "")
        if code in ("NoSuchKey", "404"):
            return
        print(f"lease not released: {error}")


def _mark_ended(client, base: str, owner: str, part: int, ending: str) -> None:
    body = {"owner": owner, "part": part, "ending": ending, "at": time.time()}
    try:
        client.put_object(Bucket=BUCKET, Key=f"{base}/{_WATCH_ENDED_FILE_NAME}", Body=json.dumps(body).encode())
    except STORE_ERRORS as error:
        warn(f"end of the watch not recorded: {type(error).__name__}")


_PART_ENDINGS = {
    "merged": "every challenger merged",
    "ended": "the run ended, but not every challenger merged",
    "deadline": "the run is past its deadline",
    "empty": "no run under this output prefix",
}


def _stop_if_an_earlier_part_ended(base: str, owner: str, part: int) -> None:
    if part <= 1:
        return
    try:
        ended = _read_lease(s3_client(), f"{base}/{_WATCH_ENDED_FILE_NAME}") or {}
    except (*STORE_ERRORS, ValueError, KeyError):
        return
    if ended.get("owner") == owner and int(ended.get("part", part)) < part:
        ending_wording = _PART_ENDINGS.get(ended.get("ending"), "it ended")
        text = f"Part {ended['part']} of this watch ended the run: {ending_wording}. Its summary has the table."
        write_text_summary(f"## Evaluate on EDITO: watch\n\n{text}\n")
        sys.exit(0)


def _sweep_targets(edito, existing: set, manifest: dict, finished: bool) -> list[dict]:
    return [
        {**job, "name": name}
        for job in manifest["jobs"]
        for name in dict.fromkeys([*job.get("dead_names", []), job["name"]])
        if name in existing
        and not (name == job["name"] and job.get("service_deleted") == name)
        and (finished or name != job["name"] or read_service_state(edito, name) not in LIVE_STATES)
    ]


def _swept_reason(listing: dict[str, float], target: dict) -> str:
    current = target["name"] not in target.get("dead_names", [])
    return DONE if current and target["success_key"] in listing else "ended with the run"


def _final_sweep(client, edito, base: str, rows: list[tuple[str, str, str]]) -> list[str]:
    existing = {service.get("id") for service in edito.services()}
    finished = {challenger for challenger, state, _path in rows if not state.startswith("running")}
    listing = list_keys(client, base)
    events = pass_events(edito)
    left = []
    for key, manifest, _launched_at in read_manifests(client, listing):
        targets = _sweep_targets(edito, existing, manifest, key.rsplit("/", 1)[0] in finished)
        if targets:
            save_events(client, events, targets)
        for target in targets:
            try:
                status = delete_service(edito, target["name"])
            except TRANSIENT_ERRORS as error:
                status = type(error).__name__
            if status in SERVICE_GONE_STATUSES:
                print(
                    f"{target['name']}: {_swept_reason(listing, target)}, service deleted after its events were saved"
                )
            else:
                left.append(target["name"])
                warn(f"{target['name']}: service not deleted at the end of the watch ({status})")
        deleted = {target["name"] for target in targets if target["name"] not in left}
        for job in manifest["jobs"]:
            if job["name"] in deleted:
                job["service_deleted"] = job["name"]
        if targets:
            client.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(manifest, indent=2).encode())
        left += [
            name
            for job in manifest["jobs"]
            for name in dict.fromkeys([*job.get("dead_names", []), job["name"]])
            if name in existing and name not in deleted and name not in left and job.get("service_deleted") != name
        ]
    return left


def _end_run(watch_end: _WatchEnd, rows, ending: str, pass_seconds: float):
    client, base, owner = watch_end.client, watch_end.base, watch_end.owner
    if ending == "handover":
        _release_lease(client, base, owner)
        return [], None
    try:
        held = _take_lease(client, base, owner, pass_seconds + DEPLOY_TIMEOUT_SECONDS)
    except TRANSIENT_ERRORS as error:
        warn(f"lease of {base}/ not read at the end of the watch: {type(error).__name__}")
        held = False
    if not held:
        warn(f"another watcher holds the lease of {base}/: no final sweep, end record or publish here")
        return [], None
    try:
        return _close_run(watch_end, rows, ending)
    finally:
        _release_lease(client, base, owner)


def _close_run(watch_end: _WatchEnd, rows, ending: str):
    client, base = watch_end.client, watch_end.base
    finished = ending in ("merged", "ended", "deadline")
    left = None
    if finished and watch_end.edito is not None:
        try:
            left = _final_sweep(client, watch_end.edito, base, rows)
        except TRANSIENT_ERRORS as error:
            warn(f"services left at the end not deleted: {type(error).__name__}: {error}")
    post_waiting(client, base, 0)
    _mark_ended(client, base, watch_end.owner, watch_end.part, ending)
    return (publish(client, base) if finished else []), left


def _report_new_failures(client, base: str) -> None:
    try:
        report_failures(client, list_keys(client, base))
    except (*STORE_ERRORS, ValueError) as error:
        warn(f"failures not read: {type(error).__name__}")


def _failures(client, base: str) -> list:
    try:
        return failure_sections(failure_details(client, list_keys(client, base)))
    except (*STORE_ERRORS, ValueError) as error:
        warn(f"failures not read: {type(error).__name__}")
        return []


def _hold_lease(client, edito, base: str, owner: str, seconds: float) -> bool:
    if _take_lease(client, base, owner, seconds):
        edito.printed_lines.forget(base, "lease")
        return True
    edito.printed_lines.print_when_changed(
        base, "lease", f"another watcher holds the lease of {base}/: this pass does nothing"
    )
    return False


def _finish_watch(watch_end: _WatchEnd, rows, ending: str, pass_seconds: float) -> None:
    client, base = watch_end.client, watch_end.base
    scores, left, failures = [], None, []
    if client is not None:
        if ending != "handover":
            _report_new_failures(client, base)
        scores, left = _end_run(watch_end, rows, ending, pass_seconds)
        failures = _failures(client, base)
    watch_summary(base, rows, ending, failures, scores, left)
    if ending not in ("merged", "handover"):
        sys.stdout.flush()
        sys.exit(1)


def watch(arguments: argparse.Namespace) -> None:
    base = dev_prefix(arguments.output_prefix)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        mask(os.environ.get(name, ""))
    interval, budget = 60 * _WATCH_INTERVAL_MINUTES, 60 * float(arguments.for_minutes)
    pass_seconds = 60 * _PASS_MINUTES
    stop = time.monotonic() + budget
    owner = _watcher_id()
    _stop_if_an_earlier_part_ended(base, owner, int(arguments.part))
    client, edito, deadline, rows, state, ending = None, None, None, [], "open", None
    while ending is None:
        recheck_soon = 0
        try:
            client = client or s3_client()
            edito = edito or Edito()
            deadline = deadline or _run_deadline(client, base, arguments.deadline_hours)
            pass_reads = start_pass(edito)
            rows, state = run_state(client, edito, base, MAX_RELAUNCHES, pass_reads)
            if state != "open":
                ending = state
            elif deadline is not None and time.time() > deadline:
                ending = "deadline"
            elif stop - time.monotonic() < pass_seconds:
                pass
            elif _hold_lease(client, edito, base, owner, interval + pass_seconds + DEPLOY_TIMEOUT_SECONDS):
                recheck_soon = _resume_pass(
                    arguments, client, edito, base, relaunch_limit=MAX_RELAUNCHES, pass_reads=pass_reads
                )
                publish(client, base)
        except TRANSIENT_ERRORS as error:
            warn(f"watch pass skipped: {type(error).__name__}: {error}")
            traceback.print_exc()
        wait = 60 * _START_RECHECK_MINUTES if recheck_soon else interval
        if ending is None and stop - time.monotonic() < max(wait, pass_seconds):
            ending = "handover" if int(arguments.part) < int(arguments.parts) else "time"
        if ending is None:
            time.sleep(wait)
    watch_end = _WatchEnd(client, edito, base, owner, int(arguments.part))
    _finish_watch(watch_end, rows, ending, interval + pass_seconds)
