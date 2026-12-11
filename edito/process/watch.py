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
    DELETED,
    LIVE_STATES,
    Edito,
    PassView,
    delete_service,
    forget_said,
    harmless,
    job_state,
    mask,
    own_events,
    pass_events,
    read_service_state,
    say_once,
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


# The run deadline when deadline_hours is not given: first launch plus this, plus 1 h. It is separate from the
# per-job time limit (max_runtime_hours, 12 h when empty), so queues for quota leave room to relaunch. The three
# watch parts of the workflow cover about 16 h. Action watch on the same output prefix goes on until the deadline.
DEFAULT_DEADLINE_HOURS = 48.0
# Wait before re-reading a lease just written, so that of two watchers writing it at once only the last one holds it.
_LEASE_SETTLE_SECONDS = 2.0
# The watch runs a resume pass this often until every challenger has merged or the run is past its runtime.
_WATCH_INTERVAL_MINUTES = 10.0
# After a pass that launched jobs, the next one comes this soon, so that a job dead at its start (a clone that failed,
# for instance) is launched again within minutes.
_START_RECHECK_MINUTES = 3.0
_WATCH_LEASE_FILE_NAME = "_WATCH_LEASE"
_WATCH_ENDED_FILE_NAME = "_WATCH_ENDED"
# The longest a pass may take (its reads, deletes and PUTs): it starts only if this much is left of --for-minutes.
_PASS_MINUTES = 15.0
# A pass deletes the service of a finished job this long after its success object, so that the last upload of its
# diagnostics, which follows the results, is not cut. Kubernetes counts a finished pod in the quota until then.
_SERVICE_DELETE_GRACE_MINUTES = 3.0
# The one word for a job whose success object is written, in the lines of a pass and of the final sweep.
DONE = "done"


# Whether the heartbeat history of the current attempt shows that it started computing and then stopped beating for
# ``STALE_HEARTBEAT_MINUTES``: positive evidence that no pod of it still computes.
def _went_stale(client, job: dict) -> bool:
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    try:
        histories = heartbeat_histories(client, BUCKET, f"{folder}/diagnostics/{job['name']}/")
        lines = read_lines(client, BUCKET, histories[-1])
        when = calendar.timegm(time.strptime(lines[-1].split("\t")[0], "%Y-%m-%dT%H:%M:%SZ"))
    except (*STORE_ERRORS, ValueError, IndexError):  # no history read: no evidence
        return False
    return time.time() - when > STALE_HEARTBEAT_MINUTES * 60


# Delete the service of the current attempt before its job is relaunched under the next name. Whether the relaunch may
# go ahead. A name EDITO refused never existed. When the delete fails, the relaunch goes ahead only for a service whose
# pod ended (failed, succeeded, gone), or one that cannot be read whose heartbeat history shows it started and went
# stale. Otherwise the job waits for a later pass, so two pods never write the same prefix.
def _delete_old(edito, client, job: dict, state: str) -> bool:
    if job.get("state") in NOT_PUT:
        return True
    name = job["name"]
    try:
        status = delete_service(edito, name)
    except TRANSIENT_ERRORS as error:  # reported below
        status = type(error).__name__
    if status in DELETED:
        _forget_delete_failures(job, {name})
        return True
    if state in ("failed", "succeeded", "missing"):
        warn(f"{name}: old service not deleted ({status}); its pod ended, relaunched under the next name")
        _record_delete_failure(job, name, status)
        return True
    if state == "unread" and _went_stale(client, job):
        warn(f"{name}: unreadable service not deleted ({status}); its heartbeat went stale, relaunched")
        _record_delete_failure(job, name, status)
        return True
    say_once(name, "not deleted", f"{name}: old service not deleted ({status}); not relaunched in this pass")
    return False


# Record in the job of the manifest that deleting its service ``name`` failed, for the summary of the watch
# (``delete_failures``, read by nothing else). A later delete of it that works forgets it.
def _record_delete_failure(job: dict, name: str, status) -> None:
    job["delete_failures"] = {**job.get("delete_failures", {}), name: str(status)}


def _forget_delete_failures(job: dict, names: set[str]) -> None:
    failures = {name: status for name, status in job.get("delete_failures", {}).items() if name not in names}
    if failures:
        job["delete_failures"] = failures
    else:
        job.pop("delete_failures", None)


# The services of the run whose last delete failed, with its status, as the manifests record them.
def _delete_failures(client, base: str) -> dict[str, str]:
    try:
        manifests = read_manifests(client, list_keys(client, base))
    except (*STORE_ERRORS, ValueError) as error:  # the summary is written without them
        warn(f"failed deletes not read: {type(error).__name__}")
        return {}
    return {
        name: status
        for _key, manifest, _launched_at in manifests
        for job in manifest["jobs"]
        for name, status in job.get("delete_failures", {}).items()
    }


def _claim_holder(client, key: str) -> str:
    try:
        return client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode(errors="replace").strip().strip("/")
    except STORE_ERRORS:  # unread: the holder is unknown
        return ""


# Why the service of the current attempt of a job can be deleted now, or '' while it may still compute. A job that
# failed for good (``shard_failed``, its marker written by this attempt: it uploads its diagnostics before), or whose
# success object is ``_SERVICE_DELETE_GRACE_MINUTES`` old. A done shard may still merge in its own pod, so it goes only
# once the challenger merged or its merge ended, another shard holds the merge claim, or no claim came
# ``STALE_HEARTBEAT_MINUTES`` after its done marker (it checked its siblings and stopped).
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


# Delete the service of each job that finished or failed for good, after saving its events, and record it in the
# manifest (``service_deleted``): Kubernetes counts its pod in the project quota until its service is deleted.
# ``cleanup`` stays the safety net at the end of the run.
def _delete_finished_services(client, edito, events, listing, manifests, save) -> None:
    ready = [
        (key, manifest, job, why)
        for key, manifest, _launched_at in manifests
        for job in manifest["jobs"]
        for why in [_service_to_delete(client, listing, key, manifest, job)]
        if why
    ]
    save_events(client, events, [job for _key, _manifest, job, _why in ready])
    for key, manifest, job, why in ready:
        name = job["name"]
        try:
            status = delete_service(edito, name)
        except TRANSIENT_ERRORS as error:  # tried again on the next pass
            status = type(error).__name__
        if status in DELETED:
            job["service_deleted"] = name
            _forget_delete_failures(job, {name})
            save(key, manifest)
            print(f"{name}: {why}, service deleted after its events were saved")
        else:
            _record_delete_failure(job, name, status)
            save(key, manifest)
            say_once(name, "not deleted", f"{name}: {why}, service not deleted ({status}); the next pass tries again")


# Launch again, under a new name recorded in the manifest and with OVERWRITE=true, every job with no success
# object whose service has ended or is gone, even while its siblings run, and a stalled or failed merge as a
# ``MODE=merge`` job once every shard is done and nothing of the challenger is live. A pending or running pod is
# never relaunched, whatever its heartbeat, so two pods never write the same prefix.
#
# Relaunching one shard beside live siblings is safe for the merge: the merge claim is taken only when every shard
# is done, so the shard that finishes last, the relaunched one or a sibling, merges.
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
        _resume_pass(arguments, client, PassView(edito), base)
    finally:
        _release_lease(client, base, owner)


# One resume over the output prefix. Returns how many jobs it launched. With ``cap`` (the watch), a job is relaunched at
# most ``cap`` times after an attempt that started computing or wrote its failed marker (``counts_against_budget``). An
# attempt that died before starting (a failed clone, a pod never scheduled) is relaunched without using the budget,
# ``MAX_START_DEATHS`` times in a row. A job that failed inside the evaluation (failed marker) is reported, not
# relaunched. The pass first reads every job, then launches as many as the free room of the project quota holds
# (``jobs_to_launch``): dead jobs first, then merges, then the jobs waiting for room in their order. A launch left out
# for lack of room costs no budget and waits for a later pass. Each manifest is written right after each launch, so an
# error in the middle of the pass loses no name.
def _resume_pass(
    arguments: argparse.Namespace,
    client,
    edito,
    base: str,
    cap: int | None = None,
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

    events = pass_events(edito)
    try:
        manifests = read_manifests(client, listing)
        if cap is not None:  # a manual resume says why it relaunches each job instead (``_resume_reason``)
            report_failures(client, listing)
        _delete_finished_services(client, edito, events, listing, manifests, save)
        actions, waiting, own_live = _pass_actions(client, edito, events, listing, manifests, cap)
        room = room_now(edito, client, base, len(actions), own_live) if actions else 0
        if not actions:
            forget_said(base, "room")
        relaunched += _run_actions(arguments, actions, room, save)
        post_waiting(client, base, sum(1 for _key, _manifest, job, _held in waiting if job.get("state") == WAITING))
    finally:
        save_manifests()
    if relaunched or cap is None:  # a watch pass that launched nothing says nothing
        print(f"{len(relaunched)} job(s) launched under {base}/")
    return len(relaunched)


# The actions of a pass (relaunches of dead jobs, then merges, then first launches of waiting jobs), the waiting jobs
# and how many jobs of the run are live. The events of the jobs read are saved to their diagnostics.
def _pass_actions(client, edito, events, listing, manifests, cap) -> tuple[list, list, int]:
    dead, merges, waiting, watched, own_live = [], [], [], [], 0
    for key, manifest, _launched_at in manifests:
        queued = False
        doomed = has_failed_shard(client, listing, manifest)
        for job in unfinished_jobs(listing, manifest):
            if job.get("state") == WAITING:
                if doomed and cap is not None:
                    text = f"{job['name']}: not launched, a shard of its challenger failed for good"
                    say_once(job["name"], "verdict", text, print)
                else:
                    waiting.append((key, manifest, job, doomed))
                continue
            watched.append(job)
            action = _dead_job_action(client, edito, events, listing, key, manifest, job, cap)
            if action is None:
                own_live += 1
            elif action:
                dead.append(action)
                queued = True
        merge = None if queued else _merge_action(client, edito, listing, key, manifest, cap)
        if merge:
            merges.append(merge)
    save_events(client, events, watched)
    launches = [_waiting_action(edito, key, manifest, job, held) for key, manifest, job, held in waiting]
    return [*dead, *merges, *launches], waiting, own_live


# Run the actions while the room of the project quota holds them. Returns the jobs put on EDITO. The launches left are
# said once, again when their count changes.
def _run_actions(arguments: argparse.Namespace, actions: list, room: int, save) -> list[dict]:
    relaunched, launched = [], 0
    for action in actions:
        if launched >= room:
            break
        wave_pause(arguments, len(relaunched))
        job = action(save)
        if job is not None:
            launched += 1
            if job.get("state") not in NOT_PUT:
                relaunched.append(job)
    if launched < len(actions):
        left = f"{len(actions) - launched} launch(es) left for a later pass: no room in the project quota"
        say_once("launches", "left", left, print)
    else:
        forget_said("launches", "left")
    return relaunched


# What a live job is doing, from its heartbeat in the listing of the pass, its pod state and its quota events. Onyxia
# lists no pod for most running jobs (``pending``), so a heartbeat written by the current attempt is what tells that
# it computes.
def _live_job_line(events, listing: dict[str, float], manifest: dict, job: dict, state: str) -> str:
    heartbeat = f"{heartbeat_prefix(job['inputs'].get('MODE', ''), job['inputs']['OUTPUT_PREFIX'])}/{HEARTBEAT_MARKER}"
    beat = listing.get(heartbeat)
    if beat is not None and beat >= attempt_launched_at(job, manifest):
        if time.time() - beat < 60 * STALE_HEARTBEAT_MINUTES:
            return "computing"
        return f"started computing, no heartbeat for over {STALE_HEARTBEAT_MINUTES} minutes"
    if state == "running":
        return "pod running, computation not started yet"
    read = events()
    if read is not None and job_state(read, job["name"]) == "queued":
        return "waiting for room in the project quota"
    if state == "unread":
        return "service unreadable, no heartbeat yet, counted as live"
    return "not started yet (no pod listed, no heartbeat)"


# None while the job is live, False when it is left alone (finished, failed for good, given up), else the action that
# relaunches it (_relaunch_action).
def _dead_job_action(client, edito, events, listing, key: str, manifest: dict, job: dict, cap):
    observed = current_attempt_state(edito, job)
    state = _attempt_state(client, edito, events, manifest, job, observed)
    if state in LIVE_STATES:
        line = _live_job_line(events, listing, manifest, job, state)
        say_once(job["name"], "live", f"{job['name']}: {line}, left alone", print)
        return None
    forget_said(job["name"], "live")
    # The listing is from the start of the pass: a job may have finished since. Its relaunch would clear it.
    if key_exists(client, BUCKET, job["success_key"]):
        print(f"{job['name']}: finished since the listing, left alone")
        return False
    trace = job_trace(client, job)
    if trace:
        say_once(job["name"], "trace", f"{job['name']}: {trace}", print)
    attempt_marker = failed_marker_of_attempt(listing, job)
    message = marker_text(client, attempt_marker) if attempt_marker else ""
    verdict = _failure_verdict(client, listing, job, cap, message)
    if verdict:
        say_once(job["name"], "verdict", verdict)
        return False
    counted = cap is not None and counts_against_budget(client, job, manifest)
    verdict = _given_up_verdict(client, events, manifest, job, cap, counted, trace)
    if verdict:
        say_once(job["name"], "verdict", verdict)
        return False
    return _relaunch_action(client, edito, listing, key, manifest, job, cap, observed, attempt_marker, message, counted)


# A pending or unread attempt with no pod left counts as gone.
def _attempt_state(client, edito, events, manifest: dict, job: dict, observed: str) -> str:
    if observed in ("pending", "unread"):
        reason = dead_without_pod(edito, client, job, events, observed, manifest)
        if reason:
            print(f"{job['name']}: {reason}, counted as dead")
            return "gone"
    return observed


# Why a job that failed for good is not relaunched (a timeout, or a failed marker while the budget applies), else "".
def _failure_verdict(client, listing, job: dict, cap, message: str) -> str:
    if message.startswith(TIMEOUT_FAILURE):
        advice = EVALUATE_TIMEOUT_ADVICE if job["inputs"].get("MODE") == "evaluate" else "rerun with more shards"
        return f"{job['name']}: timeout: {advice} (stopped at MAX_RUNTIME_HOURS), not relaunched"
    if cap is not None and shard_failed(listing, job, client):
        stop = setup_stop(message, job.get("setup_failures", [])) if message.startswith(SETUP_FAILURE) else ""
        verdict = stop or "failed inside the evaluation (failed marker)"
        return f"{job['name']}: {verdict}, not relaunched"
    return ""


# Why a job is given up (its relaunch budget is spent, or it died before computing too often in a row), else "".
def _given_up_verdict(client, events, manifest: dict, job: dict, cap, counted: bool, trace: str) -> str:
    spent = budget_spent(client, job, manifest, cap) if counted else ""
    if spent:
        return f"{job['name']}: ended without success, given up {spent}" + (f"; {trace}" if trace else "")
    start_deaths = job.get("start_deaths", 0)
    if cap is not None and not counted and start_deaths >= MAX_START_DEATHS:
        return (
            f"{job['name']}: the job never started ({start_deaths + 1} attempts in a row died before computing),"
            f" given up: {_last_events(events, job)}"
        )
    return ""


# The action that relaunches a job: it takes ``save`` and returns the job, or None when the old service could not be
# deleted.
def _relaunch_action(
    client, edito, listing, key: str, manifest: dict, job: dict, cap, observed: str, attempt_marker, message, counted
):
    failed_key = failed_marker_key(job)
    start_deaths = job.get("start_deaths", 0)

    def relaunch(save) -> dict | None:
        if not _delete_old(edito, client, job, observed):
            return None
        if message.startswith(SETUP_FAILURE):
            job["setup_failures"] = [*job.get("setup_failures", []), message]
        if cap is None:
            print(f"{job['name']}: relaunched by resume; {_resume_reason(client, listing, attempt_marker, observed)}")
        if job["inputs"].get("MODE") in ("merge", "evaluate") and failed_key in listing:
            # A stale failed marker would end the run while the relaunched job computes (a shard clears its own).
            client.delete_object(Bucket=BUCKET, Key=failed_key)
        try:
            if relaunch_job(edito, job):
                job["relaunches"] = job.get("relaunches", 0) + (1 if counted else 0)
                job["start_deaths"] = 0 if counted else start_deaths + 1
        finally:
            save(key, manifest)
        return job

    return relaunch


# Why a manual resume relaunches a job, in one line: the failure its marker records, else how its attempt ended.
def _resume_reason(client, listing: dict[str, float], marker: str, observed: str) -> str:
    if not marker:
        return f"its last attempt ended without success (service {observed}, no failed marker)"
    folder = marker.rsplit("/", 1)[0] + "/"
    details = failure_details(client, {key: time for key, time in listing.items() if key.startswith(folder)})
    detail = next((detail for detail in details if detail["key"] == marker), None)
    return f"its last attempt {failed_in_step(detail)}" if detail else "its last attempt wrote a failed marker"


# The reasons and messages of the last ``count`` Kubernetes events of the current attempt of ``job``.
def _last_events(events, job: dict, count: int = 3) -> str:
    read = events()
    if not read:
        return "no events read"
    lines = [
        f"{event.get('reason', '')} {' '.join(str(event.get('message', '')).split())}".strip()
        for event in own_events(read, job["name"])
        if not harmless(event)
    ]
    return "; ".join(without_secrets(lines[-count:])) or "no events of this attempt (see events.txt in diagnostics/)"


# The action that launches a ``MODE=merge`` job for a stalled or failed merge (``merge_to_resume``), or None.
def _merge_action(client, edito, listing, key: str, manifest: dict, cap):
    why = merge_to_resume(listing, client, manifest, key)
    challenger = key.rsplit("/", 1)[0]
    if why == "timeout":
        say_once(
            challenger,
            "merge",
            f"{challenger}: timeout: rerun with more shards (the merge stopped at MAX_RUNTIME_HOURS)",
        )
        return None
    if why == "failed" and cap is not None:
        message = marker_text(client, f"{challenger}/{MERGE_FAILED}")
        stop = setup_stop(message, manifest.get("merge_setup_failures", []))
        detail = stop if message.startswith(SETUP_FAILURE) else "the merge failed (failed marker)"
        say_once(challenger, "merge", f"{challenger}: {detail}, not relaunched by the watch")
        return None
    if not why:
        return None
    if key_exists(client, BUCKET, merged_key(key, manifest)):
        print(f"{challenger}: merged since the listing, left alone")
        return None

    def launch_merge(save) -> dict:
        if why == "setup":
            message = marker_text(client, f"{challenger}/{MERGE_FAILED}")
            manifest["merge_setup_failures"] = [*manifest.get("merge_setup_failures", []), message]
        if why in ("failed", "setup", "out of shard time"):
            client.delete_object(Bucket=BUCKET, Key=f"{challenger}/{MERGE_FAILED}")
        shard = next(job for job in manifest["jobs"] if job["inputs"].get("MODE") == "shard")
        name_parts = [*shard["name_parts"][:3], "merge"]
        merge = {
            **{field: shard[field] for field in ("repository", "branch") if field in shard},
            "name": service_name(*name_parts),
            "name_parts": name_parts,
            "dead_names": [],
            "inputs": merge_job_inputs(shard["inputs"]),
            "success_key": merged_key(key, manifest),
            "launched_at": time.time(),
        }
        print(f"{challenger}: merge {why}, launching {merge['name']}")
        manifest["jobs"].append(merge)
        try:
            put_job(edito, merge)
        finally:
            save(key, manifest)
        return merge

    return launch_merge


# The action that launches, for the first time, a job that waited for room, or (``held``, by a manual resume) one
# that the watch held back because a shard of its challenger had failed.
def _waiting_action(edito, key: str, manifest: dict, job: dict, held: bool = False):

    def launch_waiting(save) -> dict:
        if held:
            print(f"{job['name']}: launched by resume; it was never launched, as a shard of its challenger had failed")
        else:
            print(f"{job['name']}: room in the project quota, launching it")
        # A PUT that raises may still have created the service: counted as an attempt that exists.
        job["state"] = UNKNOWN
        job["launched_at"] = time.time()
        try:
            put_job(edito, job)
        finally:
            save(key, manifest)
        return job

    return launch_waiting


# The time after which the watch stops: the first launch of the run plus ``deadline_hours`` (else
# ``DEFAULT_DEADLINE_HOURS``) and one hour. None with no manifest. The per-job time limit does not set it.
def _run_deadline(client, base: str, deadline_hours: str | float = "") -> float | None:
    manifests = read_manifests(client, list_keys(client, base))
    if not manifests:
        return None
    first = min(float(manifest.get("launched_at") or launched_at) for _key, manifest, launched_at in manifests)
    hours = float(deadline_hours) if deadline_hours else DEFAULT_DEADLINE_HOURS
    return first + 3600 * (hours + 1)


# The parts of one GitHub run share their id, so a later part takes over the lease of an earlier one.
def _watcher_id() -> str:
    run = os.environ.get("GITHUB_RUN_ID")
    return f"github-{run}" if run else f"local-{os.getpid()}-{time.time():.0f}"


def _error_code(error: Exception) -> str:
    return str(((getattr(error, "response", None) or {}).get("Error") or {}).get("Code", ""))


# Whether a put failed because its condition did not hold (another writer was first).
def _precondition_failed(error: Exception) -> bool:
    return _error_code(error) in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409", "NoSuchKey", "404")


def _condition_not_supported(error: Exception) -> bool:
    return _error_code(error) in ("NotImplemented", "501")


# Take or renew the lease of the output prefix: only the holder relaunches jobs there. The lease records its owner and
# expiry. A lease held by another watcher is taken only once expired. The lease is written with ``If-Match`` on the
# version read (``If-None-Match: *`` when there is none), so of two watchers racing on an expired lease only one writes
# it. On a store that does not support the condition, a plain put is followed by a read after ``_LEASE_SETTLE_SECONDS``,
# and the watcher holds the lease only if it still shows it as owner.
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
    except STORE_ERRORS as error:  # sorted below, anything else is raised
        if _precondition_failed(error):
            return False
        if not _condition_not_supported(error):
            raise
    client.put_object(Bucket=BUCKET, Key=key, Body=body)
    if _LEASE_SETTLE_SECONDS:
        time.sleep(_LEASE_SETTLE_SECONDS)
    current = _read_lease(client, key)
    return bool(current) and current.get("owner") == owner


# The lease and its ETag. No version when there is no lease, an unreadable one has a version but no lease.
def _read_lease_version(client, key: str) -> tuple[dict | None, str | None]:
    try:
        response = client.get_object(Bucket=BUCKET, Key=key)
    except STORE_ERRORS:  # no lease
        return None, None
    try:
        return json.loads(response["Body"].read()), response.get("ETag")
    except ValueError:
        return None, response.get("ETag")


def _read_lease(client, key: str) -> dict | None:
    try:
        return json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except (*STORE_ERRORS, ValueError):  # no lease, or unreadable: treated as free
        return None


def _release_lease(client, base: str, owner: str) -> None:
    key = f"{base}/{_WATCH_LEASE_FILE_NAME}"
    try:
        if json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read()).get("owner") == owner:
            client.delete_object(Bucket=BUCKET, Key=key)
    except (*STORE_ERRORS, ValueError) as error:  # the lease expires by itself
        # No lease left (expired and taken over, or deleted): nothing to release.
        code = ((getattr(error, "response", None) or {}).get("Error") or {}).get("Code", "")
        if code in ("NoSuchKey", "404"):
            return
        print(f"lease not released: {error}")


def _mark_ended(client, base: str, owner: str, part: int, ending: str) -> None:
    body = {"owner": owner, "part": part, "ending": ending, "at": time.time()}
    try:
        client.put_object(Bucket=BUCKET, Key=f"{base}/{_WATCH_ENDED_FILE_NAME}", Body=json.dumps(body).encode())
    except STORE_ERRORS as error:  # the next part only shows the same ending again
        warn(f"end of the watch not recorded: {type(error).__name__}")


_PART_ENDINGS = {
    "merged": "every challenger merged",
    "ended": "the run ended, but not every challenger merged",
    "deadline": "the run is past its deadline",
    "empty": "no run under this output prefix",
}


# A later part of the same GitHub run ends green at once when an earlier part ended the run: that part shows the table,
# and a failed run shows one red part, not three.
def _stop_if_an_earlier_part_ended(base: str, owner: str, part: int) -> None:
    if part <= 1:
        return
    try:
        ended = _read_lease(s3_client(), f"{base}/{_WATCH_ENDED_FILE_NAME}") or {}
    except (*STORE_ERRORS, ValueError, KeyError):  # unreadable: this part watches as usual
        return
    if ended.get("owner") == owner and int(ended.get("part", part)) < part:
        why = _PART_ENDINGS.get(ended.get("ending"), "it ended")
        text = f"Part {ended['part']} of this watch ended the run: {why}. Its summary has the table."
        write_text_summary(f"## Evaluate on EDITO: watch\n\n{text}\n")
        sys.exit(0)


# The services of the jobs of a challenger to delete at the end of the watch, as jobs named after them: every service of
# a challenger that merged or failed for good, whatever its state (a leftover retry, a pod still pending for a
# challenger that no longer needs it), and the services of the other challengers whose pod is not live.
def _sweep_targets(edito, existing: set, manifest: dict, finished: bool) -> list[dict]:
    return [
        {**job, "name": name}
        for job in manifest["jobs"]
        for name in dict.fromkeys([*job.get("dead_names", []), job["name"]])
        if name in existing
        and not (name == job["name"] and job.get("service_deleted") == name)
        and (finished or name != job["name"] or read_service_state(edito, name) not in LIVE_STATES)
    ]


# Why the final sweep deletes ``target``: ``DONE`` for the current attempt of a job whose success object is written.
def _swept_reason(listing: dict[str, float], target: dict) -> str:
    current = target["name"] not in target.get("dead_names", [])
    return DONE if current and target["success_key"] in listing else "ended with the run"


# At the end of a watch (merged, ended or past its deadline), delete the services of the run that no longer compute
# anything, after saving their events: no later pass deletes them. Only the live pod of a challenger still running is
# kept. Returns the services of the run left in place.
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
            except TRANSIENT_ERRORS as error:  # cleanup stays the safety net
                status = type(error).__name__
            if status in DELETED:
                print(
                    f"{target['name']}: {_swept_reason(listing, target)}, service deleted after its events were saved"
                )
            else:
                left.append(target["name"])
                warn(f"{target['name']}: service not deleted at the end of the watch ({status})")
        deleted = {target["name"] for target in targets if target["name"] not in left}
        for job in manifest["jobs"]:
            _forget_delete_failures(job, deleted)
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


def _end_run(client, edito, base: str, owner: str, part: int, rows, ending: str, pass_seconds: float):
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
        return _close_run(client, edito, base, owner, part, rows, ending)
    finally:
        _release_lease(client, base, owner)


def _close_run(client, edito, base: str, owner: str, part: int, rows, ending: str):
    finished = ending in ("merged", "ended", "deadline")
    left = None
    if finished and edito is not None:
        try:
            left = _final_sweep(client, edito, base, rows)
        except TRANSIENT_ERRORS as error:  # cleanup stays the safety net
            warn(f"services left at the end not deleted: {type(error).__name__}: {error}")
    post_waiting(client, base, 0)
    _mark_ended(client, base, owner, part, ending)
    return (publish(client, base) if finished else []), left


# Print the failures no pass printed yet: a job found failed on the pass that ends the run is reported there too.
def _report_new_failures(client, base: str) -> None:
    try:
        report_failures(client, list_keys(client, base))
    except (*STORE_ERRORS, ValueError) as error:  # the summary lists them
        warn(f"failures not read: {type(error).__name__}")


def _failures(client, base: str) -> list:
    try:
        return failure_sections(failure_details(client, list_keys(client, base)))
    except (*STORE_ERRORS, ValueError) as error:  # the table is written without them
        warn(f"failures not read: {type(error).__name__}")
        return []


# Run a resume pass every few minutes, while holding the lease of the prefix, until every challenger has
# merged, the run has ended or is past its deadline, or this call has run ``--for-minutes``. A pass that launched
# jobs is followed by another after ``_START_RECHECK_MINUTES``. A transient EDITO or S3 error (a failed read, a lost
# connection) only skips a pass. Any other error stops the watch with its traceback. Ends with an error unless
# every challenger merged, or unless this part hands over to the next one (``--part`` below ``--parts``). Writes
# the state of each challenger to the summary.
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
        launched = 0
        try:
            client = client or s3_client()
            edito = edito or Edito()
            deadline = deadline or _run_deadline(client, base, arguments.deadline_hours)
            view = PassView(edito)
            rows, state = run_state(client, view, base, MAX_RELAUNCHES)
            if state != "open":
                ending = state
            elif deadline is not None and time.time() > deadline:
                ending = "deadline"
            elif stop - time.monotonic() < pass_seconds:
                pass
            # The lease outlasts the pass and the website deploy that publish may run.
            elif _take_lease(client, base, owner, interval + pass_seconds + DEPLOY_TIMEOUT_SECONDS):
                forget_said(base, "lease")
                launched = _resume_pass(arguments, client, view, base, cap=MAX_RELAUNCHES)
                publish(client, base)
            else:
                say_once(base, "lease", f"another watcher holds the lease of {base}/: this pass does nothing")
        except TRANSIENT_ERRORS as error:
            warn(f"watch pass skipped: {type(error).__name__}: {error}")
            traceback.print_exc()
        wait = 60 * _START_RECHECK_MINUTES if launched else interval
        if ending is None and stop - time.monotonic() < max(wait, pass_seconds):
            ending = "handover" if int(arguments.part) < int(arguments.parts) else "time"
        if ending is None:
            time.sleep(wait)
    scores, left, failures, not_deleted = [], None, [], {}
    if client is not None and ending != "handover":
        _report_new_failures(client, base)
    if client is not None:
        scores, left = _end_run(client, edito, base, owner, int(arguments.part), rows, ending, interval + pass_seconds)
        failures = _failures(client, base)
        not_deleted = _delete_failures(client, base)
    watch_summary(base, rows, ending, failures, scores, left, not_deleted)
    # The summary already starts with the ending: the exit only sets the status, so the log shows the ending once.
    if ending not in ("merged", "handover"):
        sys.stdout.flush()
        sys.exit(1)
