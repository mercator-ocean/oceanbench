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

import botocore.exceptions

from edito_job import (
    MERGE_CLAIM,
    MERGE_FAILED,
    SETUP_FAILURE,
    STALE_HEARTBEAT_MINUTES,
    TIMEOUT_FAILURE,
    heartbeat_prefix,
    key_exists,
    s3_client,
)
from edito_client import (
    DELETED,
    LIVE_STATES,
    Edito,
    PassView,
    delete_service,
    mask,
    own_events,
    pass_events,
    read_service_state,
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
    WATCH_ENDINGS,
    failure_details,
    failure_sections,
    report_failures,
    watch_summary,
    write_text_summary,
)


# The run deadline when deadline_hours is not given: first launch plus this, plus 1 h. It is separate from the
# per-job time limit (max_runtime_hours, 12 h when empty), so queues for quota leave room to relaunch. The three
# watch parts of the workflow cover about 16 h; action watch on the same output prefix goes on until the deadline.
DEFAULT_DEADLINE_HOURS = 48.0
# Wait before re-reading a lease just written, so that of two watchers writing it at once only the last one holds it.
LEASE_SETTLE_SECONDS = 2.0
# The watch runs a resume pass this often until every challenger has merged or the run is past its runtime.
WATCH_INTERVAL_MINUTES = 10.0
# After a pass that launched jobs, the next one comes this soon, so that a job dead at its start (a clone that failed,
# for instance) is launched again within minutes.
START_RECHECK_MINUTES = 3.0
WATCH_LEASE_FILE_NAME = "_WATCH_LEASE"
WATCH_ENDED_FILE_NAME = "_WATCH_ENDED"
# The longest a pass may take (its reads, deletes and PUTs): it starts only if this much is left of --for-minutes.
PASS_MINUTES = 15.0
# A pass deletes the service of a finished job this long after its success object, so that the last upload of its
# diagnostics, which follows the results, is not cut. Kubernetes counts a finished pod in the quota until then.
SERVICE_DELETE_GRACE_MINUTES = 3.0
# The errors that only skip a watch pass: an EDITO read that failed (RuntimeError), a lost connection (OSError), an
# S3 call that failed. Any other error is a bug or a wrong setting and stops the watch.
TRANSIENT_ERRORS = (RuntimeError, OSError, botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError)


def _went_stale(client, job: dict) -> bool:
    """Whether the heartbeat history of the current attempt shows that it started computing and then stopped beating
    for ``STALE_HEARTBEAT_MINUTES``: positive evidence that no pod of it still computes."""
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    key = f"{folder}/diagnostics/{job['name']}/heartbeat.txt"
    try:
        lines = client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode(errors="replace").splitlines()
        when = calendar.timegm(time.strptime(lines[-1].split("\t")[0], "%Y-%m-%dT%H:%M:%SZ"))
    except Exception:  # noqa: BLE001 (no history read: no evidence)
        return False
    return time.time() - when > STALE_HEARTBEAT_MINUTES * 60


def _delete_old(edito, client, job: dict, state: str) -> bool:
    """Delete the service of the current attempt before its job is relaunched under the next name; whether the
    relaunch may go ahead. A name EDITO refused never existed. When the delete fails, the relaunch goes ahead only for
    a service whose pod ended (failed, succeeded, gone), or one that cannot be read whose heartbeat history shows it
    started and went stale; otherwise the job waits for a later pass, so two pods never write the same prefix."""
    if job.get("state") in NOT_PUT:
        return True
    name = job["name"]
    try:
        status = delete_service(edito, name)
    except Exception as error:  # noqa: BLE001 (reported below)
        status = type(error).__name__
    if status in DELETED:
        return True
    if state in ("failed", "succeeded", "missing"):
        warn(f"{name}: old service not deleted ({status}); its pod ended, relaunched under the next name")
        return True
    if state == "unread" and _went_stale(client, job):
        warn(f"{name}: unreadable service not deleted ({status}); its heartbeat went stale, relaunched")
        return True
    warn(f"{name}: old service not deleted ({status}); not relaunched in this pass")
    return False


def _claim_holder(client, key: str) -> str:
    try:
        return client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode(errors="replace").strip().strip("/")
    except Exception:  # noqa: BLE001 (unread: the holder is unknown)
        return ""


def service_to_delete(client, listing: dict[str, float], manifest_key: str, manifest: dict, job: dict) -> str:
    """Why the service of the current attempt of a job can be deleted now, or '' while it may still compute.

    A job that failed for good (``shard_failed``, its marker written by this attempt: it uploads its diagnostics
    before), or whose success object is ``SERVICE_DELETE_GRACE_MINUTES`` old. A done shard may still merge in its own
    pod, so it goes only once the challenger merged or its merge ended, another shard holds the merge claim, or no
    claim came ``STALE_HEARTBEAT_MINUTES`` after its done marker (it checked its siblings and stopped)."""
    if job.get("state") in NOT_PUT or job.get("service_deleted") == job["name"]:
        return ""
    now = time.time()
    failed_key = failed_marker_key(job)
    failed_at = listing.get(failed_key) if failed_key else None
    if failed_at is not None and failed_at >= attempt_launched_at(job, manifest) and shard_failed(listing, job, client):
        return "failed for good"
    done_at = listing.get(job["success_key"])
    if done_at is None or now - done_at < 60 * SERVICE_DELETE_GRACE_MINUTES:
        return ""
    if job["inputs"].get("MODE") != "shard":
        return "finished"
    challenger = manifest_key.rsplit("/", 1)[0]
    if merged_key(manifest_key, manifest) in listing or f"{challenger}/{MERGE_FAILED}" in listing:
        return "done, its challenger merged or the merge ended"
    claim = f"{challenger}/{MERGE_CLAIM}"
    if claim in listing:
        holder = _claim_holder(client, claim)
        return "done, another shard merges" if holder and holder != job["inputs"]["OUTPUT_PREFIX"].strip("/") else ""
    return "done, no merge in its pod" if now - done_at >= 60 * STALE_HEARTBEAT_MINUTES else ""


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
    save_events(client, events, [job for _key, _manifest, job, _why in ready])
    for key, manifest, job, why in ready:
        name = job["name"]
        try:
            status = delete_service(edito, name)
        except Exception as error:  # noqa: BLE001 (tried again on the next pass)
            status = type(error).__name__
        if status in DELETED:
            job["service_deleted"] = name
            save(key, manifest)
            print(f"{name}: {why}, service deleted after its events were saved")
        else:
            warn(f"{name}: {why}, service not deleted ({status}); the next pass tries again")


def resume(arguments: argparse.Namespace) -> None:
    """Launch again, under a new name recorded in the manifest and with OVERWRITE=true, every job with no success
    object whose service has ended or is gone, even while its siblings run, and a stalled or failed merge as a
    ``MODE=merge`` job once every shard is done and nothing of the challenger is live. A pending or running pod is
    never relaunched, whatever its heartbeat, so two pods never write the same prefix.

    Relaunching one shard beside live siblings is safe for the merge: the merge claim is taken only when every shard
    is done, so the shard that finishes last, the relaunched one or a sibling, merges."""
    base = dev_prefix(arguments.output_prefix)
    client = s3_client()
    edito = Edito(arguments.project, arguments.region)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        mask(os.environ.get(name, ""))
    owner = _watcher_id()
    if not _take_lease(client, base, owner, 60 * PASS_MINUTES):
        sys.exit(f"Another watch or resume acts on {base}/ (lease {WATCH_LEASE_FILE_NAME}): not resumed")
    try:
        _resume_pass(arguments, client, PassView(edito), base)
    finally:
        _release_lease(client, base, owner)


def _resume_pass(
    arguments: argparse.Namespace,
    client,
    edito,
    base: str,
    cap: int | None = None,
) -> int:
    """One resume over the output prefix; how many jobs it launched.

    With ``cap`` (the watch), a job is relaunched at most ``cap`` times after an attempt that started computing or
    wrote its failed marker (``counts_against_budget``); an attempt that died before starting (a failed clone, a pod
    never scheduled) is relaunched without using the budget, ``MAX_START_DEATHS`` times in a row. A job that failed
    inside the evaluation (failed marker) is reported, not relaunched. The pass first reads every job, then launches
    as many as the free room of the project quota holds (``jobs_to_launch``): dead jobs first, then merges, then the
    jobs waiting for room in their order. A launch left out for lack of room costs no budget and waits for a later pass.
    Each manifest is written right after each launch, so an error in the middle of the pass loses no name."""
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
    report_failures(client, listing)
    try:
        manifests = read_manifests(client, listing)
        _delete_finished_services(client, edito, events, listing, manifests, save)
        dead, merges, waiting, watched, own_live = [], [], [], [], 0
        for key, manifest, _launched_at in manifests:
            queued = False
            doomed = cap is not None and has_failed_shard(client, listing, manifest)
            for job in unfinished_jobs(listing, manifest):
                if job.get("state") == WAITING:
                    if doomed:
                        print(f"{job['name']}: not launched, a shard of its challenger failed for good")
                    else:
                        waiting.append((key, manifest, job))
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
        actions = [
            *dead,
            *merges,
            *(_waiting_action(edito, key, manifest, job) for key, manifest, job in waiting),
        ]
        room = room_now(edito, client, base, len(actions), own_live) if actions else 0
        launched = 0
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
            print(f"{len(actions) - launched} launch(es) left for a later pass: no room in the project quota")
        post_waiting(client, base, sum(1 for _key, _manifest, job in waiting if job.get("state") == WAITING))
    finally:
        save_manifests()
    print(f"{len(relaunched)} job(s) launched under {base}/")
    return len(relaunched)


def _dead_job_action(client, edito, events, listing, key: str, manifest: dict, job: dict, cap):
    """None while the job is live, False when it is left alone (finished, failed for good, given up), else the action
    that relaunches it: it takes ``save`` and returns the job, or None when the old service could not be deleted."""
    state = observed = current_attempt_state(edito, job)
    if state in ("pending", "unread"):
        reason = dead_without_pod(edito, client, job, events, state, manifest)
        if reason:
            print(f"{job['name']}: {reason}, counted as dead")
            state = "gone"
    if state in LIVE_STATES:
        print(f"{job['name']}: {state}, left alone")
        return None
    # The listing is from the start of the pass: a job may have finished since; its relaunch would clear it.
    if key_exists(client, BUCKET, job["success_key"]):
        print(f"{job['name']}: finished since the listing, left alone")
        return False
    trace = job_trace(client, job)
    if trace:
        print(f"{job['name']}: {trace}")
    failed_key = failed_marker_key(job)
    attempt_marker = failed_marker_of_attempt(listing, job)
    message = marker_text(client, attempt_marker) if attempt_marker else ""
    if message.startswith(TIMEOUT_FAILURE):
        warn(f"{job['name']}: timeout: rerun with more shards (stopped at MAX_RUNTIME_HOURS), not relaunched")
        return False
    if cap is not None and shard_failed(listing, job, client):
        stop = setup_stop(message, job.get("setup_failures", [])) if message.startswith(SETUP_FAILURE) else ""
        warn(f"{job['name']}: {stop or 'failed inside the evaluation (failed marker)'}, not relaunched")
        return False
    counted = cap is not None and counts_against_budget(client, job, manifest)
    spent = budget_spent(client, job, manifest, cap) if counted else ""
    if spent:
        warn(f"{job['name']}: ended without success, given up {spent}" + (f"; {trace}" if trace else ""))
        return False
    start_deaths = job.get("start_deaths", 0)
    if cap is not None and not counted and start_deaths >= MAX_START_DEATHS:
        warn(
            f"{job['name']}: the job never started ({start_deaths + 1} attempts in a row died before computing),"
            f" given up: {_last_events(events, job)}"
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
            if relaunch_job(edito, job):
                job["relaunches"] = job.get("relaunches", 0) + (1 if counted else 0)
                job["start_deaths"] = 0 if counted else start_deaths + 1
        finally:
            save(key, manifest)
        return job

    return relaunch


def _last_events(events, job: dict, count: int = 3) -> str:
    """The reasons and messages of the last ``count`` Kubernetes events of the current attempt of ``job``."""
    read = events()
    if not read:
        return "no events read"
    lines = [
        f"{event.get('reason', '')} {' '.join(str(event.get('message', '')).split())}".strip()
        for event in own_events(read, job["name"])
    ]
    return "; ".join(without_secrets(lines[-count:])) or "no events of this attempt (see events.txt in diagnostics/)"


def _merge_action(client, edito, listing, key: str, manifest: dict, cap):
    """The action that launches a ``MODE=merge`` job for a stalled or failed merge (``merge_to_resume``), or None."""
    why = merge_to_resume(listing, client, manifest, key)
    challenger = key.rsplit("/", 1)[0]
    if why == "timeout":
        warn(f"{challenger}: timeout: rerun with more shards (the merge stopped at MAX_RUNTIME_HOURS)")
        return None
    if why == "failed" and cap is not None:
        message = marker_text(client, f"{challenger}/{MERGE_FAILED}")
        stop = setup_stop(message, manifest.get("merge_setup_failures", []))
        detail = stop if message.startswith(SETUP_FAILURE) else "the merge failed (failed marker)"
        warn(f"{challenger}: {detail}, not relaunched by the watch")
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
        if why in ("failed", "setup"):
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


def _waiting_action(edito, key: str, manifest: dict, job: dict):
    """The action that launches, for the first time, a job that waited for room."""

    def launch_waiting(save) -> dict:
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


def _run_deadline(client, base: str, deadline_hours: str | float = "") -> float | None:
    """The time after which the watch stops: the first launch of the run plus ``deadline_hours`` (else
    ``DEFAULT_DEADLINE_HOURS``) and one hour; None with no manifest. The per-job time limit does not set it."""
    manifests = read_manifests(client, list_keys(client, base))
    if not manifests:
        return None
    first = min(float(manifest.get("launched_at") or launched_at) for _key, manifest, launched_at in manifests)
    hours = float(deadline_hours) if deadline_hours else DEFAULT_DEADLINE_HOURS
    return first + 3600 * (hours + 1)


def _watcher_id() -> str:
    """The parts of one GitHub run share their id, so a later part takes over the lease of an earlier one."""
    run = os.environ.get("GITHUB_RUN_ID")
    return f"github-{run}" if run else f"local-{os.getpid()}-{time.time():.0f}"


def _error_code(error: Exception) -> str:
    return str(((getattr(error, "response", None) or {}).get("Error") or {}).get("Code", ""))


def _precondition_failed(error: Exception) -> bool:
    """Whether a put failed because its condition did not hold (another writer was first)."""
    return _error_code(error) in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409", "NoSuchKey", "404")


def _condition_not_supported(error: Exception) -> bool:
    return _error_code(error) in ("NotImplemented", "501")


def _take_lease(client, base: str, owner: str, seconds: float) -> bool:
    """Take or renew the lease of the output prefix: only the holder relaunches jobs there. The lease records its
    owner and expiry; a lease held by another watcher is taken only once expired. The lease is written with
    ``If-Match`` on the version read (``If-None-Match: *`` when there is none), so of two watchers racing on an
    expired lease only one writes it. On a store that does not support the condition, a plain put is followed by a
    read after ``LEASE_SETTLE_SECONDS``, and the watcher holds the lease only if it still shows it as owner."""
    key = f"{base}/{WATCH_LEASE_FILE_NAME}"
    body = json.dumps({"owner": owner, "expires": time.time() + seconds}).encode()
    lease, version = _read_lease_version(client, key)
    if lease and lease.get("owner") != owner and float(lease.get("expires", 0)) > time.time():
        return False
    condition = {"IfMatch": version} if version else {"IfNoneMatch": "*"}
    try:
        client.put_object(Bucket=BUCKET, Key=key, Body=body, **condition)
        return True
    except Exception as error:  # noqa: BLE001 (sorted below, anything else is raised)
        if _precondition_failed(error):
            return False
        if not _condition_not_supported(error):
            raise
    client.put_object(Bucket=BUCKET, Key=key, Body=body)
    if LEASE_SETTLE_SECONDS:
        time.sleep(LEASE_SETTLE_SECONDS)
    current = _read_lease(client, key)
    return bool(current) and current.get("owner") == owner


def _read_lease_version(client, key: str) -> tuple[dict | None, str | None]:
    """The lease and its ETag; no version when there is no lease, an unreadable one has a version but no lease."""
    try:
        response = client.get_object(Bucket=BUCKET, Key=key)
    except Exception:  # noqa: BLE001 (no lease)
        return None, None
    try:
        return json.loads(response["Body"].read()), response.get("ETag")
    except ValueError:
        return None, response.get("ETag")


def _read_lease(client, key: str) -> dict | None:
    try:
        return json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    except Exception:  # noqa: BLE001 (no lease, or unreadable: treated as free)
        return None


def _release_lease(client, base: str, owner: str) -> None:
    key = f"{base}/{WATCH_LEASE_FILE_NAME}"
    try:
        if json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read()).get("owner") == owner:
            client.delete_object(Bucket=BUCKET, Key=key)
    except Exception as error:  # noqa: BLE001 (the lease expires by itself)
        # No lease left (expired and taken over, or deleted): nothing to release.
        code = ((getattr(error, "response", None) or {}).get("Error") or {}).get("Code", "")
        if code in ("NoSuchKey", "404") or type(error).__name__ == "NoSuchKey":
            return
        print(f"lease not released: {error}")


def _mark_ended(client, base: str, owner: str, part: int, ending: str) -> None:
    body = {"owner": owner, "part": part, "ending": ending, "at": time.time()}
    try:
        client.put_object(Bucket=BUCKET, Key=f"{base}/{WATCH_ENDED_FILE_NAME}", Body=json.dumps(body).encode())
    except Exception as error:  # noqa: BLE001 (the next part only shows the same ending again)
        warn(f"end of the watch not recorded: {type(error).__name__}")


def _stop_if_an_earlier_part_ended(base: str, owner: str, part: int) -> None:
    """A later part of the same GitHub run ends green at once when an earlier part ended the run: that part shows
    the table, and a failed run shows one red part, not three."""
    if part <= 1:
        return
    try:
        ended = _read_lease(s3_client(), f"{base}/{WATCH_ENDED_FILE_NAME}") or {}
    except Exception:  # noqa: BLE001 (unreadable: this part watches as usual)
        return
    if ended.get("owner") == owner and int(ended.get("part", part)) < part:
        text = f"Part {ended['part']} of this watch ended the run ({ended.get('ending')}): its summary has the table."
        write_text_summary(f"## Evaluate on EDITO: watch\n\n{text}\n")
        sys.exit(0)


def _sweep_targets(edito, existing: set, manifest: dict, finished: bool) -> list[dict]:
    """The services of the jobs of a challenger to delete at the end of the watch, as jobs named after them: every
    service of a challenger that merged or failed for good, whatever its state (a leftover retry, a pod still pending
    for a challenger that no longer needs it), and the services of the other challengers whose pod is not live."""
    return [
        {**job, "name": name}
        for job in manifest["jobs"]
        for name in dict.fromkeys([*job.get("dead_names", []), job["name"]])
        if name in existing
        and not (name == job["name"] and job.get("service_deleted") == name)
        and (finished or name != job["name"] or read_service_state(edito, name) not in LIVE_STATES)
    ]


def _final_sweep(client, edito, base: str, rows: list[tuple[str, str, str]]) -> list[str]:
    """At the end of a watch (merged, ended or past its deadline), delete the services of the run that no longer
    compute anything, after saving their events: no later pass deletes them. Only the live pod of a challenger
    still running is kept. Returns the services of the run left in place."""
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
            except Exception as error:  # noqa: BLE001 (cleanup stays the safety net)
                status = type(error).__name__
            if status in DELETED:
                print(f"{target['name']}: ended with the run, service deleted after its events were saved")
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


def watch(arguments: argparse.Namespace) -> None:
    """Run a resume pass every few minutes, while holding the lease of the prefix, until every challenger has
    merged, the run has ended or is past its deadline, or this call has run ``--for-minutes``. A pass that launched
    jobs is followed by another after ``START_RECHECK_MINUTES``. A transient EDITO or S3 error (a failed read, a lost
    connection) only skips a pass; any other error stops the watch with its traceback. Ends with an error unless
    every challenger merged, or unless this part hands over to the next one (``--part`` below ``--parts``). Writes
    the state of each challenger to the summary."""
    base = dev_prefix(arguments.output_prefix)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        mask(os.environ.get(name, ""))
    interval, budget = 60 * float(arguments.interval_minutes), 60 * float(arguments.for_minutes)
    pass_seconds = 60 * PASS_MINUTES
    stop = time.monotonic() + budget
    owner = _watcher_id()
    _stop_if_an_earlier_part_ended(base, owner, int(arguments.part))
    client, edito, deadline, rows, state, ending = None, None, None, [], "open", None
    while ending is None:
        launched = 0
        try:
            client = client or s3_client()
            edito = edito or Edito(arguments.project, arguments.region)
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
                launched = _resume_pass(arguments, client, view, base, cap=MAX_RELAUNCHES)
                publish(client, base)
            else:
                warn(f"another watcher holds the lease of {base}/: this pass does nothing")
        except TRANSIENT_ERRORS as error:
            warn(f"watch pass skipped: {type(error).__name__}: {error}")
            traceback.print_exc()
        wait = 60 * START_RECHECK_MINUTES if launched else interval
        if ending is None and stop - time.monotonic() < max(wait, pass_seconds):
            ending = "handover" if int(arguments.part) < int(arguments.parts) else "time"
        if ending is None:
            time.sleep(wait)
    failures, scores, left = [], [], None
    if client is not None and edito is not None and ending in ("merged", "ended", "deadline"):
        try:
            left = _final_sweep(client, edito, base, rows)
        except Exception as error:  # noqa: BLE001 (cleanup stays the safety net)
            warn(f"services left at the end not deleted: {type(error).__name__}: {error}")
    if client is not None:
        _release_lease(client, base, owner)
        if ending != "handover":
            post_waiting(client, base, 0)
            _mark_ended(client, base, owner, int(arguments.part), ending)
        try:
            failures = failure_sections(failure_details(client, list_keys(client, base)))
        except Exception as error:  # noqa: BLE001 (the table is written without them)
            warn(f"failures not read: {type(error).__name__}")
        if ending in ("merged", "ended", "deadline"):
            scores = publish(client, base)
    watch_summary(base, rows, ending, failures, scores, left)
    print(f"watch: {WATCH_ENDINGS[ending]}")
    if ending not in ("merged", "handover"):
        sys.exit(WATCH_ENDINGS[ending])
