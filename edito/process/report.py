# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The summaries and reports of a run: launch summary, report action, failures, watch summary."""

import argparse
import os
import re
import sys
import time

from edito_job import (
    DIAGNOSTICS_FOLDER,
    EVALUATE_TIMEOUT_ADVICE,
    FAILED_MARKER,
    MERGE_FAILED,
    dead_shard_reason,
    heartbeat_prefix,
    s3_client,
)
from edito_client import (
    LIVE_STATES,
    PROJECT,
    Edito,
    on_github,
    read_service_state,
    without_secrets,
)
from planning import (
    BUCKET,
    dev_prefix,
    starts_label,
)
from publish import SCORES_SUFFIX, quick_test, reports_prefix, site_url
from run_state import (
    STORE_ERRORS,
    LAUNCH_FAILED,
    PLANNED_FILE_NAME,
    QUOTA_REFUSED,
    UNKNOWN,
    WAITING,
    failed_marker_key,
    failed_marker_of_attempt,
    job_trace,
    list_keys,
    marker_text,
    merge_to_resume,
    read_manifests,
    run_state,
    stopped_at_time_limit,
    unfinished_jobs,
)


# Lines of the log tail of a failed shard or merge written to the summary and the log.
_FAILURE_LOG_LINES = 20
_TRACEBACK_START = "Traceback (most recent call last):"
# The time a job log line starts with, and the last line of a Python traceback.
_LOG_TIME_PREFIX = re.compile(r"^\[[^\]]*\] ")
_EXCEPTION_LINE = re.compile(r"(?:[A-Za-z_]\w*\.)*[A-Z]\w*[a-z]\w*(?:: .*)?")
_CODE_FENCE = "`" * 3
_STATE_LABELS = {
    "": "launched, the watch follows it",
    UNKNOWN: "launch call failed, the service may exist, the watch reads it",
    QUOTA_REFUSED: "refused for the quota, the watch launches it again",
    LAUNCH_FAILED: "launch failed, the watch launches it again",
    WAITING: "waiting for room in the project quota, the watch launches it",
}


def write_text_summary(text: str) -> None:
    print(text)
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as file:
            file.write(text)


def write_launch_summary(arguments, challengers, launched, refused) -> None:
    lines = [
        "## Evaluate on EDITO",
        "",
        f"Branch `{arguments.branch}`, project `{PROJECT}`, bucket `{BUCKET}`.",
        "",
        "| Challenger | Service | Mode | Start dates | State | Output prefix |",
        "|---|---|---|---|---|---|",
    ]
    for challenger, job in launched:
        inputs = job["inputs"]
        state = job.get("state", "")
        lines.append(
            f"| {challenger} | `{job['name']}` | {inputs['MODE']} | {starts_label(inputs)} "
            f"| {_STATE_LABELS.get(state, state)} | `s3://{BUCKET}/{inputs['OUTPUT_PREFIX']}/` |"
        )
    for challenger, reason in refused:
        lines.append(f"| {challenger} | not launched: {reason} | | | | |")
    waiting = [job["name"] for _, job in launched if job.get("state") in (QUOTA_REFUSED, WAITING)]
    if waiting:
        lines += [
            "",
            f"**{len(waiting)} job(s) wait for the project quota.** The launch starts only the jobs that fit in the"
            " room free in the project quota (other people's jobs count); the watch launches the others as room frees,"
            " sharing it evenly with the other runs that wait.",
        ]
    lines += [
        "",
        "The scores file of each challenger ends up under `<output prefix>/<challenger>/merged/`.",
        "The watch job of this workflow run follows the jobs, relaunches the dead ones, deletes their services,"
        " publishes the scores of each challenger to the dev website of the branch as it merges (not for a quick"
        " test: its scores would replace the full-year ones) and ends its summary with the link of the website.",
    ]
    write_text_summary("\n".join(lines) + "\n")


def _failed_shards_text(client, listing: dict[str, float]) -> str:
    stale = _stale_markers(client, listing)
    failed = sorted(key for key in listing if key.endswith("/" + FAILED_MARKER) and key not in stale)
    shards = [key for key in failed if "/shards/" in key]
    evaluate_jobs = [key for key in failed if key not in shards]
    return _failed_markers_text(client, "Failed shards", shards, "rerun with more shards") + _failed_markers_text(
        client, "Failed evaluate jobs (a quick test, or a run in one job)", evaluate_jobs, EVALUATE_TIMEOUT_ADVICE
    )


def _failed_markers_text(client, title: str, failed: list[str], advice: str) -> str:
    if not failed:
        return ""
    timed_out = [key for key in failed if stopped_at_time_limit(client, key)]
    text = f"{title}: " + ", ".join(f"`{key}`" for key in failed) + "\n\n"
    if not timed_out:
        return text
    return text + (
        "**Timed out at MAX_RUNTIME_HOURS** (not an evaluation failure, not relaunched at the same size): "
        + ", ".join(f"`{key}`" for key in timed_out)
        + f". timeout: {advice}.\n\n"
    )


# What the report says of an unfinished job: ``dead`` (its service ended without success), ``beating late`` (a
# running shard whose heartbeat stopped), ``waiting`` (for room in the quota), or None.
def _unfinished_job_finding(client, edito, job: dict, now: float, launched_at: float) -> tuple[str, str] | None:
    if job.get("state") == WAITING:
        return "waiting", f"`{job['name']}`"
    state = read_service_state(edito, job["name"])
    if state not in LIVE_STATES:
        trace = job_trace(client, job)
        return "dead", f"`{job['name']}` (service {state}, no success object" + (f"; {trace})" if trace else ")")
    if state == "running" and job["inputs"].get("MODE") == "shard":
        reason = dead_shard_reason(client, BUCKET, job["inputs"]["OUTPUT_PREFIX"], now, launched_at)
        if reason:
            return "beating late", f"`{job['name']}` ({reason})"
    return None


def _job_findings(client, edito, listing: dict[str, float], manifests: list) -> dict[str, list[str]]:
    now = time.time()
    findings = {"dead": [], "beating late": [], "merges": [], "relaunches": [], "waiting": []}
    for key, manifest, launched_at in manifests:
        findings["relaunches"] += [
            f"`{job['name']}` {len(job['dead_names'])}" for job in manifest["jobs"] if job["dead_names"]
        ]
        for job in unfinished_jobs(listing, manifest):
            finding = _unfinished_job_finding(client, edito, job, now, launched_at)
            if finding:
                findings[finding[0]].append(finding[1])
        merge = merge_to_resume(listing, client, manifest, key)
        if merge:
            findings["merges"].append(f"`{key.rsplit('/', 1)[0]}` ({merge})")
    return findings


def _findings_text(base: str, findings: dict[str, list[str]], failures: list[str]) -> str:
    resume = f"Run action `resume` with output prefix `{base}`:"
    paragraphs = [
        findings["dead"]
        and "Jobs that ended without success: "
        + ", ".join(findings["dead"])
        + f". {resume} it launches them again now, even while their siblings run, then watches the run to its end.",
        findings["beating late"]
        and "Running pods with a stopped heartbeat: "
        + ", ".join(findings["beating late"])
        + ". Resume never touches a pending or running pod; delete the service on EDITO to have resume launch"
        " it again.",
        findings["waiting"]
        and "Jobs waiting for room in the project quota (the watch launches them): " + ", ".join(findings["waiting"]),
        failures and "\n".join(failures),
        findings["relaunches"] and "Relaunches per job (at start or by resume): " + ", ".join(findings["relaunches"]),
        findings["merges"]
        and "Merges to run again: "
        + ", ".join(findings["merges"])
        + f". {resume} it launches a `MODE=merge` job, then watches the run.",
    ]
    return "".join(f"{paragraph}\n\n" for paragraph in paragraphs if paragraph)


# Write the merged scores files of the output prefix to the step summary, and list the jobs and merges that
# resume would launch again. The bucket is listed once.
def report(arguments: argparse.Namespace) -> None:
    base = dev_prefix(arguments.output_prefix)
    client = s3_client()
    listing = list_keys(client, base)
    manifests = read_manifests(client, listing)
    keys = _merged_scores_keys(listing)
    failed_shards = _failed_shards_text(client, listing)
    edito = Edito() if manifests or f"{base}/{PLANNED_FILE_NAME}" in listing else None
    findings = _job_findings(client, edito, listing, manifests)
    header = (
        f"## Evaluate on EDITO: report\n\n`s3://{BUCKET}/{base}/`, {len(keys)} challengers merged.\n\n"
        + failed_shards
        + _findings_text(base, findings, failure_sections(failure_details(client, listing)))
    )
    rows, state = run_state(client, edito, base) if edito is not None else ([], "empty")
    write_text_summary(header + _report_state(rows, state) + "\n".join(_scores_lines(manifests, keys)))
    # The summary already holds the ending: the exit only sets the status, so the log shows the ending once.
    if state == "ended" or (state == "empty" and not keys):
        sys.stdout.flush()
        sys.exit(1)


_REPORT_ENDINGS = {
    "merged": "Every challenger has merged: its scores files are below.",
    "open": "The run is still in progress: the table says what is merged and what still runs. Run `report` again"
    " once the watch has ended.",
    "ended": "The run has ended, but not every challenger merged: see the table and the failures. Action `resume`"
    " relaunches the jobs the watch gave up or that failed, then watches the run to its end.",
    "empty": "No run under this output prefix (no `_services.json`): check the output prefix, or the launch log.",
}


def _merged_scores_keys(listing) -> list[str]:
    return sorted(key for key in listing if re.search(rf"/merged/[^/]+{re.escape(SCORES_SUFFIX)}$", key))


# The merged scores files, and the dev website of the branch that the watch publishes them to.
def _scores_lines(manifests, keys: list[str]) -> list[str]:
    lines = [f"- `s3://{BUCKET}/{key}`" for key in keys]
    branches = {manifest["jobs"][0].get("branch", "") for _, manifest, _ in manifests}
    branch = branches.pop() if len(branches) == 1 else ""
    quick = any(quick_test(manifest) for _, manifest, _ in manifests)
    if keys and branch and reports_prefix(branch) and not quick:
        lines += [
            "",
            f"The watch publishes them to `s3://{BUCKET}/{reports_prefix(branch)}/`, read by the dev website of the"
            f" branch: {site_url(branch)}",
        ]
    return ["### Scores", "", *lines, ""] if lines else []


# A row of the state table: the challenger by its name (its folder holds it last), its state and its results.
def _state_row(row: tuple[str, str, str]) -> str:
    folder, state, path = row
    return f"| `{folder.rsplit('/', 1)[-1]}` | {state} | `{path}` |"


# The state of the run for the report: one line, then each challenger with its state (``run_state``).
def _report_state(rows: list[tuple[str, str, str]], state: str) -> str:
    table = ["| Challenger | State | Results |", "|---|---|---|"] if rows else []
    table += [_state_row(row) for row in rows]
    return "\n".join([_REPORT_ENDINGS[state], "", *table, "", ""])


# The last line of the last Python traceback of the log lines, the type and message of the exception that ended it,
# or '' when the lines hold no complete traceback.
def _exception_line(lines: list[str]) -> str:
    plain = [_LOG_TIME_PREFIX.sub("", line).rstrip() for line in lines]
    starts = [index for index, line in enumerate(plain) if line == _TRACEBACK_START]
    if not starts:
        return ""
    return next((line for line in plain[starts[-1] + 1 :] if _EXCEPTION_LINE.fullmatch(line)), "")


# The last ``_FAILURE_LOG_LINES`` lines of the log tail at ``key`` and the ``_exception_line`` of the whole tail, lines
# that may hold a secret hidden.
def _log_tail(client, key: str) -> tuple[list[str], str]:
    try:
        lines = client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode(errors="replace").splitlines()
    except STORE_ERRORS as error:  # the failure is reported without its log
        return [f"log tail not read: {type(error).__name__}"], ""
    exception = _exception_line(lines)
    return without_secrets(lines[-_FAILURE_LOG_LINES:]), without_secrets([exception])[0] if exception else ""


# Each failed shard, evaluate job (a quick test runs one) or merge of the listing: its challenger, its shard
# (``evaluate job`` or ``merge``), the job of its latest log tail, the step it failed in, its marker message, the
# ``_exception_line`` and the last ``_FAILURE_LOG_LINES`` lines of that log tail, lines that may hold a secret hidden.
# A marker left by an earlier attempt of a job that was relaunched since is not a failure of the run
# (``_stale_markers``).
def failure_details(client, listing: dict[str, float]) -> list[dict]:
    details = []
    stale = _stale_markers(client, listing)
    for key in sorted(listing):
        folder = key.rsplit("/", 1)[0]
        if key in stale:
            continue
        if key.endswith("/" + FAILED_MARKER) and "/shards/" in folder:
            challenger, shard = folder.split("/shards/")[0], folder.rsplit("/", 1)[1]
            logs = f"{folder}/{DIAGNOSTICS_FOLDER}/"
        elif key.endswith("/" + FAILED_MARKER) and folder.endswith("/" + heartbeat_prefix("evaluate", "merged")):
            # An evaluate job writes its failed marker in its heartbeat prefix, next to its diagnostics.
            challenger = folder.removesuffix("/" + heartbeat_prefix("evaluate", "merged"))
            shard, logs = "evaluate job", f"{folder}/{DIAGNOSTICS_FOLDER}/"
        elif key.endswith("/" + MERGE_FAILED):
            merge_logs = heartbeat_prefix("merge", f"{folder}/merged")
            challenger, shard, logs = folder, "merge", f"{merge_logs}/{DIAGNOSTICS_FOLDER}/"
        else:
            continue
        message = marker_text(client, key)
        step = re.search(r"failed in stage (.+?):", message)
        tails = [tail for tail in listing if tail.startswith(logs) and tail.endswith("/log-tail.txt")]
        latest = max(tails, key=lambda tail: listing[tail]) if tails else ""
        lines, exception = _log_tail(client, latest) if latest else ([], "")
        details.append(
            {
                "key": key,
                "challenger": challenger.rsplit("/", 1)[-1],
                "shard": shard,
                "job": latest[len(logs) :].split("/")[0] if latest else "",
                "step": step.group(1) if step else "unknown",
                "message": without_secrets([message])[0] if message else "marker unread",
                "exception": exception,
                "log": lines,
            }
        )
    return details


# The failure of a ``failure_details`` entry: the exception line of its log tail, else its marker message.
def _failure_title(detail: dict) -> str:
    return detail["exception"] or detail["message"]


# Markdown lines that show each failure of ``failure_details``.
def failure_sections(details: list[dict]) -> list[str]:
    lines = []
    for detail in details:
        log = [line.replace(_CODE_FENCE, "' ' '") for line in detail["log"]] or ["no log tail in diagnostics/"]
        failed_job = f"{detail['challenger']} {detail['shard']} failed"
        (title,) = without_secrets([f"**{failed_job}** in step `{detail['step']}`: {_failure_title(detail)}"])
        lines += [
            "",
            title,
            "",
            _CODE_FENCE + "text",
            *log,
            _CODE_FENCE,
        ]
    return ["", "### Failures", *lines] if lines else []


_REPORTED_FAILURES: set[str] = set()


# The failed markers of the listing that an earlier attempt wrote before its job was relaunched: a relaunched shard
# clears its folder only once its pod starts, and a resume relaunches a failed job without deleting its marker.
def _stale_markers(client, listing: dict[str, float]) -> set[str]:
    jobs = [job for _key, manifest, _launched_at in read_manifests(client, listing) for job in manifest["jobs"]]
    return {
        failed_marker_key(job)
        for job in jobs
        if failed_marker_key(job) in listing and not failed_marker_of_attempt(listing, job)
    }


# One line for a failure of ``failure_details``: its job, challenger, shard, step and exception, secrets hidden.
def _failure_line(detail: dict) -> str:
    job = f"{detail['job']}: " if detail["job"] else ""
    return f"{job}{detail['challenger']} {detail['shard']} {failed_in_step(detail)}"


# ``failed in step <step>: <exception>`` for a failure of ``failure_details``, secrets hidden.
def failed_in_step(detail: dict) -> str:
    (text,) = without_secrets([f"failed in step {detail['step']}: {_failure_title(detail)}"])
    return text


# Print each failure of the listing to the log once per process, as an error annotation on GitHub: one line with its
# job and the exception line of its log tail, then the last lines of that log tail.
def report_failures(client, listing: dict[str, float]) -> None:
    for detail in failure_details(client, listing):
        if detail["key"] in _REPORTED_FAILURES:
            continue
        _REPORTED_FAILURES.add(detail["key"])
        title = _failure_line(detail)
        print(f"::error::{title}" if on_github() else f"error: {title}", flush=True)
        print("\n".join(f"    {line}" for line in detail["log"]), flush=True)


_WATCH_ENDINGS = {
    "merged": "Every challenger has merged.",
    "ended": "The run has ended, but not every challenger merged: see the table. Action `resume` relaunches"
    " the jobs the watch gave up or that failed, then watches the run to its end.",
    "empty": "No run under this output prefix (no `_services.json`): check the output prefix, or the launch log.",
    "deadline": "The run is past its deadline (first launch plus deadline_hours, 48 h by default, plus 1 h) with jobs"
    " unfinished: see the table. To go on, run action `watch` on this output prefix with a larger deadline_hours.",
    "handover": "This part of the watch reached its time: the next part goes on.",
    "time": "The last part of the watch reached its time with jobs unfinished: run action `watch` on this output"
    " prefix to go on.",
}


# ``not_deleted``: the services whose last delete failed, with its status. Those no longer listed on EDITO may
# have left Kubernetes objects behind.
def _cleanup_line(base: str, ending: str, left: list[str] | None, not_deleted: dict[str, str]) -> str:
    if ending == "empty":
        return "No service to delete."
    if ending in ("handover", "time"):
        return "The watch deletes the services of the ended jobs of this run as it goes."
    if left is None:
        return f"**The services of this run may not all be deleted**: run action `cleanup` on output prefix `{base}`."
    unlisted = ", ".join(f"`{name}` ({status})" for name, status in not_deleted.items() if name not in left)
    remains = (
        f" Deleting {unlisted} failed: EDITO no longer lists it, but Kubernetes objects of it may remain, which"
        " the workflow cannot see or delete."
        if unlisted
        else ""
    )
    if left:
        names = ", ".join(f"`{name}`" for name in left)
        return (
            f"**Services left in place**: {names}. Run action `cleanup` on output prefix `{base}` once they end."
            + remains
        )
    if remains:
        return "No service of this run is left on EDITO." + remains
    return "Every service of this run is deleted: no `cleanup` is needed."


# The watch summary. ``left``: the services of the run still in place after the final sweep, None when the
# sweep did not run to its end. ``not_deleted``: the services whose last delete failed, with its status.
def watch_summary(
    base: str,
    rows: list[tuple[str, str, str]],
    ending: str,
    failures: list[str] = (),
    scores: list[str] = (),
    left: list[str] | None = (),
    not_deleted: dict[str, str] | None = None,
) -> None:
    lines = [
        "## Evaluate on EDITO: watch",
        "",
        _WATCH_ENDINGS[ending],
        "",
        "| Challenger | State | Results |",
        "|---|---|---|",
        *(_state_row(row) for row in rows),
        *failures,
        "",
        _cleanup_line(base, ending, left, not_deleted or {}),
        f"Action `report` with output prefix `{base}` shows the state of the run again.",
        *scores,
    ]
    write_text_summary("\n".join(lines) + "\n")
