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
    FAILED_MARKER,
    MERGE_FAILED,
    dead_shard_reason,
    s3_client,
)
from edito_client import (
    LIVE_STATES,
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
    LAUNCH_FAILED,
    PLANNED_FILE_NAME,
    QUOTA_REFUSED,
    UNKNOWN,
    WAITING,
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
FAILURE_LOG_LINES = 20
CODE_FENCE = "`" * 3
STATE_LABELS = {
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
        f"Branch `{arguments.branch}`, project `{arguments.project}`, bucket `{BUCKET}`.",
        "",
        "| Challenger | Service | Mode | Start dates | State | Output prefix |",
        "|---|---|---|---|---|---|",
    ]
    for challenger, job in launched:
        inputs = job["inputs"]
        state = job.get("state", "")
        lines.append(
            f"| {challenger} | `{job['name']}` | {inputs['MODE']} | {starts_label(inputs)} "
            f"| {STATE_LABELS.get(state, state)} | `s3://{BUCKET}/{inputs['OUTPUT_PREFIX']}/` |"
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


def report(arguments: argparse.Namespace) -> None:
    """Write the merged scores files of the output prefix to the step summary, and list the jobs and merges that
    resume would launch again. The bucket is listed once."""
    base = dev_prefix(arguments.output_prefix)
    client = s3_client()
    listing = list_keys(client, base)
    manifests = read_manifests(client, listing)
    keys = merged_scores_keys(listing)
    header = f"## Evaluate on EDITO: report\n\n`s3://{BUCKET}/{base}/`, {len(keys)} challengers merged.\n\n"
    failed = sorted(key for key in listing if key.endswith("/" + FAILED_MARKER))
    if failed:
        timed_out = [key for key in failed if stopped_at_time_limit(client, key)]
        header += "Failed shards: " + ", ".join(f"`{key}`" for key in failed) + "\n\n"
        if timed_out:
            header += (
                "**Timed out at MAX_RUNTIME_HOURS** (not an evaluation failure, not relaunched at the same size): "
                + ", ".join(f"`{key}`" for key in timed_out)
                + ". timeout: rerun with more shards.\n\n"
            )
    edito = (
        Edito(arguments.project, arguments.region) if manifests or f"{base}/{PLANNED_FILE_NAME}" in listing else None
    )
    now = time.time()
    dead, beating_late, merges, relaunches, waiting = [], [], [], [], []
    for key, manifest, launched_at in manifests:
        relaunches += [f"`{job['name']}` {len(job['dead_names'])}" for job in manifest["jobs"] if job["dead_names"]]
        for job in unfinished_jobs(listing, manifest):
            if job.get("state") == WAITING:
                waiting.append(f"`{job['name']}`")
                continue
            state = read_service_state(edito, job["name"])
            if state not in LIVE_STATES:
                trace = job_trace(client, job)
                dead.append(f"`{job['name']}` (service {state}, no success object" + (f"; {trace})" if trace else ")"))
            elif state == "running" and job["inputs"].get("MODE") == "shard":
                reason = dead_shard_reason(client, BUCKET, job["inputs"]["OUTPUT_PREFIX"], now, launched_at)
                if reason:
                    beating_late.append(f"`{job['name']}` ({reason})")
        merge = merge_to_resume(listing, client, manifest, key)
        if merge:
            merges.append(f"`{key.rsplit('/', 1)[0]}` ({merge})")
    if dead:
        header += (
            "Jobs that ended without success: "
            + ", ".join(dead)
            + f". Run action `resume` with output prefix `{base}`: it launches them again now, even while their"
            " siblings run, then watches the run to its end.\n\n"
        )
    if beating_late:
        header += (
            "Running pods with a stopped heartbeat: "
            + ", ".join(beating_late)
            + ". Resume never touches a pending or running pod; delete the service on EDITO to have resume launch"
            " it again.\n\n"
        )
    if waiting:
        header += "Jobs waiting for room in the project quota (the watch launches them): " + ", ".join(waiting) + "\n\n"
    failures = failure_sections(failure_details(client, listing))
    if failures:
        header += "\n".join(failures) + "\n\n"
    if relaunches:
        header += "Relaunches per job (at start or by resume): " + ", ".join(relaunches) + "\n\n"
    if merges:
        header += (
            "Merges to run again: "
            + ", ".join(merges)
            + f". Run action `resume` with output prefix `{base}`: it launches a `MODE=merge` job, then watches"
            " the run.\n\n"
        )
    rows, state = run_state(client, edito, base) if edito is not None else ([], "empty")
    write_text_summary(header + _report_state(rows, state) + "\n".join(_scores_lines(manifests, keys)))
    ending = REPORT_ENDINGS[state]
    if state == "ended" or (state == "empty" and not keys):
        sys.exit(ending)
    print(ending)


REPORT_ENDINGS = {
    "merged": "Every challenger has merged: its scores files are below.",
    "open": "The run is still in progress: the table says what is merged and what still runs. Run `report` again"
    " once the watch has ended.",
    "ended": "The run has ended, but not every challenger merged: see the table and the failures. Action `resume`"
    " relaunches the jobs the watch gave up or that failed, then watches the run to its end.",
    "empty": "No run under this output prefix (no `_services.json`): check the output prefix, or the launch log.",
}


def merged_scores_keys(listing) -> list[str]:
    return sorted(key for key in listing if re.search(rf"/merged/[^/]+{re.escape(SCORES_SUFFIX)}$", key))


def _scores_lines(manifests, keys: list[str]) -> list[str]:
    """The merged scores files, and the dev website of the branch that the watch publishes them to."""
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


def _report_state(rows: list[tuple[str, str, str]], state: str) -> str:
    """The state of the run for the report: one line, then each challenger with its state (``run_state``)."""
    table = ["| Challenger | State | Results |", "|---|---|---|"] if rows else []
    table += [f"| `{challenger}` | {text} | `{path}` |" for challenger, text, path in rows]
    return "\n".join([REPORT_ENDINGS[state], "", *table, "", ""])


def failure_details(client, listing: dict[str, float]) -> list[dict]:
    """Each failed shard or merge of the listing: its challenger, its shard (``merge`` for a merge), the step it
    failed in, its marker message and the last ``FAILURE_LOG_LINES`` lines of its latest log tail, lines that may hold
    a secret hidden."""
    details = []
    for key in sorted(listing):
        folder = key.rsplit("/", 1)[0]
        if key.endswith("/" + FAILED_MARKER) and "/shards/" in folder:
            challenger, shard, logs = folder.split("/shards/")[0], folder.rsplit("/", 1)[1], f"{folder}/diagnostics/"
        elif key.endswith("/" + MERGE_FAILED):
            challenger, shard, logs = folder, "merge", f"{folder}/"
        else:
            continue
        message = marker_text(client, key)
        step = re.search(r"failed in stage (.+?):", message)
        tails = [tail for tail in listing if tail.startswith(logs) and tail.endswith("/log-tail.txt")]
        lines: list[str] = []
        if tails:
            latest = max(tails, key=lambda tail: listing[tail])
            try:
                text = client.get_object(Bucket=BUCKET, Key=latest)["Body"].read().decode(errors="replace")
                lines = text.splitlines()[-FAILURE_LOG_LINES:]
            except Exception as error:  # noqa: BLE001 (the marker is reported without its log)
                lines = [f"log tail not read: {type(error).__name__}"]
        details.append(
            {
                "key": key,
                "challenger": challenger.rsplit("/", 1)[-1],
                "shard": shard,
                "step": step.group(1) if step else "unknown",
                "message": without_secrets([message])[0] if message else "marker unread",
                "log": without_secrets(lines),
            }
        )
    return details


def failure_sections(details: list[dict]) -> list[str]:
    """Markdown lines that show each failure of ``failure_details``."""
    lines = []
    for detail in details:
        log = [line.replace(CODE_FENCE, "' ' '") for line in detail["log"]] or ["no log tail in diagnostics/"]
        lines += [
            "",
            f"**{detail['challenger']} {detail['shard']} failed** in step `{detail['step']}`: {detail['message']}",
            "",
            CODE_FENCE + "text",
            *log,
            CODE_FENCE,
        ]
    return ["", "### Failures", *lines] if lines else []


_REPORTED_FAILURES: set[str] = set()


def report_failures(client, listing: dict[str, float]) -> None:
    """Print each failure of the listing to the log once per process, as an error annotation on GitHub."""
    for detail in failure_details(client, listing):
        if detail["key"] in _REPORTED_FAILURES:
            continue
        _REPORTED_FAILURES.add(detail["key"])
        title = f"{detail['challenger']} {detail['shard']} failed in step {detail['step']}: {detail['message']}"
        print(f"::error::{title}" if on_github() else f"error: {title}", flush=True)
        print("\n".join(f"    {line}" for line in detail["log"]), flush=True)


WATCH_ENDINGS = {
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


def _cleanup_line(base: str, ending: str, left: list[str] | None) -> str:
    if ending == "empty":
        return "No service to delete."
    if ending in ("handover", "time"):
        return "The watch deletes the services of the ended jobs of this run as it goes."
    if left is None:
        return f"**The services of this run may not all be deleted**: run action `cleanup` on output prefix `{base}`."
    if left:
        names = ", ".join(f"`{name}`" for name in left)
        return f"**Services left in place**: {names}. Run action `cleanup` on output prefix `{base}` once they end."
    return "Every service of this run is deleted: no `cleanup` is needed."


def watch_summary(
    base: str,
    rows: list[tuple[str, str, str]],
    ending: str,
    failures: list[str] = (),
    scores: list[str] = (),
    left: list[str] | None = (),
) -> None:
    """The watch summary. ``left``: the services of the run still in place after the final sweep, None when the
    sweep did not run to its end."""
    lines = [
        "## Evaluate on EDITO: watch",
        "",
        WATCH_ENDINGS[ending],
        "",
        "| Challenger | State | Results |",
        "|---|---|---|",
        *(f"| `{challenger}` | {state} | `{path}` |" for challenger, state, path in rows),
        *failures,
        "",
        _cleanup_line(base, ending, left),
        f"Action `report` with output prefix `{base}` shows the state of the run again.",
        *scores,
    ]
    write_text_summary("\n".join(lines) + "\n")
