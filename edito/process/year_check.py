# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The full-year check of the "Evaluate year on EDITO" workflow: glo12 over the 52 start dates of the year, launched
and watched as the "Evaluate on EDITO" button does, under its own prefix of ``YEAR_CHECK_PREFIX_ROOT``, never
published.

``plan`` prints the output prefix, the watch deadline and the watch parts of a run. ``verdict`` reads the bucket once
the watch ended and gives one of three results: green when the merged scores equal the reference
(``tests/compare_scores.py`` rules), red when the code may be at fault (``failures``, a watch that stopped without
recording its end or ran out of parts, jobs that computed but did not merge, scores that differ), and not tested when
a job clearly did not run for a reason outside the code (``not_run_reason``: no room on EDITO within the waiting cap,
a launch refused by EDITO, a job whose attempts all died before computing). Not tested is a green job whose summary
starts with ``NOT_TESTED_LINE``, with a warning annotation.
"""

import argparse
import datetime
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edito_client import JOB_MEMORY_GIB  # noqa: E402
from edito_job import (  # noqa: E402
    DIAGNOSTICS_FOLDER,
    HEARTBEAT_MARKER,
    MERGE_FAILED,
    SETUP_FAILURE,
    heartbeat_prefix,
    s3_client,
)
from planning import (  # noqa: E402
    BUCKET,
    MINUTES_PER_START,
    REPOSITORY_DIRECTORY,
    YEAR_CHECK_PREFIX_ROOT,
    dev_prefix,
)
from report import write_text_summary  # noqa: E402
from run_state import (  # noqa: E402
    NOT_PUT,
    attempt_launched_at,
    failed_marker_of_attempt,
    list_keys,
    marker_text,
    merged_key,
    read_manifests,
    setup_stop,
    shard_failed,
    unfinished_jobs,
)
from watch import WATCH_ENDED_FILE_NAME  # noqa: E402

# The longest a pull request waits for room on EDITO before its check says not tested: the project quota is shared
# with the button runs, which always go first.
PULL_REQUEST_WAITING_HOURS = 24.0
# The daily run on main and a dispatch wait less: with the compute time, the hour the watch adds to the deadline, the
# plan and the verdict, the run takes 22.6 h at most, so it ends before the next daily run even when GitHub starts it
# more than 1 h late and the next one on time.
SCHEDULED_WAITING_HOURS = 19.0
# The 7 glo12 shards take about 1 h, 1.5 h on slow nodes: the watch deadline is the waiting cap plus this.
COMPUTE_HOURS = 2.0
# The watch stops this long after the deadline (``watch._run_deadline``).
WATCH_EXTRA_HOURS = 1.0
# Each watch part of evaluate-on-edito.yml watches ``--for-minutes`` this long, a GitHub job stopping at 6 h. A part is
# counted as ``WATCH_PART_COUNTED_MINUTES`` for its setup, the last pass that does not fit and the start of the next.
WATCH_PART_MINUTES = 320
WATCH_PART_COUNTED_MINUTES = 300
REFERENCE_SCORES = REPOSITORY_DIRECTORY / "assets" / "glo12_year.global.scores.json"
CHALLENGER = "glo12"
PASSED, FAILED, NOT_TESTED = "passed", "failed", "not tested"
NOT_TESTED_LINE = "NOT TESTED: the jobs did not run on EDITO"
GIGABYTES_PER_GIBIBYTE = 2**30 / 1e9
SHOWN_DIFFERENCES = 20
_EVALUATION_STAGES = ("oceanbench evaluate shard", "oceanbench evaluate")


def _compare_scores_module():
    specification = importlib.util.spec_from_file_location(
        "compare_scores", REPOSITORY_DIRECTORY / "tests" / "compare_scores.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def waiting_hours(event: str) -> float:
    return PULL_REQUEST_WAITING_HOURS if event == "pull_request" else SCHEDULED_WAITING_HOURS


# ``<YEAR_CHECK_PREFIX_ROOT>/pr-<number>/<run id>`` for a pull request, ``<YEAR_CHECK_PREFIX_ROOT>/<ref>/<run id>``
# otherwise.
def output_prefix(pull_request: str, ref: str, run_id: str) -> str:
    folder = f"pr-{pull_request}" if pull_request else re.sub(r"[^A-Za-z0-9._-]", "-", ref)
    return dev_prefix(f"{YEAR_CHECK_PREFIX_ROOT}/{folder}/{run_id}")


def deadline_hours(event: str) -> float:
    return waiting_hours(event) + COMPUTE_HOURS


# The parts of the watch, enough to follow the run until the watch stops at its deadline.
def watch_parts(event: str) -> list[int]:
    count = math.ceil((deadline_hours(event) + WATCH_EXTRA_HOURS) * 60 / WATCH_PART_COUNTED_MINUTES)
    return list(range(1, count + 1))


def _plan(arguments: argparse.Namespace) -> None:
    print(f"output_prefix={output_prefix(arguments.pull_request, arguments.ref, arguments.run_id)}")
    print(f"deadline_hours={deadline_hours(arguments.event):g}")
    print(f"watch_parts={json.dumps(watch_parts(arguments.event))}")


def _watch_ending(client, base: str, listing: dict[str, float]) -> str:
    key = f"{base}/{WATCH_ENDED_FILE_NAME}"
    if key not in listing:
        return ""
    return str(json.loads(client.get_object(Bucket=BUCKET, Key=key)["Body"].read()).get("ending", ""))


# Whether a failed marker with ``message`` may blame the code: any failure but a setup failure (an S3 or network error
# before computing, a failed clone or install), unless the same setup failure came twice (``setup_stop``: a broken
# install or a wrong commit), which the watch no longer relaunches.
def _blames_the_code(message: str, setup_failures: list[str]) -> bool:
    return not message.startswith(SETUP_FAILURE) or bool(setup_stop(message, setup_failures))


def _marker_line(client, key: str) -> str:
    return f"`{key}`: {marker_text(client, key) or 'no message'}"


# The failed marker of the merge that the last shard ran, when no merge job was launched (a merge job has its own).
def _merge_marker(client, listing: dict[str, float], key: str, manifest: dict) -> list[str]:
    marker = f"{key.rsplit('/', 1)[0]}/{MERGE_FAILED}"
    merge_jobs = [job for job in manifest["jobs"] if job["inputs"].get("MODE") == "merge"]
    if merge_jobs or marker not in listing:
        return []
    message = marker_text(client, marker)
    return [_marker_line(client, marker)] if _blames_the_code(message, manifest.get("merge_setup_failures", [])) else []


# The attempts of the job that died after they started computing, with no failed marker (a crash of the process, an
# out of memory kill or a lost node): the relaunches that count, less those that followed a setup failure.
def _deaths_while_computing(job: dict) -> int:
    return max(0, job.get("relaunches", 0) - len(job.get("setup_failures", [])))


# The merge jobs that the watch launched for another reason than a setup failure: a merge that stalled or ran out of
# the time of the last shard.
def _merge_relaunches(manifest: dict) -> int:
    merges = [job for job in manifest["jobs"] if job["inputs"].get("MODE") == "merge"]
    return max(0, len(merges) - len(manifest.get("merge_setup_failures", [])))


# The signs that the code may be at fault, ambiguous ones included: a failed marker of the current attempt of a job or
# of the merge (``_blames_the_code``), a job that died while computing, a merge launched again for any other reason
# than a setup failure (a merge that stalled or ran out of the time of the last shard). Setup failures that a relaunch
# got past, attempts that died before computing and jobs that waited for room are not signs of the code.
def failures(client, listing: dict[str, float], manifests: list) -> list[str]:
    jobs = [job for _key, manifest, _time in manifests for job in manifest["jobs"]]
    markers = [
        _marker_line(client, failed_marker_of_attempt(listing, job))
        for job in jobs
        if shard_failed(listing, job, client)
    ]
    merge_markers = [
        line for key, manifest, _time in manifests for line in _merge_marker(client, listing, key, manifest)
    ]
    deaths = [
        f"`{job['name']}` died {_deaths_while_computing(job)} time(s) while computing (crash, out of memory, lost node)"
        for job in jobs
        if _deaths_while_computing(job)
    ]
    merges = [
        f"`{key.rsplit('/', 1)[0]}`: the merge was launched again {_merge_relaunches(manifest)} time(s), not after a"
        " setup failure"
        for key, manifest, _time in manifests
        if _merge_relaunches(manifest)
    ]
    return [*markers, *merge_markers, *deaths, *merges]


def _computed(listing: dict[str, float], job: dict, manifest: dict) -> bool:
    folder = heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    return listing.get(f"{folder}/{HEARTBEAT_MARKER}", -1.0) >= attempt_launched_at(job, manifest)


# Why an unfinished job clearly did not run for a reason outside the code, or '': never put on EDITO (no room, refused
# for the quota, a launch error of EDITO), put only after ``waiting`` hours, or put but never computing (no node, or
# every attempt died before computing: a failed clone, a setup failure that did not repeat).
def not_run_reason(listing: dict[str, float], job: dict, manifest: dict, waiting: float) -> str:
    if job.get("state") in NOT_PUT:
        return str(job["state"])
    if attempt_launched_at(job, manifest) > float(manifest["launched_at"]) + 3600 * waiting:
        return f"put on EDITO only after {waiting:g} h"
    if not _computed(listing, job, manifest):
        deaths = job.get("start_deaths", 0) + len(job.get("setup_failures", []))
        return "never computed" + (f", {deaths} attempt(s) died before computing" if deaths else "")
    return ""


# The unfinished jobs that did not run, each with its ``not_run_reason``.
def jobs_not_run(listing: dict[str, float], manifests: list, waiting: float) -> list[str]:
    return [
        f"`{job['name']}`: {reason}"
        for _key, manifest, _time in manifests
        for job in unfinished_jobs(listing, manifest)
        for reason in [not_run_reason(listing, job, manifest, waiting)]
        if reason
    ]


def _differences(client, merged: str, reference: Path) -> list[str]:
    scores = json.loads(client.get_object(Bucket=BUCKET, Key=merged)["Body"].read())
    return _compare_scores_module().scores_differences(json.loads(reference.read_text("utf-8")), scores)


# The result and its reasons, from the bucket alone: the GitHub jobs of the run may have failed or been skipped.
def verdict(client, base: str, waiting: float, reference: Path) -> tuple[str, list[str]]:
    listing = list_keys(client, base)
    manifests = read_manifests(client, listing)
    if not manifests:
        return FAILED, ["No job was launched: see the launch job of the run."]
    found = failures(client, listing, manifests)
    if found:
        return FAILED, found
    merged = [merged_key(key, manifest) for key, manifest, _time in manifests]
    if all(key in listing for key in merged):
        differences = [line for key in merged for line in _differences(client, key, reference)]
        if differences:
            shown = differences[:SHOWN_DIFFERENCES]
            more = [f"and {len(differences) - len(shown)} more"] if len(differences) > len(shown) else []
            return FAILED, [f"The scores differ from `{reference.name}` in {len(differences)} place(s):", *shown, *more]
        return PASSED, [f"The full-year {CHALLENGER} scores equal `{reference.name}`."]
    ending = _watch_ending(client, base, listing)
    if ending in ("", "empty"):
        return FAILED, ["The watch stopped without recording its end: see the watch jobs of the run."]
    if ending == "time":
        return FAILED, ["The watch ran out of parts before the deadline of the run: see the watch jobs of the run."]
    not_run = jobs_not_run(listing, manifests, waiting)
    if not_run:
        return NOT_TESTED, [f"Jobs that did not run within {waiting:g} h of the launch:", *not_run]
    return FAILED, [f"The jobs computed but did not merge before the deadline (watch ending `{ending}`)."]


def _heartbeat_lines(client, listing: dict[str, float], folder: str) -> list[list[str]]:
    keys = [
        key
        for key in sorted(listing)
        if key.startswith(f"{folder}/{DIAGNOSTICS_FOLDER}/") and key.rsplit("/", 1)[-1].startswith("heartbeat")
    ]
    texts = [client.get_object(Bucket=BUCKET, Key=key)["Body"].read().decode("utf-8", "replace") for key in keys]
    return [line.split("\t") for text in texts for line in text.splitlines() if line.count("\t") >= 4]


def _epoch(text: str) -> float:
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc).timestamp()


# Peak memory of the job and its minutes of evaluation per start date, from its heartbeat histories (one line every
# 5 min, so the minutes are within 5 min over the shard).
def job_usage(client, listing: dict[str, float], job: dict) -> tuple[float | None, float | None]:
    lines = _heartbeat_lines(
        client, listing, heartbeat_prefix(job["inputs"].get("MODE", ""), job["inputs"]["OUTPUT_PREFIX"])
    )
    peaks = [float(line[4].split()[0]) for line in lines if line[4].split()]
    evaluating = [_epoch(line[0]) for line in lines if line[2] in _EVALUATION_STAGES]
    starts = len([date for date in job["inputs"].get("START_DATES", "").split(",") if date])
    minutes = (max(evaluating) - min(evaluating)) / 60 / starts if len(evaluating) > 1 and starts else None
    return (max(peaks) if peaks else None), minutes


def _usage_lines(client, listing: dict[str, float], manifests: list) -> list[str]:
    memory_limit = JOB_MEMORY_GIB * GIGABYTES_PER_GIBIBYTE
    minutes_limit = MINUTES_PER_START[CHALLENGER]
    rows = [
        (job["name"], *job_usage(client, listing, job))
        for _key, manifest, _time in manifests
        for job in manifest["jobs"]
        if job["inputs"].get("MODE") != "merge"
    ]

    def cell(value, limit, unit):
        if value is None:
            return "not measured"
        return f"{value:.1f} {unit}" + (" **over the limit**" if value > limit else "")

    return [
        "",
        f"| Job | Peak memory (limit {memory_limit:.1f} GB) | Minutes per start date (planned {minutes_limit:g}) |",
        "| --- | --- | --- |",
        *[
            f"| `{name}` | {cell(peak, memory_limit, 'GB')} | {cell(minutes, minutes_limit, 'min')} |"
            for name, peak, minutes in rows
        ],
    ]


def _first_line(result: str, reasons: list[str]) -> str:
    if result == NOT_TESTED:
        return NOT_TESTED_LINE
    return f"{'PASSED' if result == PASSED else 'FAILED'}: {reasons[0]}"


def _set_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as output:
            output.write(f"{name}={value}\n")


def _verdict(arguments: argparse.Namespace) -> None:
    client = s3_client()
    base = dev_prefix(arguments.output_prefix)
    result, reasons = verdict(client, base, waiting_hours(arguments.event), Path(arguments.reference))
    first = _first_line(result, reasons)
    annotation = {PASSED: "notice", FAILED: "error", NOT_TESTED: "warning"}[result]
    print(f"::{annotation} title=Year check::{first}")
    listing = list_keys(client, base)
    usage = _usage_lines(client, listing, read_manifests(client, listing)) if listing else []
    details = reasons if result == NOT_TESTED else reasons[1:]
    lines = [first, "", *[f"- {line}" for line in details], "", f"Output prefix: `s3://{BUCKET}/{base}/`", *usage]
    write_text_summary("\n".join(lines) + "\n")
    _set_output("result", result)
    if result == FAILED:
        sys.exit(1)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="print the output prefix and the watch deadline, for GITHUB_OUTPUT")
    plan.add_argument("--event", required=True, help="the GitHub event that started the run")
    plan.add_argument("--pull-request", default="", help="the pull request number, empty for another event")
    plan.add_argument("--ref", required=True, help="the branch of the run")
    plan.add_argument("--run-id", required=True, help="run number and attempt of this workflow run")
    check = commands.add_parser("verdict", help="say whether the run passed, failed or was not tested")
    check.add_argument("--output-prefix", required=True)
    check.add_argument("--event", required=True, help="the GitHub event that started the run")
    check.add_argument("--reference", default=str(REFERENCE_SCORES), help="the expected scores file")
    return parser


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    arguments = _parser().parse_args()
    if arguments.command == "plan":
        _plan(arguments)
    else:
        _verdict(arguments)


if __name__ == "__main__":
    main()
