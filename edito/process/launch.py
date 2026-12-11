# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Launch OceanBench evaluations as EDITO "generic process" jobs, for the "Evaluate on EDITO" workflow.

For each challenger: one ``MODE=shard`` job per shard of start dates. Each shard writes its done marker, then reads
those of its siblings: the last one to finish wins the merge claim, merges the shards into the scores file of the
challenger, in the same job. A challenger in one shard runs as one ``MODE=evaluate`` job. ``launch``
only creates the jobs that fit in the project quota and returns. ``watch`` launches the others, relaunches the jobs
that die (at start or later) and deletes the services of finished jobs.

``report`` lists the merged scores files of an output prefix and the dead jobs. ``resume`` launches again
every job of an output prefix that has no success object and whose service has ended or is gone (Kubernetes first
starts a new pod for a pod that failed with nothing recorded, up to ``JOB_BACKOFF_LIMIT`` times), even while its
siblings run, and a merge as a ``MODE=merge`` job once every shard is done and no job of the challenger is live. A
pending or running pod is never relaunched, whatever its heartbeat. ``cleanup`` deletes the services of an output
prefix that succeeded, and keeps the failed ones so their logs stay visible. With ``--cancelled`` and ``--run-id`` it
deletes every service of that run.

Environment: ``EDITO_OFFLINE_TOKEN`` (EDITO account of project-oceanbench), ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, ``AWS_S3_ENDPOINT``, ``AWS_DEFAULT_REGION`` (of the bucket: the jobs write with these),
``COPERNICUSMARINE_SERVICE_USERNAME`` and ``COPERNICUSMARINE_SERVICE_PASSWORD``. No secret is ever printed: on
GitHub Actions the access token is masked as soon as it is received.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edito_job import (  # noqa: E402
    key_exists,
    s3_client,
)
from edito_client import (  # noqa: E402
    DELETED,
    JOB_CPU_COUNT,
    JOB_MEMORY_GIB,
    Edito,
    delete_service,
    mask,
    read_service_state,
)
from planning import (  # noqa: E402
    BUCKET,
    DEFAULT_MIXED_LAYER_DEPTH_STORE,
    DEFAULT_MINUTES_PER_START,
    DEFAULT_REPOSITORY,
    dev_prefix,
    launch_prefix,
    plan,
    run_prefix,
    unmeasured_challengers,
)
from run_state import (  # noqa: E402
    TRANSIENT_ERRORS,
    LAUNCH_FAILED,
    UNKNOWN,
    WAITING,
    add_planned,
    claim_prefix,
    list_keys,
    merged_key,
    post_waiting,
    read_manifests,
    write_manifest,
)
from job_launch import (  # noqa: E402
    put_job,
    room_now,
    wave_pause,
)
from report import (  # noqa: E402
    report,
    write_launch_summary,
    write_text_summary,
)
from watch import (  # noqa: E402
    resume,
    watch,
)


def _warn_unmeasured(challengers: list[dict]) -> None:
    unmeasured = unmeasured_challengers([entry["challenger"] for entry in challengers])
    if unmeasured:
        write_text_summary(
            f"Warning: no measured time per start date for {', '.join(unmeasured)}: its shards are planned at"
            f" {DEFAULT_MINUTES_PER_START:g} min per start date (edito/process/planning.py MINUTES_PER_START).\n\n"
        )


def _check_one_job_fits(edito: Edito) -> None:
    quota_cpu, quota_memory = edito.quota()
    if JOB_CPU_COUNT > quota_cpu + 1e-9 or JOB_MEMORY_GIB > quota_memory + 1e-9:
        sys.exit(
            f"One job needs {JOB_CPU_COUNT} CPU and {JOB_MEMORY_GIB:.0f} GiB, more than the whole project quota"
            f" ({quota_cpu:g} CPU, {quota_memory:.0f} GiB): it could never start"
        )


# Why a challenger is not launched ('' when it is): a service of its jobs exists, or its prefix is not empty or claimed.
# The claim is taken here, and the prefix added to the planned ones of the run once claimed: a prefix that another run
# holds never enters this run's list.
def _refusal(client, arguments: argparse.Namespace, entry: dict, existing: set) -> str:
    clashes = [job["name"] for job in entry["jobs"] if job["name"] in existing]
    if clashes:
        return f"services already exist: {', '.join(clashes)}"
    if not claim_prefix(client, entry["prefix"], arguments.run_id):
        return f"s3://{BUCKET}/{entry['prefix']}/ is not empty or claimed"
    add_planned(client, dev_prefix(arguments.output_prefix), [entry["prefix"]])
    return ""


# Launch the jobs of a claimed challenger while ``room`` holds them. Returns the jobs launched and those left waiting
# for room.
def _launch_jobs(arguments, client, edito, entry: dict, room: int, already: int) -> tuple[list, list]:
    launched, waiting = [], []
    for job in entry["jobs"]:
        if already + len(launched) >= room:
            # No room in the project quota: the watch launches it once jobs end, ours or others'.
            job["state"] = WAITING
            waiting.append((entry["challenger"], job))
            continue
        wave_pause(arguments, already + len(launched))
        # A PUT that raises may still have created the service: counted as an attempt that exists. The manifest
        # records it before the PUT, so that a launch cancelled meanwhile leaves no service unlisted.
        job["state"] = UNKNOWN
        job["launched_at"] = time.time()
        write_manifest(client, entry)
        put_job(edito, job)
        launched.append((entry["challenger"], job))
    write_manifest(client, entry)
    return launched, waiting


def launch(arguments: argparse.Namespace) -> None:
    challengers = plan(arguments)
    _warn_unmeasured(challengers)
    edito = Edito()
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        mask(os.environ.get(name, ""))
    client = s3_client()
    _check_one_job_fits(edito)
    existing = {service.get("id") for service in edito.services()}
    base = dev_prefix(arguments.output_prefix)
    room = room_now(edito, client, base, sum(len(entry["jobs"]) for entry in challengers), 0)
    launched, waiting, refused, claimed = [], [], [], []
    try:
        for entry in challengers:
            refusal = _refusal(client, arguments, entry, existing)
            if refusal:
                refused.append((entry["challenger"], refusal))
                continue
            # Until its PUT, a job never reached EDITO: if the launch stops, the watch launches it under its own name.
            for job in entry["jobs"]:
                job["state"] = LAUNCH_FAILED
            claimed.append(entry)
            # The watch job acts only on a prefix that this launch claimed.
            _set_output("claimed", "true")
            new_launched, new_waiting = _launch_jobs(arguments, client, edito, entry, room, len(launched))
            launched += new_launched
            waiting += new_waiting
        post_waiting(client, base, len(waiting))
    finally:
        # A PUT that raised leaves its job unknown: the manifest records it before the error goes up.
        for entry in claimed:
            write_manifest(client, entry)
    write_launch_summary(arguments, challengers, [*launched, *waiting], refused)
    if refused or not (launched or waiting):
        sys.exit(1)


def _set_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as output:
            output.write(f"{name}={value}\n")


# Delete the services of the jobs of one challenger that are done (all of them when ``cancelled``, only those of the
# run ``run_id``), keeping a pod that still runs. Returns the services that could not be deleted.
def _cleanup_challenger(client, edito, existing: set, key: str, manifest: dict, cancelled: bool, run_id: str) -> list:
    sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
    done = cancelled or (
        key_exists(client, BUCKET, merged_key(key, manifest))
        if sharded
        else all(key_exists(client, BUCKET, job["success_key"]) for job in manifest["jobs"])
    )
    names = [
        name
        for job in manifest["jobs"]
        if not cancelled or job["name_parts"][2] == run_id
        for name in [*job.get("dead_names", []), job["name"]]
        if name in existing
    ]
    return [name for name in names if not _cleanup_service(edito, name, done, cancelled)]


# Delete the service ``name`` when its challenger is done. False when the delete failed.
def _cleanup_service(edito, name: str, done: bool, cancelled: bool) -> bool:
    if not done:
        print(f"kept service {name}: no merged scores yet")
        return True
    if not cancelled and read_service_state(edito, name) == "running":
        print(f"kept service {name}: its pod still runs")
        return True
    try:
        status = delete_service(edito, name)
    except TRANSIENT_ERRORS as error:  # the other services are still deleted
        status = type(error).__name__
    if status in DELETED:
        print(f"deleted service {name} (HTTP {status})")
        return True
    print(f"service {name} NOT deleted ({status})")
    return False


# Delete the services of a challenger once its merged scores file exists. Keep every service otherwise, with
# its logs. With ``cancelled`` (the run was cancelled), delete every service of the run, running or not, but only
# those of the jobs launched with the run id ``run_id`` (other runs may share the output prefix), and take the run
# off the waiting board. A failed delete fails the command, so that it shows red.
def cleanup(arguments: argparse.Namespace) -> None:
    cancelled, run_id = arguments.cancelled, arguments.run_id
    if cancelled and not run_id:
        raise SystemExit("cleanup --cancelled needs --run-id: it deletes only the services of that run")
    base = dev_prefix(arguments.output_prefix)
    edito = Edito()
    client = s3_client()
    existing = {service.get("id") for service in edito.services()}
    manifests = read_manifests(client, list_keys(client, base))
    owned = cancelled and any(
        job["name_parts"][2] == run_id for _key, manifest, _launched_at in manifests for job in manifest["jobs"]
    )
    failures = [
        name
        for key, manifest, _launched_at in manifests
        for name in _cleanup_challenger(client, edito, existing, key, manifest, cancelled, run_id)
    ]
    if owned:
        post_waiting(client, base, 0)
    if failures:
        raise SystemExit(f"{len(failures)} service(s) not deleted: {', '.join(failures)}")


def _wave_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--wave-size", default="10", help="jobs launched before each pause")
    command.add_argument("--wave-pause-seconds", default="45", help="pause between two waves of launches")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launch")
    parser.add_argument("--job-prefix", default="ob-", help="service name prefix, at most 12 of [a-z0-9-]")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("launch")
    command.add_argument("--challengers", required=True)
    command.add_argument("--shards", default="auto")
    command.add_argument("--scope", choices=("year", "quick"), default="year")
    command.add_argument("--evaluation-region", choices=("global", "ibi"), default="global")
    command.add_argument("--output-prefix", required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--max-runtime-hours", default="", help="per-job time limit in hours (empty: 12)")
    command.add_argument("--repository", default=DEFAULT_REPOSITORY)
    command.add_argument("--branch", default="main")
    command.add_argument("--commit", default="", help="the commit the jobs check out (default: branch head)")
    command.add_argument(
        "--main-scores",
        choices=("true", "false"),
        default="false",
        help="also show on the website the latest scores of main for the challengers the branch did not score",
    )
    command.add_argument(
        "--mixed-layer-depth-store",
        default=DEFAULT_MIXED_LAYER_DEPTH_STORE,
        help="S3 prefix of the stored reference mixed layer depth fields (empty: compute them in each job)",
    )
    _wave_arguments(command)
    command = commands.add_parser("resume")
    command.add_argument("--output-prefix", required=True)
    _wave_arguments(command)
    command = commands.add_parser("watch")
    command.add_argument("--output-prefix", required=True)
    command.add_argument("--for-minutes", default="320", help="how long this call watches (a GitHub job: 6 h at most)")
    command.add_argument(
        "--deadline-hours", default="", help="run deadline after the first launch (empty: DEFAULT_DEADLINE_HOURS)"
    )
    command.add_argument("--part", default="1", help="part of the watch (a GitHub job stops at 6 h)")
    command.add_argument("--parts", default="1", help="number of parts; only the last one ends red on its time")
    _wave_arguments(command)
    commands.add_parser("report").add_argument("--output-prefix", required=True)
    command = commands.add_parser("cleanup")
    command.add_argument("--output-prefix", required=True)
    command.add_argument("--cancelled", action="store_true", help="the run was cancelled: delete all its services")
    command.add_argument("--run-id", default="", help="with --cancelled: the run id whose jobs to delete")
    command = commands.add_parser("output-prefix")
    command.add_argument("--action", required=True)
    command.add_argument("--branch", required=True)
    command.add_argument("--run-id", required=True, help="run number and attempt of this workflow run")
    command.add_argument("--run", default="", help="the run of the form: empty for the latest launch of the branch")
    return parser


# Print the output prefix of the action: a new one for a launch, the run named in the form for the others.
def output_prefix(arguments: argparse.Namespace) -> None:
    if arguments.action == "launch":
        print(launch_prefix(arguments.branch, arguments.run_id))
    else:
        print(run_prefix(s3_client(), arguments.branch, arguments.run))


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    arguments = _parser().parse_args()
    if arguments.command == "launch":
        launch(arguments)
    elif arguments.command == "report":
        report(arguments)
    elif arguments.command == "resume":
        resume(arguments)
    elif arguments.command == "watch":
        watch(arguments)
    elif arguments.command == "output-prefix":
        output_prefix(arguments)
    else:
        cleanup(arguments)


if __name__ == "__main__":
    main()
