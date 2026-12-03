# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Launch OceanBench evaluations as EDITO "generic process" jobs, for the "Evaluate on EDITO" workflow.

For each challenger: one ``MODE=shard`` job per shard of start dates. Each shard writes its done marker, then reads
those of its siblings: the last one to finish wins the merge claim, merges the shards and compares the scores with
those published by main, in the same job. A challenger in one shard runs as one ``MODE=evaluate`` job. Nothing has to
wait on the GitHub side: this script launches the jobs and returns.

``report`` gathers the comparisons with main of an output prefix and lists the dead jobs; ``resume`` launches again
every job of an output prefix that has no success object and whose service has ended or is gone (the chart's Job has
``backoffLimit: 0``, so Kubernetes never retries one), even while its siblings run, and a merge as a ``MODE=merge``
job once every shard is done and no job of the challenger is live. A pending or running pod is never relaunched,
whatever its heartbeat. ``cleanup`` deletes the services of an output prefix that succeeded, and keeps the failed
ones so their logs stay visible.

Environment: ``EDITO_OFFLINE_TOKEN`` (EDITO account of project-oceanbench), ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, ``AWS_S3_ENDPOINT``, ``AWS_DEFAULT_REGION`` (of the bucket: the jobs write with these),
``COPERNICUSMARINE_SERVICE_USERNAME`` and ``COPERNICUSMARINE_SERVICE_PASSWORD``. No secret is ever printed: on
GitHub Actions the access token is masked as soon as it is received.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edito_job import (  # noqa: E402
    COMPARISON_FILE_NAME,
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
    DEFAULT_MLD_STORE,
    DEFAULT_REPOSITORY,
    dev_prefix,
    plan,
)
from run_state import (  # noqa: E402
    LAUNCH_FAILED,
    MAX_START_RELAUNCHES,
    MAX_WATCH_RELAUNCHES,
    UNKNOWN,
    WAITING,
    add_planned,
    claim_prefix,
    list_keys,
    post_waiting,
    read_manifests,
    write_manifest,
)
from job_launch import (  # noqa: E402
    put_job,
    room_now,
    start_with_retries,
    wave_pause,
)
from report import (  # noqa: E402
    report,
    write_launch_summary,
)
from watch import (  # noqa: E402
    WATCH_INTERVAL_MINUTES,
    resume,
    watch,
)


def launch(arguments: argparse.Namespace) -> None:
    challengers = plan(arguments)
    edito = Edito(arguments.project, arguments.region)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "COPERNICUSMARINE_SERVICE_PASSWORD"):
        mask(os.environ.get(name, ""))
    client = s3_client()
    quota_cpu, quota_memory = edito.quota()
    if JOB_CPU_COUNT > quota_cpu + 1e-9 or JOB_MEMORY_GIB > quota_memory + 1e-9:
        sys.exit(
            f"One job needs {JOB_CPU_COUNT} CPU and {JOB_MEMORY_GIB:.0f} GiB, more than the whole project quota"
            f" ({quota_cpu:g} CPU, {quota_memory:.0f} GiB): it could never start"
        )
    existing = {service.get("id") for service in edito.services()}
    base = dev_prefix(arguments.output_prefix)
    room = room_now(edito, client, base, sum(len(entry["jobs"]) for entry in challengers), 0)
    launched, waiting, refused, claimed = [], [], [], []

    def write_manifests() -> None:
        for entry in claimed:
            write_manifest(client, entry)

    try:
        for entry in challengers:
            clashes = [job["name"] for job in entry["jobs"] if job["name"] in existing]
            if clashes:
                refused.append((entry["challenger"], f"services already exist: {', '.join(clashes)}"))
                continue
            if not claim_prefix(client, entry["prefix"], arguments.run_id):
                refused.append((entry["challenger"], f"s3://{BUCKET}/{entry['prefix']}/ is not empty or claimed"))
                continue
            # Planned once claimed: a prefix that another run holds never enters this run's list.
            add_planned(client, dev_prefix(arguments.output_prefix), [entry["prefix"]])
            # Until its PUT, a job never reached EDITO: if the launch stops, the watch launches it under its own name.
            for job in entry["jobs"]:
                job["state"] = LAUNCH_FAILED
            claimed.append(entry)
            # The watch job acts only on a prefix that this launch claimed.
            _set_output("claimed", "true")
            for job in entry["jobs"]:
                if len(launched) >= room:
                    # No room in the project quota: the watch launches it once jobs end, ours or others'.
                    job["state"] = WAITING
                    waiting.append((entry["challenger"], job))
                    continue
                wave_pause(arguments, len(launched))
                # A PUT that raises may still have created the service: counted as an attempt that exists.
                job["state"] = UNKNOWN
                job["launched_at"] = time.time()
                put_job(edito, job)
                launched.append((entry["challenger"], job))
            write_manifest(client, entry)
        post_waiting(client, base, len(waiting))
        failures = start_with_retries(edito, [job for _, job in launched], arguments, write_manifests, client=client)
    finally:
        write_manifests()
    write_launch_summary(arguments, challengers, [*launched, *waiting], refused)
    if failures:
        sys.exit("Jobs that did not start:\n" + "\n".join(failures))
    if refused or not (launched or waiting):
        sys.exit(1)


def _set_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as output:
            output.write(f"{name}={value}\n")


def cleanup(arguments: argparse.Namespace) -> None:
    """Delete the services of a challenger once its merged comparison exists; keep every service otherwise, with
    its logs. With ``cancelled`` (the run was cancelled), delete every service of the run, running or not, but only
    those of the jobs launched by the workflow run ``run_number`` (other runs may share the output prefix), and take
    the run off the waiting board. A failed delete fails the command, so that it shows red."""
    cancelled = bool(getattr(arguments, "cancelled", False))
    run_number = str(getattr(arguments, "run_number", "") or "")
    if cancelled and not run_number:
        raise SystemExit("cleanup --cancelled needs --run-number: it deletes only the services of that run")
    base = dev_prefix(arguments.output_prefix)
    edito = Edito(arguments.project, arguments.region)
    client = s3_client()
    existing = {service.get("id") for service in edito.services()}
    failures = []
    owned = 0
    for key, manifest, _launched_at in read_manifests(client, list_keys(client, base)):
        sharded = any(job["inputs"].get("MODE") == "shard" for job in manifest["jobs"])
        done = cancelled or (
            key_exists(client, BUCKET, key.rsplit("/", 1)[0] + f"/merged/{COMPARISON_FILE_NAME}")
            if sharded
            else all(key_exists(client, BUCKET, job["success_key"]) for job in manifest["jobs"])
        )
        for job in manifest["jobs"]:
            if cancelled:
                job_run = str((job.get("name_parts") or ["", "", ""])[2]).split("-")[0]
                if job_run != run_number:
                    continue
                owned += 1
            for name in [*job.get("dead_names", []), job["name"]]:
                if name not in existing:
                    continue
                if done and not cancelled and read_service_state(edito, name) == "running":
                    print(f"kept service {name}: its pod still runs")
                elif done:
                    try:
                        status = delete_service(edito, name)
                    except Exception as error:  # noqa: BLE001 (the other services are still deleted)
                        status = type(error).__name__
                    if status in DELETED:
                        print(f"deleted service {name} (HTTP {status})")
                    else:
                        failures.append(name)
                        print(f"service {name} NOT deleted ({status})")
                else:
                    print(f"kept service {name}: no merged comparison yet")
    if cancelled and owned:
        post_waiting(client, base, 0)
    if failures:
        raise SystemExit(f"{len(failures)} service(s) not deleted: {', '.join(failures)}")


def _start_arguments(command: argparse.ArgumentParser, verify_minutes="20", max_start_minutes="45") -> None:
    command.add_argument("--verify-minutes", default=verify_minutes, help="how long to watch that the jobs start")
    command.add_argument("--relaunch-wait-minutes", default="3", help="wait before relaunching a job that died")
    command.add_argument(
        "--max-relaunches", default="4", help="relaunches of a job that died before its process, in one start check"
    )
    command.add_argument("--wave-size", default="10", help="jobs launched before each pause")
    command.add_argument("--wave-pause-seconds", default="45", help="pause between two waves of launches")
    command.add_argument("--max-start-minutes", default=max_start_minutes, help="bound on the start checks and waits")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launch")
    parser.add_argument("--project", default="project-oceanbench")
    parser.add_argument("--region", default="WAW3-1")
    parser.add_argument("--job-prefix", default="ob-", help="service name prefix, at most 12 of [a-z0-9-]")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "launch"):
        command = commands.add_parser(name)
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
            "--mld-store",
            default=DEFAULT_MLD_STORE,
            help="S3 prefix of the stored reference mixed layer depth fields (empty: compute them in each job)",
        )
        _start_arguments(command)
    command = commands.add_parser("resume")
    command.add_argument("--output-prefix", required=True)
    _start_arguments(command)
    command = commands.add_parser("watch")
    command.add_argument("--output-prefix", required=True)
    command.add_argument("--for-minutes", default="340", help="how long this call watches (a GitHub job: 6 h at most)")
    command.add_argument("--interval-minutes", default=str(WATCH_INTERVAL_MINUTES), help="minutes between passes")
    command.add_argument(
        "--watch-relaunches",
        default=str(MAX_WATCH_RELAUNCHES),
        help="relaunches by the watch of a job whose attempts started computing",
    )
    command.add_argument(
        "--start-relaunches",
        default=str(MAX_START_RELAUNCHES),
        help="relaunches by the watch of a job whose attempts died before starting",
    )
    command.add_argument(
        "--deadline-hours", default="", help="run deadline after the first launch (empty: DEFAULT_DEADLINE_HOURS)"
    )
    command.add_argument("--part", default="1", help="part of the watch (a GitHub job stops at 6 h)")
    command.add_argument("--parts", default="1", help="number of parts; only the last one ends red on its time")
    _start_arguments(command, verify_minutes="5", max_start_minutes="15")
    commands.add_parser("report").add_argument("--output-prefix", required=True)
    command = commands.add_parser("cleanup")
    command.add_argument("--output-prefix", required=True)
    command.add_argument("--cancelled", action="store_true", help="the run was cancelled: delete all its services")
    command.add_argument(
        "--run-number", default="", help="with --cancelled: the GitHub run number whose jobs to delete"
    )
    return parser


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    arguments = _parser().parse_args()
    if arguments.command == "plan":
        print(json.dumps(plan(arguments), indent=2))
    elif arguments.command == "launch":
        launch(arguments)
    elif arguments.command == "report":
        report(arguments)
    elif arguments.command == "resume":
        resume(arguments)
    elif arguments.command == "watch":
        watch(arguments)
    else:
        cleanup(arguments)


if __name__ == "__main__":
    main()
