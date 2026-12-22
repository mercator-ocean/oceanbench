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
    SERVICE_GONE_STATUSES,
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


def _refusal(client, arguments: argparse.Namespace, entry: dict, existing: set) -> str:
    clashes = [job["name"] for job in entry["jobs"] if job["name"] in existing]
    if clashes:
        return f"services already exist: {', '.join(clashes)}"
    if not claim_prefix(client, entry["prefix"], arguments.run_id):
        return f"s3://{BUCKET}/{entry['prefix']}/ is not empty or claimed"
    add_planned(client, dev_prefix(arguments.output_prefix), [entry["prefix"]])
    return ""


def _launch_jobs(arguments, client, edito, entry: dict, room: int, already: int) -> tuple[list, list]:
    launched, waiting = [], []
    for job in entry["jobs"]:
        if already + len(launched) >= room:
            job["state"] = WAITING
            waiting.append((entry["challenger"], job))
            continue
        wave_pause(arguments, already + len(launched))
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
    room, _near_full = room_now(edito, client, base, sum(len(entry["jobs"]) for entry in challengers), 0)
    launched, waiting, refused, claimed = [], [], [], []
    try:
        for entry in challengers:
            refusal = _refusal(client, arguments, entry, existing)
            if refusal:
                refused.append((entry["challenger"], refusal))
                continue
            for job in entry["jobs"]:
                job["state"] = LAUNCH_FAILED
            claimed.append(entry)
            _set_output("claimed", "true")
            new_launched, new_waiting = _launch_jobs(arguments, client, edito, entry, room, len(launched))
            launched += new_launched
            waiting += new_waiting
        post_waiting(client, base, len(waiting))
    finally:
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


def _cleanup_service(edito, name: str, done: bool, cancelled: bool) -> bool:
    if not done:
        print(f"kept service {name}: no merged scores yet")
        return True
    if not cancelled and read_service_state(edito, name) == "running":
        print(f"kept service {name}: its pod still runs")
        return True
    try:
        status = delete_service(edito, name)
    except TRANSIENT_ERRORS as error:
        status = type(error).__name__
    if status in SERVICE_GONE_STATUSES:
        print(f"deleted service {name} (HTTP {status})")
        return True
    print(f"service {name} NOT deleted ({status})")
    return False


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


def _launch_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--challengers", required=True)
    command.add_argument("--shards", default="auto")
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
    command.add_argument(
        "--viewer-parts",
        default="",
        help="also build these kinds of viewer files: all, or some of "
        "maps,columns,eddies,matchups,observations,errors,scores",
    )
    command.add_argument(
        "--viewer-only",
        choices=("true", "false"),
        default="false",
        help="build the --viewer-parts without scoring, in one job for each challenger (for example the maps)",
    )
    command.add_argument(
        "--class4-only-from",
        default="",
        help="output prefix of an earlier launch: score the Class IV observations again and update its results",
    )
    _wave_arguments(command)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launch")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("launch")
    command.add_argument("--scope", choices=("year", "quick"), default="year")
    _launch_arguments(command)
    command = commands.add_parser("button", help="run the action chosen in the form of the Evaluate on EDITO workflow")
    command.add_argument("--action", default="launch", help="launch, watch, report, resume or cleanup")
    command.add_argument("--scope", default="full year", help="full year or quick test")
    _launch_arguments(command)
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


def button(arguments: argparse.Namespace) -> None:
    if arguments.action == "watch":
        print(f"The watch job watches {arguments.output_prefix}")
    elif arguments.action == "report":
        report(arguments)
    elif arguments.action == "resume":
        resume(arguments)
    elif arguments.action == "cleanup":
        cleanup(argparse.Namespace(output_prefix=arguments.output_prefix, cancelled=False, run_id=""))
    else:
        launch(
            argparse.Namespace(**{**vars(arguments), "scope": "quick" if arguments.scope == "quick test" else "year"})
        )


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
    elif arguments.command == "button":
        button(arguments)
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
