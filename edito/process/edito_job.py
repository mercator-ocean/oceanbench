# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Helpers of the EDITO process job: challenger file with a subset of start dates, S3 transfers, CPU limit,
scores summary for the log."""

import argparse
import base64
import datetime
import functools
import gzip
import json
import math
import mimetypes
import os
import re
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

UPLOAD_THREADS = 16
DONE_MARKER = "_SHARD_DONE"
FAILED_MARKER = "_SHARD_FAILED"
HEARTBEAT_MARKER = "_SHARD_HEARTBEAT"
HEARTBEAT_MINUTES = 5.0
# A shard whose heartbeat is older than this, or that wrote none this long after its launch, looks dead: its container
# was killed (out of memory, node lost, git clone failed) before it could write _SHARD_FAILED.
STALE_HEARTBEAT_MINUTES = 30.0
NO_HEARTBEAT_HOURS = 3.0
# A shard rewrites these every heartbeat so that a job killed mid-run leaves a trace: its memory samples, step
# markers, the tail of its log and its heartbeat history, under diagnostics/<job name>/<pod name>/ so that each
# attempt, and each pod that Kubernetes started for it, keeps its own. The merge skips this folder, and clearing a
# shard for a relaunch keeps it.
DIAGNOSTICS_FOLDER = "diagnostics"
LOG_TAIL_LINES = 500
# Under the challenger prefix: the shard that wins this claim merges the shards; a failed merge writes the other one.
MERGE_CLAIM = "_MERGE_CLAIM"
MERGE_FAILED = "_MERGE_FAILED"
# A failed marker whose message starts with this tells a setup failure (git fetch, pip, S3 unreachable before the
# computation): the watch relaunches such a shard under its start budget instead of giving it up.
SETUP_FAILURE = "setup: "
# A failed marker whose message starts with this tells a shard stopped at MAX_RUNTIME_HOURS: not an evaluation failure,
# the same size would time out again, so the watch reports it (rerun with more shards) and does not relaunch it.
TIMEOUT_FAILURE = "timeout: "
# What to do when the evaluate job (a quick test, or a challenger run in one job without shards) times out.
EVALUATE_TIMEOUT_ADVICE = "rerun with a larger max_runtime_hours, or split it with the shards input"
# A merge failed marker whose message starts with this tells a merge run by the last shard that reached the shard's
# MAX_RUNTIME_HOURS: the merge had only the time left by the shard, so the watch relaunches it as a MODE=merge job.
SHARD_TIME_FAILURE = "out of shard time: "


# Where a job writes its heartbeat and diagnostics: its own folder for a shard, and for a merge or evaluate job
# (whose output folder must hold only results) the sibling folder ``<output prefix>-heartbeat``.
def heartbeat_prefix(mode: str, output_prefix: str) -> str:
    prefix = output_prefix.strip("/")
    return prefix if mode == "shard" else f"{prefix}-heartbeat"


# The message of a failed marker ('' when unreadable).
def marker_message(body: bytes) -> str:
    try:
        return str(json.loads(body or b"{}").get("message", ""))
    except (json.JSONDecodeError, AttributeError, UnicodeDecodeError):
        return ""


# Whether a failed marker records a stop at MAX_RUNTIME_HOURS (see ``TIMEOUT_FAILURE``).
def is_timeout_failure(body: bytes) -> bool:
    return marker_message(body).startswith(TIMEOUT_FAILURE)


@functools.cache
def _shared_s3_client_module():
    # Loaded by path: the workflow that runs launch.py installs boto3 only, not OceanBench and its dependencies.
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "oceanbench" / "core" / "s3_client.py"
    specification = importlib.util.spec_from_file_location("oceanbench_s3_client", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def s3_client():
    return _shared_s3_client_module().s3_client(max_pool_connections=UPLOAD_THREADS)


def _normalized_prefix(prefix: str) -> str:
    normalized = prefix.strip("/")
    if not normalized:
        raise ValueError(f"The destination prefix {prefix!r} is empty: refusing to write at the bucket root")
    return normalized


def _read_text(path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        with urlopen(path_or_url) as response:
            return response.read().decode("utf-8")
    return Path(path_or_url).read_text(encoding="utf-8")


# Copy the challenger code; the start dates are selected by ``OCEANBENCH_START_DATES`` or ``_COUNT``.
def write_challenger(source: str, destination: Path) -> None:
    Path(destination).write_text(_read_text(source), encoding="utf-8")


# The objects and folders directly under a destination prefix, without its diagnostics/ folder: that folder holds only
# traces (the events the watch saves for a pending pod, the diagnostics of an earlier pod), never outputs, so a first
# pod is not refused for what the watch wrote while it waited. Anything else, such as results or markers, is listed.
def _existing_keys(client, bucket: str, prefix: str) -> list[str]:
    listed = _normalized_prefix(prefix) + "/"
    response = client.list_objects_v2(Bucket=bucket, Prefix=listed, Delimiter="/", MaxKeys=5)
    keys = [entry["Key"] for entry in response.get("Contents", [])]
    folders = [entry["Prefix"] for entry in response.get("CommonPrefixes", [])]
    return keys + [folder for folder in folders if folder != f"{listed}{DIAGNOSTICS_FOLDER}/"]


# Fail when the destination prefix already holds objects and overwriting is not allowed.
def check_destination(bucket: str, prefix: str, overwrite: bool) -> None:
    existing_keys = _existing_keys(s3_client(), bucket, prefix)
    if existing_keys and not overwrite:
        print(
            f"Destination s3://{bucket}/{prefix}/ is not empty (for example {existing_keys[0]})."
            " Choose another OUTPUT_PREFIX or set OVERWRITE=true.",
            file=sys.stderr,
        )
        sys.exit(2)
    print(f"Destination s3://{bucket}/{prefix}/ is writable for this job")


def _content_type(path: Path) -> str:
    if path.suffix == ".json":
        return "application/json"
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _upload_one(client, bucket: str, local_path: Path, key: str) -> None:
    client.upload_file(str(local_path), bucket, key, ExtraArgs={"ContentType": _content_type(local_path)})


# Upload files and directories under the prefix.
def upload(bucket: str, prefix: str, sources: list[str]) -> None:
    client = s3_client()
    prefix = _normalized_prefix(prefix)
    missing = [source for source in sources if not Path(source).exists()]
    if missing:
        raise FileNotFoundError(f"Nothing to upload at {', '.join(missing)}")
    transfers = [
        (path, f"{prefix}/{source.name}/{path.relative_to(source).as_posix()}")
        for source in map(Path, sources)
        if source.is_dir()
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ] + [(source, f"{prefix}/{source.name}") for source in map(Path, sources) if source.is_file()]
    with ThreadPoolExecutor(max_workers=UPLOAD_THREADS) as executor:
        list(executor.map(lambda transfer: _upload_one(client, bucket, *transfer), transfers))
    print(f"Uploaded {len(transfers)} files to s3://{bucket}/{prefix}/")


# Fetch what the merge needs of a shard uploaded under ``prefix``; folder placeholder keys are skipped.
def download_shard(bucket: str, prefix: str, destination: Path) -> None:
    client = s3_client()
    prefix = _normalized_prefix(prefix) + "/"
    keys = [
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for entry in page.get("Contents", [])
        if not entry["Key"].endswith("/") and not entry["Key"].startswith(f"{prefix}{DIAGNOSTICS_FOLDER}/")
    ]
    if not keys:
        print(f"No shard at s3://{bucket}/{prefix}", file=sys.stderr)
        sys.exit(2)
    destination = Path(destination)

    def download_one(key: str) -> None:
        path = destination / key[len(prefix) :]
        path.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(path))

    with ThreadPoolExecutor(max_workers=UPLOAD_THREADS) as executor:
        list(executor.map(download_one, keys))
    print(f"Downloaded {len(keys)} files of s3://{bucket}/{prefix} to {destination}")


def cgroup_cpu_limit() -> float | None:
    cgroup_v2_file = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2_file.exists():
        quota, period = cgroup_v2_file.read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    quota_file, period_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_file.exists() and period_file.exists():
        quota = int(quota_file.read_text())
        return None if quota <= 0 else quota / int(period_file.read_text())
    return None


# Print the usable CPU count: the cgroup quota, else the CPUs this process may run on.
def _cpu_limit() -> None:
    limit = cgroup_cpu_limit()
    affinity = len(os.sched_getaffinity(0))
    print(math.ceil(min(limit, affinity)) if limit else affinity)


def _metric_means(scores: dict) -> list[tuple[str, str, int, float]]:
    totals: dict[tuple[str, str], list[float]] = {}
    for row in scores.get("rows", []):
        value = row.get("value")
        if isinstance(value, (int, float)) and math.isfinite(value):
            totals.setdefault((row.get("metric", "?"), row.get("reference", "?")), []).append(float(value))
    return [
        (metric, reference, len(values), sum(values) / len(values)) for (metric, reference), values in totals.items()
    ]


# Print the scores file to the log: gzipped and base64-encoded when small enough, else a per-metric mean table.
def print_scores(scores_file: Path, max_bytes: int = 2_000_000) -> None:
    raw = Path(scores_file).read_bytes()
    encoded = base64.b64encode(gzip.compress(raw)).decode()
    if len(encoded) <= max_bytes:
        print(f"scores file {Path(scores_file).name}: {len(raw)} bytes, {len(encoded)} bytes gzipped in base64")
        print("decode with: sed -n '/^BEGIN SCORES/,/^END SCORES/p' LOG | sed '1d;$d' | base64 -d | gunzip")
        print("BEGIN SCORES JSON GZIP BASE64")
        for start in range(0, len(encoded), 76):
            print(encoded[start : start + 76])
        print("END SCORES JSON GZIP BASE64")
        return
    print(f"scores file {Path(scores_file).name}: {len(encoded)} bytes encoded, too large for the log")
    print("BEGIN SCORES MEAN TABLE")
    print("metric\treference\tvalues\tmean")
    for metric, reference, count, mean in _metric_means(json.loads(raw)):
        print(f"{metric}\t{reference}\t{count}\t{mean:.6g}")
    print("END SCORES MEAN TABLE")


# Start dates of each shard, largest first: every shard but the last holds an even number of start dates (the
# geostrophic currents are computed by pairs, see shards.py), for example 14, 14, 12 and 12 for 52 in 4 shards.
def shard_sizes(start_count: int, shard_count: int) -> list[int]:
    pair_count = (start_count + 1) // 2
    used_shard_count = max(1, min(shard_count, pair_count))
    pairs = [
        pair_count // used_shard_count + (index < pair_count % used_shard_count) for index in range(used_shard_count)
    ]
    sizes = [2 * pairs_of_shard for pairs_of_shard in pairs]
    return sizes[:-1] + [sizes[-1] - (sum(sizes) - start_count)]


# Write a small JSON object at ``prefix/name``: the last shard job reads these markers of its siblings.
def put_marker(bucket: str, prefix: str, name: str, message: str = "", quiet: bool = False) -> None:
    body = json.dumps({"status": name, "message": message}) + "\n"
    key = f"{_normalized_prefix(prefix)}/{name}"
    s3_client().put_object(Bucket=bucket, Key=key, Body=body.encode(), ContentType="application/json")
    if not quiet:
        print(f"Marker s3://{bucket}/{key} written", flush=True)


# Write each of ``files`` (name to content) under ``prefix/diagnostics/<job_name>/<pod name>/``.
def put_diagnostics(client, bucket: str, prefix: str, job_name: str, files: dict[str, bytes]) -> None:
    for name, body in files.items():
        key = f"{_normalized_prefix(prefix)}/{DIAGNOSTICS_FOLDER}/{job_name}/{socket.gethostname()}/{name}"
        client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="text/plain")


# The heartbeat histories (``heartbeat.txt``, one per pod) under ``folder``, oldest first.
def heartbeat_histories(client, bucket: str, folder: str) -> list[str]:
    entries = [
        entry
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=folder)
        for entry in page.get("Contents", [])
        if entry["Key"].endswith("/heartbeat.txt")
    ]
    return [entry["Key"] for entry in sorted(entries, key=lambda entry: entry["LastModified"])]


# The pods of the job ``job_name`` that started computing under the heartbeat ``folder`` (each wrote its
# ``diagnostics/<job name>/<pod name>/heartbeat.txt``), oldest first.
def computing_pods(client, bucket: str, folder: str, job_name: str) -> list[str]:
    histories = heartbeat_histories(client, bucket, f"{_normalized_prefix(folder)}/{DIAGNOSTICS_FOLDER}/{job_name}/")
    return [key.split("/")[-2] for key in histories]


def read_lines(client, bucket: str, key: str) -> list[str]:
    return client.get_object(Bucket=bucket, Key=key)["Body"].read().decode(errors="replace").splitlines()


# One line of the heartbeat history of an attempt.
def heartbeat_line(epoch: float, job_name: str, stage: str, step: str, peak_bytes: int) -> str:
    when = datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc)
    return f"{when:%Y-%m-%dT%H:%M:%SZ}\t{job_name}\t{stage}\t{step}\t{peak_bytes / 1e9:.2f} GB\n"


# The last step and peak memory that the latest attempt of the shard wrote to its heartbeat history, as
# ``attempt <name> last at <time>, stage <stage>, step <step>, peak memory <GB>``; '' when there is none.
def last_trace(client, bucket: str, prefix: str) -> str:
    histories = heartbeat_histories(client, bucket, f"{_normalized_prefix(prefix)}/{DIAGNOSTICS_FOLDER}/")
    if not histories:
        return ""
    lines = read_lines(client, bucket, histories[-1])
    fields = (lines[-1].split("\t") + [""] * 5)[:5] if lines else []
    if not fields or not fields[0]:
        return ""
    when, name, stage, step, peak = fields
    return f"attempt {name} last at {when}, stage {stage}, step {_step_name(step) or 'none'}, peak memory {peak}"


# The step of a step marker line ("epoch begin|end step tasks computes", or "epoch mld store ..."), named as the other
# lines name it: without its time and counts.
def _step_name(marker: str) -> str:
    step = re.fullmatch(r"[0-9.]+ (begin|end) (\S+) [0-9]+ [0-9]+", marker)
    if step:
        return step.group(2) if step.group(1) == "begin" else f"{step.group(2)} (ended)"
    store = re.fullmatch(r"[0-9.]+ (mld store .*)", marker)
    return store.group(1) if store else marker


# EDITO service names are at most this long; launch.py shortens the challenger part to fit.
MAX_SERVICE_NAME_LENGTH = 50


# The shard job name without its relaunch suffix, and the relaunch number (0 for the first attempt).
def _attempt(name: str) -> tuple[str, int]:
    match = re.fullmatch(r"(.+)-r([0-9]+)", name)
    return (match.group(1), int(match.group(2))) if match else (name, 0)


# Whether two attempt names without their -rN are one job's: equal, or equal but for the challenger, which a longer -rN
# suffix shortens in the middle of the name (the start and the run id and shard tail stay whole).
def _same_base(first: str, second: str) -> bool:
    if first == second:
        return True
    short, long_ = sorted((first, second), key=len)
    head = next((index for index, (x, y) in enumerate(zip(short, long_)) if x != y), len(short))
    tail = 0
    while tail < len(short) - head and short[-1 - tail] == long_[-1 - tail]:
        tail += 1
    return head > 0 and tail > 0 and head + tail == len(short)


# True when ``writer`` is an earlier attempt of the shard job ``job_name`` (same base name, lower -rN).
def _earlier_attempt(writer: str, job_name: str) -> bool:
    if not writer or not job_name:
        return False
    (writer_base, writer_number), (base, number) = _attempt(writer), _attempt(job_name)
    # Only a name at the length limit has a shortened challenger: otherwise a different challenger with a longer name
    # (glo12 and glo12_persistence) would pass for the same job.
    if writer_base != base and len(job_name) < MAX_SERVICE_NAME_LENGTH - 1:
        return False
    return writer_number < number and _same_base(writer_base, base)


# The owner a job writes in its heartbeat marker: its job name and its pod name. A pod that Kubernetes starts again
# for the same Job (its backoffLimit) finds the folder its Job's, and a pod finds out when another one took it over.
def heartbeat_owner(job_name: str) -> str:
    return f"{job_name} {socket.gethostname()}"


# The owner written in the heartbeat marker under ``prefix``, '' when there is none (the job name alone in a marker
# written before the pod name was recorded).
def heartbeat_writer(client, bucket: str, prefix: str) -> str:
    key = f"{_normalized_prefix(prefix)}/{HEARTBEAT_MARKER}"
    return (
        marker_message(client.get_object(Bucket=bucket, Key=key)["Body"].read())
        if key_exists(client, bucket, key)
        else ""
    )


# Whether the heartbeat ``writer`` is a pod of the job ``job_name``.
def same_job(writer: str, job_name: str) -> bool:
    return bool(job_name) and writer.split(" ")[0] == job_name


# Delete what a previous attempt left under the shard ``prefix`` (its markers and any partial output): a rerun
# with OVERWRITE, or a new pod of the same Job, starts from an empty shard, so no file of the failed attempt can reach
# the merge. The ``diagnostics/`` folder is kept: it holds the traces of the earlier attempts, and the merge skips it.
#
# It deletes only a dev shard folder (``dev/.../shards/shard-<n>``), never a finished shard, and never one whose
# heartbeat shows another job writing it now. A recent heartbeat of an earlier attempt of the same shard does not
# block: a relaunch happens only once that attempt is confirmed failed and its service deleted. Nor does one of an
# earlier pod of the same job: Kubernetes starts a new pod only once the earlier one failed. The heartbeat is claimed
# before anything is deleted, so that a pod still alive stops at its next check (job_runner.Superseded).
def clear_shard_output(bucket: str, prefix: str, job_name: str = "") -> None:
    prefix = _normalized_prefix(prefix)
    if ".." in prefix.split("/") or "" in prefix.split("/") or not re.fullmatch(r"dev/.+/shards/shard-[0-9]+", prefix):
        sys.exit(
            f"Refusing to clear s3://{bucket}/{prefix}/: a relaunch with OVERWRITE clears only a"
            " dev/<run>/<challenger>/shards/shard-<n> folder. This output prefix is not one: launch the run under dev/"
            " (as the workflow does), or delete the shard folder by hand before relaunching it"
        )
    client = s3_client()
    if key_exists(client, bucket, f"{prefix}/{DONE_MARKER}"):
        sys.exit(f"Refusing to clear s3://{bucket}/{prefix}/: this shard is already done")
    heartbeat = last_modified(client, bucket, f"{prefix}/{HEARTBEAT_MARKER}")
    writer = heartbeat_writer(client, bucket, prefix) if heartbeat is not None else ""
    if same_job(writer, job_name):
        print(f"Taking the shard over from {writer}, an earlier pod of this job")
    elif heartbeat is not None and time.time() - heartbeat < 2 * HEARTBEAT_MINUTES * 60:
        if _earlier_attempt(writer.split(" ")[0], job_name):
            print(f"Ignoring the recent heartbeat of {writer}, an earlier attempt of this shard")
        else:
            sys.exit(f"Refusing to clear s3://{bucket}/{prefix}/: another job wrote its heartbeat a few minutes ago")
    put_marker(bucket, prefix, HEARTBEAT_MARKER, heartbeat_owner(job_name), quiet=True)
    keys = [
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/")
        for entry in page.get("Contents", [])
        if not entry["Key"].startswith(f"{prefix}/{DIAGNOSTICS_FOLDER}/")
        and entry["Key"] != f"{prefix}/{HEARTBEAT_MARKER}"
    ]
    for key in keys:
        client.delete_object(Bucket=bucket, Key=key)
    if keys:
        print(f"Deleted {len(keys)} objects of a previous attempt under s3://{bucket}/{prefix}/")


# The modification time (epoch seconds) of the object ``key`` itself, None when it does not exist.
def last_modified(client, bucket: str, key: str) -> float | None:
    response = client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return next(
        (entry["LastModified"].timestamp() for entry in response.get("Contents", []) if entry["Key"] == key), None
    )


def key_exists(client, bucket: str, key: str) -> bool:
    return last_modified(client, bucket, key) is not None


# Why a shard without a done or failed marker looks dead, or an empty string while it may still run or wait for
# quota: a heartbeat older than ``STALE_HEARTBEAT_MINUTES``, or none ``NO_HEARTBEAT_HOURS`` after its launch.
def dead_shard_reason(client, bucket: str, prefix: str, now: float, launched_at: float) -> str:
    heartbeat = last_modified(client, bucket, f"{prefix}/{HEARTBEAT_MARKER}")
    # A heartbeat older than the launch was left by an earlier attempt: it says nothing of this one.
    if heartbeat is not None and heartbeat < launched_at:
        heartbeat = None
    if heartbeat is None:
        if now - launched_at > NO_HEARTBEAT_HOURS * 3600:
            return f"no heartbeat {NO_HEARTBEAT_HOURS:g} h after the launch"
        return ""
    if now - heartbeat > STALE_HEARTBEAT_MINUTES * 60:
        return f"last heartbeat {round((now - heartbeat) / 60)} min ago"
    return ""


# ``done``, ``failed`` or ``running`` for each shard prefix, from its markers.
def shard_states(client, bucket: str, prefixes: list[str]) -> dict[str, str]:
    states = {}
    for prefix in map(_normalized_prefix, prefixes):
        if key_exists(client, bucket, f"{prefix}/{FAILED_MARKER}"):
            states[prefix] = "failed"
        elif key_exists(client, bucket, f"{prefix}/{DONE_MARKER}"):
            states[prefix] = "done"
        else:
            states[prefix] = "running"
    return states


# The commit each done shard recorded in its done marker ("" when it recorded none).
def shard_commits(client, bucket: str, prefixes: list[str]) -> dict[str, str]:
    commits = {}
    for prefix in map(_normalized_prefix, prefixes):
        body = client.get_object(Bucket=bucket, Key=f"{prefix}/{DONE_MARKER}")["Body"].read()
        commits[prefix] = json.loads(body or b"{}").get("message", "")
    return commits


# Write ``key`` only if it does not exist yet (``If-None-Match: *``): True for the one caller that wrote it. The
# listing before covers a store that would ignore the condition.
def claim_once(client, bucket: str, key: str, owner: str) -> bool:
    if key_exists(client, bucket, key):
        return False
    try:
        client.put_object(Bucket=bucket, Key=key, Body=f"{owner}\n".encode(), IfNoneMatch="*")
    except Exception as error:
        if "PreconditionFailed" in str(error) or "ConditionalRequestConflict" in str(error):
            return False
        raise
    return True


# The name of the scores file of a challenger (a name or a file path) in a region.
def scores_file_name(challenger: str, region: str) -> str:
    return f"{Path(challenger.rsplit('/', 1)[-1]).stem}.{(region or 'global').lower()}.scores.json"


# The merged scores file of the challenger prefix whose jobs have these inputs: the marker that it merged.
def merged_scores_key(prefix: str, inputs: dict) -> str:
    return f"{prefix}/merged/{scores_file_name(inputs['CHALLENGER'], inputs.get('REGION', ''))}"


# Write the failed marker of a shard or evaluate job that stopped before job_runner.py, in its heartbeat prefix: no
# sibling merges, report lists it; whether it was written. Nothing with ``UPLOAD=false``, which keeps the job off S3.
def _mark_failed_shard(message: str) -> bool:
    bucket, prefix = os.environ.get("OUTPUT_BUCKET", ""), os.environ.get("OUTPUT_PREFIX", "")
    mode = os.environ.get("MODE", "")
    upload = os.environ.get("UPLOAD", "true").strip().lower() not in ("false", "0", "no")
    if mode not in ("shard", "evaluate") or not bucket or not prefix or not upload:
        return False
    try:
        put_marker(bucket, heartbeat_prefix(mode, prefix), FAILED_MARKER, SETUP_FAILURE + message)
    except Exception as error:
        print(f"could not write the failed marker: {type(error).__name__}", file=sys.stderr)
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="edito_job")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cpu-limit")
    commands.add_parser("mark-failed-shard").add_argument("message")
    parsed_arguments = parser.parse_args()
    if parsed_arguments.command == "cpu-limit":
        _cpu_limit()
    else:
        sys.exit(0 if _mark_failed_shard(parsed_arguments.message) else 1)
