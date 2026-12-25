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
import hashlib
import json
import math
import mimetypes
import os
import re
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

_UPLOAD_THREADS = 16
DONE_MARKER = "_SHARD_DONE"
FAILED_MARKER = "_SHARD_FAILED"
HEARTBEAT_MARKER = "_SHARD_HEARTBEAT"
HEARTBEAT_MINUTES = 5.0
STALE_HEARTBEAT_MINUTES = 30.0
_NO_HEARTBEAT_HOURS = 3.0
DIAGNOSTICS_FOLDER = "diagnostics"
LOG_TAIL_LINES = 500
_SHARD_FOLDER = re.compile(r"dev/.+/shards/shard-[0-9]+")
MERGE_CLAIM = "_MERGE_CLAIM"
MERGE_FAILED = "_MERGE_FAILED"
SETUP_FAILURE = "setup: "
TIMEOUT_FAILURE = "timeout: "
EVALUATE_TIMEOUT_ADVICE = "rerun make evaluate-on-edito by hand with a larger SHARDS or MAX_RUNTIME_HOURS"
SHARD_TIME_FAILURE = "out of shard time: "


def heartbeat_prefix(mode: str, output_prefix: str) -> str:
    prefix = output_prefix.strip("/")
    return prefix if mode == "shard" else f"{prefix}-heartbeat"


def marker_message(body: bytes) -> str:
    try:
        return str(json.loads(body or b"{}").get("message", ""))
    except (json.JSONDecodeError, AttributeError, UnicodeDecodeError):
        return ""


@functools.cache
def _shared_s3_client_module():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "oceanbench" / "core" / "s3_client.py"
    specification = importlib.util.spec_from_file_location("oceanbench_s3_client", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def s3_client():
    return _shared_s3_client_module().s3_client(max_pool_connections=_UPLOAD_THREADS)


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


def write_challenger(source: str, destination: Path) -> None:
    Path(destination).write_text(_read_text(source), encoding="utf-8")


def _existing_keys(client, bucket: str, prefix: str) -> list[str]:
    listed = _normalized_prefix(prefix) + "/"
    response = client.list_objects_v2(Bucket=bucket, Prefix=listed, Delimiter="/", MaxKeys=5)
    keys = [entry["Key"] for entry in response.get("Contents", [])]
    folders = [entry["Prefix"] for entry in response.get("CommonPrefixes", [])]
    return keys + [folder for folder in folders if folder != f"{listed}{DIAGNOSTICS_FOLDER}/"]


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
    with ThreadPoolExecutor(max_workers=_UPLOAD_THREADS) as executor:
        list(executor.map(lambda transfer: _upload_one(client, bucket, *transfer), transfers))
    print(f"Uploaded {len(transfers)} files to s3://{bucket}/{prefix}/")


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

    with ThreadPoolExecutor(max_workers=_UPLOAD_THREADS) as executor:
        list(executor.map(download_one, keys))
    print(f"Downloaded {len(keys)} files of s3://{bucket}/{prefix} to {destination}")


def _files_of(directory: Path) -> dict[str, Path]:
    return {path.relative_to(directory).as_posix(): path for path in directory.rglob("*") if path.is_file()}


def _objects_of(client, bucket: str, folder: str) -> dict[str, dict]:
    return {
        entry["Key"][len(folder) + 1 :]: entry
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{folder}/")
        for entry in page.get("Contents", [])
    }


def _is_stored(path: Path, entry: dict | None) -> bool:
    if entry is None or entry["Size"] != path.stat().st_size:
        return False
    # The ETag of a file sent in one part is its MD5 sum. In several parts it has a dash and is no sum of the file.
    etag = entry["ETag"].strip('"')
    return "-" in etag or etag == hashlib.md5(path.read_bytes()).hexdigest()


def _reason_to_keep_shard_folders(
    client, bucket: str, prefix: str, merged_directory: Path, shard_directories: dict[str, Path]
) -> str:
    folder_name = merged_directory.name
    shards_folder = f"{PurePosixPath(prefix).parent}/shards"
    for shard in shard_directories:
        if not _SHARD_FOLDER.fullmatch(shard) or str(PurePosixPath(shard).parent) != shards_folder:
            return f"{shard} is not a shard of this run"
    files = _files_of(merged_directory)
    objects = _objects_of(client, bucket, f"{prefix}/{folder_name}")
    with ThreadPoolExecutor(max_workers=_UPLOAD_THREADS) as executor:
        are_stored = list(executor.map(lambda name: _is_stored(files[name], objects.get(name)), files))
    missing = [name for name, is_stored in zip(files, are_stored) if not is_stored]
    if missing or not files:
        example = f", for example {missing[0]}" if missing else ""
        return f"{len(missing)} of the {len(files)} merged files are not in the bucket as they were written{example}"
    for shard, directory in shard_directories.items():
        if set(_objects_of(client, bucket, f"{shard}/{folder_name}")) != set(_files_of(directory / folder_name)):
            return f"{shard}/{folder_name}/ does not hold the files that were merged"
    return ""


def remove_merged_shard_folders(
    bucket: str, prefix: str, merged_directory: Path, shard_directories: dict[str, Path]
) -> None:
    """
    Remove from each shard the folder that the merge joined into ``merged_directory`` and uploaded to ``prefix``.

    ``shard_directories`` gives the local copy of each shard that was merged. Every folder stays when a merged file is
    not in the bucket, or when a shard is not one of this run or holds other files than its copy.
    """
    client = s3_client()
    reason = _reason_to_keep_shard_folders(client, bucket, prefix, merged_directory, shard_directories)
    if reason:
        print(f"The {merged_directory.name} folders of the shards stay: {reason}", flush=True)
        return
    for shard in shard_directories:
        folder = f"{shard}/{merged_directory.name}"
        objects = _objects_of(client, bucket, folder)
        with ThreadPoolExecutor(max_workers=_UPLOAD_THREADS) as executor:
            list(executor.map(lambda name: client.delete_object(Bucket=bucket, Key=f"{folder}/{name}"), objects))
        size = sum(entry["Size"] for entry in objects.values()) / 1e9
        print(f"Removed s3://{bucket}/{folder}/ after its merge: {len(objects)} files, {size:.2f} GB", flush=True)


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


def print_scores(scores_file: Path, max_bytes: int = 2_000_000) -> None:
    scores_bytes = Path(scores_file).read_bytes()
    encoded = base64.b64encode(gzip.compress(scores_bytes)).decode()
    if len(encoded) <= max_bytes:
        print(
            f"scores file {Path(scores_file).name}: {len(scores_bytes)} bytes, {len(encoded)} bytes gzipped in base64"
        )
        print("decode with: sed -n '/^BEGIN SCORES/,/^END SCORES/p' LOG | sed '1d;$d' | base64 -d | gunzip")
        print("BEGIN SCORES JSON GZIP BASE64")
        for start in range(0, len(encoded), 76):
            print(encoded[start : start + 76])
        print("END SCORES JSON GZIP BASE64")
        return
    print(f"scores file {Path(scores_file).name}: {len(encoded)} bytes encoded, too large for the log")
    print("BEGIN SCORES MEAN TABLE")
    print("metric\treference\tvalues\tmean")
    for metric, reference, count, mean in _metric_means(json.loads(scores_bytes)):
        print(f"{metric}\t{reference}\t{count}\t{mean:.6g}")
    print("END SCORES MEAN TABLE")


def shard_sizes(start_count: int, shard_count: int) -> list[int]:
    pair_count = (start_count + 1) // 2
    used_shard_count = max(1, min(shard_count, pair_count))
    pairs = [
        pair_count // used_shard_count + (index < pair_count % used_shard_count) for index in range(used_shard_count)
    ]
    sizes = [2 * pairs_of_shard for pairs_of_shard in pairs]
    return sizes[:-1] + [sizes[-1] - (sum(sizes) - start_count)]


def put_marker(bucket: str, prefix: str, name: str, message: str = "", quiet: bool = False) -> None:
    body = json.dumps({"status": name, "message": message}) + "\n"
    key = f"{_normalized_prefix(prefix)}/{name}"
    s3_client().put_object(Bucket=bucket, Key=key, Body=body.encode(), ContentType="application/json")
    if not quiet:
        print(f"Marker s3://{bucket}/{key} written", flush=True)


def put_diagnostics(client, bucket: str, prefix: str, job_name: str, files: dict[str, bytes]) -> None:
    for name, body in files.items():
        key = f"{_normalized_prefix(prefix)}/{DIAGNOSTICS_FOLDER}/{job_name}/{socket.gethostname()}/{name}"
        client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="text/plain")


def heartbeat_histories(client, bucket: str, folder: str) -> list[str]:
    entries = [
        entry
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=folder)
        for entry in page.get("Contents", [])
        if entry["Key"].endswith("/heartbeat.txt")
    ]
    return [entry["Key"] for entry in sorted(entries, key=lambda entry: entry["LastModified"])]


def read_lines(client, bucket: str, key: str) -> list[str]:
    return client.get_object(Bucket=bucket, Key=key)["Body"].read().decode(errors="replace").splitlines()


def heartbeat_line(epoch: float, job_name: str, stage: str, step: str, peak_bytes: int) -> str:
    beat_time = datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc)
    return f"{beat_time:%Y-%m-%dT%H:%M:%SZ}\t{job_name}\t{stage}\t{step}\t{peak_bytes / 1e9:.2f} GB\n"


def last_trace(client, bucket: str, prefix: str) -> str:
    histories = heartbeat_histories(client, bucket, f"{_normalized_prefix(prefix)}/{DIAGNOSTICS_FOLDER}/")
    if not histories:
        return ""
    lines = read_lines(client, bucket, histories[-1])
    fields = (lines[-1].split("\t") + [""] * 5)[:5] if lines else []
    if not fields or not fields[0]:
        return ""
    last_beat_time, name, stage, step, peak = fields
    return (
        f"attempt {name} last at {last_beat_time}, stage {stage}, step {_step_name(step) or 'none'}, peak memory {peak}"
    )


def _step_name(marker: str) -> str:
    step = re.fullmatch(r"[0-9.]+ (begin|end) (\S+) [0-9]+ [0-9]+", marker)
    if step:
        return step.group(2) if step.group(1) == "begin" else f"{step.group(2)} (ended)"
    store = re.fullmatch(r"[0-9.]+ (mld store .*)", marker)
    return store.group(1) if store else marker


MAX_SERVICE_NAME_LENGTH = 50


def heartbeat_owner(job_name: str) -> str:
    return f"{job_name} {socket.gethostname()}"


def heartbeat_writer(client, bucket: str, prefix: str) -> str:
    key = f"{_normalized_prefix(prefix)}/{HEARTBEAT_MARKER}"
    return (
        marker_message(client.get_object(Bucket=bucket, Key=key)["Body"].read())
        if key_exists(client, bucket, key)
        else ""
    )


def same_job(writer: str, job_name: str) -> bool:
    return bool(job_name) and writer.split(" ")[0] == job_name


def clear_shard_output(bucket: str, prefix: str, job_name: str = "", earlier_jobs: tuple[str, ...] = ()) -> None:
    prefix = _normalized_prefix(prefix)
    if ".." in prefix.split("/") or "" in prefix.split("/") or not _SHARD_FOLDER.fullmatch(prefix):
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
        if writer.split(" ")[0] in earlier_jobs:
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


def last_modified(client, bucket: str, key: str) -> float | None:
    response = client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return next(
        (entry["LastModified"].timestamp() for entry in response.get("Contents", []) if entry["Key"] == key), None
    )


def key_exists(client, bucket: str, key: str) -> bool:
    return last_modified(client, bucket, key) is not None


def dead_shard_reason(client, bucket: str, prefix: str, now: float, launched_at: float) -> str:
    heartbeat = last_modified(client, bucket, f"{prefix}/{HEARTBEAT_MARKER}")
    if heartbeat is not None and heartbeat < launched_at:
        heartbeat = None
    if heartbeat is None:
        if now - launched_at > _NO_HEARTBEAT_HOURS * 3600:
            return f"no heartbeat {_NO_HEARTBEAT_HOURS:g} h after the launch"
        return ""
    if now - heartbeat > STALE_HEARTBEAT_MINUTES * 60:
        return f"last heartbeat {round((now - heartbeat) / 60)} min ago"
    return ""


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


def shard_commits(client, bucket: str, prefixes: list[str]) -> dict[str, str]:
    commits = {}
    for prefix in map(_normalized_prefix, prefixes):
        body = client.get_object(Bucket=bucket, Key=f"{prefix}/{DONE_MARKER}")["Body"].read()
        commits[prefix] = json.loads(body or b"{}").get("message", "")
    return commits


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


VIEWER_WITHOUT_SCORES = ("maps", "data")


def scores_file_name(challenger: str, region: str) -> str:
    return f"{Path(challenger.rsplit('/', 1)[-1]).stem}.{(region or 'global').lower()}.scores.json"


def merged_result_key(prefix: str, inputs: dict) -> str:
    if inputs.get("VIEWER") in VIEWER_WITHOUT_SCORES:
        return f"{prefix}/merged/{DONE_MARKER}"
    return f"{prefix}/merged/{scores_file_name(inputs['CHALLENGER'], inputs.get('REGION', ''))}"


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
