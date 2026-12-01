# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Helpers of the EDITO process job: challenger file with a subset of start dates, S3 transfers, CPU limit,
scores summary for the log."""

import argparse
import base64
import gzip
import json
import math
import mimetypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

LAST_FILE_NAMES = {"datasets.json", "insights.json", "scores-summary.json", "index.json", "eddies.json"}
ZARR_METADATA_FILE_NAMES = {".zmetadata", ".zarray", ".zattrs", ".zgroup", "zarr.json"}
UPLOAD_THREADS = 16
DONE_MARKER = "_SHARD_DONE"
FAILED_MARKER = "_SHARD_FAILED"
HEARTBEAT_MARKER = "_SHARD_HEARTBEAT"
HEARTBEAT_MINUTES = 5.0
# A shard whose heartbeat is older than this, or that wrote none this long after the merge started waiting, is dead:
# its container was killed (out of memory, node lost) before it could write _SHARD_FAILED.
STALE_HEARTBEAT_MINUTES = 30.0
NO_HEARTBEAT_HOURS = 3.0
COMPARISON_FILE_NAME = "comparison-with-main.md"


def _s3_client():
    import boto3
    from botocore.config import Config

    endpoint = os.environ.get("BOTO3_ENDPOINT_URL") or os.environ["AWS_S3_ENDPOINT"]
    endpoint_url = endpoint if endpoint.startswith(("http://", "https://")) else f"https://{endpoint}"
    return boto3.client("s3", endpoint_url=endpoint_url, config=Config(max_pool_connections=UPLOAD_THREADS))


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


def write_challenger(arguments: argparse.Namespace) -> None:
    """Copy the challenger code; the start dates are selected by ``OCEANBENCH_START_DATES`` or ``_COUNT``."""
    Path(arguments.destination).write_text(_read_text(arguments.source), encoding="utf-8")


def _existing_keys(client, bucket: str, prefix: str) -> list[str]:
    response = client.list_objects_v2(Bucket=bucket, Prefix=_normalized_prefix(prefix) + "/", MaxKeys=5)
    return [entry["Key"] for entry in response.get("Contents", [])]


def check_destination(arguments: argparse.Namespace) -> None:
    """Fail when the destination prefix already holds objects and overwriting is not allowed."""
    client = _s3_client()
    existing_keys = _existing_keys(client, arguments.bucket, arguments.prefix)
    if existing_keys and not arguments.overwrite:
        print(
            f"Destination s3://{arguments.bucket}/{arguments.prefix}/ is not empty (for example {existing_keys[0]})."
            " Choose another OUTPUT_PREFIX or set OVERWRITE=true.",
            file=sys.stderr,
        )
        sys.exit(2)
    print(f"Destination s3://{arguments.bucket}/{arguments.prefix}/ is writable for this job")


def _upload_rank(relative_path: PurePosixPath) -> int:
    """Data first, then zarr metadata, then the JSON files of subdirectories, then top level files, indexes last."""
    name = relative_path.name
    if name in LAST_FILE_NAMES or "manifest" in name or name.startswith("index"):
        return 4
    if len(relative_path.parts) == 1:
        return 3
    if name in ZARR_METADATA_FILE_NAMES:
        return 1
    if name.endswith(".json"):
        return 2
    return 0


def _content_type(path: Path) -> str:
    if path.suffix == ".json":
        return "application/json"
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _upload_one(client, bucket: str, local_path: Path, key: str) -> None:
    client.upload_file(str(local_path), bucket, key, ExtraArgs={"ContentType": _content_type(local_path)})


def upload(arguments: argparse.Namespace) -> None:
    """Upload files and directories under the prefix, one rank after the other so that indexes come last."""
    client = _s3_client()
    prefix = _normalized_prefix(arguments.prefix)
    missing = [source for source in arguments.sources if not Path(source).exists()]
    if missing:
        raise FileNotFoundError(f"Nothing to upload at {', '.join(missing)}")
    transfers = [
        (
            path,
            PurePosixPath(source.name) / path.relative_to(source).as_posix(),
            PurePosixPath(path.relative_to(source).as_posix()),
        )
        for source in map(Path, arguments.sources)
        if source.is_dir()
        for path in sorted(source.rglob("*"))
        if path.is_file()
    ] + [
        (source, PurePosixPath(source.name), PurePosixPath(source.name))
        for source in map(Path, arguments.sources)
        if source.is_file()
    ]
    ranks = sorted({_upload_rank(rank_path) for _, _, rank_path in transfers})
    for rank in ranks:
        batch = [(path, f"{prefix}/{key}") for path, key, rank_path in transfers if _upload_rank(rank_path) == rank]
        with ThreadPoolExecutor(max_workers=UPLOAD_THREADS) as executor:
            list(executor.map(lambda transfer: _upload_one(client, arguments.bucket, *transfer), batch))
        print(f"Uploaded {len(batch)} files (rank {rank}) to s3://{arguments.bucket}/{prefix}/")


def download(arguments: argparse.Namespace) -> None:
    """Fetch a file given as s3://bucket/key, an HTTPS URL or a local path."""
    destination = Path(arguments.destination)
    if arguments.source.startswith("s3://"):
        bucket, _, key = arguments.source[len("s3://") :].partition("/")
        _s3_client().download_file(bucket, key, str(destination))
    else:
        destination.write_text(_read_text(arguments.source), encoding="utf-8")


def download_shard(arguments: argparse.Namespace) -> None:
    """Fetch what the merge needs of a shard uploaded under ``prefix``."""
    client = _s3_client()
    prefix = _normalized_prefix(arguments.prefix) + "/"
    keys = [
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=arguments.bucket, Prefix=prefix)
        for entry in page.get("Contents", [])
    ]
    if not keys:
        print(f"No shard at s3://{arguments.bucket}/{prefix}", file=sys.stderr)
        sys.exit(2)
    destination = Path(arguments.destination)

    def download_one(key: str) -> None:
        path = destination / key[len(prefix) :]
        path.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(arguments.bucket, key, str(path))

    with ThreadPoolExecutor(max_workers=UPLOAD_THREADS) as executor:
        list(executor.map(download_one, keys))
    print(f"Downloaded {len(keys)} files of s3://{arguments.bucket}/{prefix} to {destination}")


def _cgroup_cpu_limit() -> float | None:
    cgroup_v2_file = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2_file.exists():
        quota, period = cgroup_v2_file.read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    quota_file, period_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_file.exists() and period_file.exists():
        quota = int(quota_file.read_text())
        return None if quota <= 0 else quota / int(period_file.read_text())
    return None


def cpu_limit(arguments: argparse.Namespace) -> None:
    """Print the usable CPU count: the cgroup quota, else the CPUs this process may run on."""
    limit = _cgroup_cpu_limit()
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


def print_scores(arguments: argparse.Namespace) -> None:
    """Print the scores file to the log: gzipped and base64-encoded when small enough, else a per-metric mean table."""
    raw = Path(arguments.scores_file).read_bytes()
    encoded = base64.b64encode(gzip.compress(raw)).decode()
    if len(encoded) <= arguments.max_bytes:
        print(
            f"scores file {Path(arguments.scores_file).name}: {len(raw)} bytes, {len(encoded)} bytes gzipped in base64"
        )
        print("decode with: sed -n '/^BEGIN SCORES/,/^END SCORES/p' LOG | sed '1d;$d' | base64 -d | gunzip")
        print("BEGIN SCORES JSON GZIP BASE64")
        for start in range(0, len(encoded), 76):
            print(encoded[start : start + 76])
        print("END SCORES JSON GZIP BASE64")
        return
    print(f"scores file {Path(arguments.scores_file).name}: {len(encoded)} bytes encoded, too large for the log")
    print("BEGIN SCORES MEAN TABLE")
    print("metric\treference\tvalues\tmean")
    for metric, reference, count, mean in _metric_means(json.loads(raw)):
        print(f"{metric}\t{reference}\t{count}\t{mean:.6g}")
    print("END SCORES MEAN TABLE")


def shard_sizes(start_count: int, shard_count: int) -> list[int]:
    """Start dates of each shard, largest first: every shard but the last holds an even number of start dates (the
    geostrophic currents are computed by pairs, see shards.py), for example 14, 14, 12 and 12 for 52 in 4 shards."""
    pair_count = (start_count + 1) // 2
    used_shard_count = max(1, min(shard_count, pair_count))
    pairs = [
        pair_count // used_shard_count + (index < pair_count % used_shard_count) for index in range(used_shard_count)
    ]
    sizes = [2 * pairs_of_shard for pairs_of_shard in pairs]
    return sizes[:-1] + [sizes[-1] - (sum(sizes) - start_count)]


def put_marker(bucket: str, prefix: str, name: str, message: str = "", quiet: bool = False) -> None:
    """Write a small JSON object at ``prefix/name``: the merge job waits for these markers of the shard jobs."""
    body = json.dumps({"status": name, "message": message}) + "\n"
    key = f"{_normalized_prefix(prefix)}/{name}"
    _s3_client().put_object(Bucket=bucket, Key=key, Body=body.encode(), ContentType="application/json")
    if not quiet:
        print(f"Marker s3://{bucket}/{key} written", flush=True)


def _last_modified(client, bucket: str, key: str) -> float | None:
    """The modification time (epoch seconds) of the object ``key`` itself, None when it does not exist."""
    response = client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return next(
        (entry["LastModified"].timestamp() for entry in response.get("Contents", []) if entry["Key"] == key), None
    )


def _key_exists(client, bucket: str, key: str) -> bool:
    return _last_modified(client, bucket, key) is not None


def _dead_shard(client, bucket: str, prefix: str, now: float, waiting_since: float) -> str:
    """Why a shard without a done or failed marker is dead, or an empty string while it may still be running."""
    heartbeat = _last_modified(client, bucket, f"{prefix}/{HEARTBEAT_MARKER}")
    if heartbeat is None:
        if now - waiting_since > NO_HEARTBEAT_HOURS * 3600:
            return f"{prefix} (no heartbeat {NO_HEARTBEAT_HOURS:g} h after the merge started)"
        return ""
    if now - heartbeat > STALE_HEARTBEAT_MINUTES * 60:
        return f"{prefix} (last heartbeat {round((now - heartbeat) / 60)} min ago)"
    return ""


def wait_shards(
    bucket: str, prefixes: list[str], hours: float, interval_seconds: float = 120.0, client=None, clock=None
) -> None:
    """Wait until every shard prefix holds the done marker; raise at the first failed marker, at a dead shard (stale
    heartbeat, see ``STALE_HEARTBEAT_MINUTES``) or after ``hours``."""
    import time

    client = client or _s3_client()
    now, sleep = clock or (time.time, time.sleep)
    normalized = [_normalized_prefix(prefix) for prefix in prefixes]
    waiting_since = now()
    deadline = waiting_since + hours * 3600
    while True:
        failed = [prefix for prefix in normalized if _key_exists(client, bucket, f"{prefix}/{FAILED_MARKER}")]
        if failed:
            raise RuntimeError(f"shards failed, no merge: {', '.join(failed)}")
        pending = [prefix for prefix in normalized if not _key_exists(client, bucket, f"{prefix}/{DONE_MARKER}")]
        if not pending:
            print(f"All {len(normalized)} shards are done", flush=True)
            return
        current = now()
        dead = [reason for prefix in pending if (reason := _dead_shard(client, bucket, prefix, current, waiting_since))]
        if dead:
            raise RuntimeError(f"shards stopped without a marker, no merge: {', '.join(dead)}")
        if current > deadline:
            raise TimeoutError(f"shards still not done after {hours} h: {', '.join(pending)}")
        print(f"Waiting for {len(pending)} of {len(normalized)} shards: {', '.join(pending)}", flush=True)
        sleep(interval_seconds)


def _comparison_key(row: dict) -> tuple:
    return tuple(str(row.get(name)) for name in ("metric", "reference", "variable", "depth", "lead_day"))


def _finite_values(scores: dict) -> dict[tuple, float]:
    return {
        _comparison_key(row): float(row["value"])
        for row in scores.get("rows", [])
        if isinstance(row.get("value"), (int, float)) and math.isfinite(row["value"])
    }


def _region_name(scores: dict) -> str:
    region = scores.get("region", "global")
    return str(region.get("display_name") or region.get("id")) if isinstance(region, dict) else str(region)


def comparison_lines(ours: dict, main: dict, main_label: str, partial_label: str = "") -> list[str]:
    """Markdown table of the mean over lead days of every metric, reference, variable and depth found in both scores
    files (rows matched on these and the lead day), with the relative difference to main. ``partial_label`` names
    the start dates of a run that does not cover main's year, whose differences are then expected."""
    our_values, main_values = _finite_values(ours), _finite_values(main)
    common = sorted(set(our_values) & set(main_values))
    groups: dict[tuple, list[tuple]] = {}
    for key in common:
        groups.setdefault(key[:4], []).append(key)
    partial = (
        [
            f"**Not comparable: this run scores {partial_label} only, main the full year.** The differences below"
            " come from the start dates, not from the code; only a full year run checks the code.",
            "",
        ]
        if partial_label
        else []
    )
    lines = [
        f"### {ours.get('challenger', '?')} ({_region_name(ours)}) compared with main",
        "",
        *partial,
        f"Main: {main_label}. {len(common)} rows in both files, {len(our_values) - len(common)} only in this branch,"
        f" {len(main_values) - len(common)} only in main. Means over the lead days.",
        "",
        "| Metric | Reference | Variable | Depth | Branch | Main | Relative difference |",
        "|---|---|---|---|---|---|---|",
    ]
    for group, keys in groups.items():
        our_mean = sum(our_values[key] for key in keys) / len(keys)
        main_mean = sum(main_values[key] for key in keys) / len(keys)
        relative = (our_mean - main_mean) / abs(main_mean) if main_mean else float("nan")
        lines.append(f"| {' | '.join(group)} | {our_mean:.6g} | {main_mean:.6g} | {relative:+.2%} |")
    return lines


def mark_failed_shard(arguments: argparse.Namespace) -> None:
    """Write the failed marker of a shard job that stopped before job_runner.py, so the merge job stops waiting."""
    bucket, prefix = os.environ.get("OUTPUT_BUCKET", ""), os.environ.get("OUTPUT_PREFIX", "")
    if os.environ.get("MODE") != "shard" or not bucket or not prefix:
        return
    try:
        put_marker(bucket, prefix, FAILED_MARKER, arguments.message)
    except Exception as error:
        print(f"could not write the failed marker: {type(error).__name__}", file=sys.stderr)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edito_job")
    commands = parser.add_subparsers(dest="command", required=True)
    challenger = commands.add_parser("write-challenger")
    challenger.add_argument("source")
    challenger.add_argument("destination")
    challenger.set_defaults(function=write_challenger)
    destination = commands.add_parser("check-destination")
    destination.add_argument("bucket")
    destination.add_argument("prefix")
    destination.add_argument("--overwrite", action="store_true")
    destination.set_defaults(function=check_destination)
    upload_command = commands.add_parser("upload")
    upload_command.add_argument("bucket")
    upload_command.add_argument("prefix")
    upload_command.add_argument("sources", nargs="+")
    upload_command.set_defaults(function=upload)
    download_command = commands.add_parser("download")
    download_command.add_argument("source")
    download_command.add_argument("destination")
    download_command.set_defaults(function=download)
    shard = commands.add_parser("download-shard")
    shard.add_argument("bucket")
    shard.add_argument("prefix")
    shard.add_argument("destination")
    shard.set_defaults(function=download_shard)
    failed = commands.add_parser("mark-failed-shard")
    failed.add_argument("message")
    failed.set_defaults(function=mark_failed_shard)
    cpu = commands.add_parser("cpu-limit")
    cpu.set_defaults(function=cpu_limit)
    scores = commands.add_parser("print-scores")
    scores.add_argument("scores_file")
    scores.add_argument("--max-bytes", type=int, default=2_000_000)
    scores.set_defaults(function=print_scores)
    return parser


if __name__ == "__main__":
    parsed_arguments = _parser().parse_args()
    parsed_arguments.function(parsed_arguments)
