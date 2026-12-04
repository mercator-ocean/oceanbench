# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Helpers of the EDITO process job: challenger file with a subset of start dates, S3 transfers, CPU limit,
scores summary for the log."""

import argparse
import base64
import datetime
import gzip
import json
import math
import mimetypes
import os
import re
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
COMPARISON_FILE_NAME = "comparison-with-main.md"
# A shard rewrites these every heartbeat so that a job killed mid-run leaves a trace: its memory samples, step
# markers, the tail of its log and its heartbeat history, under diagnostics/<job name>/ so that each attempt keeps
# its own. The merge skips this folder, and clearing a shard for a relaunch keeps it.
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
# The comparison file of a job whose scores could not be compared with main starts its message with this.
NOT_COMPARED = "WARNING: NOT COMPARED WITH MAIN"


def heartbeat_prefix(mode: str, output_prefix: str) -> str:
    """Where a job writes its heartbeat and diagnostics: its own folder for a shard, and for a merge or evaluate job
    (whose output folder must hold only results) the sibling folder ``<output prefix>-heartbeat``.
    """
    prefix = output_prefix.strip("/")
    return prefix if mode == "shard" else f"{prefix}-heartbeat"


def _marker_message(body: bytes) -> str:
    try:
        return str(json.loads(body or b"{}").get("message", ""))
    except (json.JSONDecodeError, AttributeError, UnicodeDecodeError):
        return ""


def is_setup_failure(body: bytes) -> bool:
    """Whether a failed marker records a setup failure (``SETUP_FAILURE``): not one of the evaluation, relaunched a
    few times unless it repeats with the same message. A timeout is not one (see ``is_timeout_failure``).
    """
    return _marker_message(body).startswith(SETUP_FAILURE)


def marker_message(body: bytes) -> str:
    """The message of a failed marker ('' when unreadable)."""
    return _marker_message(body)


def is_timeout_failure(body: bytes) -> bool:
    """Whether a failed marker records a stop at MAX_RUNTIME_HOURS (see ``TIMEOUT_FAILURE``)."""
    return _marker_message(body).startswith(TIMEOUT_FAILURE)


def _shared_s3_client_module():
    # Loaded by path: the workflow that runs launch.py installs boto3 only, not OceanBench and its dependencies.
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "oceanbench" / "core" / "s3_client.py"
    specification = importlib.util.spec_from_file_location("oceanbench_s3_client", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _s3_client():
    return _shared_s3_client_module().s3_client(max_pool_connections=UPLOAD_THREADS)


def _normalized_prefix(prefix: str) -> str:
    normalized = prefix.strip("/")
    if not normalized:
        raise ValueError(
            f"The destination prefix {prefix!r} is empty: refusing to write at the bucket root"
        )
    return normalized


def _read_text(path_or_url: str) -> str:
    if path_or_url.startswith(("http://", "https://")):
        with urlopen(path_or_url) as response:
            return response.read().decode("utf-8")
    return Path(path_or_url).read_text(encoding="utf-8")


def write_challenger(source: str, destination: Path) -> None:
    """Copy the challenger code; the start dates are selected by ``OCEANBENCH_START_DATES`` or ``_COUNT``."""
    Path(destination).write_text(_read_text(source), encoding="utf-8")


def _existing_keys(client, bucket: str, prefix: str) -> list[str]:
    response = client.list_objects_v2(
        Bucket=bucket, Prefix=_normalized_prefix(prefix) + "/", MaxKeys=5
    )
    return [entry["Key"] for entry in response.get("Contents", [])]


def check_destination(bucket: str, prefix: str, overwrite: bool) -> None:
    """Fail when the destination prefix already holds objects and overwriting is not allowed."""
    existing_keys = _existing_keys(_s3_client(), bucket, prefix)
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
    client.upload_file(
        str(local_path),
        bucket,
        key,
        ExtraArgs={"ContentType": _content_type(local_path)},
    )


def upload(bucket: str, prefix: str, sources: list[str]) -> None:
    """Upload files and directories under the prefix."""
    client = _s3_client()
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
    ] + [
        (source, f"{prefix}/{source.name}")
        for source in map(Path, sources)
        if source.is_file()
    ]
    with ThreadPoolExecutor(max_workers=UPLOAD_THREADS) as executor:
        list(
            executor.map(
                lambda transfer: _upload_one(client, bucket, *transfer), transfers
            )
        )
    print(f"Uploaded {len(transfers)} files to s3://{bucket}/{prefix}/")


def download_shard(bucket: str, prefix: str, destination: Path) -> None:
    """Fetch what the merge needs of a shard uploaded under ``prefix``; folder placeholder keys are skipped."""
    client = _s3_client()
    prefix = _normalized_prefix(prefix) + "/"
    keys = [
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix
        )
        for entry in page.get("Contents", [])
        if not entry["Key"].endswith("/")
        and not entry["Key"].startswith(f"{prefix}{DIAGNOSTICS_FOLDER}/")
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


def _cgroup_cpu_limit() -> float | None:
    cgroup_v2_file = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2_file.exists():
        quota, period = cgroup_v2_file.read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    quota_file, period_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path(
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
    )
    if quota_file.exists() and period_file.exists():
        quota = int(quota_file.read_text())
        return None if quota <= 0 else quota / int(period_file.read_text())
    return None


def cpu_limit() -> None:
    """Print the usable CPU count: the cgroup quota, else the CPUs this process may run on."""
    limit = _cgroup_cpu_limit()
    affinity = len(os.sched_getaffinity(0))
    print(math.ceil(min(limit, affinity)) if limit else affinity)


def _metric_means(scores: dict) -> list[tuple[str, str, int, float]]:
    totals: dict[tuple[str, str], list[float]] = {}
    for row in scores.get("rows", []):
        value = row.get("value")
        if isinstance(value, (int, float)) and math.isfinite(value):
            totals.setdefault(
                (row.get("metric", "?"), row.get("reference", "?")), []
            ).append(float(value))
    return [
        (metric, reference, len(values), sum(values) / len(values))
        for (metric, reference), values in totals.items()
    ]


def print_scores(scores_file: Path, max_bytes: int = 2_000_000) -> None:
    """Print the scores file to the log: gzipped and base64-encoded when small enough, else a per-metric mean table."""
    raw = Path(scores_file).read_bytes()
    encoded = base64.b64encode(gzip.compress(raw)).decode()
    if len(encoded) <= max_bytes:
        print(
            f"scores file {Path(scores_file).name}: {len(raw)} bytes, {len(encoded)} bytes gzipped in base64"
        )
        print(
            "decode with: sed -n '/^BEGIN SCORES/,/^END SCORES/p' LOG | sed '1d;$d' | base64 -d | gunzip"
        )
        print("BEGIN SCORES JSON GZIP BASE64")
        for start in range(0, len(encoded), 76):
            print(encoded[start : start + 76])
        print("END SCORES JSON GZIP BASE64")
        return
    print(
        f"scores file {Path(scores_file).name}: {len(encoded)} bytes encoded, too large for the log"
    )
    print("BEGIN SCORES MEAN TABLE")
    print("metric\treference\tvalues\tmean")
    for metric, reference, count, mean in _metric_means(json.loads(raw)):
        print(f"{metric}\t{reference}\t{count}\t{mean:.6g}")
    print("END SCORES MEAN TABLE")


def shard_sizes(start_count: int, shard_count: int) -> list[int]:
    """Start dates of each shard, largest first: every shard but the last holds an even number of start dates (the
    geostrophic currents are computed by pairs, see shards.py), for example 14, 14, 12 and 12 for 52 in 4 shards.
    """
    pair_count = (start_count + 1) // 2
    used_shard_count = max(1, min(shard_count, pair_count))
    pairs = [
        pair_count // used_shard_count + (index < pair_count % used_shard_count)
        for index in range(used_shard_count)
    ]
    sizes = [2 * pairs_of_shard for pairs_of_shard in pairs]
    return sizes[:-1] + [sizes[-1] - (sum(sizes) - start_count)]


def put_marker(
    bucket: str, prefix: str, name: str, message: str = "", quiet: bool = False
) -> None:
    """Write a small JSON object at ``prefix/name``: the last shard job reads these markers of its siblings."""
    body = json.dumps({"status": name, "message": message}) + "\n"
    key = f"{_normalized_prefix(prefix)}/{name}"
    _s3_client().put_object(
        Bucket=bucket, Key=key, Body=body.encode(), ContentType="application/json"
    )
    if not quiet:
        print(f"Marker s3://{bucket}/{key} written", flush=True)


def put_diagnostics(
    client, bucket: str, prefix: str, job_name: str, files: dict[str, bytes]
) -> None:
    """Write each of ``files`` (name to content) under ``prefix/diagnostics/<job_name>/``."""
    for name, body in files.items():
        key = f"{_normalized_prefix(prefix)}/{DIAGNOSTICS_FOLDER}/{job_name}/{name}"
        client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="text/plain")


def heartbeat_line(
    epoch: float, job_name: str, stage: str, step: str, peak_bytes: int
) -> str:
    """One line of the heartbeat history of an attempt."""
    when = datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc)
    return f"{when:%Y-%m-%dT%H:%M:%SZ}\t{job_name}\t{stage}\t{step}\t{peak_bytes / 1e9:.2f} GB\n"


def last_trace(client, bucket: str, prefix: str) -> str:
    """The last step and peak memory that the latest attempt of the shard wrote to its heartbeat history, as
    ``attempt <name> last at <time>, stage <stage>, step <step>, peak memory <GB>``; '' when there is none.
    """
    folder = f"{_normalized_prefix(prefix)}/{DIAGNOSTICS_FOLDER}/"
    entries = [
        entry
        for page in client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=folder
        )
        for entry in page.get("Contents", [])
        if entry["Key"].endswith("/heartbeat.txt")
    ]
    if not entries:
        return ""
    latest = max(entries, key=lambda entry: entry["LastModified"])
    lines = (
        client.get_object(Bucket=bucket, Key=latest["Key"])["Body"]
        .read()
        .decode(errors="replace")
        .splitlines()
    )
    fields = (lines[-1].split("\t") + [""] * 5)[:5] if lines else []
    if not fields or not fields[0]:
        return ""
    when, name, stage, step, peak = fields
    return f"attempt {name} last at {when}, stage {stage}, step {step or 'none'}, peak memory {peak}"


# EDITO service names are at most this long; launch.py shortens the challenger part to fit.
MAX_SERVICE_NAME_LENGTH = 50


def _attempt(name: str) -> tuple[str, int]:
    """The shard job name without its relaunch suffix, and the relaunch number (0 for the first attempt)."""
    match = re.fullmatch(r"(.+)-r([0-9]+)", name)
    return (match.group(1), int(match.group(2))) if match else (name, 0)


def _same_base(first: str, second: str) -> bool:
    """Whether two attempt names without their -rN are one job's: equal, or equal but for the challenger, which a
    longer -rN suffix shortens in the middle of the name (the start and the run id and shard tail stay whole).
    """
    if first == second:
        return True
    short, long_ = sorted((first, second), key=len)
    head = next(
        (index for index, (x, y) in enumerate(zip(short, long_)) if x != y), len(short)
    )
    tail = 0
    while tail < len(short) - head and short[-1 - tail] == long_[-1 - tail]:
        tail += 1
    return head > 0 and tail > 0 and head + tail == len(short)


def _earlier_attempt(writer: str, job_name: str) -> bool:
    """True when ``writer`` is an earlier attempt of the shard job ``job_name`` (same base name, lower -rN)."""
    if not writer or not job_name:
        return False
    (writer_base, writer_number), (base, number) = _attempt(writer), _attempt(job_name)
    # Only a name at the length limit has a shortened challenger: otherwise a different challenger with a longer name
    # (glo12 and glo12_persistence) would pass for the same job.
    if writer_base != base and len(job_name) < MAX_SERVICE_NAME_LENGTH - 1:
        return False
    return writer_number < number and _same_base(writer_base, base)


def clear_shard_output(bucket: str, prefix: str, job_name: str = "") -> None:
    """Delete what a previous attempt left under the shard ``prefix`` (its markers and any partial output): a rerun
    with OVERWRITE starts from an empty shard, so no file of the failed attempt can reach the merge. The
    ``diagnostics/`` folder is kept: it holds the traces of the earlier attempts, and the merge skips it.

    It deletes only a dev shard folder (``dev/.../shards/shard-<n>``), never a finished shard, and never one whose
    heartbeat shows another job writing it now. A recent heartbeat of an earlier attempt of the same shard does not
    block: a relaunch happens only once that attempt is confirmed failed and its service deleted.
    """
    prefix = _normalized_prefix(prefix)
    if (
        ".." in prefix.split("/")
        or "" in prefix.split("/")
        or not re.fullmatch(r"dev/.+/shards/shard-[0-9]+", prefix)
    ):
        sys.exit(
            f"Refusing to clear s3://{bucket}/{prefix}/: a relaunch with OVERWRITE clears only a"
            " dev/<run>/<challenger>/shards/shard-<n> folder. This output prefix is not one: launch the run under dev/"
            " (as the workflow does), or delete the shard folder by hand before relaunching it"
        )
    client = _s3_client()
    if _key_exists(client, bucket, f"{prefix}/{DONE_MARKER}"):
        sys.exit(
            f"Refusing to clear s3://{bucket}/{prefix}/: this shard is already done"
        )
    heartbeat = _last_modified(client, bucket, f"{prefix}/{HEARTBEAT_MARKER}")
    if heartbeat is not None and time.time() - heartbeat < 2 * HEARTBEAT_MINUTES * 60:
        body = client.get_object(Bucket=bucket, Key=f"{prefix}/{HEARTBEAT_MARKER}")[
            "Body"
        ].read()
        try:
            writer = str(json.loads(body or b"{}").get("message", ""))
        except (json.JSONDecodeError, AttributeError):
            writer = ""
        if _earlier_attempt(writer, job_name):
            print(
                f"Ignoring the recent heartbeat of {writer}, an earlier attempt of this shard"
            )
        else:
            sys.exit(
                f"Refusing to clear s3://{bucket}/{prefix}/: another job wrote its heartbeat a few minutes ago"
            )
    keys = [
        entry["Key"]
        for page in client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix + "/"
        )
        for entry in page.get("Contents", [])
        if not entry["Key"].startswith(f"{prefix}/{DIAGNOSTICS_FOLDER}/")
    ]
    for key in keys:
        client.delete_object(Bucket=bucket, Key=key)
    if keys:
        print(
            f"Deleted {len(keys)} objects of a previous attempt under s3://{bucket}/{prefix}/"
        )


def _last_modified(client, bucket: str, key: str) -> float | None:
    """The modification time (epoch seconds) of the object ``key`` itself, None when it does not exist."""
    response = client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return next(
        (
            entry["LastModified"].timestamp()
            for entry in response.get("Contents", [])
            if entry["Key"] == key
        ),
        None,
    )


def _key_exists(client, bucket: str, key: str) -> bool:
    return _last_modified(client, bucket, key) is not None


def dead_shard_reason(
    client, bucket: str, prefix: str, now: float, launched_at: float
) -> str:
    """Why a shard without a done or failed marker looks dead, or an empty string while it may still run or wait for
    quota: a heartbeat older than ``STALE_HEARTBEAT_MINUTES``, or none ``NO_HEARTBEAT_HOURS`` after its launch.
    """
    heartbeat = _last_modified(client, bucket, f"{prefix}/{HEARTBEAT_MARKER}")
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


def shard_states(client, bucket: str, prefixes: list[str]) -> dict[str, str]:
    """``done``, ``failed`` or ``running`` for each shard prefix, from its markers."""
    states = {}
    for prefix in map(_normalized_prefix, prefixes):
        if _key_exists(client, bucket, f"{prefix}/{FAILED_MARKER}"):
            states[prefix] = "failed"
        elif _key_exists(client, bucket, f"{prefix}/{DONE_MARKER}"):
            states[prefix] = "done"
        else:
            states[prefix] = "running"
    return states


def shard_commits(client, bucket: str, prefixes: list[str]) -> dict[str, str]:
    """The commit each done shard recorded in its done marker ("" when it recorded none)."""
    commits = {}
    for prefix in map(_normalized_prefix, prefixes):
        body = client.get_object(Bucket=bucket, Key=f"{prefix}/{DONE_MARKER}")[
            "Body"
        ].read()
        commits[prefix] = json.loads(body or b"{}").get("message", "")
    return commits


def claim_once(client, bucket: str, key: str, owner: str) -> bool:
    """Write ``key`` only if it does not exist yet (``If-None-Match: *``): True for the one caller that wrote it. The
    listing before covers a store that would ignore the condition."""
    if _key_exists(client, bucket, key):
        return False
    try:
        client.put_object(
            Bucket=bucket, Key=key, Body=f"{owner}\n".encode(), IfNoneMatch="*"
        )
    except Exception as error:
        if "PreconditionFailed" in str(error) or "ConditionalRequestConflict" in str(
            error
        ):
            return False
        raise
    return True


def _comparison_key(row: dict) -> tuple:
    return tuple(
        str(row.get(name))
        for name in ("metric", "reference", "variable", "depth", "lead_day")
    )


def _finite_values(scores: dict) -> dict[tuple, float]:
    return {
        _comparison_key(row): float(row["value"])
        for row in scores.get("rows", [])
        if isinstance(row.get("value"), (int, float)) and math.isfinite(row["value"])
    }


def _region_name(scores: dict) -> str:
    region = scores.get("region", "global")
    return (
        str(region.get("display_name") or region.get("id"))
        if isinstance(region, dict)
        else str(region)
    )


def comparison_lines(
    ours: dict, main: dict, main_label: str, partial_label: str = ""
) -> list[str]:
    """Markdown table of the mean over lead days of every metric, reference, variable and depth found in both scores
    files (rows matched on these and the lead day), with the relative difference to main. ``partial_label`` names
    the start dates of a run that does not cover main's year, whose differences are then expected.
    """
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
        relative = (
            (our_mean - main_mean) / abs(main_mean) if main_mean else float("nan")
        )
        lines.append(
            f"| {' | '.join(group)} | {our_mean:.6g} | {main_mean:.6g} | {relative:+.2%} |"
        )
    return lines


def mark_failed_shard(message: str) -> None:
    """Write the failed marker of a shard job that stopped before job_runner.py: no sibling merges, report lists it.
    Nothing with ``UPLOAD=false``, which keeps the job off S3."""
    bucket, prefix = os.environ.get("OUTPUT_BUCKET", ""), os.environ.get(
        "OUTPUT_PREFIX", ""
    )
    upload = os.environ.get("UPLOAD", "true").strip().lower() not in (
        "false",
        "0",
        "no",
    )
    if os.environ.get("MODE") != "shard" or not bucket or not prefix or not upload:
        return
    try:
        put_marker(bucket, prefix, FAILED_MARKER, SETUP_FAILURE + message)
    except Exception as error:
        print(
            f"could not write the failed marker: {type(error).__name__}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="edito_job")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cpu-limit")
    commands.add_parser("mark-failed-shard").add_argument("message")
    parsed_arguments = parser.parse_args()
    if parsed_arguments.command == "cpu-limit":
        cpu_limit()
    else:
        mark_failed_shard(parsed_arguments.message)
