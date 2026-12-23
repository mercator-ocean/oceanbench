# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The plan of a run: challengers, start dates, shards, job inputs and service names."""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

from edito_job import (
    MAX_SERVICE_NAME_LENGTH,
    shard_sizes,
)
from edito_client import (
    JOB_BACKOFF_LIMIT,
    JOB_CPU,
    JOB_MEMORY,
    JOB_PREFIX,
)


CATALOG_ID = "core-processes"
PACKAGE_NAME = "generic"
PACKAGE_VERSION = "1.4.2"
BUCKET = "oceanbench-bucket"
DEFAULT_JOB_HOURS = 12
_YEAR_FIRST_START_DATE = date(2024, 1, 3)
_YEAR_LAST_START_DATE = date(2024, 12, 25)
START_DATES = tuple(
    (_YEAR_FIRST_START_DATE + timedelta(days=days)).isoformat()
    for days in range(0, (_YEAR_LAST_START_DATE - _YEAR_FIRST_START_DATE).days + 1, 7)
)
_QUICK_TEST_START_COUNT = 4
MINUTES_PER_START = {
    "glo12": 7.0,
    "glo12_persistence": 14.5,
    "wenhai": 17.0,
    "xihe": 18.0,
    "langya": 16.0,
    "glonet": 2.5,
    "hclimrep": 2.0,
    "njord": 2.7,
    "glo12_1_degree": 5.0,
    "glo12_persistence_1_degree": 6.5,
    "wenhai_1_degree": 10.0,
    "xihe_1_degree": 8.5,
    "langya_1_degree": 7.5,
    "glonet_1_degree": 2.5,
    "hclimrep_1_degree": 2.0,
    "njord_1_degree": 2.7,
}
DEFAULT_MINUTES_PER_START = 15.0
_SHARD_OVERHEAD_HOURS = 0.5
_TARGET_SHARD_MINUTES = 60.0
REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[2]
DEFAULT_REPOSITORY = "https://github.com/mercator-ocean/oceanbench.git"
DEFAULT_MIXED_LAYER_DEPTH_STORE = "s3://oceanbench-bucket/public/benchmark/mld-store"
LAUNCH_PREFIX_ROOT = "dev/benchmark/edito-button"
VIEWER_DATA = "viewer-data"


def service_name(job_prefix: str, challenger: str, run_id: str, suffix: str) -> str:
    tail = re.sub(r"[^a-z0-9-]+", "-", f"{run_id}-{suffix}".lower()).strip("-")
    stem = re.sub(r"[^a-z0-9-]+", "-", challenger.lower()).strip("-")
    room = MAX_SERVICE_NAME_LENGTH - len(job_prefix) - len(tail) - 1
    if room < 1:
        sys.exit(f"The run id {run_id!r} is too long for a service name of {MAX_SERVICE_NAME_LENGTH} characters")
    return f"{job_prefix}{stem[:room].strip('-')}-{tail}"


def _minutes_per_start(challenger: str) -> float:
    return MINUTES_PER_START.get(challenger, DEFAULT_MINUTES_PER_START)


def unmeasured_challengers(challengers: list[str]) -> list[str]:
    return [challenger for challenger in challengers if challenger not in MINUTES_PER_START]


def _auto_shard_count(challenger: str, start_count: int) -> int:
    pairs_per_shard = max(1, round(_TARGET_SHARD_MINUTES / (2 * _minutes_per_start(challenger))))
    pair_count = (start_count + 1) // 2
    return max(1, -(-pair_count // pairs_per_shard))


def _available_challengers() -> list[str]:
    return sorted(path.stem for path in (REPOSITORY_DIRECTORY / "challenger_datasets").glob("*.py"))


def _challengers(text: str) -> list[str]:
    available = _available_challengers()
    if text.strip() == "all":
        return available
    names = [name.strip().removesuffix(".py") for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in available]
    if unknown or not names:
        sys.exit(
            f"Unknown challenger {', '.join(unknown) or repr(text)}: the challengers of this branch are the files of"
            f" challenger_datasets/: {', '.join(available)}, or all"
        )
    return names


def _start_groups(start_dates: tuple[str, ...], sizes: list[int]) -> list[tuple[str, ...]]:
    ends = [sum(sizes[: index + 1]) for index in range(len(sizes))]
    return [start_dates[end - size : end] for size, end in zip(sizes, ends)]


def _selected_start_dates(scope: str) -> tuple[str, ...]:
    if scope == "year":
        return START_DATES
    if scope == "quick":
        return START_DATES[:_QUICK_TEST_START_COUNT]
    sys.exit(f"The scope is year or quick, not {scope!r}")


def dev_prefix(text: str) -> str:
    base = text.strip().strip("/")
    if not base.startswith("dev/") or ".." in base.split("/"):
        sys.exit(f"The output prefix must be under dev/, not {base!r}")
    return base


def launch_prefix(branch: str, run_id: str) -> str:
    return dev_prefix(f"{LAUNCH_PREFIX_ROOT}/{branch}/{run_id}")


def _launch_runs(client, branch: str) -> list[tuple[int, int]]:
    root = f"{LAUNCH_PREFIX_ROOT}/{branch}/"
    folders = {
        entry["Prefix"][len(root) :].rstrip("/")
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=root, Delimiter="/")
        for entry in page.get("CommonPrefixes", [])
    }
    return sorted(
        tuple(int(part) for part in folder.split("-")) for folder in folders if re.fullmatch(r"\d+-\d+", folder)
    )


def _github_headers(token: str) -> dict[str, str]:
    authorization = {"Authorization": f"Bearer {token}"} if token else {}
    return {"Accept": "application/vnd.github+json", **authorization}


def _github_run(repository: str, url_run_id: str) -> tuple[str, int]:
    this_repository = os.environ.get("GITHUB_REPOSITORY", "mercator-ocean/oceanbench")
    if repository.lower() != this_repository.lower():
        sys.exit(f"The run URL is of {repository}, not of {this_repository}: give a run of this repository")
    request = urllib.request.Request(
        f"https://api.github.com/repos/{this_repository}/actions/runs/{url_run_id}",
        headers=_github_headers(os.environ.get("GITHUB_TOKEN", "")),
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            run = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as error:
        sys.exit(f"Could not read run {url_run_id} of {this_repository} on GitHub: {error}")
    return run["head_branch"], int(run["run_number"])


def run_prefix(client, branch: str, run: str) -> str:
    text = run.strip()
    if "<" in text or ">" in text:
        sys.exit(f"{text!r} is a placeholder: leave the run empty for the latest launch of branch {branch}")
    if text.startswith("dev/"):
        return dev_prefix(text)
    url = re.fullmatch(
        r"https://github\.com/([^/]+/[^/]+)/actions/runs/(\d+)(?:/attempts/(\d+))?/?(?:job/\d+)?/?", text
    )
    if url:
        branch, run_number = _github_run(url.group(1), url.group(2))
        text = f"{run_number}-{url.group(3)}" if url.group(3) else str(run_number)
    number = re.fullmatch(r"#?(\d+)(?:-(\d+))?", text)
    if text and not number:
        sys.exit(f"The run {text!r} is not a run number such as 47, a run URL or empty (the latest launch)")
    runs = _launch_runs(client, branch)
    if number and number.group(2):
        runs = (
            [(int(number.group(1)), int(number.group(2)))]
            if (int(number.group(1)), int(number.group(2))) in runs
            else []
        )
    elif number:
        runs = [entry for entry in runs if entry[0] == int(number.group(1))]
    if not runs:
        which = f"run {text}" if text else "any launch"
        sys.exit(f"No output of {which} of branch {branch} under s3://{BUCKET}/{LAUNCH_PREFIX_ROOT}/{branch}/")
    return launch_prefix(branch, "-".join(str(part) for part in runs[-1]))


def _viewer_only(arguments: argparse.Namespace) -> bool:
    return getattr(arguments, "viewer_only", "false") == "true"


def _checked_shard_sizes(arguments: argparse.Namespace, challenger: str, start_count: int) -> list[int]:
    auto_count = _auto_shard_count(challenger, start_count)
    text = arguments.shards.strip()
    if text not in ("", "auto") and not (text.isdigit() and int(text) > 0):
        sys.exit(f"shards is auto or a positive number, not {arguments.shards!r}")
    if _viewer_only(arguments):
        return [start_count]
    sizes = shard_sizes(start_count, int(text) if text not in ("", "auto") else auto_count)
    hours = max(sizes) * _minutes_per_start(challenger) / 60 + _SHARD_OVERHEAD_HOURS
    max_runtime_hours = float(arguments.max_runtime_hours or DEFAULT_JOB_HOURS)
    if hours > max_runtime_hours:
        sys.exit(
            f"{challenger} in {len(sizes)} shard(s) needs about {hours:.0f} h per job, over"
            f" max_runtime_hours={max_runtime_hours:g}: choose more shards (auto gives {auto_count})"
        )
    return sizes


def _challenger_folder(output_prefix: str, challenger: str, region: str) -> str:
    base = dev_prefix(output_prefix)
    return f"{base}/{challenger}" if region == "global" else f"{base}/{region}/{challenger}"


def _viewer_inputs(arguments: argparse.Namespace, challenger: str, region: str) -> dict:
    viewer_parts = getattr(arguments, "viewer_parts", "").strip()
    earlier_prefix = getattr(arguments, "class4_only_from", "").strip()
    if _viewer_only(arguments) and (earlier_prefix or not viewer_parts):
        sys.exit("--viewer-only needs --viewer-parts, without --class4-only-from")
    return {
        **({"VIEWER_PARTS": viewer_parts} if viewer_parts else {}),
        **({"VIEWER_ONLY": "true"} if _viewer_only(arguments) else {}),
        **(
            {"EARLIER_OUTPUT_PREFIX": f"{_challenger_folder(earlier_prefix, challenger, region)}/merged"}
            if earlier_prefix
            else {}
        ),
    }


def _common_inputs(arguments: argparse.Namespace, challenger: str, region: str) -> dict:
    mixed_layer_depth_store = getattr(arguments, "mixed_layer_depth_store", DEFAULT_MIXED_LAYER_DEPTH_STORE).strip()
    return {
        "CHALLENGER": challenger,
        "REGION": region,
        "OUTPUT_BUCKET": BUCKET,
        "MAX_RUNTIME_HOURS": arguments.max_runtime_hours or str(DEFAULT_JOB_HOURS),
        **({"COMMIT": arguments.commit} if getattr(arguments, "commit", "") else {}),
        **({"OCEANBENCH_MIXED_LAYER_DEPTH_STORE": mixed_layer_depth_store} if mixed_layer_depth_store else {}),
        **_viewer_inputs(arguments, challenger, region),
    }


def _single_job(name_parts: list[str], common: dict, prefix: str, start_count: int | None) -> dict:
    inputs = {
        **common,
        "MODE": "evaluate",
        "OUTPUT_PREFIX": f"{prefix}/merged",
        **({"START_COUNT": str(start_count)} if start_count else {}),
    }
    return {"name_parts": [*name_parts, "all"], "inputs": inputs}


def _shard_jobs(
    name_parts: list[str], common: dict, prefix: str, start_dates: list[str], sizes: list[int], start_count: int | None
) -> list[dict]:
    shard_prefixes = [f"{prefix}/shards/shard-{index + 1}" for index in range(len(sizes))]
    merge_inputs = {
        "SHARD_PREFIXES": ",".join(shard_prefixes),
        "MERGE_OUTPUT_PREFIX": f"{prefix}/merged",
        **({"MERGE_START_COUNT": str(start_count)} if start_count else {}),
    }
    return [
        {
            "name_parts": [*name_parts, f"s{index + 1}"],
            "starts": len(group),
            "inputs": {
                **common,
                "MODE": "shard",
                "START_DATES": ",".join(group),
                "LAGRANGIAN_SEEDING_START_DATE": start_dates[0],
                "LAST_START_DATE": start_dates[-1],
                "OUTPUT_PREFIX": shard_prefixes[index],
                **merge_inputs,
            },
        }
        for index, group in enumerate(_start_groups(start_dates, sizes))
    ]


def _challenger_plan(arguments: argparse.Namespace, challenger: str, start_dates: list[str]) -> dict:
    start_count = None if arguments.scope == "year" else len(start_dates)
    sizes = _checked_shard_sizes(arguments, challenger, len(start_dates))
    region = getattr(arguments, "evaluation_region", "global")
    prefix = _challenger_folder(arguments.output_prefix, challenger, region)
    common = _common_inputs(arguments, challenger, region)
    name_parts = [JOB_PREFIX, challenger, arguments.run_id]
    jobs = (
        [_single_job(name_parts, common, prefix, start_count)]
        if len(sizes) == 1 and "EARLIER_OUTPUT_PREFIX" not in common
        else _shard_jobs(name_parts, common, prefix, start_dates, sizes, start_count)
    )
    return _plan_entry(arguments, challenger, prefix, jobs)


def _plan_entry(arguments: argparse.Namespace, challenger: str, prefix: str, jobs: list[dict]) -> dict:
    return {
        "challenger": challenger,
        "prefix": prefix,
        "jobs": [
            {
                **job,
                "name": service_name(*job["name_parts"]),
                "repository": getattr(arguments, "repository", DEFAULT_REPOSITORY),
                "branch": getattr(arguments, "branch", "main"),
                "dead_names": [],
            }
            for job in jobs
        ],
        "main_scores": getattr(arguments, "main_scores", "false") == "true",
    }


def viewer_data_plan(arguments: argparse.Namespace, runs: list[str]) -> dict:
    """The one job that brings the data of the ocean viewer up to date with the models of these runs."""
    prefix = _challenger_folder(arguments.output_prefix, VIEWER_DATA, "global")
    inputs = {
        "CHALLENGER": VIEWER_DATA,
        "OUTPUT_BUCKET": BUCKET,
        "MAX_RUNTIME_HOURS": arguments.max_runtime_hours or str(DEFAULT_JOB_HOURS),
        **({"COMMIT": arguments.commit} if getattr(arguments, "commit", "") else {}),
        "VIEWER_PARTS": "all",
        "VIEWER_ONLY": "true",
        "VIEWER_RUNS": ",".join(runs),
    }
    job = _single_job([JOB_PREFIX, VIEWER_DATA, arguments.run_id], inputs, prefix, None)
    return _plan_entry(arguments, VIEWER_DATA, prefix, [job])


def plan(arguments: argparse.Namespace) -> list[dict]:
    start_dates = _selected_start_dates(arguments.scope)
    challengers = [
        _challenger_plan(arguments, challenger, start_dates) for challenger in _challengers(arguments.challengers)
    ]
    return sorted(challengers, key=lambda entry: -len(entry["jobs"]))


def _friendly_name(name: str, actor: str) -> str:
    actor = re.sub(r"[^A-Za-z0-9_-]", "", actor)[:39]
    return f"{name} by {actor}" if actor else name


def launch_body(name: str, inputs: dict, repository: str, branch: str) -> dict:
    options = {
        "catalogType": "Process",
        "configuration": {
            "source": "My code is based on a Python or Shell script",
            "script": {
                "entrypointPath": "edito/process/run-evaluation.sh",
                "environmentPath": "edito/process/environment.yaml",
            },
            "git": {"repository": repository, "branch": branch},
        },
        "target": {
            "type": "My process should execute on EDITO Cloud",
            "edito": {
                "requests": {"cpu": JOB_CPU, "memory": JOB_MEMORY},
                "limits": {"cpu": JOB_CPU, "memory": JOB_MEMORY},
                "backoffLimit": JOB_BACKOFF_LIMIT,
            },
        },
        "processInputs": [{"name": key, "value": value} for key, value in {**inputs, "JOB_NAME": name}.items()],
        "s3": {
            "enabled": True,
            "accessKeyId": os.environ["AWS_ACCESS_KEY_ID"],
            "secretAccessKey": os.environ["AWS_SECRET_ACCESS_KEY"],
            "sessionToken": "",
            "endpoint": os.environ["AWS_S3_ENDPOINT"],
            "defaultRegion": os.environ.get("AWS_DEFAULT_REGION", ""),
        },
        "copernicusMarine": {
            "enabled": True,
            "username": os.environ["COPERNICUSMARINE_SERVICE_USERNAME"],
            "password": os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"],
        },
    }
    return {
        "catalogId": CATALOG_ID,
        "packageName": PACKAGE_NAME,
        "packageVersion": PACKAGE_VERSION,
        "name": name,
        "friendlyName": _friendly_name(name, os.environ.get("GITHUB_ACTOR", "")),
        "share": True,
        "options": options,
    }


def _dates_label(dates: list[str]) -> str:
    return f"from {dates[0]} to {dates[-1]}"


def starts_label(inputs: dict) -> str:
    if inputs.get("START_DATES"):
        dates = inputs["START_DATES"].split(",")
        return f"{len(dates)} {_dates_label(dates)}"
    return f"first {inputs['START_COUNT']}" if "START_COUNT" in inputs else "all"


def job_label(inputs: dict) -> str:
    shard = re.search(r"/shards/shard-([0-9]+)$", inputs.get("OUTPUT_PREFIX", ""))
    mode = f"shard {shard.group(1)}" if inputs["MODE"] == "shard" and shard else inputs["MODE"]
    if inputs.get("START_DATES"):
        dates = inputs["START_DATES"].split(",")
        return f"{mode}, {len(dates)} start dates {_dates_label(dates)}"
    count = f"first {inputs['START_COUNT']} start dates" if "START_COUNT" in inputs else "all start dates"
    return f"{mode}, {count}"


def _retry_name(job: dict, attempt: int) -> str:
    prefix, challenger, run_id, job_suffix = job["name_parts"]
    return service_name(prefix, challenger, run_id, f"{job_suffix}-r{attempt}")


def next_retry_name(job: dict) -> str:
    attempts = [
        int(match.group(1))
        for name in [*job.get("dead_names", []), job["name"]]
        for match in [re.search(r"-r([0-9]+)$", name)]
        if match
    ]
    return _retry_name(job, max(attempts, default=0) + 1)


def merge_job_inputs(shard_inputs: dict) -> dict:
    shard_only = ("START_DATES", "LAGRANGIAN_SEEDING_START_DATE", "LAST_START_DATE", "START_COUNT", "EARLIER_JOBS")
    inputs = {
        key: value
        for key, value in shard_inputs.items()
        if key not in (*shard_only, "MERGE_OUTPUT_PREFIX", "MERGE_START_COUNT")
    }
    inputs.update(MODE="merge", OUTPUT_PREFIX=shard_inputs["MERGE_OUTPUT_PREFIX"], OVERWRITE="true")
    if shard_inputs.get("MERGE_START_COUNT"):
        inputs["START_COUNT"] = shard_inputs["MERGE_START_COUNT"]
    return inputs
