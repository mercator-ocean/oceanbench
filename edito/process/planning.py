# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The plan of a run: challengers, start dates, shards, job inputs and service names."""

import argparse
import os
import re
import sys
from pathlib import Path

from edito_job import (
    MAX_SERVICE_NAME_LENGTH,
    shard_sizes,
)
from edito_client import (
    JOB_CPU,
    JOB_MEMORY,
)


CATALOG_ID = "core-processes"
PACKAGE_NAME = "generic"
PACKAGE_VERSION = "1.3.1"
BUCKET = "oceanbench-bucket"
# The per-job time limit when max_runtime_hours is empty.
DEFAULT_JOB_HOURS = 12
START_DATES = tuple(
    f"2024-{month:02d}-{day:02d}"
    for month, day in (
        (1, 3),
        (1, 10),
        (1, 17),
        (1, 24),
        (1, 31),
        (2, 7),
        (2, 14),
        (2, 21),
        (2, 28),
        (3, 6),
        (3, 13),
        (3, 20),
        (3, 27),
        (4, 3),
        (4, 10),
        (4, 17),
        (4, 24),
        (5, 1),
        (5, 8),
        (5, 15),
        (5, 22),
        (5, 29),
        (6, 5),
        (6, 12),
        (6, 19),
        (6, 26),
        (7, 3),
        (7, 10),
        (7, 17),
        (7, 24),
        (7, 31),
        (8, 7),
        (8, 14),
        (8, 21),
        (8, 28),
        (9, 4),
        (9, 11),
        (9, 18),
        (9, 25),
        (10, 2),
        (10, 9),
        (10, 16),
        (10, 23),
        (10, 30),
        (11, 6),
        (11, 13),
        (11, 20),
        (11, 27),
        (12, 4),
        (12, 11),
        (12, 18),
        (12, 25),
    )
)
QUICK_TEST_START_COUNT = 4
MAX_JOB_PREFIX_LENGTH = 12
# Minutes of evaluation per start date in one 7.2 CPU job, global region, read from S3 without staging. Measured from
# the step markers of the full-year t10 run of 2026-12-01 (range over its shards): glo12 5.5 to 8.0, langya 26 to 39,
# wenhai 22 to 38, xihe 23 to 38, glonet 1.9 to 2.5, 1 degree challengers 0.9 (hclimrep_1_degree) to 10.3
# (xihe_1_degree). Each value is the top of its range, a margin so that auto shards stay near one hour. The 1 degree
# variants read their full-resolution parent and interpolate it, so they cost like the parent's reads: the three
# 1/12 degree ones take xihe_1_degree's 10.3. Not measured: glo12_persistence (taken as glo12, same grid and size),
# hclimrep (conservative 5.0, about twice glonet), the other 1 degree variants, and every IBI run (IBI uses the
# global values, an upper bound for a smaller region). A challenger not listed takes the largest value.
MINUTES_PER_START = {
    "glo12": 8.0,
    "glo12_persistence": 8.0,  # not measured
    "wenhai": 38.0,
    "xihe": 38.0,
    "langya": 39.0,
    "glonet": 2.5,
    "hclimrep": 5.0,  # not measured
    "glo12_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "glo12_persistence_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "wenhai_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "xihe_1_degree": 10.3,
    "langya_1_degree": 10.3,  # not measured, taken as xihe_1_degree
    "glonet_1_degree": 3.0,  # not measured, conservative (hclimrep_1_degree measured 0.9)
    "hclimrep_1_degree": 3.0,  # measured 0.9, conservative like glonet_1_degree
}
# Setup before the evaluation and the merge of the last shard, counted in the max_runtime_hours guard.
SHARD_OVERHEAD_HOURS = 0.5
# auto: shards of about this many minutes of evaluation, so the 2 to 3 min of fixed setup stay near 5%.
TARGET_SHARD_MINUTES = 60.0
REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[2]
# The reference mixed layer depths of the full year, built once by a MODE=mld-store job: every job reads them, and
# checks one date against a fresh computation (VERIFY), never writes them.
DEFAULT_REPOSITORY = "https://github.com/mercator-ocean/oceanbench.git"
DEFAULT_MLD_STORE = "s3://oceanbench-bucket/public/benchmark/mld-store"


def job_prefix(text: str) -> str:
    """The service name prefix: lowercase letters, digits and dashes, starting with a letter, at most 12 characters."""
    prefix = text.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,%d}" % (MAX_JOB_PREFIX_LENGTH - 1), prefix):
        sys.exit(
            f"The job prefix {text!r} must start with a letter and hold at most {MAX_JOB_PREFIX_LENGTH}"
            " lowercase letters, digits and dashes"
        )
    return prefix


def service_name(job_prefix: str, challenger: str, run_id: str, suffix: str) -> str:
    """``<prefix><challenger>-<run id>-<suffix>``: only the challenger is shortened to fit, so that two runs never
    share a name."""
    tail = re.sub(r"[^a-z0-9-]+", "-", f"{run_id}-{suffix}".lower()).strip("-")
    stem = re.sub(r"[^a-z0-9-]+", "-", challenger.lower()).strip("-")
    room = MAX_SERVICE_NAME_LENGTH - len(job_prefix) - len(tail) - 1
    if room < 1:
        sys.exit(f"The run id {run_id!r} is too long for a service name of {MAX_SERVICE_NAME_LENGTH} characters")
    return f"{job_prefix}{stem[:room].strip('-')}-{tail}"


def minutes_per_start(challenger: str) -> float:
    return MINUTES_PER_START.get(challenger, max(MINUTES_PER_START.values()))


def auto_shard_count(challenger: str, start_count: int) -> int:
    """Shards of about TARGET_SHARD_MINUTES: a whole number of start date pairs per shard (shard_sizes)."""
    pairs_per_shard = max(1, round(TARGET_SHARD_MINUTES / (2 * minutes_per_start(challenger))))
    pair_count = (start_count + 1) // 2
    return max(1, -(-pair_count // pairs_per_shard))


def available_challengers() -> list[str]:
    """The challenger files."""
    return sorted(path.stem for path in (REPOSITORY_DIRECTORY / "challenger_datasets").glob("*.py"))


def _challengers(text: str) -> list[str]:
    available = available_challengers()
    if text.strip() == "all":
        return available
    names = [name.strip().removesuffix(".py") for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in available]
    if unknown or not names:
        sys.exit(f"Unknown challengers {unknown}: choose among {', '.join(available)} or all")
    return names


def _start_groups(start_dates: tuple[str, ...], sizes: list[int]) -> list[tuple[str, ...]]:
    ends = [sum(sizes[: index + 1]) for index in range(len(sizes))]
    return [start_dates[end - size : end] for size, end in zip(sizes, ends)]


def selected_start_dates(scope: str) -> tuple[str, ...]:
    if scope == "year":
        return START_DATES
    if scope == "quick":
        return START_DATES[:QUICK_TEST_START_COUNT]
    sys.exit(f"The scope is year or quick, not {scope!r}")


def dev_prefix(text: str) -> str:
    base = text.strip().strip("/")
    if not base.startswith("dev/") or ".." in base.split("/"):
        sys.exit(f"The output prefix must be under dev/, not {base!r}")
    return base


def plan(arguments: argparse.Namespace) -> list[dict]:
    """The jobs of every challenger, challengers with most jobs first; the last shard to finish merges."""
    start_dates = selected_start_dates(arguments.scope)
    start_count = None if arguments.scope == "year" else len(start_dates)
    base = dev_prefix(arguments.output_prefix)
    name_prefix = job_prefix(arguments.job_prefix)
    challengers = []
    for challenger in _challengers(arguments.challengers):
        auto_count = auto_shard_count(challenger, len(start_dates))
        text = arguments.shards.strip()
        if text not in ("", "auto") and not (text.isdigit() and int(text) > 0):
            sys.exit(f"shards is auto or a positive number, not {arguments.shards!r}")
        shard_count = int(text) if text not in ("", "auto") else auto_count
        sizes = shard_sizes(len(start_dates), shard_count)
        hours = max(sizes) * minutes_per_start(challenger) / 60 + SHARD_OVERHEAD_HOURS
        if hours > float(arguments.max_runtime_hours or DEFAULT_JOB_HOURS):
            sys.exit(
                f"{challenger} in {len(sizes)} shard(s) needs about {hours:.0f} h per job, over"
                f" max_runtime_hours={arguments.max_runtime_hours}: choose more shards (auto gives {auto_count})"
            )
        region = getattr(arguments, "evaluation_region", "global")
        prefix = f"{base}/{challenger}" if region == "global" else f"{base}/{region}/{challenger}"
        common = {
            "CHALLENGER": challenger,
            "REGION": region,
            "OUTPUT_BUCKET": BUCKET,
            "MAX_RUNTIME_HOURS": arguments.max_runtime_hours or str(DEFAULT_JOB_HOURS),
            **({"COMMIT": arguments.commit} if getattr(arguments, "commit", "") else {}),
        }
        mld_store = getattr(arguments, "mld_store", DEFAULT_MLD_STORE).strip()
        if mld_store:
            common.update(OCEANBENCH_MLD_STORE=mld_store, OCEANBENCH_MLD_STORE_VERIFY="1")
        jobs = []
        if len(sizes) == 1:
            inputs = {**common, "MODE": "evaluate", "OUTPUT_PREFIX": f"{prefix}/merged", "COMPARE_WITH_MAIN": "true"}
            if start_count:
                inputs["START_COUNT"] = str(start_count)
            jobs.append({"name_parts": [name_prefix, challenger, arguments.run_id, "all"], "inputs": inputs})
        else:
            shard_prefixes = [f"{prefix}/shards/shard-{index + 1}" for index in range(len(sizes))]
            merge_inputs = {
                "SHARD_PREFIXES": ",".join(shard_prefixes),
                "MERGE_OUTPUT_PREFIX": f"{prefix}/merged",
                "COMPARE_WITH_MAIN": "true",
            }
            if start_count:
                merge_inputs["MERGE_START_COUNT"] = str(start_count)
            for index, group in enumerate(_start_groups(start_dates, sizes)):
                jobs.append(
                    {
                        "name_parts": [name_prefix, challenger, arguments.run_id, f"s{index + 1}"],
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
                )
        for job in jobs:
            job.update(
                name=service_name(*job["name_parts"]),
                repository=getattr(arguments, "repository", DEFAULT_REPOSITORY),
                branch=getattr(arguments, "branch", "main"),
                dead_names=[],
            )
        challengers.append({"challenger": challenger, "prefix": prefix, "jobs": jobs})
    challengers.sort(key=lambda entry: -len(entry["jobs"]))
    return challengers


def friendly_name(name: str, actor: str) -> str:
    """The Datalab name of a job: its service name and the GitHub user who launched it (letters, digits, - and _)."""
    actor = re.sub(r"[^A-Za-z0-9_-]", "", actor)[:39]
    return f"{name} by {actor}" if actor else name


def launch_body(name: str, inputs: dict, repository: str, branch: str) -> dict:
    """The generic process clones ``branch``; run-evaluation.sh then checks out ``COMMIT`` when given."""
    options = {
        # EDITO lists a service under My processes, not My applications, by this key, as its Process catalog sets it.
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
            },
        },
        # JOB_NAME lets a shard tell the heartbeat of its own earlier attempt from that of another job.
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
        "friendlyName": friendly_name(name, os.environ.get("GITHUB_ACTOR", "")),
        # Shared so every project member sees the job in the Datalab, whoever launched it.
        "share": True,
        "options": options,
    }


def _retry_name(job: dict, attempt: int) -> str:
    """The name of a relaunch: the run id and suffix stay whole, only the challenger is shortened to fit."""
    suffix = f"-r{attempt}"
    if job.get("name_parts"):
        prefix, challenger, run_id, job_suffix = job["name_parts"]
        return service_name(prefix, challenger, run_id, f"{job_suffix}{suffix}")
    stem = re.sub(r"-r[0-9]+$", "", job["name"])
    return f"{stem[: MAX_SERVICE_NAME_LENGTH - len(suffix)].rstrip('-')}{suffix}"


def starts_label(inputs: dict) -> str:
    dates = inputs.get("START_DATES", "")
    if dates:
        first, *_, last = dates.split(",") if "," in dates else (dates, dates)
        return f"{len(dates.split(','))} from {first} to {last}"
    return f"first {inputs['START_COUNT']}" if "START_COUNT" in inputs else "all"


def next_retry_name(job: dict) -> str:
    attempts = [
        int(match.group(1))
        for name in [*job.get("dead_names", []), job["name"]]
        for match in [re.search(r"-r([0-9]+)$", name)]
        if match
    ]
    return _retry_name(job, max(attempts, default=0) + 1)


def merge_job_inputs(shard_inputs: dict) -> dict:
    """The inputs of a ``MODE=merge`` job over the shards of a challenger, built as ``job_runner.merge_settings``
    builds those of the merge that the last shard runs, with OVERWRITE for the partial output of a failed merge."""
    shard_only = ("START_DATES", "LAGRANGIAN_SEEDING_START_DATE", "LAST_START_DATE", "START_COUNT")
    inputs = {
        key: value
        for key, value in shard_inputs.items()
        if key not in (*shard_only, "MERGE_OUTPUT_PREFIX", "MERGE_START_COUNT")
    }
    inputs.update(MODE="merge", OUTPUT_PREFIX=shard_inputs["MERGE_OUTPUT_PREFIX"], OVERWRITE="true")
    if shard_inputs.get("MERGE_START_COUNT"):
        inputs["START_COUNT"] = shard_inputs["MERGE_START_COUNT"]
    return inputs
