# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Evaluate a challenger year as several jobs, each on some of its start dates (a shard), then merge them: the command
line of ``oceanbench.core.sharding``, which documents how the merge gives the scores of one evaluation.

The start dates of a job are the ones of ``OCEANBENCH_START_DATES`` or ``OCEANBENCH_START_COUNT`` (all when neither
is set).

``evaluate-shard`` scores the start dates of one shard into ``--output-dir``, with the merge inputs in its
``merge-inputs`` directory, and the eddy census into ``--viewer-artifacts-dir``. Its Lagrangian particles are seeded
on ``--lagrangian-seeding-start-date``, the first start date of the whole year, as one evaluation of the year seeds
them.

``merge`` reads the shard directories, given in start date order, and writes the scores file of the year and, with
``--viewer-artifacts-dir``, its viewer data, maps included.

``eddy-census`` and ``eddy-merge`` do the same for the eddy census alone, to add it to viewer data built without
it: each shard detects the eddies of its start dates, and the merge copies them with their start index in the year
into ``insights/<challenger>/<region>/`` of the viewer directory. Nothing else of the viewer data is written.
"""

import argparse
import contextlib
from datetime import date
from pathlib import Path, PurePosixPath

from oceanbench.core import evaluate, sharding


def _challenger(arguments: argparse.Namespace) -> tuple[str, str]:
    return evaluate.read_challenger_python_code(arguments.challenger), PurePosixPath(arguments.challenger).stem


def evaluate_shard(arguments: argparse.Namespace) -> None:
    code, name = _challenger(arguments)
    region = evaluate.resolve_evaluation_region(arguments.region or None)
    seeding_start_date = (
        date.fromisoformat(arguments.lagrangian_seeding_start_date) if arguments.lagrangian_seeding_start_date else None
    )
    last_start_date = date.fromisoformat(arguments.last_start_date) if arguments.last_start_date else None
    markers = sharding.StepMarkers(Path(arguments.step_markers)) if arguments.step_markers else contextlib.nullcontext()
    with markers:
        scores_file = sharding.evaluate_shard(
            code,
            name,
            region,
            Path(arguments.output_dir),
            eddy_census_viewer_directory=Path(arguments.viewer_artifacts_dir),
            seeding_start_date=seeding_start_date,
            last_start_date=last_start_date,
        )
    print(f"Shard scores written to {scores_file}")


def merge(arguments: argparse.Namespace) -> None:
    code, name = _challenger(arguments)
    region = evaluate.resolve_evaluation_region(arguments.region or None)
    scores_file = sharding.merge(
        code,
        name,
        region,
        [Path(directory) for directory in arguments.shards],
        Path(arguments.output_dir),
        Path(arguments.viewer_artifacts_dir) if arguments.viewer_artifacts_dir else None,
    )
    print(f"Scores of {len(arguments.shards)} shards written to {scores_file}")


def eddy_census(arguments: argparse.Namespace) -> None:
    code, name = _challenger(arguments)
    region = evaluate.resolve_evaluation_region(arguments.region or None)
    challenger_dataset = evaluate.open_challenger_dataset(code)
    if sharding.write_eddy_census(challenger_dataset, name, region, Path(arguments.viewer_artifacts_dir)) is None:
        raise SystemExit("No eddy census possible: the grid is too coarse or py-eddy-tracker is not installed")
    print(f"Eddy census of {len(sharding.start_dates(challenger_dataset))} start dates written")


def eddy_merge(arguments: argparse.Namespace) -> None:
    code, name = _challenger(arguments)
    region = evaluate.resolve_evaluation_region(arguments.region or None)
    insights_directory = sharding.eddy_merge(
        code, name, region, [Path(directory) for directory in arguments.shards], Path(arguments.viewer_artifacts_dir)
    )
    print(f"Eddy census of {len(arguments.shards)} shards written to {insights_directory}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shards")
    commands = parser.add_subparsers(dest="command", required=True)
    shard = commands.add_parser("evaluate-shard")
    shard.add_argument("challenger")
    shard.add_argument("--output-dir", required=True)
    shard.add_argument("--viewer-artifacts-dir", required=True)
    shard.add_argument("--region", default="")
    shard.add_argument(
        "--lagrangian-seeding-start-date", default="", help="the first start date of the year, ISO format"
    )
    shard.add_argument(
        "--last-start-date", default="", help="the last start date of the year, ISO format (Class IV observations)"
    )
    shard.add_argument("--step-markers", default="", help="file to append the begin and end time of each step to")
    shard.set_defaults(function=evaluate_shard)
    merge_command = commands.add_parser("merge")
    merge_command.add_argument("challenger")
    merge_command.add_argument("shards", nargs="+", help="shard directories, in start date order")
    merge_command.add_argument("--output-dir", required=True)
    merge_command.add_argument("--viewer-artifacts-dir", default="")
    merge_command.add_argument("--region", default="")
    merge_command.set_defaults(function=merge)
    eddy_command = commands.add_parser("eddy-census")
    eddy_command.add_argument("challenger")
    eddy_command.add_argument("--viewer-artifacts-dir", required=True)
    eddy_command.add_argument("--region", default="")
    eddy_command.set_defaults(function=eddy_census)
    eddy_merge_command = commands.add_parser("eddy-merge")
    eddy_merge_command.add_argument("challenger")
    eddy_merge_command.add_argument("shards", nargs="+", help="eddy census shard directories, in start date order")
    eddy_merge_command.add_argument("--viewer-artifacts-dir", required=True)
    eddy_merge_command.add_argument("--region", default="")
    eddy_merge_command.set_defaults(function=eddy_merge)
    return parser


if __name__ == "__main__":
    parsed_arguments = _parser().parse_args()
    with contextlib.suppress(BrokenPipeError):
        parsed_arguments.function(parsed_arguments)
