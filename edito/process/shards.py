# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Evaluate a challenger year as several jobs, each on some of its start dates (a shard), then merge them: the command
line of ``oceanbench.core.sharding``, which documents how the merge gives the scores of one evaluation.

The start dates of a job are the ones of ``OCEANBENCH_START_DATES`` or ``OCEANBENCH_START_COUNT`` (all when neither
is set).

``evaluate-shard`` scores the start dates of one shard into ``--output-dir``, with the merge inputs in its
``merge-inputs`` directory. Its Lagrangian particles are seeded on ``--lagrangian-seeding-start-date``, the first
start date of the whole year, as one evaluation of the year seeds them.

``merge`` reads the shard directories, given in start date order, and writes the scores file of the year.

With ``--viewer-parts``, a shard also writes its part of the viewer data in the ``viewer`` directory of its output,
and ``merge --viewer-dir`` joins them. ``--class4-only`` scores the Class IV observations alone, for observations that
changed: the merge then updates ``--earlier-scores-file`` and the earlier files that ``--viewer-dir`` holds.
"""

import argparse
import contextlib
from datetime import date
from pathlib import Path, PurePosixPath

from oceanbench.core import evaluate, sharding
from oceanbench.core.mixed_layer_depth_progress import print_mixed_layer_depth_progress
from oceanbench.core.viewer_parts import parse_viewer_parts
from step_markers import StepMarkers


def _challenger(arguments: argparse.Namespace) -> tuple[str, str]:
    return evaluate.read_challenger_python_code(arguments.challenger), PurePosixPath(arguments.challenger).stem


def _evaluate_shard(arguments: argparse.Namespace) -> None:
    code, name = _challenger(arguments)
    region = evaluate.resolve_evaluation_region(arguments.region or None)
    seeding_start_date = (
        date.fromisoformat(arguments.lagrangian_seeding_start_date) if arguments.lagrangian_seeding_start_date else None
    )
    last_start_date = date.fromisoformat(arguments.last_start_date) if arguments.last_start_date else None
    markers = StepMarkers(Path(arguments.step_markers)) if arguments.step_markers else contextlib.nullcontext()
    with markers:
        scores_file = sharding.evaluate_shard(
            code,
            name,
            region,
            Path(arguments.output_dir),
            seeding_start_date=seeding_start_date,
            last_start_date=last_start_date,
            viewer_parts=parse_viewer_parts(arguments.viewer_parts) if arguments.viewer_parts else None,
            class4_only=arguments.class4_only,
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
        viewer_directory=Path(arguments.viewer_dir) if arguments.viewer_dir else None,
        earlier_scores_file=Path(arguments.earlier_scores_file) if arguments.earlier_scores_file else None,
    )
    print(f"Scores of {len(arguments.shards)} shards written to {scores_file}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shards")
    commands = parser.add_subparsers(dest="command", required=True)
    shard = commands.add_parser("evaluate-shard")
    shard.add_argument("challenger")
    shard.add_argument("--output-dir", required=True)
    shard.add_argument("--region", default="")
    shard.add_argument(
        "--lagrangian-seeding-start-date", default="", help="the first start date of the year, ISO format"
    )
    shard.add_argument(
        "--last-start-date", default="", help="the last start date of the year, ISO format (Class IV observations)"
    )
    shard.add_argument("--step-markers", default="", help="file to append the begin and end time of each step to")
    shard.add_argument("--viewer-parts", default="", help="also write these kinds of viewer files, or all")
    shard.add_argument("--class4-only", action="store_true", help="score the Class IV observations alone")
    shard.set_defaults(function=_evaluate_shard)
    merge_command = commands.add_parser("merge")
    merge_command.add_argument("challenger")
    merge_command.add_argument("shards", nargs="+", help="shard directories, in start date order")
    merge_command.add_argument("--output-dir", required=True)
    merge_command.add_argument("--region", default="")
    merge_command.add_argument("--viewer-dir", default="", help="join the viewer data of the shards into it")
    merge_command.add_argument("--earlier-scores-file", default="", help="scores file that Class IV shards update")
    merge_command.set_defaults(function=merge)
    return parser


if __name__ == "__main__":
    parsed_arguments = _parser().parse_args()
    print_mixed_layer_depth_progress()
    with contextlib.suppress(BrokenPipeError):
        parsed_arguments.function(parsed_arguments)
