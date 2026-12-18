# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from urllib.request import Request, urlopen

from oceanbench.core.local_stage import cleanup_local_stage_directory
from oceanbench.core.evaluation_year import SUPPORTED_EVALUATION_YEARS
from oceanbench.core.regions import RegionLike, get_pre_defined_region_names, load_region_file
from oceanbench.core.runtime_configuration import RuntimeConfiguration, runtime_configuration_from_environment
from oceanbench.core.version import __version__

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/mercator-ocean/oceanbench"
GITHUB_API_BASE = "https://api.github.com/repos/mercator-ocean/oceanbench/contents"
CHALLENGER_DIRECTORY = "challenger_datasets"


@dataclass(frozen=True)
class EvaluationResult:
    challenger: str
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


def _get_version_ref() -> str:
    return f"v{__version__}"


def _resolve_all_challenger_urls() -> list[str]:
    ref = _get_version_ref()
    url = f"{GITHUB_API_BASE}/{CHALLENGER_DIRECTORY}?ref={ref}"
    request = Request(url, headers={"Accept": "application/vnd.github.v3+json"})
    with urlopen(request) as response:
        entries = json.loads(response.read())
    return [
        f"{GITHUB_RAW_BASE}/{ref}/{CHALLENGER_DIRECTORY}/{entry['name']}"
        for entry in entries
        if entry["name"].endswith(".py")
    ]


def _resolve_region_argument(args: argparse.Namespace) -> RegionLike:
    if args.region_file is not None:
        return load_region_file(args.region_file)
    return args.region


def _evaluate_one(
    challenger: str,
    output_bucket: str | None,
    output_prefix: str | None,
    runtime_configuration: RuntimeConfiguration,
    region: RegionLike,
) -> EvaluationResult:
    try:
        from oceanbench.core.evaluate import evaluate_challenger

        evaluate_challenger(
            challenger_python_code_uri_or_local_path=challenger,
            output_bucket=output_bucket,
            output_prefix=output_prefix,
            runtime_configuration=runtime_configuration,
            region=region,
        )
        return EvaluationResult(challenger=challenger)
    except Exception as exception:
        traceback.print_exc()
        return EvaluationResult(challenger=challenger, error=f"{type(exception).__name__}: {exception}")


def _resolve_challengers(args: argparse.Namespace) -> list[str]:
    if args.all_challengers:
        return _resolve_all_challenger_urls()
    return args.challengers


def _evaluate_all(
    challengers: list[str],
    output_bucket: str | None,
    output_prefix: str | None,
    max_workers: int | None,
    runtime_configuration: RuntimeConfiguration,
    region: RegionLike,
) -> list[EvaluationResult]:
    if len(challengers) == 1:
        # In a worker process, the evaluation could not start the processes that compute its scores.
        return [_evaluate_one(challengers[0], output_bucket, output_prefix, runtime_configuration, region)]
    # Notebook evaluations are heavy and can leave substantial state behind in a
    # worker process. Recycle the worker after each challenger to avoid
    # cross-challenger memory growth during `oceanbench evaluate a.py b.py ...`.
    with ProcessPoolExecutor(max_workers=max_workers, max_tasks_per_child=1) as executor:
        futures = {
            executor.submit(
                _evaluate_one,
                challenger,
                output_bucket,
                output_prefix,
                runtime_configuration,
                region,
            ): challenger
            for challenger in challengers
        }
        return [future.result() for future in as_completed(futures)]


def _print_results(results: list[EvaluationResult]) -> None:
    for result in results:
        if result.success:
            print(f"OK: {result.challenger}")
        else:
            print(f"FAIL: {result.challenger}: {result.error}", file=sys.stderr)

    successes = sum(1 for result in results if result.success)
    failures = sum(1 for result in results if not result.success)
    print(f"\n{successes} succeeded, {failures} failed")


def _runtime_configuration_from_args(args: argparse.Namespace) -> RuntimeConfiguration:
    environment_configuration = runtime_configuration_from_environment()
    return RuntimeConfiguration(
        staged_components=(
            tuple(args.stage) if args.stage is not None else environment_configuration.staged_components
        ),
        stage_directory=args.stage_dir if args.stage_dir is not None else environment_configuration.stage_directory,
        stage_max_workers=(
            args.stage_max_workers
            if args.stage_max_workers is not None
            else environment_configuration.stage_max_workers
        ),
        remote_retries=(
            args.remote_retries if args.remote_retries is not None else environment_configuration.remote_retries
        ),
        evaluation_year=(
            args.evaluation_year if args.evaluation_year is not None else environment_configuration.evaluation_year
        ),
        class4_fast_interpolation=environment_configuration.class4_fast_interpolation,
    )


def _run_stage(args: argparse.Namespace) -> int:
    from oceanbench.core.stage import stage_challenger_assets

    try:
        defaults = RuntimeConfiguration()
        runtime_configuration = RuntimeConfiguration(
            staged_components=("all",),
            stage_directory=args.stage_dir,
            stage_max_workers=args.stage_max_workers or defaults.stage_max_workers,
            remote_retries=args.remote_retries or defaults.remote_retries,
            evaluation_year=args.evaluation_year or defaults.evaluation_year,
        )
        stage_challenger_assets(args.challenger, runtime_configuration, region=_resolve_region_argument(args))
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    challengers = _resolve_challengers(args)

    if not challengers:
        print(
            "Error: provide challenger files or use --all-challengers",
            file=sys.stderr,
        )
        return 1

    if args.max_workers is not None and args.max_workers < 1:
        print("Error: --max-workers must be >= 1", file=sys.stderr)
        return 1

    try:
        runtime_configuration = _runtime_configuration_from_args(args)
        region = _resolve_region_argument(args)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    results = _evaluate_all(
        challengers,
        args.output_bucket,
        args.output_prefix,
        args.max_workers,
        runtime_configuration,
        region,
    )
    if (
        runtime_configuration.has_local_stage()
        and runtime_configuration.stage_directory is None
        and not args.keep_stage
        and all(result.success for result in results)
    ):
        cleanup_local_stage_directory(runtime_configuration.resolved_stage_directory())
    _print_results(results)
    return 0 if all(result.success for result in results) else 1


def _build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(
        prog="oceanbench",
        description="OceanBench CLI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate one or more challengers",
        description="Evaluate challengers against OceanBench metrics.",
    )
    evaluate_parser.add_argument(
        "challengers",
        nargs="*",
        help="Challenger file paths or URLs to evaluate",
    )
    evaluate_parser.add_argument(
        "--all-challengers",
        action="store_true",
        help="Evaluate all challengers from GitHub for the current version",
    )
    evaluate_parser.add_argument(
        "--output-bucket",
        default=None,
        help="S3 bucket for output notebooks",
    )
    evaluate_parser.add_argument(
        "--output-prefix",
        default=None,
        help="S3 prefix for output notebooks",
    )
    evaluate_parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum number of worker processes to use for evaluation",
    )
    evaluate_parser.add_argument(
        "--stage",
        action="append",
        choices=["challenger", "references", "observations", "all"],
        help="Stage selected datasets locally before evaluation. Repeat the flag to enable multiple staging targets.",
    )
    evaluate_parser.add_argument(
        "--stage-dir",
        default=None,
        help="Directory used for local staging when --stage is enabled",
    )
    evaluate_parser.add_argument(
        "--stage-max-workers",
        type=int,
        default=None,
        help="Maximum number of worker threads used to build local stage data",
    )
    evaluate_parser.add_argument(
        "--remote-retries",
        type=int,
        default=None,
        help="Number of attempts for each remote data read, retrying transient failures",
    )
    evaluate_parser.add_argument(
        "--evaluation-year",
        type=int,
        choices=SUPPORTED_EVALUATION_YEARS,
        default=None,
        help="OceanBench evaluation year",
    )
    evaluate_parser.add_argument(
        "--keep-stage",
        action="store_true",
        help="Keep staged data after a successful evaluate command",
    )
    region_group = evaluate_parser.add_mutually_exclusive_group()
    region_group.add_argument(
        "--region",
        choices=get_pre_defined_region_names(),
        default=None,
        help="Official OceanBench region to evaluate on",
    )
    region_group.add_argument(
        "--region-file",
        default=None,
        help="Path to a JSON file describing a custom evaluation region",
    )
    stage_parser = subparsers.add_parser("stage", help="Stage all datasets needed by a challenger")
    stage_parser.add_argument("challenger", help="Challenger file path or URL")
    stage_parser.add_argument("--stage-dir", default=None)
    stage_parser.add_argument("--stage-max-workers", type=int, default=None)
    stage_parser.add_argument("--remote-retries", type=int, default=None)
    stage_parser.add_argument("--evaluation-year", type=int, choices=SUPPORTED_EVALUATION_YEARS, default=None)
    stage_region_group = stage_parser.add_mutually_exclusive_group()
    stage_region_group.add_argument("--region", choices=get_pre_defined_region_names(), default=None)
    stage_region_group.add_argument("--region-file", default=None)
    return parser, evaluate_parser


def main():
    parser, evaluate_parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "evaluate":
        if args.all_challengers and args.challengers:
            evaluate_parser.error("--all-challengers cannot be used with positional challenger arguments")
        sys.exit(_run_evaluate(args))
    if args.command == "stage":
        sys.exit(_run_stage(args))


if __name__ == "__main__":
    main()
