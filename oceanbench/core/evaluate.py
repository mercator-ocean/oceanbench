# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import importlib.util
import json
import logging
import os
import sys
from collections.abc import Sequence
from datetime import date
from dataclasses import dataclass
from os import environ
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable
from urllib.request import urlopen

import pandas
import xarray

from oceanbench import metrics
from oceanbench.core import metrics as core_metrics
from oceanbench.core import mixed_layer_depth_cache
from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.s3_client import s3_client
from oceanbench.core.classIV_matchups import Class4Matchups
from oceanbench.core.regions import RegionLike, RegionSpec, region_to_dict, resolve_region
from oceanbench.core.runtime_configuration import (
    RuntimeConfiguration,
    runtime_configuration_from_environment,
    set_runtime_configuration,
)
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.start_date_selection import (
    StartDateSelection,
    select_start_dates,
    selecting_start_dates,
    start_date_selection,
)
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    GRIDDED_METRIC_FUNCTION_NAMES,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
    SCORES_SCHEMA_VERSION,
    scores_document,
    scores_file_name,
    write_scores_file,
)
from oceanbench.core.scores_page import scores_page_instructions, uploaded_scores_file_url
from oceanbench.core.version import __version__
from oceanbench.core.viewer_parts import CLASS4_VIEWER_PARTS, VIEWER_PARTS, parse_viewer_parts


def _parse_variable_environment(
    variable: str | None,
    environment_variable_name: OceanbenchEnvironmentVariable,
) -> str | None:
    return variable if variable else environ.get(environment_variable_name.value)


def _parse_input_non_manadatory(
    variable: str | None,
    environment_variable_name: OceanbenchEnvironmentVariable,
) -> str | None:
    return _parse_variable_environment(variable, environment_variable_name)


def _parse_input_mandatory(
    variable: str | None,
    environment_variable_name: OceanbenchEnvironmentVariable,
) -> str:
    parsed_variable = _parse_variable_environment(variable, environment_variable_name)
    if parsed_variable in (None, ""):
        raise Exception(
            f"Input {environment_variable_name.value} is mandatory for "
            + "OceanBench evaluation"
            + ", either as python parameter or environment variable"
        )
    return parsed_variable


def _resolve_region_input(region: RegionLike) -> RegionLike:
    if region is not None:
        return region
    return _parse_input_non_manadatory(
        None,
        OceanbenchEnvironmentVariable.OCEANBENCH_REGION,
    )


def resolve_evaluation_region(region: RegionLike) -> RegionSpec:
    return resolve_region(_resolve_region_input(region))


def read_challenger_python_code(
    challenger_python_code_uri_or_local_path: str,
) -> str:
    try:
        with open(challenger_python_code_uri_or_local_path, "r", encoding="utf8") as file:
            return file.read()
    except Exception:
        with urlopen(challenger_python_code_uri_or_local_path) as response:
            return response.read().decode("utf-8")


def _add_current_directory_to_python_path() -> None:
    # Same rule as IPython's InteractiveShellApp.init_path, so the challenger file imports what it imports in Jupyter.
    if "" in sys.path:
        return
    for index, path in enumerate(sys.path):
        if os.path.basename(path) in {"site-packages", "dist-packages"}:
            break
    else:
        index = 0
    sys.path.insert(index, "")


def start_date_selection_from_environment() -> StartDateSelection:
    return start_date_selection(
        environ.get(OceanbenchEnvironmentVariable.OCEANBENCH_START_DATES.value, ""),
        environ.get(OceanbenchEnvironmentVariable.OCEANBENCH_START_COUNT.value, ""),
    )


def open_challenger_dataset(
    challenger_python_code: str,
    selection: StartDateSelection | None = None,
) -> xarray.Dataset:
    selection = start_date_selection_from_environment() if selection is None else selection
    _add_current_directory_to_python_path()
    challenger_namespace: dict = {"__name__": "__main__"}
    with selecting_start_dates(selection):
        exec(challenger_python_code, challenger_namespace)
    return select_start_dates(challenger_namespace["challenger_dataset"], selection)


def evaluate_challenger(
    challenger_python_code_uri_or_local_path: str | None = None,
    output_bucket: str | None = None,
    output_prefix: str | None = None,
    runtime_configuration: RuntimeConfiguration | None = None,
    region: RegionLike = None,
    viewer_artifacts_directory: str | None = None,
    viewer_only: bool = False,
    scores_file: str | None = None,
    viewer_parts: str | None = None,
):
    """
    Compute all the benchmark scores for the given challenger dataset, by calling all functions of the `metrics` module.
    It runs the python code that opens the challenger dataset as `challenger_dataset: xarray.Dataset`, prints each score table and writes them to a scores file.

    This function is used for official evaluation.

    The scores file name is automatically derived from the challenger file name and the region:
    ``glonet.py`` becomes ``glonet.global.scores.json``.

    Parameters
    ----------
    challenger_python_code_uri_or_local_path : str, optional
        The python content that opens the challenger dataset. Required. Can be a remote file (URL), a DataURI or the path to a local file. Can also be configured with environment variable ``OCEANBENCH_CHALLENGER_PYTHON_CODE_URI_OR_LOCAL_PATH``.
    output_bucket : str, optional
        The destination S3 bucket of the scores file. If not provided, the scores file is written on the local filesystem. If provided, it is uploaded instead, using AWS S3 environment variables. Can also be configured with environment variable ``OCEANBENCH_OUTPUT_BUCKET``.
    output_prefix : str, optional
        The destination S3 prefix of the scores file. If ``output_bucket`` is not provided, this option is ignored. If provided, uses AWS S3 environment variables. Can also be configured with environment variable ``OCEANBENCH_OUTPUT_PREFIX``.
    runtime_configuration : RuntimeConfiguration, optional
        Runtime settings applied to the evaluation, including staging and remote retry behavior.
    region : str, RegionSpec, or None, optional
        The OceanBench region to evaluate on. This can be an official region id such as ``global`` or ``ibi``, or a custom ``oceanbench.regions.RegionSpec`` value.
    viewer_artifacts_directory : str, optional
        A local directory to also write the viewer data of the challenger to, after the scores file. The directory mirrors the viewer data prefix and can hold several challengers. Needs the optional ``viewer`` extra. Can also be configured with environment variable ``OCEANBENCH_VIEWER_ARTIFACTS_DIR``.
    viewer_only : bool, optional
        Build only the viewer data and write no scores file. The ``scores`` part reads the score rows from the scores file of a previous evaluation, the Class IV parts recompute the match-ups, and the other parts (for example ``maps``) need neither. Needs ``viewer_artifacts_directory``.
    scores_file : str, optional
        With ``viewer_only``, the local scores file to read. By default, the scores file of the challenger and region is read from ``output_bucket``/``output_prefix`` if a bucket is given, else from the current directory.
    viewer_parts : str, optional
        The parts of the viewer data to write, a comma separated list of ``maps``, ``columns``, ``eddies``, ``matchups`` and ``scores``. All of them by default. The others are left as they are.
    """  # noqa
    resolved_challenger_python_code_uri_or_local_path = _parse_input_mandatory(
        challenger_python_code_uri_or_local_path,
        OceanbenchEnvironmentVariable.OCEANBENCH_CHALLENGER_PYTHON_CODE_URI_OR_LOCAL_PATH,
    )
    resolved_region = resolve_evaluation_region(region)
    resolved_output_bucket = _parse_input_non_manadatory(
        output_bucket,
        OceanbenchEnvironmentVariable.OCEANBENCH_OUTPUT_BUCKET,
    )
    resolved_output_prefix = _parse_input_non_manadatory(
        output_prefix,
        OceanbenchEnvironmentVariable.OCEANBENCH_OUTPUT_PREFIX,
    )
    resolved_runtime_configuration = runtime_configuration or runtime_configuration_from_environment()
    resolved_viewer_artifacts_directory = _parse_input_non_manadatory(
        viewer_artifacts_directory,
        OceanbenchEnvironmentVariable.OCEANBENCH_VIEWER_ARTIFACTS_DIR,
    )
    if viewer_only:
        if not resolved_viewer_artifacts_directory:
            raise ValueError("viewer_only needs a viewer artifacts directory")
        _build_viewer_data_only(
            resolved_challenger_python_code_uri_or_local_path,
            resolved_output_bucket,
            resolved_output_prefix,
            resolved_runtime_configuration,
            resolved_region,
            resolved_viewer_artifacts_directory,
            scores_file,
            parse_viewer_parts(viewer_parts),
        )
        return
    if scores_file:
        raise ValueError("scores_file is only used with viewer_only")
    _evaluate_challenger(
        resolved_challenger_python_code_uri_or_local_path,
        resolved_output_bucket,
        resolved_output_prefix,
        resolved_runtime_configuration,
        resolved_region,
        resolved_viewer_artifacts_directory,
        parse_viewer_parts(viewer_parts),
    )


STEP_LOGGER = logging.getLogger("oceanbench.steps")


def timed_step(timings: dict[str, float], step: str, function: Callable):
    STEP_LOGGER.info("begin %s", step, extra={"step": step, "event": "begin"})
    step_start = perf_counter()
    try:
        result = function()
    finally:
        STEP_LOGGER.info("end %s", step, extra={"step": step, "event": "end"})
    timings[step] = perf_counter() - step_start
    return result


@dataclass(frozen=True)
class MetricResults:

    tables: dict[str, pandas.DataFrame]
    gridded_start_scores: dict
    class4_sums: core_metrics.Class4StartSums | None
    lagrangian_start_deviations: dict
    class4_matchups: Class4Matchups | None = None


def _class4_result(
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    last_start_date: date | None,
    keep_sums: bool,
    keep_matchups: bool,
) -> tuple[pandas.DataFrame, tuple[core_metrics.Class4StartSums | None, Class4Matchups | None]]:
    if keep_sums and keep_matchups:
        table, sums, matchups = core_metrics.class4_rmsd_sums_and_matchups_compared_to_observations(
            challenger_dataset, region, last_start_date=last_start_date
        )
        return table, (sums, matchups)
    if keep_matchups:
        table, matchups = core_metrics.class4_rmsd_and_matchups_compared_to_observations(challenger_dataset, region)
        return table, (None, matchups)
    table, sums = core_metrics.class4_rmsd_and_sums_compared_to_observations(
        challenger_dataset, region, last_start_date=last_start_date
    )
    return table, (sums, None)


def _metric_result(
    metric_function_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    keep_start_scores: bool,
    keep_lagrangian_start_deviations: bool,
    lagrangian_seeding_mask: xarray.DataArray | None,
    class4_last_start_date: date | None,
    keep_class4_sums: bool,
    keep_class4_matchups: bool,
):
    if metric_function_name == CLASS4_METRIC_FUNCTION_NAME and (keep_class4_sums or keep_class4_matchups):
        return _class4_result(
            challenger_dataset, region, class4_last_start_date, keep_class4_sums, keep_class4_matchups
        )
    if keep_start_scores and metric_function_name in GRIDDED_METRIC_FUNCTION_NAMES:
        return core_metrics.gridded_metric_with_start_scores(metric_function_name, challenger_dataset, region)
    if keep_lagrangian_start_deviations and metric_function_name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
        return core_metrics.lagrangian_metric_with_start_deviations(
            metric_function_name, challenger_dataset, region, lagrangian_seeding_mask
        )
    return getattr(metrics, metric_function_name)(challenger_dataset, region=region), None


def _printed(metric_function_name: str, result: tuple) -> tuple:
    print(f"\n{metric_function_name}\n{result[0].to_string()}")
    return result


def _metric_results(
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    timings: dict[str, float],
    keep_start_scores: bool,
    keep_lagrangian_start_deviations: bool,
    lagrangian_seeding_mask: xarray.DataArray | None,
    class4_last_start_date: date | None,
    keep_class4_sums: bool,
    keep_class4_matchups: bool,
    metric_function_names: Sequence[str],
) -> dict:
    return {
        metric_function_name: _printed(
            metric_function_name,
            timed_step(
                timings,
                metric_function_name,
                lambda: _metric_result(
                    metric_function_name,
                    challenger_dataset,
                    region,
                    keep_start_scores,
                    keep_lagrangian_start_deviations,
                    lagrangian_seeding_mask,
                    class4_last_start_date,
                    keep_class4_sums,
                    keep_class4_matchups,
                ),
            ),
        )
        for metric_function_name in metric_function_names
    }


def evaluate_metrics(
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    timings: dict[str, float],
    keep_start_scores: bool = False,
    keep_lagrangian_start_deviations: bool = False,
    lagrangian_seeding_mask: xarray.DataArray | None = None,
    class4_last_start_date: date | None = None,
    keep_class4_sums: bool = False,
    keep_class4_matchups: bool = False,
    metric_function_names: Sequence[str] | None = None,
) -> MetricResults:
    with mixed_layer_depth_cache.evaluation_cache():
        results = _metric_results(
            challenger_dataset,
            region,
            timings,
            keep_start_scores,
            keep_lagrangian_start_deviations,
            lagrangian_seeding_mask,
            class4_last_start_date,
            keep_class4_sums,
            keep_class4_matchups,
            METRIC_FUNCTION_NAMES if metric_function_names is None else metric_function_names,
        )
    class4_sums, class4_matchups = results.get(CLASS4_METRIC_FUNCTION_NAME, (None, None))[1] or (None, None)
    return MetricResults(
        tables={name: table for name, (table, _) in results.items()},
        gridded_start_scores={
            name: kept
            for name, (_, kept) in results.items()
            if name in GRIDDED_METRIC_FUNCTION_NAMES and kept is not None
        },
        class4_sums=class4_sums,
        lagrangian_start_deviations={
            name: kept
            for name, (_, kept) in results.items()
            if name in LAGRANGIAN_METRIC_FUNCTION_NAMES and kept is not None
        },
        class4_matchups=class4_matchups,
    )


def start_tables_by_metric(gridded_start_scores: dict) -> dict:
    """The score tables of each start date by gridded metric function name, as the viewer data takes them."""
    return {name: list(scores.tables) for name, scores in gridded_start_scores.items()}


def format_evaluation_timings(timings: dict[str, float], scores_name: str) -> str:
    lines = [f"OceanBench step timings for {scores_name}:"]
    lines += [f"{duration:10.1f} s  {step}" for step, duration in timings.items()]
    return "\n".join(lines)


def _upload_scores_document(document: dict, output_file_name: str, output_bucket: str, output_name: str) -> None:
    with TemporaryDirectory() as temporary_directory:
        temporary_file_name = str(Path(temporary_directory) / output_file_name)
        write_scores_file(document, temporary_file_name)
        _upload_scores_file(temporary_file_name, output_bucket, output_name)


def _upload_scores_file(scores_file_name: str, output_bucket: str, output_name: str) -> None:
    s3_client().upload_file(
        scores_file_name,
        output_bucket,
        output_name,
        ExtraArgs={"ContentType": "application/json"},
    )


def _evaluate_challenger(
    challenger_python_code_uri_or_local_path: str,
    output_bucket: str | None,
    output_prefix: str | None,
    runtime_configuration: RuntimeConfiguration,
    region: RegionSpec,
    viewer_artifacts_directory: str | None = None,
    viewer_parts: Sequence[str] = VIEWER_PARTS,
):
    if viewer_artifacts_directory:
        require_viewer_extra()
    set_runtime_configuration(runtime_configuration)
    evaluation_start = perf_counter()
    timings: dict[str, float] = {}
    challenger_python_code = read_challenger_python_code(challenger_python_code_uri_or_local_path)
    selection = start_date_selection_from_environment()
    challenger_dataset = timed_step(
        timings,
        "open_challenger_dataset",
        lambda: open_challenger_dataset(challenger_python_code, selection),
    )
    with_viewer = bool(viewer_artifacts_directory)
    results = evaluate_metrics(
        challenger_dataset, region, timings, keep_start_scores=with_viewer, keep_class4_matchups=with_viewer
    )
    timings["total"] = perf_counter() - evaluation_start

    challenger_name = PurePosixPath(challenger_python_code_uri_or_local_path).stem
    output_file_name = scores_file_name(challenger_name, region)
    document = scores_document(
        challenger_name, challenger_python_code, challenger_dataset, region, results.tables, timings, selection
    )
    output_name = f"{output_prefix}/{output_file_name}" if output_prefix else output_file_name
    if output_bucket:
        _upload_scores_document(document, output_file_name, output_bucket, output_name)
    else:
        write_scores_file(document, output_file_name)
    print(format_evaluation_timings(timings, output_name))
    uploaded_url = uploaded_scores_file_url(output_bucket, output_name) if output_bucket else None
    print(scores_page_instructions(output_file_name, uploaded_url))
    if viewer_artifacts_directory:
        _build_viewer_data(
            viewer_artifacts_directory,
            challenger_name,
            challenger_dataset,
            region,
            results.class4_matchups,
            document["rows"],
            start_tables_by_metric(results.gridded_start_scores),
            viewer_parts,
        )


VIEWER_EXTRA_MODULES = ("pyarrow",)


def require_viewer_extra() -> None:
    """Fail early, before any scoring, when the optional ``viewer`` extra is not installed."""
    missing = [name for name in VIEWER_EXTRA_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(
            "Building the viewer data (--viewer-artifacts-dir or OCEANBENCH_VIEWER_ARTIFACTS_DIR) needs the optional "
            f"'viewer' extra, missing: {', '.join(missing)}. Install it with: pip install \"oceanbench[viewer]\""
        )


def _build_viewer_data(
    viewer_artifacts_directory: str,
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    matchups,
    document_rows: list,
    start_tables: dict | None = None,
    viewer_parts: Sequence[str] = VIEWER_PARTS,
) -> None:
    # Imported here so that scoring alone never loads the viewer builder and its optional dependencies.
    from oceanbench.publish.viewer_build import build_viewer_data

    viewer_start = perf_counter()
    build_viewer_data(
        viewer_artifacts_directory,
        challenger_name,
        challenger_dataset,
        region,
        matchups,
        document_rows,
        start_tables,
        viewer_parts,
    )
    viewer_duration = perf_counter() - viewer_start
    print(f"Viewer data for {challenger_name} written to {viewer_artifacts_directory} in {viewer_duration:.1f} s")


def read_scores_document(
    challenger_name: str,
    region: RegionSpec,
    output_bucket: str | None,
    output_prefix: str | None,
    scores_file: str | None,
) -> dict:
    output_file_name = scores_file_name(challenger_name, region)
    if scores_file:
        location = scores_file
    elif output_bucket:
        output_name = f"{output_prefix}/{output_file_name}" if output_prefix else output_file_name
        location = f"s3://{output_bucket}/{output_name}"
    else:
        location = output_file_name
    try:
        if scores_file or not output_bucket:
            with open(location, encoding="utf-8") as file:
                document = json.load(file)
        else:
            response = s3_client().get_object(Bucket=output_bucket, Key=output_name)
            document = json.loads(response["Body"].read())
    except FileNotFoundError:
        raise ValueError(f"No scores file at {location}: run evaluate without viewer_only first") from None
    try:
        validate_against_schema(document, f"scores-v{SCORES_SCHEMA_VERSION}")
    except Exception as error:
        raise ValueError(f"{location} is not a valid scores file: {error}") from error
    expected = {
        "challenger": challenger_name,
        "region": region_to_dict(region),
        "oceanbench_version": __version__,
    }
    for field, value in expected.items():
        if document[field] != value:
            raise ValueError(
                f"{location} does not match this evaluation: {field} is {document[field]!r}, expected {value!r}"
            )
    return document


def _build_viewer_data_only(
    challenger_python_code_uri_or_local_path: str,
    output_bucket: str | None,
    output_prefix: str | None,
    runtime_configuration: RuntimeConfiguration,
    region: RegionSpec,
    viewer_artifacts_directory: str,
    scores_file: str | None,
    viewer_parts: Sequence[str] = VIEWER_PARTS,
) -> None:
    require_viewer_extra()
    set_runtime_configuration(runtime_configuration)
    challenger_name = PurePosixPath(challenger_python_code_uri_or_local_path).stem
    # Checked before opening the dataset, so a missing or stale scores file fails fast.
    document_rows = (
        read_scores_document(challenger_name, region, output_bucket, output_prefix, scores_file)["rows"]
        if "scores" in viewer_parts
        else []
    )
    challenger_python_code = read_challenger_python_code(challenger_python_code_uri_or_local_path)
    challenger_dataset = open_challenger_dataset(challenger_python_code)
    needs_matchups = bool(set(viewer_parts) & set(CLASS4_VIEWER_PARTS))
    matchups = (
        core_metrics.class4_rmsd_and_matchups_compared_to_observations(challenger_dataset, region)[1]
        if needs_matchups
        else None
    )
    _build_viewer_data(
        viewer_artifacts_directory,
        challenger_name,
        challenger_dataset,
        region,
        matchups,
        document_rows,
        viewer_parts=viewer_parts,
    )
