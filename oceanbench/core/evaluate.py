# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import logging
import os
import sys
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
from oceanbench.core.regions import RegionLike, RegionSpec, resolve_region
from oceanbench.core.lead_day_utils import lead_day_labels
from oceanbench.core.reanalysis import assimilated_observations, is_reanalysis, scored_days_as_start_dates
from oceanbench.core.reanalysis_scores import reanalysis_scores_document, reanalysis_scores_file_name
from oceanbench.core.runtime_configuration import (
    RuntimeConfiguration,
    runtime_configuration_from_environment,
    set_runtime_configuration,
)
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
    scores_document,
    scores_file_name,
    write_scores_file,
)
from oceanbench.core.scores_page import scores_page_instructions, uploaded_scores_file_url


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


def _run_challenger_python_code(challenger_python_code: str, selection: StartDateSelection) -> xarray.Dataset:
    _add_current_directory_to_python_path()
    challenger_namespace: dict = {"__name__": "__main__"}
    with selecting_start_dates(selection):
        exec(challenger_python_code, challenger_namespace)
    return challenger_namespace["challenger_dataset"]


def open_challenger_dataset(
    challenger_python_code: str,
    selection: StartDateSelection | None = None,
) -> xarray.Dataset:
    selection = start_date_selection_from_environment() if selection is None else selection
    challenger_dataset = _run_challenger_python_code(challenger_python_code, selection)
    if is_reanalysis(challenger_dataset):
        raise ValueError("A reanalysis has no start dates, it is only evaluated with `oceanbench evaluate`")
    return select_start_dates(challenger_dataset, selection)


def evaluate_challenger(
    challenger_python_code_uri_or_local_path: str | None = None,
    output_bucket: str | None = None,
    output_prefix: str | None = None,
    runtime_configuration: RuntimeConfiguration | None = None,
    region: RegionLike = None,
):
    """
    Compute all the benchmark scores for the given challenger dataset, by calling all functions of the `metrics` module.
    It runs the python code that opens the challenger dataset as `challenger_dataset: xarray.Dataset`, prints each score table and writes them to a scores file.

    This function is used for official evaluation.

    The scores file name is automatically derived from the challenger file name and the region:
    ``glonet.py`` becomes ``glonet.global.scores.json``.

    A dataset with daily fields on a ``time`` dimension and no lead days is a reanalysis.
    It is only compared to observations and its scores file is ``<name>.<region>.reanalysis-scores.json``.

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
    _evaluate_challenger(
        resolved_challenger_python_code_uri_or_local_path,
        resolved_output_bucket,
        resolved_output_prefix,
        resolved_runtime_configuration,
        resolved_region,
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


def _metric_result(
    metric_function_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    keep_start_scores: bool,
    keep_lagrangian_start_deviations: bool,
    lagrangian_seeding_mask: xarray.DataArray | None,
    class4_last_start_date: date | None,
):
    if keep_start_scores and metric_function_name == CLASS4_METRIC_FUNCTION_NAME:
        return core_metrics.class4_rmsd_and_sums_compared_to_observations(
            challenger_dataset, region, last_start_date=class4_last_start_date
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
                ),
            ),
        )
        for metric_function_name in METRIC_FUNCTION_NAMES
    }


def evaluate_metrics(
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    timings: dict[str, float],
    keep_start_scores: bool = False,
    keep_lagrangian_start_deviations: bool = False,
    lagrangian_seeding_mask: xarray.DataArray | None = None,
    class4_last_start_date: date | None = None,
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
        )
    return MetricResults(
        tables={name: table for name, (table, _) in results.items()},
        gridded_start_scores={
            name: kept
            for name, (_, kept) in results.items()
            if name in GRIDDED_METRIC_FUNCTION_NAMES and kept is not None
        },
        class4_sums=results.get(CLASS4_METRIC_FUNCTION_NAME, (None, None))[1],
        lagrangian_start_deviations={
            name: kept
            for name, (_, kept) in results.items()
            if name in LAGRANGIAN_METRIC_FUNCTION_NAMES and kept is not None
        },
    )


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


def _forecast_scores_document(
    challenger_name: str,
    challenger_python_code: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    selection: StartDateSelection,
    timings: dict[str, float],
    evaluation_start: float,
) -> dict:
    selected_dataset = select_start_dates(challenger_dataset, selection)
    results = evaluate_metrics(selected_dataset, region, timings)
    timings["total"] = perf_counter() - evaluation_start
    return scores_document(
        challenger_name, challenger_python_code, selected_dataset, region, results.tables, timings, selection
    )


def _reanalysis_scores_document(
    reanalysis_name: str,
    reanalysis_python_code: str,
    reanalysis_dataset: xarray.Dataset,
    region: RegionSpec,
    selection: StartDateSelection,
    timings: dict[str, float],
    evaluation_start: float,
) -> dict:
    assimilated = assimilated_observations(reanalysis_dataset)
    scored_dataset = select_start_dates(scored_days_as_start_dates(reanalysis_dataset), selection)
    table = timed_step(
        timings,
        CLASS4_METRIC_FUNCTION_NAME,
        lambda: metrics.rmsd_of_variables_compared_to_observations(scored_dataset, region=region),
    )
    _printed(CLASS4_METRIC_FUNCTION_NAME, (table.rename(columns={lead_day_labels(1, 1)[0]: "RMSD"}),))
    timings["total"] = perf_counter() - evaluation_start
    return reanalysis_scores_document(
        reanalysis_name, reanalysis_python_code, scored_dataset, assimilated, region, table, timings, selection
    )


def _evaluate_challenger(
    challenger_python_code_uri_or_local_path: str,
    output_bucket: str | None,
    output_prefix: str | None,
    runtime_configuration: RuntimeConfiguration,
    region: RegionSpec,
):
    set_runtime_configuration(runtime_configuration)
    evaluation_start = perf_counter()
    timings: dict[str, float] = {}
    challenger_python_code = read_challenger_python_code(challenger_python_code_uri_or_local_path)
    selection = start_date_selection_from_environment()
    challenger_dataset = timed_step(
        timings,
        "open_challenger_dataset",
        lambda: _run_challenger_python_code(challenger_python_code, selection),
    )
    challenger_name = PurePosixPath(challenger_python_code_uri_or_local_path).stem
    file_name, document_function = (
        (reanalysis_scores_file_name, _reanalysis_scores_document)
        if is_reanalysis(challenger_dataset)
        else (scores_file_name, _forecast_scores_document)
    )
    output_file_name = file_name(challenger_name, region)
    document = document_function(
        challenger_name, challenger_python_code, challenger_dataset, region, selection, timings, evaluation_start
    )
    output_name = f"{output_prefix}/{output_file_name}" if output_prefix else output_file_name
    if output_bucket:
        _upload_scores_document(document, output_file_name, output_bucket, output_name)
    else:
        write_scores_file(document, output_file_name)
    print(format_evaluation_timings(timings, output_name))
    if not is_reanalysis(challenger_dataset):
        uploaded_url = uploaded_scores_file_url(output_bucket, output_name) if output_bucket else None
        print(scores_page_instructions(output_file_name, uploaded_url))
