# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import logging
import multiprocessing
import os
import sys
from collections.abc import Sequence
from datetime import date
from dataclasses import dataclass
from functools import partial
from os import environ
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable
from urllib.request import urlopen

import dask
import pandas
import xarray
from dask.system import CPU_COUNT

from oceanbench import metrics
from oceanbench.core import metrics as core_metrics
from oceanbench.core import mixed_layer_depth_cache
from oceanbench.core.classIV_support import without_lead_day_counts
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.processes import number_of_processes, started_processes
from oceanbench.core.s3_client import s3_client
from oceanbench.core.regions import RegionLike, RegionSpec, resolve_region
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

# The longest first. The two mixed layer depths share the ones of the challenger.
_METRICS_COMPUTED_TOGETHER = (
    (
        "rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis",
        "rmsd_of_mixed_layer_depth_compared_to_glo12_analysis",
    ),
    ("rmsd_of_variables_compared_to_observations",),
    ("rmsd_of_variables_compared_to_glorys_reanalysis",),
    ("rmsd_of_variables_compared_to_glo12_analysis",),
    ("deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis",),
    ("deviation_of_lagrangian_trajectories_compared_to_glo12_analysis",),
    (
        "rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis",
        "rmsd_of_geostrophic_currents_compared_to_glo12_analysis",
    ),
)
_MEMORY_OF_A_METRIC = 4 * 10**9
_FIELDS_IN_MEMORY_OF_A_METRIC = 80
# More threads need more memory for each metric and are not faster.
_LARGEST_NUMBER_OF_THREADS_OF_A_METRIC = 16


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
    class4_matchups_directory: Path | None,
):
    if metric_function_name == CLASS4_METRIC_FUNCTION_NAME:
        table, class4_sums = core_metrics.class4_rmsd_and_sums_compared_to_observations(
            challenger_dataset,
            region,
            last_start_date=class4_last_start_date,
            matchups_directory=class4_matchups_directory,
        )
        if class4_sums is not None and not keep_start_scores:
            class4_sums.raise_if_no_start_overlaps_region()
        return table, class4_sums
    if keep_start_scores and metric_function_name in GRIDDED_METRIC_FUNCTION_NAMES:
        return core_metrics.gridded_metric_with_start_scores(metric_function_name, challenger_dataset, region)
    if keep_lagrangian_start_deviations and metric_function_name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
        return core_metrics.lagrangian_metric_with_start_deviations(
            metric_function_name, challenger_dataset, region, lagrangian_seeding_mask
        )
    if metric_function_name == CLASS4_METRIC_FUNCTION_NAME:
        # The public function leaves out the counts of each lead day.
        return core_metrics.rmsd_of_variables_compared_to_observations(challenger_dataset, region), None
    return getattr(metrics, metric_function_name)(challenger_dataset, region=region), None


def _printed(metric_function_name: str, result: tuple) -> tuple:
    print(f"\n{metric_function_name}\n{without_lead_day_counts(result[0]).to_string()}", flush=True)
    return result


def _metric_results(
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    timings: dict[str, float],
    keep_start_scores: bool,
    keep_lagrangian_start_deviations: bool,
    lagrangian_seeding_mask: xarray.DataArray | None,
    class4_last_start_date: date | None,
    metric_function_names: Sequence[str],
    class4_matchups_directory: Path | None,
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
                    class4_matchups_directory,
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
    metric_function_names: Sequence[str] | None = None,
    class4_matchups_directory: Path | None = None,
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
            metric_function_names or METRIC_FUNCTION_NAMES,
            class4_matchups_directory,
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


def _results_of_metrics(
    challenger_python_code: str,
    selection: StartDateSelection,
    region: RegionSpec,
    runtime_configuration: RuntimeConfiguration,
    metric_function_names: Sequence[str],
) -> tuple[MetricResults, dict[str, float]]:
    set_runtime_configuration(runtime_configuration)
    timings: dict[str, float] = {}
    threads = min(dask.config.get("num_workers", CPU_COUNT), _LARGEST_NUMBER_OF_THREADS_OF_A_METRIC)
    with dask.config.set(num_workers=threads):
        challenger_dataset = open_challenger_dataset(challenger_python_code, selection)
        results = evaluate_metrics(challenger_dataset, region, timings, metric_function_names=metric_function_names)
    return results, timings


def _number_of_processes(challenger_dataset: xarray.Dataset, runtime_configuration: RuntimeConfiguration) -> int:
    if runtime_configuration.has_local_stage() or multiprocessing.parent_process():
        return 1
    sizes = rename_dataset_with_standard_names(challenger_dataset).sizes
    field_memory = 8 * sizes[Dimension.LATITUDE.key()] * sizes[Dimension.LONGITUDE.key()]
    metric_memory = _MEMORY_OF_A_METRIC + _FIELDS_IN_MEMORY_OF_A_METRIC * field_memory
    return number_of_processes(min(len(_METRICS_COMPUTED_TOGETHER), CPU_COUNT), metric_memory)


def _tables_and_class4_sums(
    challenger_dataset: xarray.Dataset,
    challenger_python_code: str,
    selection: StartDateSelection,
    region: RegionSpec,
    runtime_configuration: RuntimeConfiguration,
    timings: dict[str, float],
) -> tuple[dict[str, pandas.DataFrame], core_metrics.Class4StartSums | None]:
    processes_count = _number_of_processes(challenger_dataset, runtime_configuration)
    if processes_count == 1:
        results = evaluate_metrics(challenger_dataset, region, timings)
        return results.tables, results.class4_sums
    results_of = partial(_results_of_metrics, challenger_python_code, selection, region, runtime_configuration)
    with started_processes(processes_count, __name__) as processes:
        results = list(processes.map(results_of, _METRICS_COMPUTED_TOGETHER))
    for _, timings_of_metrics in results:
        timings.update(timings_of_metrics)
    tables = {name: table for metric_results, _ in results for name, table in metric_results.tables.items()}
    class4_sums = next(
        (metric_results.class4_sums for metric_results, _ in results if metric_results.class4_sums), None
    )
    return {name: tables[name] for name in METRIC_FUNCTION_NAMES}, class4_sums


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
):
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
    tables, class4_sums = _tables_and_class4_sums(
        challenger_dataset, challenger_python_code, selection, region, runtime_configuration, timings
    )
    timings["total"] = perf_counter() - evaluation_start

    challenger_name = PurePosixPath(challenger_python_code_uri_or_local_path).stem
    output_file_name = scores_file_name(challenger_name, region)
    document = scores_document(
        challenger_name,
        challenger_python_code,
        challenger_dataset,
        region,
        tables,
        timings,
        selection,
        class4_sums,
    )
    output_name = f"{output_prefix}/{output_file_name}" if output_prefix else output_file_name
    if output_bucket:
        _upload_scores_document(document, output_file_name, output_bucket, output_name)
    else:
        write_scores_file(document, output_file_name)
    print(format_evaluation_timings(timings, output_name))
    uploaded_url = uploaded_scores_file_url(output_bucket, output_name) if output_bucket else None
    print(scores_page_instructions(output_file_name, uploaded_url))
