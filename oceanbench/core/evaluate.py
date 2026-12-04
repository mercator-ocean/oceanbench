# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from contextlib import contextmanager
from dataclasses import replace
import os
import sys
from os import environ
from pathlib import PurePosixPath

from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.evaluation_timings import format_evaluation_timings
from oceanbench.core.evaluation_year import validate_evaluation_year
from oceanbench.core.python2jupyter import generate_evaluation_notebook_file
from oceanbench.core.regions import RegionLike, RegionSpec, resolve_region
from oceanbench.core.runtime_configuration import (
    RuntimeConfiguration,
    runtime_configuration_from_environment,
)
from urllib.request import urlopen

import xarray
from papermill import execute_notebook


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
    if "" in sys.path:
        return
    for index, path in enumerate(sys.path):
        if os.path.basename(path) in {"site-packages", "dist-packages"}:
            break
    else:
        index = 0
    sys.path.insert(index, "")


def open_challenger_dataset(challenger_python_code: str) -> xarray.Dataset:
    _add_current_directory_to_python_path()
    challenger_namespace: dict = {"__name__": "__main__"}
    exec(challenger_python_code, challenger_namespace)
    return challenger_namespace["challenger_dataset"]


def _derive_output_notebook_file_name(
    challenger_path: str,
    region: RegionLike,
    evaluation_year: int,
) -> str:
    resolved_region = resolve_region(region)
    stem = PurePosixPath(challenger_path).stem
    return f"{stem}.{evaluation_year}.{resolved_region.id}.report.ipynb"


@contextmanager
def _runtime_configuration_environment(runtime_configuration: RuntimeConfiguration):
    environment_updates = {
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value: ",".join(runtime_configuration.staged_components),
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value: runtime_configuration.stage_directory,
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS.value: str(runtime_configuration.stage_max_workers),
        OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES.value: str(runtime_configuration.remote_retries),
        OceanbenchEnvironmentVariable.OCEANBENCH_EVALUATION_YEAR.value: str(runtime_configuration.evaluation_year),
    }
    previous_environment = {
        environment_variable_name: environ.get(environment_variable_name)
        for environment_variable_name in environment_updates
    }
    for environment_variable_name, value in environment_updates.items():
        if value in (None, ""):
            environ.pop(environment_variable_name, None)
        else:
            environ[environment_variable_name] = value
    try:
        yield
    finally:
        for environment_variable_name, previous_value in previous_environment.items():
            if previous_value is None:
                environ.pop(environment_variable_name, None)
            else:
                environ[environment_variable_name] = previous_value


def evaluate_challenger(
    challenger_python_code_uri_or_local_path: str | None = None,
    output_bucket: str | None = None,
    output_prefix: str | None = None,
    runtime_configuration: RuntimeConfiguration | None = None,
    region: RegionLike = None,
    evaluation_year: int | str | None = None,
):
    """
    Compute all the benchmark scores for the given challenger dataset, by calling all functions of the `metrics` module.
    It generates and executes a notebook based on the python code that opens the challenger dataset as `challenger_dataset: xarray.Dataset`.

    This function is used for official evaluation.

    The output notebook file name is automatically derived from the challenger file name:
    ``glonet.py`` becomes ``glonet.2024.global.report.ipynb`` for a global evaluation in 2024.

    Parameters
    ----------
    challenger_python_code_uri_or_local_path : str, optional
        The python content that opens the challenger dataset. Required. Can be a remote file (URL), a DataURI or the path to a local file. Can also be configured with environment variable ``OCEANBENCH_CHALLENGER_PYTHON_CODE_URI_OR_LOCAL_PATH``.
    output_bucket : str, optional
        The destination S3 bucket of the executed notebook. If not provided, the notebook is written on the local filesystem. If provided, uses AWS S3 environment variables. Can also be configured with environment variable ``OCEANBENCH_OUTPUT_BUCKET``.
    output_prefix : str, optional
        The destination S3 prefix of the executed notebook. If ``output_bucket`` is not provided, this option is ignored. If provided, uses AWS S3 environment variables. Can also be configured with environment variable ``OCEANBENCH_OUTPUT_PREFIX``.
    runtime_configuration : RuntimeConfiguration, optional
        Runtime settings applied inside the generated notebook execution, including staging and remote retry behavior.
    region : str, RegionSpec, or None, optional
        The OceanBench region to evaluate on. This can be an official region id such as ``global`` or ``ibi``, or a custom ``oceanbench.regions.RegionSpec`` value.
    evaluation_year : int or str, optional
        The OceanBench evaluation year. Supported values are 2024 and 2025.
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
    if evaluation_year is not None:
        resolved_runtime_configuration = replace(
            resolved_runtime_configuration,
            evaluation_year=validate_evaluation_year(evaluation_year),
        )
    output_notebook_file_name = _derive_output_notebook_file_name(
        resolved_challenger_python_code_uri_or_local_path,
        resolved_region,
        resolved_runtime_configuration.evaluation_year,
    )
    _evaluate_challenger(
        resolved_challenger_python_code_uri_or_local_path,
        output_notebook_file_name,
        resolved_output_bucket,
        resolved_output_prefix,
        resolved_runtime_configuration,
        resolved_region,
    )


def _execute_evaluation_notebook_file(
    output_notebook_file_name: str,
    output_bucket: str | None,
    output_prefix: str | None,
    runtime_configuration: RuntimeConfiguration,
):
    output_name = f"{output_prefix}/{output_notebook_file_name}" if output_prefix else output_notebook_file_name
    if output_bucket:
        environ.setdefault("BOTO3_ENDPOINT_URL", f"https://{environ['AWS_S3_ENDPOINT']}")
        output_path = f"s3://{output_bucket}/{output_name}"
    else:
        output_path = output_notebook_file_name
    with _runtime_configuration_environment(runtime_configuration):
        executed_notebook = execute_notebook(
            output_notebook_file_name,
            output_path,
        )
    print(format_evaluation_timings(executed_notebook, output_name))


def _evaluate_challenger(
    challenger_python_code_uri_or_local_path: str,
    output_notebook_file_name: str,
    output_bucket: str | None,
    output_prefix: str | None,
    runtime_configuration: RuntimeConfiguration,
    region: RegionLike,
):
    generate_evaluation_notebook_file(
        challenger_python_code_uri_or_local_path,
        output_notebook_file_path=output_notebook_file_name,
        region=region,
    )
    _execute_evaluation_notebook_file(
        output_notebook_file_name,
        output_bucket,
        output_prefix,
        runtime_configuration,
    )
