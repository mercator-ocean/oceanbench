# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import pytest

from oceanbench.cli import _build_parser, _runtime_configuration_from_args
from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.runtime_configuration import RuntimeConfiguration, runtime_configuration_from_environment


RUNTIME_ENVIRONMENT_VARIABLES = [
    OceanbenchEnvironmentVariable.OCEANBENCH_STAGE,
    OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR,
    OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS,
    OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES,
    OceanbenchEnvironmentVariable.OCEANBENCH_EVALUATION_YEAR,
    OceanbenchEnvironmentVariable.OCEANBENCH_CLASS4_FAST_INTERPOLATION,
]


def _clear_runtime_environment(monkeypatch):
    for environment_variable in RUNTIME_ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(environment_variable.value, raising=False)


def test_runtime_configuration_reads_environment(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "references, observations")
    monkeypatch.setenv(
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value,
        "/tmp/oceanbench-stage-env",
    )
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS.value, "2")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES.value, "7")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_CLASS4_FAST_INTERPOLATION.value, "1")

    runtime_configuration = runtime_configuration_from_environment()

    assert runtime_configuration.staged_components == ("references", "observations")
    assert runtime_configuration.stage_directory == "/tmp/oceanbench-stage-env"
    assert runtime_configuration.stage_max_workers == 2
    assert runtime_configuration.remote_retries == 7
    assert runtime_configuration.class4_fast_interpolation is True


def test_runtime_configuration_rejects_invalid_class4_fast_interpolation(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_CLASS4_FAST_INTERPOLATION.value, "maybe")

    with pytest.raises(ValueError, match="OCEANBENCH_CLASS4_FAST_INTERPOLATION must be one of"):
        runtime_configuration_from_environment()


def test_evaluate_cli_runtime_arguments_override_environment(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "references")
    monkeypatch.setenv(
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value,
        "/tmp/oceanbench-stage-env",
    )
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS.value, "2")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES.value, "7")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_CLASS4_FAST_INTERPOLATION.value, "1")
    parser, _evaluate_parser = _build_parser()
    args = parser.parse_args(
        [
            "evaluate",
            "challenger.py",
            "--stage",
            "challenger",
            "--stage",
            "observations",
            "--stage-dir",
            "/tmp/oceanbench-stage-cli",
            "--stage-max-workers",
            "3",
            "--remote-retries",
            "4",
            "--evaluation-year",
            "2025",
        ]
    )

    runtime_configuration = _runtime_configuration_from_args(args)

    assert runtime_configuration.staged_components == ("challenger", "observations")
    assert runtime_configuration.stage_directory == "/tmp/oceanbench-stage-cli"
    assert runtime_configuration.stage_max_workers == 3
    assert runtime_configuration.remote_retries == 4
    assert runtime_configuration.evaluation_year == 2025
    assert runtime_configuration.class4_fast_interpolation is True


def test_evaluate_cli_uses_environment_runtime_configuration_by_default(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "all")
    monkeypatch.setenv(
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value,
        "/tmp/oceanbench-stage-env",
    )
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS.value, "2")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES.value, "7")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_EVALUATION_YEAR.value, "2025")
    parser, _evaluate_parser = _build_parser()
    args = parser.parse_args(["evaluate", "challenger.py"])

    runtime_configuration = _runtime_configuration_from_args(args)

    assert runtime_configuration.staged_components == ("all",)
    assert runtime_configuration.stage_directory == "/tmp/oceanbench-stage-env"
    assert runtime_configuration.stage_max_workers == 2
    assert runtime_configuration.remote_retries == 7
    assert runtime_configuration.evaluation_year == 2025


def _evaluate_runtime_configuration(arguments: list[str]):
    parser, _evaluate_parser = _build_parser()
    return _runtime_configuration_from_args(parser.parse_args(["evaluate", "challenger.py", *arguments]))


def test_evaluate_cli_stage_directory_alone_stages_all(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    assert _evaluate_runtime_configuration(["--stage-dir", "/tmp/oceanbench-stage-cli"]).staged_components == ("all",)


def test_environment_stage_directory_alone_stages_all(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "/tmp/oceanbench-stage-env")
    assert runtime_configuration_from_environment().staged_components == ("all",)
    assert _evaluate_runtime_configuration([]).staged_components == ("all",)


def test_evaluate_cli_explicit_stage_components_win_over_stage_directory(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    assert _evaluate_runtime_configuration(
        ["--stage", "references", "--stage-dir", "/tmp/stage"]
    ).staged_components == ("references",)


def test_environment_stage_components_win_over_stage_directory(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "references")
    assert _evaluate_runtime_configuration(["--stage-dir", "/tmp/stage"]).staged_components == ("references",)


def test_evaluate_cli_without_stage_components_or_directory_does_not_stage(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    configuration = _evaluate_runtime_configuration([])
    assert configuration.staged_components == ()
    assert not configuration.has_local_stage()


@pytest.mark.parametrize("command", ["evaluate", "stage"])
def test_empty_stage_directory_is_treated_as_unset(command, monkeypatch):
    _clear_runtime_environment(monkeypatch)
    parser, _evaluate_parser = _build_parser()
    arguments = [command, "challenger.py"]
    unset = _runtime_configuration_from_args(parser.parse_args(arguments))
    empty = _runtime_configuration_from_args(parser.parse_args([*arguments, "--stage-dir", ""]))
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "")
    environment_empty = _runtime_configuration_from_args(parser.parse_args(arguments))
    assert unset.stage_directory is None
    assert empty == unset == environment_empty


def test_empty_stage_directory_in_the_python_api_is_treated_as_unset():
    configuration = RuntimeConfiguration(stage_directory="")
    assert configuration.stage_directory is None
    assert configuration == RuntimeConfiguration()
    assert not configuration.has_local_stage()
