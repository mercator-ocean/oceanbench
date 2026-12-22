# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import pytest

from oceanbench import cli
from oceanbench.cli import _build_parser, _run_evaluate, _runtime_configuration_from_args
from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.runtime_configuration import RuntimeConfiguration, runtime_configuration_from_environment


RUNTIME_ENVIRONMENT_VARIABLES = [
    OceanbenchEnvironmentVariable.OCEANBENCH_STAGE,
    OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR,
    OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS,
    OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES,
    OceanbenchEnvironmentVariable.OCEANBENCH_CLASS4_FAST_INTERPOLATION,
    OceanbenchEnvironmentVariable.OCEANBENCH_GPU,
]


def _clear_runtime_environment(monkeypatch):
    for environment_variable in RUNTIME_ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(environment_variable.value, raising=False)


def test_runtime_configuration_reads_environment(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "references, observations")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "/tmp/oceanbench-stage-env")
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
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "/tmp/oceanbench-stage-env")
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
        ]
    )

    runtime_configuration = _runtime_configuration_from_args(args)

    assert runtime_configuration.staged_components == ("challenger", "observations")
    assert runtime_configuration.stage_directory == "/tmp/oceanbench-stage-cli"
    assert runtime_configuration.stage_max_workers == 3
    assert runtime_configuration.remote_retries == 4
    assert runtime_configuration.class4_fast_interpolation is True


def test_evaluate_cli_uses_environment_runtime_configuration_by_default(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "all")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "/tmp/oceanbench-stage-env")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_MAX_WORKERS.value, "2")
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_REMOTE_RETRIES.value, "7")
    parser, _evaluate_parser = _build_parser()
    args = parser.parse_args(["evaluate", "challenger.py"])

    runtime_configuration = _runtime_configuration_from_args(args)

    assert runtime_configuration.staged_components == ("all",)
    assert runtime_configuration.stage_directory == "/tmp/oceanbench-stage-env"
    assert runtime_configuration.stage_max_workers == 2
    assert runtime_configuration.remote_retries == 7


def _evaluate_runtime_configuration(arguments: list[str]):
    parser, _evaluate_parser = _build_parser()
    return _runtime_configuration_from_args(parser.parse_args(["evaluate", "challenger.py", *arguments]))


def test_the_gpu_is_used_only_when_it_is_asked_for(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    assert not _evaluate_runtime_configuration([]).gpu
    assert _evaluate_runtime_configuration(["--gpu"]).gpu
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_GPU.value, "true")
    assert _evaluate_runtime_configuration([]).gpu


def test_the_command_says_that_there_is_no_gpu(monkeypatch, capsys):
    def no_gpu():
        raise RuntimeError("No NVIDIA GPU")

    _clear_runtime_environment(monkeypatch)
    monkeypatch.setattr(cli, "check_gpu", no_gpu)
    parser, _evaluate_parser = _build_parser()
    assert _run_evaluate(parser.parse_args(["evaluate", "challenger.py", "--gpu"])) == 1
    assert capsys.readouterr().err == "Error: No NVIDIA GPU\n"


def test_evaluate_cli_stage_directory_alone_stages_all(monkeypatch):
    _clear_runtime_environment(monkeypatch)

    runtime_configuration = _evaluate_runtime_configuration(["--stage-dir", "/tmp/oceanbench-stage-cli"])

    assert runtime_configuration.staged_components == ("all",)


def test_environment_stage_directory_alone_stages_all(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "/tmp/oceanbench-stage-env")

    assert runtime_configuration_from_environment().staged_components == ("all",)
    assert _evaluate_runtime_configuration([]).staged_components == ("all",)


def test_evaluate_cli_explicit_stage_components_win_over_stage_directory(monkeypatch):
    _clear_runtime_environment(monkeypatch)

    runtime_configuration = _evaluate_runtime_configuration(
        ["--stage", "references", "--stage-dir", "/tmp/oceanbench-stage-cli"]
    )

    assert runtime_configuration.staged_components == ("references",)


def test_environment_stage_components_win_over_stage_directory(monkeypatch):
    _clear_runtime_environment(monkeypatch)
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE.value, "references")

    runtime_configuration = _evaluate_runtime_configuration(["--stage-dir", "/tmp/oceanbench-stage-cli"])

    assert runtime_configuration.staged_components == ("references",)


def test_evaluate_cli_without_stage_components_or_directory_does_not_stage(monkeypatch):
    _clear_runtime_environment(monkeypatch)

    runtime_configuration = _evaluate_runtime_configuration([])

    assert runtime_configuration.staged_components == ()
    assert not runtime_configuration.has_local_stage()


@pytest.mark.parametrize("command", ["evaluate", "stage"])
def test_empty_stage_directory_is_treated_as_unset(command, monkeypatch):
    _clear_runtime_environment(monkeypatch)
    parser, _evaluate_parser = _build_parser()
    unset_configuration = _runtime_configuration_from_args(parser.parse_args([command, "challenger.py"]))
    empty_option_configuration = _runtime_configuration_from_args(
        parser.parse_args([command, "challenger.py", "--stage-dir", ""])
    )
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR.value, "")
    empty_environment_configuration = _runtime_configuration_from_args(parser.parse_args([command, "challenger.py"]))

    assert unset_configuration.stage_directory is None
    assert empty_option_configuration == unset_configuration
    assert empty_environment_configuration == unset_configuration


def test_empty_stage_directory_in_the_python_api_is_treated_as_unset():
    empty_directory_configuration = RuntimeConfiguration(stage_directory="")

    assert empty_directory_configuration.stage_directory is None
    assert empty_directory_configuration == RuntimeConfiguration()
    assert not empty_directory_configuration.has_local_stage()
