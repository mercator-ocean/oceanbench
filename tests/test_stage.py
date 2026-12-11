# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import inspect
import os
import sys
import textwrap

import numpy
import pytest
import xarray
import zarr

import oceanbench.cli as cli
import oceanbench.core.metrics as core_metrics
import oceanbench.core.references.climatology as climatology
import oceanbench.core.runtime_configuration as runtime_configuration
import oceanbench.core.stage as stage
from oceanbench.core.classIV import Class4RmsdAndSums
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.regions import resolve_region
from oceanbench.core.resolution import get_dataset_resolution
from oceanbench.core.runtime_configuration import (
    STAGE_ALL_KEY,
    current_runtime_configuration,
    set_runtime_configuration,
)
from oceanbench.core.scores import GRIDDED_METRIC_FUNCTION_NAMES, LAGRANGIAN_METRIC_FUNCTION_NAMES

CHALLENGER_CODE = """
import numpy
import xarray

from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.environment_variables import OceanbenchEnvironmentVariable
from oceanbench.core.regions import resolve_region

challenger_dataset = xarray.Dataset(
    coords={
        Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]"),
        Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
        Dimension.DEPTH.key(): numpy.array([0.494025, 47.37369]),
        Dimension.LATITUDE.key(): numpy.array([0.0, 0.25, 0.5]),
        Dimension.LONGITUDE.key(): numpy.array([10.0, 10.25, 10.5]),
    }
)
"""

REFERENCE_OPENER_NAMES = ["glorys_reanalysis_dataset", "glo12_analysis_dataset", "observations"]
START_REFERENCE_OPENER_NAMES = ["observations_by_start"]


def _asset_key(opener_name: str, challenger_dataset) -> tuple:
    return (
        opener_name,
        tuple(challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values.tolist()),
        challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()],
        tuple(challenger_dataset[Dimension.DEPTH.key()].values.tolist()),
        get_dataset_resolution(challenger_dataset),
    )


def _record_asset_openers(monkeypatch, module, opened_assets: set) -> None:
    for opener_name in REFERENCE_OPENER_NAMES:

        def record_reference(challenger_dataset, *other_arguments, opener_name=opener_name):
            assert current_runtime_configuration().staged_components == (STAGE_ALL_KEY,)
            opened_assets.add(_asset_key(opener_name, challenger_dataset))
            return challenger_dataset

        monkeypatch.setattr(module, opener_name, record_reference)
    for opener_name in START_REFERENCE_OPENER_NAMES:

        def record_start_references(challenger_dataset, *other_arguments, opener_name=opener_name):
            assert current_runtime_configuration().staged_components == (STAGE_ALL_KEY,)
            opened_assets.add(_asset_key(opener_name, challenger_dataset))
            return iter([])

        monkeypatch.setattr(module, opener_name, record_start_references)
    monkeypatch.setattr(module, "ocean_mask", lambda: opened_assets.add(("ocean_mask",)))
    monkeypatch.setattr(
        module, "glorys_monthly_climatology_dataset", lambda: opened_assets.add(("glorys_monthly_climatology",))
    )


def _forbid(*_args, **_kwargs):
    raise AssertionError("Staging must not compute any score or delete the stage directory.")


@pytest.fixture
def challenger_file(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_configuration, "_runtime_configuration", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = tmp_path / "challenger.py"
    path.write_text(CHALLENGER_CODE, encoding="utf8")
    return path


def test_stage_command_stages_every_asset_and_computes_nothing(challenger_file, tmp_path, monkeypatch) -> None:
    staged_assets: set = set()
    _record_asset_openers(monkeypatch, stage, staged_assets)
    monkeypatch.setattr(
        stage,
        "load_mean_dynamic_topography",
        lambda resolution: staged_assets.add(("mean_dynamic_topography", resolution)),
    )
    for metric_computation in (
        "rmsd",
        "class4_rmsd_and_sums",
        "class4_rmsd_and_sums_by_start",
        "deviation_of_lagrangian_trajectories",
    ):
        monkeypatch.setattr(core_metrics, metric_computation, _forbid)
    monkeypatch.setattr(cli, "cleanup_local_stage_directory", _forbid)
    stage_directory = tmp_path / "stage"
    args = cli._build_parser()[0].parse_args(["stage", str(challenger_file), "--stage-dir", str(stage_directory)])

    assert cli._run_stage(args) == 0

    first_day_datetimes = tuple(numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]").tolist())
    reference_key = (first_day_datetimes, 10, (0.494025, 47.37369), "quarter_degree")
    assert staged_assets == {
        ("glorys_reanalysis_dataset", *reference_key),
        ("glo12_analysis_dataset", *reference_key),
        ("observations_by_start", *reference_key),
        ("mean_dynamic_topography", "quarter_degree"),
        ("ocean_mask",),
        ("glorys_monthly_climatology",),
    }
    assert current_runtime_configuration().resolved_stage_directory() == stage_directory


def test_stage_command_opens_the_same_assets_as_the_metrics(challenger_file, monkeypatch) -> None:
    staged_assets: set = set()
    _record_asset_openers(monkeypatch, stage, staged_assets)
    monkeypatch.setattr(stage, "load_mean_dynamic_topography", lambda resolution: None)
    stage.stage_challenger_assets(
        str(challenger_file),
        runtime_configuration.RuntimeConfiguration(staged_components=(STAGE_ALL_KEY,)),
    )

    metric_assets: set = set()
    _record_asset_openers(monkeypatch, core_metrics, metric_assets)
    for computation in (
        "rmsd",
        "rmsd_with_start_scores",
        "deviation_of_lagrangian_trajectories",
        "deviation_of_lagrangian_trajectories_with_start_deviations",
        "point_climatology_reader",
        "compute_mixed_layer_depth",
        "compute_geostrophic_currents",
        "_lagrangian_particle_count",
    ):
        monkeypatch.setattr(core_metrics, computation, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        core_metrics, "class4_rmsd_and_sums", lambda *args, **kwargs: Class4RmsdAndSums(None, None, None)
    )
    monkeypatch.setattr(
        core_metrics, "class4_rmsd_and_sums_by_start", lambda *args, **kwargs: Class4RmsdAndSums(None, None, None)
    )
    challenger_namespace: dict = {}
    exec(CHALLENGER_CODE, challenger_namespace)
    metric_functions_taking_a_name = [
        core_metrics.gridded_metric_with_start_scores,
        core_metrics.lagrangian_metric_with_start_deviations,
    ]
    metric_functions = [
        function
        for name, function in inspect.getmembers(core_metrics, inspect.isfunction)
        if function.__module__ == core_metrics.__name__
        and not name.startswith("_")
        and function not in metric_functions_taking_a_name
    ]
    for metric_function in metric_functions:
        metric_function(challenger_namespace["challenger_dataset"])
    for metric_function_name in GRIDDED_METRIC_FUNCTION_NAMES:
        core_metrics.gridded_metric_with_start_scores(
            metric_function_name, challenger_namespace["challenger_dataset"], "global"
        )
    for metric_function_name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
        core_metrics.lagrangian_metric_with_start_deviations(
            metric_function_name, challenger_namespace["challenger_dataset"], "global", None
        )

    assert len(metric_functions) + len(GRIDDED_METRIC_FUNCTION_NAMES) + len(LAGRANGIAN_METRIC_FUNCTION_NAMES) == 19
    assert metric_assets == staged_assets


def test_stage_command_reads_the_region_from_the_environment_like_evaluate(challenger_file, monkeypatch) -> None:
    monkeypatch.setenv(OceanbenchEnvironmentVariable.OCEANBENCH_REGION.value, "ibi")
    _record_asset_openers(monkeypatch, stage, set())
    monkeypatch.setattr(stage, "load_mean_dynamic_topography", lambda resolution: None)
    subset_regions = []
    monkeypatch.setattr(
        stage,
        "subset_dataset_to_region",
        lambda dataset, region: subset_regions.append(region) or dataset,
    )

    stage.stage_challenger_assets(
        str(challenger_file),
        runtime_configuration.RuntimeConfiguration(staged_components=(STAGE_ALL_KEY,)),
    )

    assert subset_regions == [resolve_region("ibi")]


def _stage_challenger_from_its_directory(challenger_file, monkeypatch) -> set:
    staged_assets: set = set()
    _record_asset_openers(monkeypatch, stage, staged_assets)
    monkeypatch.setattr(stage, "load_mean_dynamic_topography", lambda resolution: None)
    monkeypatch.chdir(challenger_file.parent)
    monkeypatch.setattr(sys, "path", [path for path in sys.path if path not in ("", os.getcwd())])
    stage.stage_challenger_assets(
        challenger_file.name,
        runtime_configuration.RuntimeConfiguration(staged_components=(STAGE_ALL_KEY,)),
    )
    return staged_assets


def test_stage_command_runs_the_challenger_file_as_main_like_evaluate(challenger_file, monkeypatch) -> None:
    challenger_file.write_text(
        'if __name__ == "__main__":\n' + textwrap.indent(CHALLENGER_CODE, "    "), encoding="utf8"
    )

    assert ("ocean_mask",) in _stage_challenger_from_its_directory(challenger_file, monkeypatch)


def test_stage_command_imports_a_module_next_to_the_challenger_file_like_evaluate(challenger_file, monkeypatch) -> None:
    (challenger_file.parent / "stage_test_challenger_utils.py").write_text(CHALLENGER_CODE, encoding="utf8")
    challenger_file.write_text(
        "from stage_test_challenger_utils import challenger_dataset\n",
        encoding="utf8",
    )
    monkeypatch.delitem(sys.modules, "stage_test_challenger_utils", raising=False)

    try:
        assert ("ocean_mask",) in _stage_challenger_from_its_directory(challenger_file, monkeypatch)
    finally:
        sys.modules.pop("stage_test_challenger_utils", None)


def _run_successful_evaluate(monkeypatch, arguments: list[str]) -> list:
    for environment_variable in (
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE,
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR,
    ):
        monkeypatch.delenv(environment_variable.value, raising=False)
    monkeypatch.setattr(
        cli,
        "_evaluate_all",
        lambda challengers, *_args: [cli.EvaluationResult(challenger=challenger) for challenger in challengers],
    )
    deleted_directories = []
    monkeypatch.setattr(cli, "cleanup_local_stage_directory", deleted_directories.append)
    args = cli._build_parser()[0].parse_args(["evaluate", "challenger.py", *arguments])

    assert cli._run_evaluate(args) == 0
    return deleted_directories


def test_evaluate_keeps_a_named_stage_directory(tmp_path, monkeypatch) -> None:
    assert _run_successful_evaluate(monkeypatch, ["--stage-dir", str(tmp_path / "stage")]) == []


def test_evaluate_deletes_the_default_stage_directory(monkeypatch) -> None:
    deleted_directories = _run_successful_evaluate(monkeypatch, ["--stage", STAGE_ALL_KEY])

    assert deleted_directories == [runtime_configuration.RuntimeConfiguration().resolved_stage_directory()]


def test_evaluate_keep_stage_keeps_the_default_stage_directory(monkeypatch) -> None:
    assert _run_successful_evaluate(monkeypatch, ["--stage", STAGE_ALL_KEY, "--keep-stage"]) == []


def test_evaluate_with_an_empty_stage_directory_deletes_nothing_in_the_current_directory(tmp_path, monkeypatch) -> None:
    for environment_variable in (
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE,
        OceanbenchEnvironmentVariable.OCEANBENCH_STAGE_DIR,
    ):
        monkeypatch.delenv(environment_variable.value, raising=False)
    monkeypatch.setattr(runtime_configuration.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    monkeypatch.setattr(
        cli,
        "_evaluate_all",
        lambda challengers, *_args: [cli.EvaluationResult(challenger=challenger) for challenger in challengers],
    )
    working_directory = tmp_path / "work"
    (working_directory / "results").mkdir(parents=True)
    (working_directory / "challenger.py").write_text(CHALLENGER_CODE, encoding="utf8")
    monkeypatch.chdir(working_directory)
    args = cli._build_parser()[0].parse_args(["evaluate", "challenger.py", "--stage", STAGE_ALL_KEY, "--stage-dir", ""])

    assert cli._run_evaluate(args) == 0

    assert sorted(path.name for path in working_directory.iterdir()) == ["challenger.py", "results"]


def test_climatology_is_read_from_the_stage_when_the_references_are_staged(tmp_path, monkeypatch) -> None:
    source = xarray.Dataset(
        {"thetao": (("time", "latitude"), numpy.arange(6, dtype="int16").reshape(3, 2))},
        coords={"time": numpy.arange(3), "latitude": [0.0, 1.0]},
    )
    source["thetao"].encoding = {"scale_factor": 0.5, "add_offset": 10.0, "dtype": "int16"}
    source_path = tmp_path / "source.zarr"
    source.to_zarr(source_path)
    monkeypatch.setattr(climatology, "GLORYS_MONTHLY_CLIMATOLOGY_URL", str(source_path))
    monkeypatch.setattr(climatology, "remote_zarr_store", lambda url: zarr.storage.DirectoryStore(url))
    monkeypatch.setattr(climatology, "copernicusmarine", None)
    monkeypatch.setattr(climatology, "_GLORYS_MONTHLY_CLIMATOLOGY_DATASET_CACHE", {})
    previous_configuration = current_runtime_configuration()
    set_runtime_configuration(
        runtime_configuration.RuntimeConfiguration(
            staged_components=("references",), stage_directory=str(tmp_path / "stage")
        )
    )
    try:
        staged = climatology.glorys_monthly_climatology_dataset()
        assert climatology.glorys_monthly_climatology_dataset() is staged
    finally:
        set_runtime_configuration(previous_configuration)

    assert (tmp_path / "stage" / climatology.GLORYS_MONTHLY_CLIMATOLOGY_STAGE_NAME).exists()
    assert staged["thetao"].encoding["dtype"] == numpy.dtype("int16")
    xarray.testing.assert_identical(staged.load(), xarray.open_dataset(source_path, engine="zarr").load())
