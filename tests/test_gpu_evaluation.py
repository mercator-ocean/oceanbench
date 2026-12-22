# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy
import pandas
import pytest
import xarray
from numcodecs.blosc import Blosc

import oceanbench.core.metrics as core_metrics
from oceanbench.core import classIV_support, gpu_evaluation
from oceanbench.core.arrays import check_gpu
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.evaluate import evaluate_metrics
from oceanbench.core.gpu_reading import reading_on_gpu
from oceanbench.core.regions import resolve_region
from oceanbench.core.scores import METRIC_FUNCTION_NAMES
from tests import synthetic_class4, synthetic_sharding

FIRST_DAY_KEY = Dimension.FIRST_DAY_DATETIME.key()


def _write_store(dataset: xarray.Dataset, path: Path, lead_days_together: int) -> None:
    chunks = {FIRST_DAY_KEY: 1, Dimension.LEAD_DAY_INDEX.key(): lead_days_together, Dimension.DEPTH.key(): 1}
    compression = {"compressor": Blosc(cname="lz4")}
    dataset.chunk(chunks).to_zarr(path, encoding={name: compression for name in dataset.data_vars})


def _open_reference(path: Path, challenger: xarray.Dataset) -> xarray.Dataset:
    reference = xarray.open_dataset(path, engine="zarr", chunks={})
    return reference.sel({FIRST_DAY_KEY: challenger[FIRST_DAY_KEY].values})


@pytest.fixture
def challenger_path(tmp_path, monkeypatch) -> Path:
    challenger = synthetic_sharding.challenger_dataset()
    _write_store(challenger, tmp_path / "challenger.zarr", lead_days_together=1)
    _write_store(synthetic_sharding.reference_dataset(challenger), tmp_path / "reference.zarr", lead_days_together=2)
    open_reference = partial(_open_reference, tmp_path / "reference.zarr")
    monkeypatch.setattr(core_metrics, "glorys_reanalysis_dataset", open_reference)
    monkeypatch.setattr(core_metrics, "glo12_analysis_dataset", open_reference)
    monkeypatch.setattr(core_metrics, "observations_by_start", synthetic_sharding.observations_by_start)
    monkeypatch.setattr(core_metrics, "_CLASS4_VARIABLES", synthetic_class4.VARIABLES)
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_sharding.ocean_mask)
    monkeypatch.setattr(gpu_evaluation, "_processes", ThreadPoolExecutor)
    monkeypatch.setattr(gpu_evaluation, "_LARGEST_NUMBER_OF_PROCESSES", 1)
    return tmp_path / "challenger.zarr"


def _assert_same_scores(challenger_path: Path) -> None:
    region = resolve_region("global")
    challenger = xarray.open_dataset(challenger_path, engine="zarr", chunks={})
    expected_tables = evaluate_metrics(challenger, region, {}).tables
    with reading_on_gpu():
        challenger = xarray.open_dataset(challenger_path, engine="zarr", chunks={})
        tables = gpu_evaluation.metric_tables_on_gpu(challenger, region)

    assert list(tables) == METRIC_FUNCTION_NAMES
    for name, expected_table in expected_tables.items():
        pandas.testing.assert_frame_equal(tables[name], expected_table, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("gpu_bytes", [16 * 2**30, 20_000], ids=["large memory", "small memory"])
def test_the_scores_are_the_usual_ones_without_a_gpu(gpu_bytes, numpy_as_cupy, challenger_path, monkeypatch):
    monkeypatch.setattr(gpu_evaluation, "gpu_memory", lambda: gpu_bytes)
    monkeypatch.setattr(gpu_evaluation, "limit_gpu_memory", lambda size: None)
    monkeypatch.setattr(gpu_evaluation, "_BYTES_OF_THE_LIBRARIES", 0)
    monkeypatch.setattr(gpu_evaluation, "_POINTS_AT_ONCE", 100)
    _assert_same_scores(challenger_path)


def test_the_scores_are_the_usual_ones_on_a_gpu(challenger_path):
    if not pytest.importorskip("cupy").is_available():
        pytest.skip("No GPU")
    _assert_same_scores(challenger_path)


def test_the_processes_do_not_run_the_main_script_again(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "from oceanbench.core.gpu_evaluation import _processes\n"
        "print('evaluation')\n"
        "with _processes(2) as processes:\n"
        "    print(*processes.map(abs, [-1, -2]))\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert result.stdout.split() == ["evaluation", "1", "2"]


def test_the_profiles_are_interpolated_as_without_a_gpu(numpy_as_cupy):
    temperature = synthetic_sharding.challenger_dataset()[Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()]
    field = temperature.isel({FIRST_DAY_KEY: 0, Dimension.LEAD_DAY_INDEX.key(): 0})
    latitudes, longitudes = numpy.random.default_rng(0).uniform(9.5, 14.5, (2, 200))
    numpy.testing.assert_allclose(
        classIV_support._linearly_interpolated_profiles_on_gpu(field, latitudes, longitudes),
        classIV_support._linearly_interpolated_profiles(field, latitudes, longitudes),
        rtol=1e-12,
    )


def test_a_computer_without_a_gpu_gets_a_clear_message(monkeypatch):
    modules = ["nvidia", "nvidia.nvcomp", "obstore"]
    for name in modules:
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(is_available=lambda: False))
    with pytest.raises(RuntimeError, match="No NVIDIA GPU"):
        check_gpu()


def test_a_missing_package_gets_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(RuntimeError, match=r"oceanbench\[gpu\]"):
        check_gpu()
