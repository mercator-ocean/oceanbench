# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy
import pandas
import pytest
import xarray
from numcodecs.blosc import Blosc

import oceanbench.core.metrics as core_metrics
from oceanbench.core import classIV_support, gpu_evaluation, reference_mixed_layer_depth
from oceanbench.core.arrays import check_gpu, on_gpu
from oceanbench.core.dataset_utils import DepthLevel, Dimension, Variable
from oceanbench.core.evaluate import evaluate_metrics
from oceanbench.core.gpu_reading import reading_on_gpu
from oceanbench.core.references import glo12, glorys
from oceanbench.core.regions import resolve_region
from oceanbench.core.scores import METRIC_FUNCTION_NAMES
from tests import synthetic_class4, synthetic_sharding

FIRST_DAY_KEY = Dimension.FIRST_DAY_DATETIME.key()


def _write_store(dataset: xarray.Dataset, path: Path, lead_days_together: int) -> None:
    chunks = {FIRST_DAY_KEY: 1, Dimension.LEAD_DAY_INDEX.key(): lead_days_together, Dimension.DEPTH.key(): 1}
    compression = {"compressor": Blosc(cname="lz4")}
    dataset.chunk(chunks).to_zarr(path, encoding={name: compression for name in dataset.data_vars})


def _with_a_deeper_level(dataset: xarray.Dataset) -> xarray.Dataset:
    """A scored depth that the challenger does not have, with a much higher density."""
    depth_key = Dimension.DEPTH.key()
    level = dataset.isel({depth_key: [-1]}).assign_coords({depth_key: [DepthLevel.MINUS_200_METERS.value]})
    salinity = Variable.SEA_WATER_SALINITY.key()
    return xarray.concat([dataset, level.assign({salinity: level[salinity] + 1})], depth_key, data_vars="minimal")


def _open_reference(path: Path, challenger: xarray.Dataset) -> xarray.Dataset:
    reference = xarray.open_dataset(path, engine="zarr", chunks={})
    return reference.sel({FIRST_DAY_KEY: challenger[FIRST_DAY_KEY].values})


def _write_saved_levels_of_the_first_start(reference: xarray.Dataset, path: Path) -> None:
    lead_day_key, time_key = Dimension.LEAD_DAY_INDEX.key(), Dimension.TIME.key()
    start = reference.isel({FIRST_DAY_KEY: 0})
    times = start[FIRST_DAY_KEY].values + start[lead_day_key].values.astype("timedelta64[D]")
    levels = reference_mixed_layer_depth.saved_levels(start.rename({lead_day_key: time_key}))
    levels.assign_coords({time_key: times}).drop_vars(FIRST_DAY_KEY).chunk({time_key: 1}).to_zarr(path)


def _with_all_the_variables(observations: xarray.Dataset) -> xarray.Dataset:
    values = observations[Variable.SEA_WATER_SALINITY.key()] - 35
    others = set(core_metrics._CLASS4_VARIABLES) - set(synthetic_class4.VARIABLES)
    return observations.assign({variable.key(): values for variable in others})


def _observations_by_start(challenger: xarray.Dataset, last_start_date=None):
    """The lead days of a start can also be asked as a shorter forecast that starts later."""
    first_days = challenger[FIRST_DAY_KEY].values
    duration = numpy.timedelta64(challenger.sizes[Dimension.LEAD_DAY_INDEX.key()], "D")
    last_start = first_days.max() if last_start_date is None else numpy.datetime64(last_start_date, "ns")
    for first_day in first_days:
        start = max(day for day in synthetic_sharding.FIRST_DAYS if day <= first_day)
        observations = [synthetic_sharding.start_observations(start)]
        if first_day < last_start:
            observations.append(synthetic_sharding._next_file_observations(start))
        observations = _with_all_the_variables(xarray.concat(observations, "observation"))
        times = observations[Dimension.TIME.key()].values
        observations = observations.isel(observation=(times >= first_day) & (times < first_day + duration))
        yield observations.assign(
            {FIRST_DAY_KEY: ("observation", numpy.full(observations.sizes["observation"], first_day))}
        )


@pytest.fixture
def challenger_path(tmp_path, monkeypatch) -> Path:
    challenger = synthetic_sharding.challenger_dataset().isel({FIRST_DAY_KEY: slice(2)})
    _write_store(challenger, tmp_path / "challenger.zarr", lead_days_together=1)
    reference = _with_a_deeper_level(synthetic_sharding.reference_dataset(challenger))
    _write_store(reference, tmp_path / "reference.zarr", lead_days_together=2)
    _write_saved_levels_of_the_first_start(reference, tmp_path / "levels.zarr")

    def open_reference(challenger_dataset):
        return _open_reference(tmp_path / "reference.zarr", challenger_dataset)

    monkeypatch.setattr(glorys, "_glorys_reanalysis_dataset_1_4", open_reference)
    monkeypatch.setattr(glo12, "_glo12_analysis_dataset_1_4", open_reference)
    monkeypatch.setattr(
        reference_mixed_layer_depth,
        "open_saved_levels",
        lambda *_: xarray.open_dataset(tmp_path / "levels.zarr", engine="zarr", chunks={}),
    )
    monkeypatch.setattr(core_metrics, "observations_by_start", _observations_by_start)
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_sharding.ocean_mask)
    monkeypatch.setattr(gpu_evaluation, "started_processes", lambda count, *_, **__: ThreadPoolExecutor(count))
    monkeypatch.setattr(gpu_evaluation, "set_runtime_configuration", lambda configuration: None)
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
    monkeypatch.setattr(gpu_evaluation, "_smallest_memory", lambda dataset: 0)
    monkeypatch.setattr(gpu_evaluation, "_MEMORY_OF_THE_FIELDS_OF_A_DENSITY", 1e-6)
    _assert_same_scores(challenger_path)


def test_depths_that_follow_each_other_are_not_copied():
    depth_key = Dimension.DEPTH.key()
    dataset = xarray.Dataset({"field": (depth_key, numpy.zeros(4))}, {depth_key: [0.0, 10.0, 50.0, 100.0]})
    together, apart = (gpu_evaluation._at_depths(dataset, depths)["field"].values for depths in ([1, 11], [1, 51]))
    assert together.size == apart.size == 2
    assert numpy.shares_memory(together, dataset["field"].values)
    assert not numpy.shares_memory(apart, dataset["field"].values)


def test_a_gpu_that_is_too_small_gets_a_clear_message(challenger_path, monkeypatch):
    monkeypatch.setattr(gpu_evaluation, "gpu_memory", lambda: 10**6)
    with pytest.raises(RuntimeError, match="This grid needs 0.6 GB of GPU memory, and 0.0 GB are free"):
        gpu_evaluation.metric_tables_on_gpu(xarray.open_dataset(challenger_path, engine="zarr"), "global")


def test_the_scores_are_the_usual_ones_on_a_gpu(challenger_path):
    if not pytest.importorskip("cupy").is_available():
        pytest.skip("No GPU")
    _assert_same_scores(challenger_path)


def test_the_observations_are_reached_as_without_a_gpu(numpy_as_cupy):
    """Descending latitudes, blocks smaller than a field, and observations on and after the last longitude."""
    generator = numpy.random.default_rng(0)
    first_days = pandas.to_datetime(["2024-01-03", "2024-01-10"])
    coordinates = {
        FIRST_DAY_KEY: first_days,
        Dimension.LEAD_DAY_INDEX.key(): range(3),
        Dimension.DEPTH.key(): [0.5, 10.0, 50.0, 100.0],
        Dimension.LATITUDE.key(): numpy.arange(80.0, -81.0, -10.0),
        Dimension.LONGITUDE.key(): numpy.arange(-180.0, 180.0, 10.0),
    }
    values = generator.normal(size=[len(positions) for positions in coordinates.values()])
    model_data = xarray.DataArray(numpy.where(values > 2, numpy.nan, values), coordinates, list(coordinates))
    count = 500
    observations = pandas.DataFrame(
        {
            "first_day": first_days[generator.integers(0, 2, count)],
            "lead_day": generator.integers(0, 3, count),
            Dimension.DEPTH.key(): generator.uniform(0, 90, count),
            Dimension.LATITUDE.key(): generator.uniform(-85, 85, count),
            Dimension.LONGITUDE.key(): generator.uniform(-180, 180, count),
        }
    )
    observations.loc[:50, Dimension.LONGITUDE.key()] = 170.0
    blocks = model_data.chunk(
        {Dimension.LEAD_DAY_INDEX.key(): 2, Dimension.LATITUDE.key(): 5, Dimension.DEPTH.key(): 1}
    )
    model_values = classIV_support.interpolate_class4_model_to_observations(on_gpu(blocks), observations)
    expected = classIV_support.interpolate_class4_model_to_observations(model_data, observations)
    assert 0.5 < numpy.isfinite(expected).mean() < 1
    numpy.testing.assert_allclose(model_values, expected, rtol=1e-9, atol=1e-12)


def test_a_computer_without_a_gpu_gets_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "obstore", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(is_available=lambda: False))
    with pytest.raises(RuntimeError, match="No NVIDIA GPU"):
        check_gpu()


def test_a_missing_package_gets_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(RuntimeError, match=r"oceanbench\[gpu\]"):
        check_gpu()
