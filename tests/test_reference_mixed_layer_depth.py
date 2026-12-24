# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pytest
import xarray

from oceanbench.core import reference_mixed_layer_depth
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.mixed_layer_depth import compute_mixed_layer_depth
from oceanbench.core.reference_depths import nearest_reference_levels

DEPTHS = numpy.array([0.5, 10.0, 50.0, 100.0, 300.0, 541.0, 643.6, 760.0], dtype="float32")
LATITUDES = numpy.arange(-2.0, 2.0, 0.25)
LONGITUDES = numpy.arange(0.0, 5.0, 0.25)
FIRST_DAYS = numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]")
LEAD_DAYS_COUNT = 10


def _days() -> xarray.Dataset:
    generator = numpy.random.default_rng(0)
    times = numpy.arange("2024-01-03", "2024-01-20", dtype="datetime64[D]").astype("datetime64[ns]")
    shape = (times.size, DEPTHS.size, LATITUDES.size, LONGITUDES.size)
    temperature = 15 - DEPTHS[:, None, None] / 1000 + generator.normal(0, 0.1, shape)
    temperature[generator.random(shape) < 0.1] = numpy.nan
    dimensions = ("time", "depth", "latitude", "longitude")
    return xarray.Dataset(
        {
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (dimensions, temperature.astype("float32")),
            Variable.SEA_WATER_SALINITY.key(): (dimensions, numpy.full(shape, 35, dtype="float32")),
        },
        coords={"time": times, "depth": DEPTHS, "latitude": LATITUDES, "longitude": LONGITUDES},
    )


def _reference() -> xarray.Dataset:
    starts = [
        _days()
        .sel(time=slice(first_day, first_day + numpy.timedelta64(LEAD_DAYS_COUNT - 1, "D")))
        .rename({"time": Dimension.LEAD_DAY_INDEX.key()})
        .assign_coords({Dimension.LEAD_DAY_INDEX.key(): numpy.arange(LEAD_DAYS_COUNT)})
        for first_day in FIRST_DAYS
    ]
    first_day_dimension = Dimension.FIRST_DAY_DATETIME.key()
    reference = xarray.concat(starts, dim=first_day_dimension).assign_coords({first_day_dimension: FIRST_DAYS})
    return reference.chunk({first_day_dimension: 1, Dimension.LEAD_DAY_INDEX.key(): 5, "depth": 1})


@pytest.fixture
def saved(monkeypatch) -> dict:
    saved = {"levels": reference_mixed_layer_depth.saved_levels(_days()).chunk({"time": 1}), "urls": []}

    def open_remote_zarr(url, chunks):
        saved["urls"].append(url)
        return saved["levels"]

    monkeypatch.setattr(reference_mixed_layer_depth, "open_remote_zarr", open_remote_zarr)
    monkeypatch.setattr(reference_mixed_layer_depth, "should_stage_locally", lambda _: False)
    return saved


def _computed_and_read(reference: xarray.Dataset, target_depths) -> tuple[xarray.DataArray, xarray.DataArray, list]:
    target_depths, computed_levels = numpy.array(target_depths), []

    def compute(dataset):
        computed_levels.append(dataset.sizes["depth"])
        return compute_mixed_layer_depth(dataset)

    key = Variable.MIXED_LAYER_DEPTH.key()
    expected = compute_mixed_layer_depth(nearest_reference_levels(reference, target_depths))[key]
    read = reference_mixed_layer_depth.reference_mixed_layer_depth("glo12_analysis", reference, target_depths, compute)
    return expected, read[key], computed_levels


def test_the_calculation_is_the_one_of_the_saved_files() -> None:
    depths = [*numpy.linspace(0.5, 590.0, 32), 643.6, 760.0]
    # The density passes the threshold in steps of about 0.4 % of it, so a small change moves a bit.
    cooling = numpy.array([0.0, *numpy.linspace(0.94, 1.06, 33)])[:, None, None]
    temperature = numpy.array([[10.0], [15.0], [28.0]]) - cooling * numpy.array([[0.2082], [0.1349], [0.0868]])
    temperature[20:, 1] = numpy.nan
    salinity = numpy.broadcast_to([[20.0], [35.0], [38.0]], temperature.shape)
    dimensions = ("depth", "latitude", "longitude")
    dataset = xarray.Dataset(
        {
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (dimensions, temperature),
            Variable.SEA_WATER_SALINITY.key(): (dimensions, salinity),
        },
        coords={"depth": depths, "latitude": [-60.0, 40.0, 0.0], "longitude": [-30.0]},
    )

    levels = reference_mixed_layer_depth.saved_levels(dataset)

    values = {name: [f"{value:08x}" for value in levels[name].values.ravel()] for name in levels.data_vars}
    expected = {
        "past_density_threshold": ["fffe0000", "000e0000", "fffe0000"],
        "has_value": ["ffffffff", "000fffff", "ffffffff"],
    }
    assert (values, levels["depth"].values.tolist()) == (expected, depths[:33]), (
        "The mixed layer depth calculation has changed: make the files at SAVED_LEVELS_URL again, "
        "then change the numbers of this test."
    )


@pytest.mark.parametrize(
    "target_depths",
    [DEPTHS, [0.4, 48.0, 310.0], [0.4], [0.4, 90.0, 541.0, 595.0], [0.4, 0.6, 90.0, 110.0]],
    ids=["all levels", "nearest levels", "first level only", "nearest to a level below 600 m", "same nearest level"],
)
def test_the_saved_levels_give_the_computed_mixed_layer_depth(saved, target_depths):
    reference = _reference().isel(latitude=slice(2, 9), longitude=slice(3, None))
    expected, read, computed_levels = _computed_and_read(reference, target_depths)
    assert expected.isnull().any() and expected.notnull().any()
    xarray.testing.assert_identical(read, expected)
    assert (read.dtype, read.chunks) == (expected.dtype, expected.chunks)
    assert computed_levels == [1]
    assert saved["urls"] == [f"{reference_mixed_layer_depth.SAVED_LEVELS_URL}/glo12_analysis_quarter_degree.zarr"]


def test_a_first_level_below_the_top_or_a_missing_day_is_computed_from_the_reference(saved):
    expected, read, computed_levels = _computed_and_read(_reference(), [10.0, 100.0])
    xarray.testing.assert_identical(read, expected)
    assert computed_levels == [1, 2]
    saved["levels"] = saved["levels"].isel(time=slice(1, None))
    expected, read, computed_levels = _computed_and_read(_reference(), [0.5, 100.0])
    xarray.testing.assert_identical(read, expected)
    assert computed_levels == [1, 2]


def test_staged_saved_levels_give_the_same_mixed_layer_depth_without_the_network(saved, monkeypatch, tmp_path):
    monkeypatch.setattr(reference_mixed_layer_depth, "should_stage_locally", lambda key: key == "references")
    monkeypatch.setattr(reference_mixed_layer_depth, "local_stage_directory", lambda: tmp_path)
    reference_mixed_layer_depth.open_saved_levels("glo12_analysis", "quarter_degree")
    assert len(saved["urls"]) == 1
    expected, read, computed_levels = _computed_and_read(_reference(), [0.5, 100.0])
    xarray.testing.assert_identical(read, expected)
    assert (read.dtype, read.chunks, computed_levels) == (expected.dtype, expected.chunks, [1])
    assert len(saved["urls"]) == 1
