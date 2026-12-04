# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import dask.array
import numpy
import pandas
import pytest
import xarray

from oceanbench.core.classIV_support import (
    interpolate_class4_model_to_observations,
)
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.runtime_configuration import RuntimeConfiguration
import oceanbench.core.runtime_configuration as runtime_configuration


def _model_data(first_day_unit: str = "ns") -> xarray.DataArray:
    first_days = numpy.array(
        ["2024-01-03", "2024-01-10"], dtype=f"datetime64[{first_day_unit}]"
    )
    lead_days = numpy.array([0, 1, 2])
    depths = numpy.array([0.0])
    latitudes = numpy.array([0.0, 1.0])
    longitudes = numpy.array([10.0, 11.0])
    values = numpy.empty(
        (len(first_days), len(lead_days), len(depths), len(latitudes), len(longitudes))
    )

    for first_day_index in range(len(first_days)):
        for lead_day_index, lead_day in enumerate(lead_days):
            for latitude_index, latitude in enumerate(latitudes):
                for longitude_index, longitude in enumerate(longitudes):
                    values[
                        first_day_index,
                        lead_day_index,
                        0,
                        latitude_index,
                        longitude_index,
                    ] = (
                        100 * first_day_index
                        + 10 * lead_day
                        + latitude
                        + 2 * (longitude - 10)
                    )

    return xarray.DataArray(
        dask.array.from_array(
            values, chunks=(1, 1, 1, len(latitudes), len(longitudes))
        ),
        dims=[
            Dimension.FIRST_DAY_DATETIME.key(),
            Dimension.LEAD_DAY_INDEX.key(),
            Dimension.DEPTH.key(),
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
        ],
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): first_days,
            Dimension.LEAD_DAY_INDEX.key(): lead_days,
            Dimension.DEPTH.key(): depths,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
        name=Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(),
    )


def _observations_dataframe() -> pandas.DataFrame:
    first_days = numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]")
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): pandas.to_datetime(
                ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-10", "2024-01-12"]
            ),
            Dimension.LATITUDE.key(): [0.0, 0.5, 1.0, 0.25, 0.75],
            Dimension.LONGITUDE.key(): [10.0, 10.5, 11.0, 10.25, 10.75],
            "first_day": [
                first_days[0],
                first_days[0],
                first_days[0],
                first_days[1],
                first_days[1],
            ],
            Dimension.DEPTH.key(): [0.0] * 5,
            "lead_day": [0, 1, 2, 0, 2],
            "observation_value": [0.0] * 5,
        }
    )


def _record_first_day_block_compute_calls(monkeypatch) -> list[tuple[int, ...]]:
    original_compute = xarray.DataArray.compute
    first_day_block_compute_calls = []

    def record_compute(data_array: xarray.DataArray, *args, **kwargs):
        if (
            Dimension.LEAD_DAY_INDEX.key() in data_array.dims
            and Dimension.FIRST_DAY_DATETIME.key() not in data_array.dims
        ):
            first_day_block_compute_calls.append(
                tuple(data_array[Dimension.LEAD_DAY_INDEX.key()].values.tolist())
            )
        return original_compute(data_array, *args, **kwargs)

    monkeypatch.setattr(xarray.DataArray, "compute", record_compute)
    return first_day_block_compute_calls


def test_class4_model_interpolation_uses_memory_safe_materialization_by_default(
    monkeypatch,
) -> None:
    first_day_block_compute_calls = _record_first_day_block_compute_calls(monkeypatch)

    model_values = interpolate_class4_model_to_observations(
        _model_data(), _observations_dataframe()
    )

    numpy.testing.assert_allclose(model_values, [0.0, 11.5, 23.0, 100.75, 122.25])
    assert first_day_block_compute_calls == []


def test_class4_fast_interpolation_materializes_each_first_day_block_once(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        runtime_configuration,
        "_runtime_configuration",
        RuntimeConfiguration(class4_fast_interpolation=True),
    )
    first_day_block_compute_calls = _record_first_day_block_compute_calls(monkeypatch)

    model_values = interpolate_class4_model_to_observations(
        _model_data(), _observations_dataframe()
    )

    numpy.testing.assert_allclose(model_values, [0.0, 11.5, 23.0, 100.75, 122.25])
    assert first_day_block_compute_calls == [(0, 1, 2), (0, 1, 2)]


@pytest.mark.parametrize("first_day_unit", ["D", "s", "ns"])
def test_class4_interpolation_matches_first_days_whatever_their_datetime_unit(
    first_day_unit: str,
) -> None:
    model_values = interpolate_class4_model_to_observations(
        _model_data(first_day_unit), _observations_dataframe()
    )

    numpy.testing.assert_allclose(model_values, [0.0, 11.5, 23.0, 100.75, 122.25])


@pytest.mark.parametrize("first_day_unit", ["D", "s", "ns"])
def test_class4_interpolation_matches_a_single_first_day_whatever_its_datetime_unit(
    first_day_unit: str,
) -> None:
    model_data = _model_data(first_day_unit).isel(
        {Dimension.FIRST_DAY_DATETIME.key(): [0]}
    )

    model_values = interpolate_class4_model_to_observations(
        model_data, _observations_dataframe().iloc[:3]
    )

    numpy.testing.assert_allclose(model_values, [0.0, 11.5, 23.0])


def _salinity_model_data() -> xarray.DataArray:
    first_days = numpy.array(["2024-01-03"], dtype="datetime64[ns]")
    lead_days = numpy.array([0])
    depths = numpy.array([0.0, 10.0, 20.0])
    latitudes = numpy.array([0.0, 1.0])
    longitudes = numpy.array([10.0, 11.0])
    values = numpy.empty((1, 1, len(depths), len(latitudes), len(longitudes)))
    for depth_index, depth in enumerate(depths):
        values[0, 0, depth_index, :, :] = 35.0 + depth / 10.0

    return xarray.DataArray(
        dask.array.from_array(
            values, chunks=(1, 1, 1, len(latitudes), len(longitudes))
        ),
        dims=[
            Dimension.FIRST_DAY_DATETIME.key(),
            Dimension.LEAD_DAY_INDEX.key(),
            Dimension.DEPTH.key(),
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
        ],
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): first_days,
            Dimension.LEAD_DAY_INDEX.key(): lead_days,
            Dimension.DEPTH.key(): depths,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
        name=Variable.SEA_WATER_SALINITY.key(),
    )


def _salinity_observations_dataframe() -> pandas.DataFrame:
    first_days = numpy.array(["2024-01-03"], dtype="datetime64[ns]")
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): pandas.to_datetime(
                ["2024-01-03", "2024-01-03", "2024-01-03"]
            ),
            Dimension.LATITUDE.key(): [0.0, 0.0, 0.0],
            Dimension.LONGITUDE.key(): [10.0, 10.0, 10.0],
            "first_day": [first_days[0]] * 3,
            Dimension.DEPTH.key(): [5.0, 15.0, 25.0],
            "lead_day": [0, 0, 0],
            "observation_value": [35.0, 35.0, 35.0],
        }
    )


def test_class4_salinity_is_interpolated_between_bracketing_levels_and_clamped_below_the_deepest_one() -> (
    None
):
    model_values = interpolate_class4_model_to_observations(
        _salinity_model_data(),
        _salinity_observations_dataframe(),
    )

    assert not numpy.isnan(model_values).any()
    numpy.testing.assert_allclose(model_values, [35.5, 36.5, 37.0])


def _surface_model_data(longitudes: numpy.ndarray) -> xarray.DataArray:
    latitudes = numpy.array([-1.5, -0.5, 0.5, 1.5])
    values = latitudes[:, numpy.newaxis] + longitudes[numpy.newaxis, :]
    return xarray.DataArray(
        values[numpy.newaxis, numpy.newaxis, numpy.newaxis, :, :],
        dims=[
            Dimension.FIRST_DAY_DATETIME.key(),
            Dimension.LEAD_DAY_INDEX.key(),
            Dimension.DEPTH.key(),
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
        ],
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(
                ["2024-01-03"], dtype="datetime64[ns]"
            ),
            Dimension.LEAD_DAY_INDEX.key(): [0],
            Dimension.DEPTH.key(): [0.0],
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
        name=Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(),
    )


def _surface_observations_dataframe(
    latitudes: list[float], longitudes: list[float]
) -> pandas.DataFrame:
    first_day = numpy.datetime64("2024-01-03", "ns")
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): pandas.to_datetime(["2024-01-03"] * len(latitudes)),
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
            "first_day": [first_day] * len(latitudes),
            Dimension.DEPTH.key(): [0.0] * len(latitudes),
            "lead_day": [0] * len(latitudes),
            "observation_value": [0.0] * len(latitudes),
        }
    )


def test_class4_interpolation_crosses_the_dateline_on_a_global_one_degree_grid() -> (
    None
):
    # The field is latitude plus longitude, so across the seam it goes linearly from 179.5 at the last
    # column to -179.5 at the first one, one degree further east.
    model_values = interpolate_class4_model_to_observations(
        _surface_model_data(numpy.arange(-179.5, 180.0, 1.0)),
        _surface_observations_dataframe(
            [0.0, 0.0, 1.0, 0.0, 0.0], [179.9, -179.9, 180.0, -180.0, 100.25]
        ),
    )

    numpy.testing.assert_allclose(
        model_values, [179.5 - 0.4 * 359, 179.5 - 0.6 * 359, 1.0, 0.0, 100.25]
    )


def test_class4_interpolation_leaves_a_regional_grid_unwrapped() -> None:
    model_values = interpolate_class4_model_to_observations(
        _surface_model_data(numpy.arange(-19.5, 5.0, 1.0)),
        _surface_observations_dataframe([0.0, 0.0, 0.0], [-10.25, 4.9, -19.9]),
    )

    numpy.testing.assert_allclose(model_values, [-10.25, numpy.nan, numpy.nan])


def _layered_model_data(depths: numpy.ndarray) -> xarray.DataArray:
    latitudes = numpy.array([0.0, 1.0])
    longitudes = numpy.array([10.0, 11.0])
    rng = numpy.random.default_rng(0)
    values = rng.normal(size=(1, 1, len(depths), len(latitudes), len(longitudes)))
    return xarray.DataArray(
        dask.array.from_array(values, chunks=(1, 1, 1, 2, 2)),
        dims=[
            Dimension.FIRST_DAY_DATETIME.key(),
            Dimension.LEAD_DAY_INDEX.key(),
            Dimension.DEPTH.key(),
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
        ],
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(
                ["2024-01-03"], dtype="datetime64[ns]"
            ),
            Dimension.LEAD_DAY_INDEX.key(): numpy.array([0]),
            Dimension.DEPTH.key(): depths,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


def _observations_at_depths(depths: list[float]) -> pandas.DataFrame:
    count = len(depths)
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): pandas.to_datetime(["2024-01-03"] * count),
            Dimension.LATITUDE.key(): numpy.linspace(0.1, 0.9, count),
            Dimension.LONGITUDE.key(): numpy.linspace(10.2, 10.8, count),
            "first_day": pandas.to_datetime(["2024-01-03"] * count),
            Dimension.DEPTH.key(): depths,
            "lead_day": [0] * count,
        }
    )


@pytest.mark.parametrize(
    "observation_depths",
    [[0.2], [0.5, 3.0], [1.0, 7.5, 2.0], [15.0, 40.0], [40.0, 120.0], [numpy.nan, 1.0]],
)
def test_class4_interpolation_reads_only_the_levels_down_to_the_deepest_observation(
    observation_depths,
) -> None:
    depths = numpy.array([0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
    model_data = _layered_model_data(depths)
    observations = _observations_at_depths(observation_depths)
    expected = interpolate_class4_model_to_observations(
        model_data.compute(), observations
    )

    # Levels below the bracket of the deepest observation fail when read.
    deepest = numpy.max(observation_depths)
    needed = (
        len(depths)
        if not deepest <= depths[-1]
        else max(int(numpy.searchsorted(depths, deepest)), 1) + 1
    )

    def unreadable(block):
        raise AssertionError("a level below the deepest observation was read")

    data = model_data.data
    if needed < len(depths):
        data = dask.array.concatenate(
            [
                data[:, :, :needed],
                data[:, :, needed:].map_blocks(unreadable, dtype=data.dtype),
            ],
            axis=2,
        )
    numpy.testing.assert_array_equal(
        interpolate_class4_model_to_observations(
            model_data.copy(data=data), observations
        ),
        expected,
    )
