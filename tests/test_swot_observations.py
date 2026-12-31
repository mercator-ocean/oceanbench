# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest
import xarray

from oceanbench.core import runtime_configuration
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.references import swot_observations


def _write_swot_observation_day_store(
    store_path,
    observation_datetimes: list[str],
    subsample_factor: int = swot_observations.EXPECTED_SWOT_OBSERVATIONS_SUBSAMPLE_FACTOR,
) -> None:
    observations_count = len(observation_datetimes)
    observation_dimension = swot_observations.OBSERVATION_DIMENSION_KEY
    day_store = xarray.Dataset(
        {
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): (
                observation_dimension,
                numpy.linspace(-0.25, 0.25, observations_count),
            ),
            Dimension.LATITUDE.key(): (observation_dimension, numpy.linspace(-10.0, 10.0, observations_count)),
            Dimension.LONGITUDE.key(): (observation_dimension, numpy.linspace(-170.0, 170.0, observations_count)),
            Dimension.TIME.key(): (observation_dimension, pandas.to_datetime(observation_datetimes).values),
        },
        attrs={
            swot_observations.SWOT_OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: (
                swot_observations.EXPECTED_SWOT_OBSERVATIONS_BASIS_VERSION
            ),
            swot_observations.SWOT_OBSERVATIONS_SUBSAMPLE_FACTOR_ATTRIBUTE: subsample_factor,
            "source_pass_files": ["SWOT_L3_LR_SSH_Basic_test.nc"],
        },
    )
    day_store.to_zarr(
        store_path,
        mode="w",
        consolidated=True,
        encoding={
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(): {
                "dtype": "int32",
                "scale_factor": 0.0001,
                "_FillValue": 2147483647,
            },
            Dimension.TIME.key(): {"units": "seconds since 2000-01-01 00:00:00.0", "dtype": "float64"},
        },
    )


def _use_local_day_stores(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        swot_observations,
        "swot_observation_path",
        lambda day: str(tmp_path / f"{pandas.Timestamp(day):%Y%m%d}.zarr"),
    )


def _selected_swot_observations(observation_days: list[str], first_days: list[str]) -> xarray.Dataset:
    first_day_datetimes = numpy.array(first_days, dtype="datetime64[ns]")
    return swot_observations._selected_swot_observations_dataset(
        observation_days=numpy.array(observation_days, dtype="datetime64[D]"),
        first_day_timestamps=pandas.to_datetime(first_day_datetimes),
        first_day_datetimes=first_day_datetimes,
        lead_days_count=10,
    )


def test_selected_swot_observations_have_the_shape_expected_by_the_class4(tmp_path, monkeypatch) -> None:
    _write_swot_observation_day_store(tmp_path / "20240103.zarr", ["2024-01-03T01:00", "2024-01-03T23:00"])
    _use_local_day_stores(monkeypatch, tmp_path)

    selected = _selected_swot_observations(["2024-01-03"], ["2024-01-03"])

    assert selected.sizes == {swot_observations.OBSERVATION_DIMENSION_KEY: 2}
    assert set(selected.variables) == {
        Dimension.TIME.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
        Dimension.DEPTH.key(),
        Dimension.FIRST_DAY_DATETIME.key(),
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
    }
    assert (selected[Dimension.DEPTH.key()].values == 0.0).all()
    numpy.testing.assert_allclose(selected[Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()].values, [-0.25, 0.25])


def test_swot_observations_are_selected_once_per_overlapping_forecast(tmp_path, monkeypatch) -> None:
    _write_swot_observation_day_store(tmp_path / "20240110.zarr", ["2024-01-10T12:00"])
    _use_local_day_stores(monkeypatch, tmp_path)

    selected = _selected_swot_observations(["2024-01-10"], ["2024-01-03", "2024-01-10"])

    assert pandas.to_datetime(selected[Dimension.FIRST_DAY_DATETIME.key()].values).tolist() == [
        pandas.Timestamp("2024-01-03"),
        pandas.Timestamp("2024-01-10"),
    ]


def test_days_without_converted_swot_observations_are_skipped(tmp_path, monkeypatch) -> None:
    _write_swot_observation_day_store(tmp_path / "20240103.zarr", ["2024-01-03T12:00"])
    _write_swot_observation_day_store(tmp_path / "20240105.zarr", ["2024-01-05T12:00"])
    _use_local_day_stores(monkeypatch, tmp_path)

    selected = _selected_swot_observations(["2024-01-03", "2024-01-04", "2024-01-05"], ["2024-01-03"])

    assert selected.sizes[swot_observations.OBSERVATION_DIMENSION_KEY] == 2


def test_no_converted_swot_observation_day_raises_unavailable_error(tmp_path, monkeypatch) -> None:
    _use_local_day_stores(monkeypatch, tmp_path)

    with pytest.raises(swot_observations.ObservationDataUnavailableError, match="No converted SWOT"):
        _selected_swot_observations(["2024-01-03"], ["2024-01-03"])


def test_unexpected_swot_subsample_factor_raises_with_found_factor(tmp_path, monkeypatch) -> None:
    _write_swot_observation_day_store(tmp_path / "20240103.zarr", ["2024-01-03T12:00"], subsample_factor=1)
    _use_local_day_stores(monkeypatch, tmp_path)

    expected_basis_version = swot_observations.EXPECTED_SWOT_OBSERVATIONS_BASIS_VERSION
    with pytest.raises(swot_observations.ObservationBasisVersionError, match=f"found '{expected_basis_version}' and 1"):
        _selected_swot_observations(["2024-01-03"], ["2024-01-03"])


def test_challenger_starting_before_2024_raises_unavailable_error() -> None:
    challenger_dataset = xarray.Dataset(
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2023-12-27"], dtype="datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
        }
    )

    with pytest.raises(swot_observations.ObservationDataUnavailableError, match="2023-12-27"):
        next(swot_observations.swot_observations_by_start(challenger_dataset))


def _challenger_dataset(first_days: list[str]) -> xarray.Dataset:
    return xarray.Dataset(
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(first_days, dtype="datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
        }
    )


def _start_days(start_observations: list[xarray.Dataset]) -> list[list[pandas.Timestamp]]:
    return [
        sorted(set(pandas.to_datetime(observations[Dimension.FIRST_DAY_DATETIME.key()].values)))
        for observations in start_observations
    ]


def test_a_start_date_without_swot_observations_is_left_out(tmp_path, monkeypatch) -> None:
    _write_swot_observation_day_store(tmp_path / "20240103.zarr", ["2024-01-03T12:00"])
    _use_local_day_stores(monkeypatch, tmp_path)
    monkeypatch.setattr(swot_observations, "should_stage_locally", lambda _stage_key: False)

    start_observations = list(
        swot_observations.swot_observations_by_start(_challenger_dataset(["2024-01-03", "2024-01-20"]))
    )

    assert _start_days(start_observations) == [[pandas.Timestamp("2024-01-03")]]


def test_swot_observations_are_read_from_the_stage_once_staged(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_configuration,
        "_runtime_configuration",
        runtime_configuration.RuntimeConfiguration(stage_directory=str(tmp_path / "stage")),
    )
    _write_swot_observation_day_store(tmp_path / "20240103.zarr", ["2024-01-03T12:00"])
    _write_swot_observation_day_store(tmp_path / "20240110.zarr", ["2024-01-10T12:00"])
    _use_local_day_stores(monkeypatch, tmp_path)
    challenger_dataset = _challenger_dataset(["2024-01-03", "2024-01-10"])
    for _start_observations in swot_observations.swot_observations_by_start(challenger_dataset):
        pass

    def fail_to_read_remote_observations(**_keywords):
        raise AssertionError("The staged SWOT observations should be read from the stage directory")

    monkeypatch.setattr(swot_observations, "_selected_swot_observations_dataset", fail_to_read_remote_observations)
    start_observations = list(swot_observations.swot_observations_by_start(challenger_dataset))

    assert _start_days(start_observations) == [[pandas.Timestamp("2024-01-03")], [pandas.Timestamp("2024-01-10")]]
    observation_counts = [
        observations.sizes[swot_observations.OBSERVATION_DIMENSION_KEY] for observations in start_observations
    ]
    assert observation_counts == [2, 1]


def test_swot_stage_path_changes_with_the_conversion_basis(monkeypatch) -> None:
    stage_path_arguments = (pandas.to_datetime(["2024-01-03"]), "2024-01-03", "2024-01-12", 10)
    stage_path = swot_observations._swot_observations_stage_path(*stage_path_arguments)
    monkeypatch.setattr(swot_observations, "EXPECTED_SWOT_OBSERVATIONS_SUBSAMPLE_FACTOR", 1)

    assert swot_observations._swot_observations_stage_path(*stage_path_arguments) != stage_path
