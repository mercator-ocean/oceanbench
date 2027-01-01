# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest
import xarray

from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.classIV import _create_observations_dataframe
from oceanbench.core import runtime_configuration
from oceanbench.core.references import observations


def _observation_source() -> xarray.Dataset:
    observation_dimension = "obs"
    variables = {
        Dimension.TIME.key(): (
            observation_dimension,
            pandas.to_datetime(["2024-01-03", "2024-01-10", "2024-01-12", "2024-01-14"]).values,
        ),
        Dimension.LATITUDE.key(): (observation_dimension, [0.0, 1.0, 2.0, 3.0]),
        Dimension.LONGITUDE.key(): (observation_dimension, [10.0, 11.0, 12.0, 13.0]),
        Dimension.DEPTH.key(): (observation_dimension, [0.0, 0.0, 0.0, 0.0]),
    }
    for variable in (
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
        Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
        Variable.SEA_WATER_SALINITY,
        Variable.EASTWARD_SEA_WATER_VELOCITY,
        Variable.NORTHWARD_SEA_WATER_VELOCITY,
    ):
        variables[variable.key()] = (observation_dimension, [1.0, 2.0, 3.0, 4.0])
    return xarray.Dataset(variables)


def test_selected_observations_dataset_preserves_overlapping_forecast_windows(tmp_path, monkeypatch) -> None:
    observation_days = numpy.array(["2024-01-03", "2024-01-10", "2024-01-12", "2024-01-14"], dtype="datetime64[D]")
    for observation_index, observation_day in enumerate(observation_days):
        _write_observation_day_store(
            tmp_path / f"{pandas.Timestamp(observation_day):%Y%m%d}.zarr",
            observations.EXPECTED_OBSERVATIONS_BASIS_VERSION,
            observation_indices=[observation_index],
        )
    monkeypatch.setattr(
        observations,
        "observation_path",
        lambda day: str(tmp_path / f"{pandas.Timestamp(day):%Y%m%d}.zarr"),
    )
    monkeypatch.setattr(observations, "climatology_path", lambda _day: str(tmp_path / "climatology.zarr"))
    first_day_datetimes = numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]")

    selected = observations._selected_observations_dataset(
        observation_days=observation_days,
        first_day_timestamps=pandas.to_datetime(first_day_datetimes),
        first_day_datetimes=first_day_datetimes,
        lead_days_count=10,
    )

    result = pandas.DataFrame(
        {
            "time": pandas.to_datetime(selected[Dimension.TIME.key()].values).strftime("%Y-%m-%d"),
            "first_day": pandas.to_datetime(selected[Dimension.FIRST_DAY_DATETIME.key()].values).strftime("%Y-%m-%d"),
            "value": selected[Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()].values,
        }
    )

    assert result.to_dict(orient="records") == [
        {"time": "2024-01-03", "first_day": "2024-01-03", "value": 1.0},
        {"time": "2024-01-10", "first_day": "2024-01-03", "value": 2.0},
        {"time": "2024-01-12", "first_day": "2024-01-03", "value": 3.0},
        {"time": "2024-01-10", "first_day": "2024-01-10", "value": 2.0},
        {"time": "2024-01-12", "first_day": "2024-01-10", "value": 3.0},
        {"time": "2024-01-14", "first_day": "2024-01-10", "value": 4.0},
    ]

    observations_dataframe = _create_observations_dataframe(
        selected,
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
        lead_days_count=10,
    )

    assert observations_dataframe[["observation_value", "lead_day"]].to_dict(orient="records") == [
        {"observation_value": 1.0, "lead_day": 0},
        {"observation_value": 2.0, "lead_day": 7},
        {"observation_value": 3.0, "lead_day": 9},
        {"observation_value": 2.0, "lead_day": 0},
        {"observation_value": 3.0, "lead_day": 2},
        {"observation_value": 4.0, "lead_day": 4},
    ]


def test_observations_by_start_are_the_parts_of_the_observations_of_all_starts(monkeypatch) -> None:
    monkeypatch.setattr(observations, "open_remote_multizarr", lambda *_args, **_kwargs: _observation_source())
    monkeypatch.setattr(observations, "_should_stage_observations_locally", lambda: False)
    first_day_datetimes = numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]")
    challenger_dataset = xarray.Dataset(
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes,
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
        }
    )

    every_start = observations.observations(challenger_dataset).load()
    by_start = [start.load() for start in observations.observations_by_start(challenger_dataset)]

    assert observations.has_increasing_start_dates(challenger_dataset)
    assert len(by_start) == len(first_day_datetimes)
    for first_day, start in zip(first_day_datetimes, by_start):
        part = every_start.isel(observations=every_start[Dimension.FIRST_DAY_DATETIME.key()].values == first_day)
        xarray.testing.assert_identical(start, part)


def test_observations_stage_path_uses_overlap_safe_version() -> None:
    assert (
        observations._observations_stage_path(
            pandas.to_datetime(["2024-12-25", "2024-01-03"]), "2024-01-03", "2025-01-03", 10
        ).name
        == "observations-v8-20240103-20250103-10d-2starts-4fb144071950.zarr"
    )


def test_observations_stage_of_an_earlier_version_is_not_reused(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_configuration,
        "_runtime_configuration",
        runtime_configuration.RuntimeConfiguration(stage_directory=str(tmp_path / "stage")),
    )
    challenger_dataset = xarray.Dataset(
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): numpy.array(["2024-01-03"], dtype="datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
        }
    )
    temperature_key = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    earlier_source = _observation_source()
    earlier_source[temperature_key] = earlier_source[temperature_key] + 100.0
    with monkeypatch.context() as earlier_version:
        earlier_version.setattr(observations, "OBSERVATIONS_STAGE_VERSION", "v7")
        earlier_version.setattr(observations, "open_remote_multizarr", lambda *_args, **_kwargs: earlier_source)
        observations.observations(challenger_dataset)
    monkeypatch.setattr(observations, "open_remote_multizarr", lambda *_args, **_kwargs: _observation_source())

    selected = observations.observations(challenger_dataset)

    assert selected[temperature_key].values.tolist() == [1.0, 2.0, 3.0]
    assert sorted(path.name.split("-")[1] for path in (tmp_path / "stage").glob("observations-*.zarr")) == [
        "v7",
        "v8",
    ]


def test_staged_observations_match_the_start_dates_of_each_challenger(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        runtime_configuration,
        "_runtime_configuration",
        runtime_configuration.RuntimeConfiguration(stage_directory=str(tmp_path / "stage")),
    )
    monkeypatch.setattr(observations, "open_remote_multizarr", lambda *_args, **_kwargs: _observation_source())
    every_start = numpy.array(["2024-01-03", "2024-01-05", "2024-01-10"], dtype="datetime64[ns]")
    same_span_fewer_starts = numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]")

    for first_day_datetimes in (every_start, same_span_fewer_starts):
        challenger_dataset = xarray.Dataset(
            coords={
                Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes,
                Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
            }
        )
        selected = observations.observations(challenger_dataset)

        assert set(numpy.unique(selected[Dimension.FIRST_DAY_DATETIME.key()].values)) == set(first_day_datetimes)


def _write_observation_day_store(
    store_path,
    basis_version: str,
    observation_indices: slice | list[int] = slice(None),
) -> None:
    source = _observation_source().isel(obs=observation_indices)
    day_store = source.assign(
        {
            Dimension.TIME.key(): (
                "obs",
                source[Dimension.TIME.key()].values.astype("datetime64[ns]").astype("int64"),
            ),
            "obs_id": ("obs", numpy.array(["a", "b", "c", "d"], dtype="<U96")[observation_indices]),
        }
    )
    day_store.attrs[observations.OBSERVATIONS_BASIS_VERSION_ATTRIBUTE] = basis_version
    day_store.to_zarr(store_path, mode="w")


def test_expected_observation_basis_version_opens_and_drops_extra_columns(tmp_path, monkeypatch) -> None:
    store_path = tmp_path / "20240103.zarr"
    _write_observation_day_store(store_path, observations.EXPECTED_OBSERVATIONS_BASIS_VERSION)
    climatology_path = tmp_path / "climatology" / "20240103.zarr"
    monkeypatch.setattr(observations, "observation_path", lambda _day: str(store_path))
    monkeypatch.setattr(observations, "climatology_path", lambda _day: str(climatology_path))

    selected = _selected_observations_of_first_day()

    assert "obs_id" not in selected.variables
    assert set(observations._consumed_observation_variable_keys()) <= set(selected.variables)


def _selected_observations_of_first_day() -> xarray.Dataset:
    first_day_datetimes = numpy.array(["2024-01-03"], dtype="datetime64[ns]")
    return observations._selected_observations_dataset(
        observation_days=numpy.array(["2024-01-03"], dtype="datetime64[D]"),
        first_day_timestamps=pandas.to_datetime(first_day_datetimes),
        first_day_datetimes=first_day_datetimes,
        lead_days_count=10,
    )


def test_the_climatology_is_read_in_the_row_order_of_the_observations(tmp_path, monkeypatch, caplog) -> None:
    store_path = tmp_path / "observations.zarr"
    climatology_path = tmp_path / "climatology.zarr"
    _write_observation_day_store(store_path, observations.EXPECTED_OBSERVATIONS_BASIS_VERSION)
    monkeypatch.setattr(observations, "observation_path", lambda _day: str(store_path))
    monkeypatch.setattr(observations, "climatology_path", lambda _day: str(climatology_path))
    temperature_key = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    climatology_key = observations.climatology_variable_key(temperature_key)

    assert climatology_key not in _selected_observations_of_first_day()
    assert "a file is missing" in caplog.text

    xarray.Dataset(
        {climatology_key: ("obs", [10.0, 20.0, 30.0, 40.0])},
        attrs={observations.OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: observations.EXPECTED_OBSERVATIONS_BASIS_VERSION},
    ).to_zarr(climatology_path)
    selected = _selected_observations_of_first_day()

    assert selected[climatology_key].values.tolist() == (10 * selected[temperature_key]).values.tolist()


def test_observation_platforms_describe_each_observed_place_once(tmp_path, monkeypatch) -> None:
    temperature_key = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    sea_level_key = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
    _write_observation_day_store(tmp_path / "source.zarr", observations.EXPECTED_OBSERVATIONS_BASIS_VERSION)
    source = xarray.open_dataset(tmp_path / "source.zarr", engine="zarr", decode_cf=False).load()
    one_level_below = source.isel(obs=[0]).assign({Dimension.DEPTH.key(): ("obs", [50.0])})
    day_store = xarray.concat([source, one_level_below], dim="obs", data_vars="all").assign(
        {
            Dimension.TIME.key(): ("obs", ["2024-01-03 06:00:00"] * 5),
            temperature_key: ("obs", [1.0, 2.0, numpy.nan, numpy.nan, 3.0]),
            sea_level_key: ("obs", [numpy.nan, numpy.nan, numpy.nan, 1.0, numpy.nan]),
            "obs_type": ("obs", [1, 2, 3, 4, 1]),
            "platform_code": ("obs", ["1901735", "1301570", "5601695", "alg_c178_t433", "1901735"]),
            "platform_source": ("obs", ["854", "drifting surface float", "", "duacs_l3_my", "854"]),
            "sla_mission": ("obs", ["", "", "", "alg", ""]),
        }
    )
    day_store.to_zarr(tmp_path / "20240103.zarr")
    monkeypatch.setattr(observations, "observation_path", lambda _day: str(tmp_path / "20240103.zarr"))

    platforms = observations.observation_platforms(numpy.datetime64("2024-01-03"))

    temperature, sea_level = (platforms[platforms["variable"] == key] for key in (temperature_key, sea_level_key))
    assert list(temperature["platform"]) == ["1901735", "1301570"]
    assert list(temperature["instrument"]) == ["argo_profile 854", "drifter_sst"]
    assert list(temperature["time"]) == [pandas.Timestamp("2024-01-03 06:00")] * 2
    assert list(sea_level["platform"]) == ["alg_c178_t433"]
    assert list(sea_level["instrument"]) == ["sla alg"]


def test_unexpected_observation_basis_version_raises_with_found_version(tmp_path, monkeypatch) -> None:
    store_path = tmp_path / "20240103.zarr"
    _write_observation_day_store(store_path, "2024-v2.0.1")
    monkeypatch.setattr(observations, "observation_path", lambda _day: str(store_path))
    first_day_datetimes = numpy.array(["2024-01-03"], dtype="datetime64[ns]")

    with pytest.raises(observations.ObservationBasisVersionError) as raised_error:
        observations._selected_observations_dataset(
            observation_days=numpy.array(["2024-01-03"], dtype="datetime64[D]"),
            first_day_timestamps=pandas.to_datetime(first_day_datetimes),
            first_day_datetimes=first_day_datetimes,
            lead_days_count=10,
        )

    assert "2024-v2.0.1" in str(raised_error.value)
    assert observations.EXPECTED_OBSERVATIONS_BASIS_VERSION in str(raised_error.value)


def test_observation_basis_version_is_required_on_every_day_store(tmp_path, monkeypatch) -> None:
    _write_observation_day_store(tmp_path / "20240103.zarr", observations.EXPECTED_OBSERVATIONS_BASIS_VERSION)
    _write_observation_day_store(tmp_path / "20240104.zarr", "2024-v2.0.1")
    monkeypatch.setattr(
        observations,
        "observation_path",
        lambda day: str(tmp_path / f"{pandas.Timestamp(day):%Y%m%d}.zarr"),
    )
    first_day_datetimes = numpy.array(["2024-01-03"], dtype="datetime64[ns]")

    with pytest.raises(observations.ObservationBasisVersionError, match="2024-v2.0.1"):
        observations._selected_observations_dataset(
            observation_days=numpy.array(["2024-01-03", "2024-01-04"], dtype="datetime64[D]"),
            first_day_timestamps=pandas.to_datetime(first_day_datetimes),
            first_day_datetimes=first_day_datetimes,
            lead_days_count=10,
        )
