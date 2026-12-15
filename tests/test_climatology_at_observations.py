# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import shutil
from pathlib import Path

import aiohttp
import numpy
import pandas
import pytest
import xarray

import oceanbench.core.classIV_support as classIV_support
import oceanbench.core.references.climatology_at_observations as climatology_at_observations
import oceanbench.core.runtime_configuration as runtime_configuration
from oceanbench.core.anomaly_statistics import PointClimatologyUnavailableError, point_climatology_reader
from oceanbench.core.classIV_support import create_class4_observations_dataframe
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.references.climatology_at_observations import (
    ClimatologyAtObservationsMismatchError,
    climatology_at_observations_of_day,
    climatology_at_observations_path,
    stage_climatology_at_observations,
    stored_point_climatology,
)
from oceanbench.core.references.observations import (
    OBSERVATIONS_BASIS_VERSION_ATTRIBUTE,
    ObservationBasisVersionError,
)
from oceanbench.core.runtime_configuration import RuntimeConfiguration

STAGE_DIRECTORY_NAME = "climatology-at-observations-observations2024-v2"
VARIABLES = [Variable.SEA_WATER_POTENTIAL_TEMPERATURE, Variable.SEA_WATER_SALINITY]
DAYS = numpy.array(["2024-01-31", "2024-02-01"], dtype="datetime64[ns]")
DEPTHS = numpy.array([0.5, 50.0, 400.0])
LATITUDES = numpy.arange(0.0, 4.01, 0.25)
LONGITUDES = numpy.arange(10.0, 14.01, 0.25)
OBSERVATIONS_PER_DAY = 200
OBSERVATION_DIMENSION = "observation"


def _climatology() -> xarray.Dataset:
    generator = numpy.random.default_rng(3)
    shape = (12, len(DEPTHS), len(LATITUDES), len(LONGITUDES))
    temperature = 15.0 + generator.normal(0.0, 1.0, shape)
    salinity = 35.0 + generator.normal(0.0, 0.1, shape)
    temperature[:, :, 5, 5], salinity[:, :, 5, 5] = numpy.nan, numpy.nan
    dimensions = [Dimension.TIME.key(), Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
    return xarray.Dataset(
        {
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (dimensions, temperature),
            Variable.SEA_WATER_SALINITY.key(): (dimensions, salinity),
        },
        coords={
            Dimension.TIME.key(): pandas.date_range("2004-01-01", periods=12, freq="MS").values,
            Dimension.DEPTH.key(): DEPTHS,
            Dimension.LATITUDE.key(): LATITUDES,
            Dimension.LONGITUDE.key(): LONGITUDES,
        },
    )


def _observations(first_day: numpy.datetime64 | None = None) -> xarray.Dataset:
    generator = numpy.random.default_rng(4)
    count = OBSERVATIONS_PER_DAY * len(DAYS)
    times = numpy.repeat(DAYS, OBSERVATIONS_PER_DAY) + generator.integers(0, 86_400, count).astype("timedelta64[s]")
    latitudes = generator.uniform(0.5, 3.5, count)
    longitudes = generator.uniform(10.5, 13.5, count)
    depths = generator.uniform(0.0, 300.0, count)
    # A repeated observation, as the observation files hold, and one where the climatology is missing.
    times[1], latitudes[1], longitudes[1], depths[1] = times[0], latitudes[0], longitudes[0], depths[0]
    latitudes[2], longitudes[2] = LATITUDES[5], LONGITUDES[5]
    first_days = numpy.full(count, DAYS[0]) if first_day is None else numpy.full(count, first_day)
    return xarray.Dataset(
        {
            Dimension.TIME.key(): (OBSERVATION_DIMENSION, times.astype("datetime64[ns]")),
            Dimension.LATITUDE.key(): (OBSERVATION_DIMENSION, latitudes),
            Dimension.LONGITUDE.key(): (OBSERVATION_DIMENSION, longitudes),
            Dimension.FIRST_DAY_DATETIME.key(): (OBSERVATION_DIMENSION, first_days.astype("datetime64[ns]")),
            Dimension.DEPTH.key(): (OBSERVATION_DIMENSION, depths),
            **{variable.key(): (OBSERVATION_DIMENSION, generator.normal(20.0, 1.0, count)) for variable in VARIABLES},
        }
    )


def _observations_of_day(day: numpy.datetime64) -> xarray.Dataset:
    observations = _observations(numpy.datetime64(day, "ns"))
    days = observations[Dimension.TIME.key()].values.astype("datetime64[D]")
    return observations.isel({OBSERVATION_DIMENSION: days == numpy.datetime64(day, "D")})


def _start_observations(variable: Variable) -> pandas.DataFrame:
    return create_class4_observations_dataframe(_observations(), variable.key(), variable.key(), len(DAYS))


def _clear_opened_tables() -> None:
    climatology_at_observations._opened_remote_table.cache_clear()
    climatology_at_observations._opened_staged_table.cache_clear()


@pytest.fixture
def stored_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(climatology_at_observations, "CLIMATOLOGY_AT_OBSERVATIONS_URL", str(tmp_path / "tables"))
    monkeypatch.setattr(climatology_at_observations, "CLIMATOLOGY_AT_OBSERVATIONS_VARIABLES", VARIABLES)
    monkeypatch.setattr(climatology_at_observations, "observations_of_day", _observations_of_day)
    monkeypatch.setattr(runtime_configuration, "_runtime_configuration", RuntimeConfiguration())
    _clear_opened_tables()

    def store(days: numpy.ndarray, edit_table=lambda table: table) -> None:
        for day in days:
            table = climatology_at_observations_of_day(day, point_climatology_reader(_climatology()))
            edit_table(table).to_zarr(climatology_at_observations_path(day), consolidated=True)

    yield store
    _clear_opened_tables()


@pytest.mark.parametrize("variable", VARIABLES)
def test_the_stored_climatology_is_the_climatology_read_at_each_observation(stored_tables, variable) -> None:
    stored_tables(DAYS)
    observations = _start_observations(variable)

    stored_values = stored_point_climatology(variable.key(), observations)

    expected_values = point_climatology_reader(_climatology())(variable.key(), observations)
    assert stored_values.dtype == expected_values.dtype
    numpy.testing.assert_array_equal(stored_values, expected_values)
    assert numpy.isnan(stored_values).any() and not numpy.isnan(stored_values).all()


def test_a_day_without_its_table_raises_naming_the_missing_table(stored_tables) -> None:
    stored_tables(DAYS[:1])

    with pytest.raises(PointClimatologyUnavailableError, match="no table for 1 of 2 observation days") as error:
        stored_point_climatology(Variable.SEA_WATER_SALINITY.key(), _start_observations(Variable.SEA_WATER_SALINITY))

    assert climatology_at_observations_path(DAYS[1]) in str(error.value)


@pytest.mark.parametrize(
    "error",
    [OSError("403 Forbidden"), TimeoutError("read timed out"), aiohttp.ClientPayloadError("connection reset")],
)
def test_a_table_that_cannot_be_opened_raises_as_a_missing_table_naming_the_table_and_the_error(
    stored_tables, monkeypatch, error
) -> None:
    stored_tables(DAYS)

    def failing_open(path, **arguments):
        raise error

    monkeypatch.setattr(climatology_at_observations, "open_remote_zarr", failing_open)

    with pytest.raises(PointClimatologyUnavailableError) as raised:
        stored_point_climatology(Variable.SEA_WATER_SALINITY.key(), _start_observations(Variable.SEA_WATER_SALINITY))

    assert climatology_at_observations_path(DAYS[0]) in str(raised.value)
    assert repr(error) in str(raised.value)


def test_a_table_whose_values_cannot_be_read_raises_as_a_missing_table(stored_tables) -> None:
    variable_key = Variable.SEA_WATER_SALINITY.key()
    stored_tables(DAYS)
    for chunk in Path(climatology_at_observations_path(DAYS[1]), f"{variable_key}_{Dimension.DEPTH.key()}").glob("0*"):
        chunk.write_bytes(b"not a compressed chunk")

    with pytest.raises(PointClimatologyUnavailableError, match="could not be read from the tables of 2 observation"):
        stored_point_climatology(variable_key, _start_observations(Variable.SEA_WATER_SALINITY))


def test_staging_stops_with_a_warning_at_a_table_that_cannot_be_read(stored_tables, tmp_path, monkeypatch, caplog):
    stored_tables(DAYS)
    monkeypatch.setattr(
        runtime_configuration,
        "_runtime_configuration",
        RuntimeConfiguration(staged_components=("observations",), stage_directory=str(tmp_path / "stage")),
    )

    def failing_open(path, **arguments):
        raise OSError("403 Forbidden")

    monkeypatch.setattr(climatology_at_observations, "open_remote_zarr", failing_open)

    stage_climatology_at_observations(_observations())

    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert climatology_at_observations_path(DAYS[0]) in caplog.records[0].getMessage()
    stage_directory = tmp_path / "stage" / STAGE_DIRECTORY_NAME
    assert not stage_directory.exists() or not any(path.suffix == ".zarr" for path in stage_directory.iterdir())


def test_staged_tables_give_the_stored_climatology_and_a_missing_table_stages_nothing(
    stored_tables, tmp_path, monkeypatch
) -> None:
    stored_tables(DAYS[:1])
    stage_directory = tmp_path / "stage"
    monkeypatch.setattr(
        runtime_configuration,
        "_runtime_configuration",
        RuntimeConfiguration(staged_components=("observations",), stage_directory=str(stage_directory)),
    )
    observations = _start_observations(Variable.SEA_WATER_SALINITY)
    first_day_observations = observations[observations[Dimension.TIME.key()].dt.floor("D") == DAYS[0]]
    first_day_expected = point_climatology_reader(_climatology())(
        Variable.SEA_WATER_SALINITY.key(), first_day_observations
    )

    stage_climatology_at_observations(_observations())
    _clear_opened_tables()
    shutil.rmtree(tmp_path / "tables")

    staged_tables = sorted(path.name for path in (stage_directory / STAGE_DIRECTORY_NAME).iterdir())
    assert staged_tables == [climatology_at_observations_path(DAYS[0]).rsplit("/", 1)[1]]
    numpy.testing.assert_array_equal(
        stored_point_climatology(Variable.SEA_WATER_SALINITY.key(), first_day_observations), first_day_expected
    )
    with pytest.raises(PointClimatologyUnavailableError):
        stored_point_climatology(Variable.SEA_WATER_SALINITY.key(), observations)


def test_an_observation_without_its_stored_climatology_raises(stored_tables) -> None:
    variable_key = Variable.SEA_WATER_SALINITY.key()
    stored_tables(
        DAYS,
        edit_table=lambda table: table.isel({f"{variable_key}_observations": slice(1, None)}),
    )

    with pytest.raises(ClimatologyAtObservationsMismatchError, match="have no stored climatology"):
        stored_point_climatology(variable_key, _start_observations(Variable.SEA_WATER_SALINITY))


def test_a_table_of_another_observation_set_raises(stored_tables) -> None:
    stored_tables(DAYS, edit_table=lambda table: table.assign_attrs({OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: "2023"}))

    with pytest.raises(ObservationBasisVersionError):
        stored_point_climatology(Variable.SEA_WATER_SALINITY.key(), _start_observations(Variable.SEA_WATER_SALINITY))


def test_two_climatology_values_at_one_observation_key_raise(stored_tables) -> None:
    def two_values_at_one_key(variable_key: str, observations: pandas.DataFrame) -> numpy.ndarray:
        return numpy.arange(len(observations), dtype=float)

    with pytest.raises(ClimatologyAtObservationsMismatchError, match="got two values"):
        climatology_at_observations_of_day(DAYS[0], two_values_at_one_key)


def test_a_day_table_ignores_observations_cached_for_a_former_dataset_with_the_same_id(monkeypatch) -> None:
    first_day_observations, second_day_observations = (_observations_of_day(day) for day in DAYS)
    monkeypatch.setattr(climatology_at_observations, "CLIMATOLOGY_AT_OBSERVATIONS_VARIABLES", VARIABLES)
    monkeypatch.setattr(climatology_at_observations, "observations_of_day", lambda day: second_day_observations)
    # Python gives a freed dataset's id to a new one, so the cache may hold the former day under the new id.
    classIV_support._CLASS4_OBSERVATIONS_CACHE[(id(second_day_observations), 1)] = (
        classIV_support._prepared_class4_observations(first_day_observations, 1)
    )

    table = climatology_at_observations_of_day(DAYS[1], point_climatology_reader(_climatology()))

    for variable in VARIABLES:
        times = table[f"{variable.key()}_{Dimension.TIME.key()}"].values.astype("datetime64[ns]")
        assert (times.astype("datetime64[D]") == DAYS[1].astype("datetime64[D]")).all()
    assert classIV_support._CLASS4_OBSERVATIONS_CACHE == {}
