# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pandas
import pyarrow
import pyarrow.parquet
import pytest
import xarray

from oceanbench.core import input_observations
from oceanbench.datasets.input import end_to_end_inputs

START = datetime(2024, 6, 12)
TIME_TO_LIMIT = timedelta(hours=2)
NEVER = None
BUOYS_FILE = "other_profiles/buoys/2024-06.parquet"
SHIPS_FILE = "other_profiles/ships/2024-06.parquet"
SATELLITE_FILE = "sea_level/satellite/2024-06.parquet"
TABLES = ("other_profiles", "sea_level")
YEAR_STARTS = [datetime(2024, *day) for day in [(1, 3), (1, 10), (1, 17), (7, 24), (12, 18)]]
EARLIER_ICE_DAYS = [datetime(2023, 12, 28), datetime(2024, 1, 4), datetime(2024, 1, 11)]
ROWS_PER_ROW_GROUP = 2


def _hours(hours: float) -> datetime:
    return START + timedelta(hours=hours)


def _rows(source: str, value_name: str, rows: list[tuple]) -> pandas.DataFrame:
    table = pandas.DataFrame(rows, columns=["name", "obs_time", "available_from", "available_until"])
    times = table[["obs_time", "available_from", "available_until"]].astype("datetime64[us]")
    text = table[["name"]].assign(source=source, availability_label="real").astype("category")
    return pandas.concat([text, times], axis="columns").assign(**{value_name: range(len(table))})


def _write_archive(folder: Path, tables: dict[str, pandas.DataFrame], starts: Sequence[datetime] = (START,)) -> None:
    index_lines = []
    for file, table in tables.items():
        family, source, _ = file.split("/")
        (folder / file).parent.mkdir(parents=True)
        pyarrow.parquet.write_table(pyarrow.Table.from_pandas(table), folder / file, row_group_size=ROWS_PER_ROW_GROUP)
        for row_group in range(0, -(-len(table) // ROWS_PER_ROW_GROUP)):
            rows = table.iloc[row_group * ROWS_PER_ROW_GROUP : (row_group + 1) * ROWS_PER_ROW_GROUP]
            index_lines.append(
                {
                    "file": file,
                    "row_group": row_group,
                    "family": family,
                    "source": source,
                    "first_obs_time": rows["obs_time"].min(),
                    "last_obs_time": rows["obs_time"].max(),
                    "first_available_from": rows["available_from"].min(),
                    "last_available_until": rows["available_until"].max(skipna=False),
                }
            )
    pandas.DataFrame(index_lines).to_parquet(folder / "index.parquet")
    limits = pandas.DataFrame({"start": starts, "latest_arrival": [start + TIME_TO_LIMIT for start in starts]})
    limits.to_csv(folder / "start_limits.csv", index=False)


@pytest.fixture
def archive(tmp_path: Path) -> str:
    buoys = [
        ("arrives after the limit", _hours(-5), _hours(3), NEVER),
        ("arrives at the limit", _hours(-5), _hours(2), NEVER),
        ("first version, replaced", _hours(-48), _hours(-40), _hours(-10)),
        ("second version, current", _hours(-48), _hours(-10), _hours(30)),
        ("third version, later", _hours(-48), _hours(30), NEVER),
        ("replaced at the limit", _hours(-48), _hours(-40), _hours(2)),
        ("removed after the limit", _hours(-48), _hours(-40), _hours(5)),
        ("too old", _hours(-24 * 10 - 1), _hours(-24 * 9), NEVER),
        ("first of the period", _hours(-24 * 10), _hours(-24 * 9), NEVER),
        ("before the archive period", _hours(-24 * 30), _hours(-24 * 29), NEVER),
        ("measured at the start", _hours(0), _hours(1), NEVER),
        ("end of the archive period", _hours(72), _hours(73), NEVER),
        ("first of the default period", _hours(-24 * 21), _hours(-24 * 20), NEVER),
        ("before the default period", _hours(-24 * 21 - 1), _hours(-24 * 20), NEVER),
    ]
    satellite = [
        ("before the archive period", _hours(-24 * 30), _hours(-24 * 29), NEVER),
        ("track", _hours(-30), _hours(-20), NEVER),
        ("end of the archive period", _hours(72), _hours(73), NEVER),
    ]
    tables = {
        BUOYS_FILE: _rows("buoys", "TEMP", buoys),
        SHIPS_FILE: _rows("ships", "PSAL", [("ship", _hours(-30), _hours(-20), NEVER)]),
        SATELLITE_FILE: _rows("satellite", "sla", satellite),
    }
    _write_archive(tmp_path, tables)
    return str(tmp_path)


@pytest.fixture
def archive_url(archive: str) -> Iterator[str]:
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *arguments) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=archive))
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _names(table: pandas.DataFrame) -> set[str]:
    return set(table["name"])


def test_only_current_versions_available_at_the_limit_of_the_week_are_returned(archive: str) -> None:
    observations = end_to_end_inputs(START, TABLES, history_days=10, archive=archive)

    assert _names(observations["other_profiles"]) == {
        "arrives at the limit",
        "second version, current",
        "removed after the limit",
        "first of the period",
        "ship",
    }
    assert "available_until" not in observations["other_profiles"]


def test_the_default_history_is_21_days_and_a_longer_one_can_be_asked_for(archive: str) -> None:
    by_default = end_to_end_inputs(START, TABLES, archive=archive)
    longer = end_to_end_inputs(START, TABLES, history_days=22, archive=archive)

    assert "first of the default period" in _names(by_default["other_profiles"])
    assert _names(longer["other_profiles"]) - _names(by_default["other_profiles"]) == {"before the default period"}


def test_a_start_that_is_not_official_needs_a_limit(archive: str) -> None:
    with pytest.raises(ValueError, match="Give latest_arrival, or one of the 1 official starts"):
        end_to_end_inputs(_hours(24), TABLES, history_days=10, archive=archive)


def test_a_later_limit_returns_the_later_version(archive: str) -> None:
    observations = end_to_end_inputs(_hours(1), TABLES, latest_arrival=_hours(30), history_days=10, archive=archive)

    assert "third version, later" in _names(observations["other_profiles"])
    assert "second version, current" not in _names(observations["other_profiles"])


@pytest.mark.parametrize("columns", [None, ["name", "TEMP", "PSAL"]])
def test_sources_of_a_table_are_joined_with_missing_values(archive: str, columns: list[str] | None) -> None:
    observations = end_to_end_inputs(START, TABLES, history_days=10, columns=columns, archive=archive)

    profiles = observations["other_profiles"].set_index("name")
    assert profiles.loc["ship", ["source", "PSAL"]].to_list() == ["ships", 0]
    assert profiles.loc["arrives at the limit", "TEMP"] == 1
    assert pandas.isna(profiles.loc["ship", "TEMP"])
    assert _names(observations["sea_level"]) == {"track"}


def test_tables_and_columns_can_be_selected(archive: str) -> None:
    observations = end_to_end_inputs(
        START, history_days=10, names=["other_profiles"], columns=["TEMP"], archive=archive
    )

    assert set(observations) == {"other_profiles"}
    assert set(observations["other_profiles"].columns) == {
        "obs_time",
        "available_from",
        "availability_label",
        "source",
        "TEMP",
    }


def test_columns_can_be_selected_when_a_table_has_no_row(archive: str) -> None:
    observations = end_to_end_inputs(START, TABLES, history_days=1, columns=["sla"], archive=archive)

    assert observations["sea_level"].empty


def test_a_start_with_a_time_zone_is_converted_to_utc(archive: str) -> None:
    start_datetime = START.replace(tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=5)))

    observations = end_to_end_inputs(start_datetime, TABLES, history_days=10, archive=archive)

    expected_observations = end_to_end_inputs(START, TABLES, history_days=10, archive=archive)
    pandas.testing.assert_frame_equal(observations["other_profiles"], expected_observations["other_profiles"])


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"names": ["unknown"]}, r"Unknown names \['unknown'\]. The archive has \['argo', "),
        ({"names": "sea_level"}, r'names is a single text, give a list: \["sea_level"\]'),
        ({"columns": "TEMP"}, r'columns is a single text, give a list: \["TEMP"\]'),
        ({"history_days": 0}, "at least 1 day"),
        ({"start_datetime": 20240612}, "20240612 is a number, not a date"),
        ({"latest_arrival": 20240612}, "20240612 is a number, not a date"),
        ({"latest_arrival": _hours(3)}, "is after 2024-06-12 02:00:00, the limit of the start"),
    ],
)
def test_wrong_arguments_are_refused(archive: str, arguments: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        end_to_end_inputs(**{"start_datetime": START, "names": TABLES, "archive": archive, **arguments})


@pytest.mark.parametrize("names", [["sea_level"], TABLES, ["sea_level_maps"]])
def test_unknown_columns_are_refused_with_the_columns_of_the_table(archive_url: str, names: list[str]) -> None:
    sea_level_columns = r"sea_level has \['availability_label', 'available_from', 'name', 'obs_time', 'sla', 'source'\]"
    with pytest.raises(ValueError, match=rf"Unknown columns \['unknown'\].*{sea_level_columns}"):
        end_to_end_inputs(START, names, columns=["sla", "unknown"], archive=archive_url)


@pytest.mark.parametrize("start_datetime", [_hours(-24 * 25), _hours(24 * 5)])
def test_a_period_outside_the_archive_is_refused(archive: str, start_datetime: datetime) -> None:
    with pytest.raises(ValueError, match="covers"):
        end_to_end_inputs(start_datetime, TABLES, latest_arrival=start_datetime, history_days=10, archive=archive)


def test_an_http_archive_gives_the_same_rows(archive: str, archive_url: str) -> None:
    remote_observations = end_to_end_inputs(START, TABLES, history_days=10, archive=archive_url)

    local_observations = end_to_end_inputs(START, TABLES, history_days=10, archive=archive)
    for name, table in local_observations.items():
        pandas.testing.assert_frame_equal(remote_observations[name], table)


def test_a_missing_file_stops_the_read(archive: str, archive_url: str) -> None:
    (Path(archive) / BUOYS_FILE).unlink()

    with pytest.raises(FileNotFoundError):
        end_to_end_inputs(START, TABLES, history_days=10, archive=archive_url)


def _ifs_forcing(first_day: datetime, lead_days: range = range(10)) -> xarray.Dataset:
    values = [[[[first_day.day * 100 + lead_day] * 2] for lead_day in lead_days]]
    dimensions = ("first_day_datetime", "lead_day_index", "lat", "lon")
    return xarray.Dataset(
        {name: (dimensions, values, {"units": "K"}) for name in ["sotemair", "cp", "ewss", "nsss"]},
        coords={"first_day_datetime": [first_day], "lead_day_index": lead_days, "lat": [0.1], "lon": [0.0, 359.9]},
    )


def _past_weather(days: pandas.DatetimeIndex) -> xarray.Dataset:
    values = [[[day.day, day.day + 0.5]] for day in days]
    return xarray.Dataset(
        {"sotemair": (("time", "lat", "lon"), values, {"units": "K"})},
        coords={"time": days, "lead_day_index": ("time", [0] * len(days)), "lat": [0.0], "lon": [0.0, 359.75]},
    )


def _write_datasets(archive: str, days: pandas.DatetimeIndex, starts: Sequence[datetime]) -> None:
    maps = xarray.Dataset({"field": (("time", "latitude"), [[1, 2]] * len(days))}, coords={"time": days})
    for store, hours_to_arrival in [
        ("sea_level_maps.zarr", 24),
        ("surface_temperature.zarr", 31),
        ("satellite_surface_temperature.zarr", 13),
    ]:
        available_from = days + timedelta(hours=hours_to_arrival)
        maps.assign_coords(available_from=("time", available_from)).to_zarr(f"{archive}/{store}")
    _sea_ice(starts).to_zarr(f"{archive}/sea_ice.zarr")
    last_days = [_ifs_forcing(start - timedelta(days=1), range(10, 11)) for start in starts]
    xarray.concat(last_days, "first_day_datetime")[["sotemair"]].to_zarr(f"{archive}/weather_last_day.zarr")
    _past_weather(days[:-1]).to_zarr(f"{archive}/weather_past_days.zarr")
    xarray.Dataset({"field": 3}).to_zarr(f"{archive}/static_fields.zarr")


def _sea_ice(starts: Sequence[datetime]) -> xarray.Dataset:
    return xarray.Dataset(
        {
            "field": ("first_day_datetime", range(1, len(starts) + 1)),
            "earlier_field": ("earlier_map_day", range(len(EARLIER_ICE_DAYS))),
        },
        coords={
            "first_day_datetime": starts,
            "map_day": ("first_day_datetime", [start - timedelta(days=2) for start in starts]),
            "file_date": ("first_day_datetime", [start - timedelta(days=1) for start in starts]),
            "earlier_map_day": EARLIER_ICE_DAYS,
            "earlier_file_date": ("earlier_map_day", [day + timedelta(hours=28) for day in EARLIER_ICE_DAYS]),
        },
    )


@pytest.fixture
def complete_archive(archive: str, monkeypatch: pytest.MonkeyPatch) -> str:
    days = pandas.date_range(START - timedelta(days=10), START + timedelta(days=1), freq="D")
    _write_datasets(archive, days, [START - timedelta(days=7), START])
    monkeypatch.setattr(input_observations, "ifs_forcing", _ifs_forcing)
    return archive


@pytest.fixture
def year_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    days = pandas.date_range("2023-12-01", "2024-12-31", freq="D")
    rows = [(str(hour), day, day + timedelta(hours=hour), NEVER) for day in days for hour in (2, 27)]
    tables = {f"{name}/source/all.parquet": _rows("source", "value", rows) for name in input_observations._TABLES}
    _write_archive(tmp_path, tables, YEAR_STARTS)
    _write_datasets(str(tmp_path), days, YEAR_STARTS)
    monkeypatch.setattr(input_observations, "ifs_forcing", _ifs_forcing)
    return str(tmp_path)


def _latest_times(inputs: pandas.DataFrame | xarray.Dataset) -> dict[str, pandas.Timestamp]:
    names = inputs.columns if isinstance(inputs, pandas.DataFrame) else inputs.variables
    return {name: pandas.Timestamp(inputs[name].values.max()) for name in names if inputs[name].dtype.kind == "M"}


@pytest.mark.parametrize(
    "name, latest_arrival, days_before_start",
    [
        ("sea_level_maps", None, [7, 6, 5, 4, 3, 2, 1]),
        ("sea_level_maps", _hours(-24), [7, 6, 5, 4, 3, 2]),
        ("surface_temperature_maps", None, [7, 6, 5, 4, 3, 2]),
        ("surface_temperature_maps", _hours(-24), [7, 6, 5, 4, 3]),
        ("satellite_surface_temperature_maps", None, [7, 6, 5, 4, 3, 2, 1]),
        ("satellite_surface_temperature_maps", _hours(-24), [7, 6, 5, 4, 3, 2]),
    ],
)
def test_daily_maps_follow_both_limits(
    complete_archive: str, name: str, latest_arrival: datetime | None, days_before_start: list[int]
) -> None:
    inputs = end_to_end_inputs(START, [name], 7, latest_arrival=latest_arrival, archive=complete_archive)

    assert list(inputs[name].indexes["time"]) == [START - timedelta(days=days) for days in days_before_start]


def test_a_history_longer_than_the_daily_maps_gives_the_maps_that_exist(complete_archive: str) -> None:
    inputs = end_to_end_inputs(START, ["sea_level_maps"], history_days=30, archive=complete_archive)

    assert inputs["sea_level_maps"].indexes["time"].min() == START - timedelta(days=10)


@pytest.mark.parametrize("start_datetime", [_hours(-24 * 12), _hours(24 * 5)])
def test_a_start_outside_the_daily_maps_is_refused(complete_archive: str, start_datetime: datetime) -> None:
    with pytest.raises(ValueError, match="covers"):
        end_to_end_inputs(start_datetime, ["sea_level_maps"], latest_arrival=start_datetime, archive=complete_archive)


def test_all_the_inputs_of_an_official_start_are_given_by_default(complete_archive: str) -> None:
    inputs = end_to_end_inputs(START, archive=complete_archive)

    assert set(inputs) == {
        "argo",
        "other_profiles",
        "drifters",
        "sea_level",
        "sea_level_maps",
        "surface_temperature_maps",
        "satellite_surface_temperature_maps",
        "sea_ice",
        "weather",
        "static_fields",
    }
    assert [int(inputs[name]["field"]) for name in ["sea_ice", "static_fields"]] == [2, 3]


@pytest.mark.parametrize("history_days, past_days", [(1, [11]), (9, [6, 7, 8, 9, 10, 11])])
def test_the_weather_is_the_tuesday_run_after_at_most_six_past_days(
    complete_archive: str, history_days: int, past_days: list[int]
) -> None:
    weather = end_to_end_inputs(START, ["weather"], history_days, archive=complete_archive)["weather"]

    days = pandas.date_range(START - timedelta(days=len(past_days)), START + timedelta(days=9))
    assert list(weather.indexes["time"]) == list(days)
    assert weather["lead_day_index"].values.tolist() == [*(0 for _ in past_days), *range(1, 11)]
    assert weather["sotemair"].isel(lat=0, lon=0).values.tolist() == [*past_days, *range(1101, 1111)]
    assert weather["sotemair"].isel(lat=0, lon=1).values.tolist()[: len(past_days)] == [day + 0.5 for day in past_days]
    assert set(weather.data_vars) == {"sotemair"}
    assert weather["sotemair"].attrs == {"units": "K"}


@pytest.mark.parametrize("start", YEAR_STARTS)
def test_no_input_was_measured_or_arrived_after_the_limit(year_archive: str, start: datetime) -> None:
    inputs = end_to_end_inputs(start, archive=year_archive)

    weather = inputs.pop("weather")
    assert (weather.indexes["time"] - pandas.to_timedelta(weather["lead_day_index"], unit="D")).max() < start
    latest_times = {(name, time): value for name in inputs for time, value in _latest_times(inputs[name]).items()}
    assert {name for name, _ in latest_times} == set(inputs) - {"static_fields"}
    assert max(latest_times.values()) <= start + TIME_TO_LIMIT
    assert all(latest_times[name, "obs_time"] < start for name in input_observations._TABLES)


@pytest.mark.parametrize("start, maps_count", zip(YEAR_STARTS, [1, 2, 3, 0, 0], strict=True))
def test_earlier_sea_ice_maps_are_given_to_the_starts_that_need_them(
    year_archive: str, start: datetime, maps_count: int
) -> None:
    sea_ice = end_to_end_inputs(start, ["sea_ice"], archive=year_archive)["sea_ice"]

    assert sea_ice.sizes.get("earlier_map_day", 0) == maps_count
    assert ("earlier_field" in sea_ice) == (maps_count > 0)


def test_another_start_has_no_sea_ice_and_no_weather(complete_archive: str) -> None:
    arguments = {"latest_arrival": START, "history_days": 10, "archive": complete_archive}

    assert not {"sea_ice", "weather"} & set(end_to_end_inputs(_hours(1), **arguments))
    with pytest.raises(ValueError, match=r"\['weather'\] exist only for the 1 official starts"):
        end_to_end_inputs(_hours(1), ["argo", "weather"], **arguments)
