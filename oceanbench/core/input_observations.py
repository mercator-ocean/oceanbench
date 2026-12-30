# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
This module reads the inputs of the end-to-end models, which start from observations.
"""

from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from itertools import chain
from numbers import Number

import pandas
import pyarrow
import pyarrow.compute
import pyarrow.parquet
import xarray
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.parquet import open_parquet_file

from oceanbench.core.input_datasets import ifs_forcing
from oceanbench.core.remote_http import RetryingHTTPFileSystem, open_remote_zarr

INPUT_ARCHIVE_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/input-observations"

_INDEX_FILE = "index.parquet"
_START_LIMITS_FILE = "start_limits.csv"

_TABLES = ("argo", "other_profiles", "drifters", "sea_level")
_STORES = {
    "sea_level_maps": "sea_level_maps.zarr",
    "surface_temperature_maps": "surface_temperature.zarr",
    "satellite_surface_temperature_maps": "satellite_surface_temperature.zarr",
    "sea_ice": "sea_ice.zarr",
    "weather": "weather_past_days.zarr",
    "static_fields": "static_fields.zarr",
}
_LAST_MEASUREMENT_OF_DAILY_MAPS = {
    "sea_level_maps": timedelta(hours=12),
    "surface_temperature_maps": timedelta(hours=30),
    "satellite_surface_temperature_maps": timedelta(hours=14),
}
_LAST_WEATHER_DAY_STORE = "weather_last_day.zarr"
_LONGEST_WEATHER_HISTORY = timedelta(days=6)
_LONGEST_AGE_OF_THE_EARLIER_SEA_ICE = timedelta(days=7)
_ONLY_FOR_OFFICIAL_STARTS = ("sea_ice", "weather")
_UNUSABLE_IFS_FORCING_VARIABLES = ("cp", "ewss", "nsss")

_ALWAYS_RETURNED_COLUMNS = ("obs_time", "available_from", "availability_label", "source")
_AVAILABLE_UNTIL_COLUMN = "available_until"
_PARALLEL_FILE_READS_COUNT = 4
_LARGEST_READ_BYTES = 8_000_000
_LARGEST_FOOTER_BYTES = 2_000_000


@dataclass(frozen=True)
class _TimeLimits:
    first_time: pandas.Timestamp
    start: pandas.Timestamp
    latest_arrival: pandas.Timestamp


def end_to_end_inputs(
    start_datetime: datetime,
    names: Collection[str] | None,
    history_days: int,
    columns: Collection[str] | None,
    latest_arrival: datetime | None,
    archive: str,
) -> dict[str, pandas.DataFrame | xarray.Dataset]:
    _require_a_list("names", names)
    _require_a_list("columns", columns)
    if history_days < 1:
        raise ValueError(f"history_days is {history_days}, but at least 1 day is needed.")
    file_system = _file_system(archive)
    start = _naive_utc(start_datetime)
    official_limits = _read_official_limits(file_system, archive)
    selected_names = _selected_names(names, start, official_limits.index)
    limits = _TimeLimits(
        first_time=start - timedelta(days=history_days),
        start=start,
        latest_arrival=_latest_arrival(start, latest_arrival, official_limits),
    )
    tables = [name for name in _TABLES if name in selected_names]
    return _read_tables(file_system, archive, tables, limits, columns) | {
        name: _open_dataset(archive, name, limits) for name in _STORES if name in selected_names
    }


def _read_official_limits(file_system: AbstractFileSystem, archive: str) -> pandas.Series:
    table_bytes = file_system.cat_file(f"{archive}/{_START_LIMITS_FILE}")
    limits = pandas.read_csv(BytesIO(table_bytes), parse_dates=["start", "latest_arrival"], index_col="start")
    return limits["latest_arrival"]


def _latest_arrival(
    start: pandas.Timestamp, asked_latest_arrival: datetime | None, official_limits: pandas.Series
) -> pandas.Timestamp:
    is_official = start in official_limits.index
    if asked_latest_arrival is None and not is_official:
        raise ValueError(
            f"{start} is not an official start. Give latest_arrival, or one of the {_describe(official_limits.index)}."
        )
    if asked_latest_arrival is None:
        return official_limits[start]
    latest_arrival = _naive_utc(asked_latest_arrival)
    if is_official and latest_arrival > official_limits[start]:
        raise ValueError(
            f"latest_arrival {latest_arrival} is after {official_limits[start]}, the limit of the start {start}."
        )
    return latest_arrival


def _selected_names(
    names: Collection[str] | None, start: pandas.Timestamp, official_starts: pandas.DatetimeIndex
) -> Collection[str]:
    all_names = (*_TABLES, *_STORES)
    missing_names = () if start in official_starts else _ONLY_FOR_OFFICIAL_STARTS
    if names is None:
        return [name for name in all_names if name not in missing_names]
    _require_known_names(names, all_names)
    refused_names = sorted(set(names) & set(missing_names))
    if refused_names:
        raise ValueError(f"{refused_names} exist only for the {_describe(official_starts)}, not for {start}.")
    return names


def _describe(official_starts: pandas.DatetimeIndex) -> str:
    return (
        f"{len(official_starts)} official starts, every Wednesday at 00:00 UTC "
        f"from {official_starts.min():%Y-%m-%d} to {official_starts.max():%Y-%m-%d}"
    )


def _open_dataset(archive: str, name: str, limits: _TimeLimits) -> xarray.Dataset:
    dataset = _open_store(f"{archive}/{_STORES[name]}")
    if name in _LAST_MEASUREMENT_OF_DAILY_MAPS:
        return _available_maps(name, dataset, limits)
    if name == "sea_ice":
        return _sea_ice(dataset.sel(first_day_datetime=limits.start), limits)
    if name == "weather":
        return _daily_weather(archive, dataset, limits)
    return dataset


def _open_store(path: str) -> xarray.Dataset:
    if _is_remote(path):
        return open_remote_zarr(path, chunks={})
    return xarray.open_dataset(path, engine="zarr", chunks={})


def _available_maps(name: str, maps: xarray.Dataset, limits: _TimeLimits) -> xarray.Dataset:
    days = maps.indexes["time"]
    _require_covered_period(name, days.min(), days.max() + timedelta(days=1), limits.start, limits.start)
    in_period = (days >= limits.first_time) & (days + _LAST_MEASUREMENT_OF_DAILY_MAPS[name] <= limits.start)
    before_limit = maps["available_from"].values <= limits.latest_arrival.to_datetime64()
    return maps.isel(time=in_period & before_limit)


def _sea_ice(maps: xarray.Dataset, limits: _TimeLimits) -> xarray.Dataset:
    earlier_days = maps.indexes["earlier_map_day"]
    if limits.start - earlier_days.max() > _LONGEST_AGE_OF_THE_EARLIER_SEA_ICE:
        return maps.drop_dims("earlier_map_day")
    before_limit = maps["earlier_file_date"].values <= limits.latest_arrival.to_datetime64()
    return maps.isel(earlier_map_day=(earlier_days < limits.start) & before_limit)


def _daily_weather(archive: str, past_days: xarray.Dataset, limits: _TimeLimits) -> xarray.Dataset:
    tuesday = limits.start - timedelta(days=1)
    first_past_day = max(limits.first_time, limits.start - _LONGEST_WEATHER_HISTORY)
    last_forecast_day = _open_store(f"{archive}/{_LAST_WEATHER_DAY_STORE}").sel(first_day_datetime=[tuesday])
    forecast = ifs_forcing(tuesday).drop_vars(_UNUSABLE_IFS_FORCING_VARIABLES).sel(lead_day_index=slice(1, None))
    days_before_start = (
        past_days.sel(time=slice(first_past_day, tuesday))
        .reindex(lat=forecast["lat"], lon=forecast["lon"], method="nearest")
        .astype("float32")
    )
    return xarray.concat(
        [days_before_start, _by_day(forecast), _by_day(last_forecast_day)],
        dim="time",
        join="exact",
        combine_attrs="drop_conflicts",
    )


def _by_day(forecast: xarray.Dataset) -> xarray.Dataset:
    first_day = forecast.indexes["first_day_datetime"][0]
    days = first_day + pandas.to_timedelta(forecast.indexes["lead_day_index"], unit="D")
    return (
        forecast.isel(first_day_datetime=0, drop=True)
        .assign_coords(time=("lead_day_index", days))
        .swap_dims(lead_day_index="time")
    )


def _read_tables(
    file_system: AbstractFileSystem,
    archive: str,
    names: Collection[str],
    limits: _TimeLimits,
    columns: Collection[str] | None,
) -> dict[str, pandas.DataFrame]:
    if not names and not columns:
        return {}
    index = _read_index(file_system, archive)
    for name in names:
        table_index = index[index["family"] == name]
        _require_covered_period(
            name,
            table_index["first_obs_time"].min(),
            table_index["last_obs_time"].max(),
            limits.first_time,
            limits.start,
        )
    if columns:
        _require_known_columns(file_system, archive, index, names or _TABLES, columns)
    row_groups = _row_groups_to_read(index, limits)
    return {
        name: _read_table(file_system, archive, row_groups[row_groups["family"] == name], limits, columns)
        for name in names
    }


def _naive_utc(value: datetime) -> pandas.Timestamp:
    if isinstance(value, Number):
        raise ValueError(f"{value} is a number, not a date. Give a datetime.")
    timestamp = pandas.Timestamp(value)
    return timestamp if timestamp.tz is None else timestamp.tz_convert("UTC").tz_localize(None)


def _file_system(archive: str) -> AbstractFileSystem:
    return RetryingHTTPFileSystem() if _is_remote(archive) else LocalFileSystem()


def _is_remote(path: str) -> bool:
    return path.startswith(("http://", "https://"))


def _read_index(file_system: AbstractFileSystem, archive: str) -> pandas.DataFrame:
    index_bytes = file_system.cat_file(f"{archive}/{_INDEX_FILE}")
    return pyarrow.parquet.read_table(pyarrow.BufferReader(index_bytes)).to_pandas()


def _require_a_list(description: str, values: Collection[str] | None) -> None:
    if isinstance(values, str):
        raise ValueError(f'{description} is a single text, give a list: ["{values}"].')


def _require_known_names(names: Collection[str], known_names: Collection[str]) -> None:
    unknown_names = sorted(set(names) - set(known_names))
    if unknown_names:
        raise ValueError(f"Unknown names {unknown_names}. The archive has {sorted(known_names)}.")


def _require_known_columns(
    file_system: AbstractFileSystem,
    archive: str,
    index: pandas.DataFrame,
    table_names: Collection[str],
    columns: Collection[str],
) -> None:
    known_columns = {
        name: _read_column_names(file_system, archive, index[index["family"] == name]) for name in table_names
    }
    unknown_columns = sorted(set(columns).difference(*known_columns.values()))
    if unknown_columns:
        descriptions = [f"{name} has {sorted(table_columns)}." for name, table_columns in known_columns.items()]
        raise ValueError(" ".join([f"Unknown columns {unknown_columns}.", *descriptions]))


def _read_column_names(file_system: AbstractFileSystem, archive: str, table_index: pandas.DataFrame) -> set[str]:
    def read_file_column_names(file: str) -> list[str]:
        with file_system.open(f"{archive}/{file}") as opened_file:
            return pyarrow.parquet.read_schema(opened_file).names

    file_of_each_source = table_index.groupby("source")["file"].max()
    with ThreadPoolExecutor(_PARALLEL_FILE_READS_COUNT) as executor:
        column_names = chain.from_iterable(executor.map(read_file_column_names, file_of_each_source))
        return set(column_names) - {_AVAILABLE_UNTIL_COLUMN}


def _require_covered_period(
    description: str,
    first_time: pandas.Timestamp,
    last_time: pandas.Timestamp,
    first_needed_time: pandas.Timestamp,
    last_needed_time: pandas.Timestamp,
) -> None:
    first_covered_time = first_time.floor("D")
    last_covered_time = last_time.ceil("D")
    if first_needed_time < first_covered_time or last_needed_time > last_covered_time:
        raise ValueError(
            f"The archive of {description} covers {first_covered_time} to {last_covered_time}, "
            f"not {first_needed_time} to {last_needed_time}."
        )


def _row_groups_to_read(index: pandas.DataFrame, limits: _TimeLimits) -> pandas.DataFrame:
    in_period = (index["last_obs_time"] >= limits.first_time) & (index["first_obs_time"] < limits.start)
    has_available_rows = index["first_available_from"] <= limits.latest_arrival
    has_current_rows = index["last_available_until"].isna() | (index["last_available_until"] > limits.latest_arrival)
    return index[in_period & has_available_rows & has_current_rows]


def _read_table(
    file_system: AbstractFileSystem,
    archive: str,
    row_groups: pandas.DataFrame,
    limits: _TimeLimits,
    columns: Collection[str] | None,
) -> pandas.DataFrame:
    def read_file(file_and_numbers: tuple[str, Sequence[int]]) -> pyarrow.Table:
        file, numbers = file_and_numbers
        return _read_file(file_system, f"{archive}/{file}", numbers, limits, columns)

    numbers_by_file = row_groups.groupby("file")["row_group"].agg(list)
    with ThreadPoolExecutor(_PARALLEL_FILE_READS_COUNT) as executor:
        tables = list(executor.map(read_file, numbers_by_file.items()))
    if not tables:
        return pandas.DataFrame(columns=list(_ALWAYS_RETURNED_COLUMNS))
    table = pyarrow.concat_tables(tables, promote_options="permissive").unify_dictionaries()
    del tables
    return table.to_pandas(split_blocks=True, self_destruct=True)


def _read_file(
    file_system: AbstractFileSystem,
    path: str,
    row_group_numbers: Sequence[int],
    limits: _TimeLimits,
    columns: Collection[str] | None,
) -> pyarrow.Table:
    read_columns = None if columns is None else [*{*_ALWAYS_RETURNED_COLUMNS, _AVAILABLE_UNTIL_COLUMN, *columns}]
    with open_parquet_file(
        path,
        fs=file_system,
        columns=read_columns,
        row_groups=row_group_numbers,
        engine="pyarrow",
        max_block=_LARGEST_READ_BYTES,
        footer_sample_size=_LARGEST_FOOTER_BYTES,
        strict=True,
    ) as opened_file:
        parquet_file = pyarrow.parquet.ParquetFile(opened_file)
        return pyarrow.concat_tables(
            [
                _available_rows(parquet_file.read_row_group(number, columns=read_columns), limits)
                for number in row_group_numbers
            ]
        )


def _available_rows(table: pyarrow.Table, limits: _TimeLimits) -> pyarrow.Table:
    obs_time = pyarrow.compute.field("obs_time")
    available_until = pyarrow.compute.field(_AVAILABLE_UNTIL_COLUMN)
    return table.filter(
        (obs_time >= limits.first_time)
        & (obs_time < limits.start)
        & (pyarrow.compute.field("available_from") <= limits.latest_arrival)
        & (available_until.is_null() | (available_until > limits.latest_arrival))
    ).drop_columns([_AVAILABLE_UNTIL_COLUMN])
