# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import itertools
import logging
from collections.abc import Callable
from pathlib import Path

import dask
import numpy
import pandas
import xarray

from oceanbench.core.anomaly_statistics import PointClimatologyUnavailableError
from oceanbench.core.classIV_support import create_class4_observations_dataframe, reset_class4_observations_cache
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.local_stage import (
    ensure_local_stage,
    local_stage_directory,
    should_stage_locally,
    write_dataset_to_local_stage,
)
from oceanbench.core.references.climatology import GLORYS_MONTHLY_CLIMATOLOGY_DATASET_IDENTIFIER
from oceanbench.core.references.observations import (
    EXPECTED_OBSERVATIONS_BASIS_VERSION,
    LOCAL_STAGE_OBSERVATIONS_KEY,
    OBSERVATIONS_BASIS_VERSION_ATTRIBUTE,
    OBSERVATIONS_FIRST_AVAILABLE_DATE,
    ObservationBasisVersionError,
    observations_of_day,
)
from oceanbench.core.remote_http import open_remote_zarr

CLIMATOLOGY_AT_OBSERVATIONS_URL = (
    "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/"
    "dev/ai-200-captured-drawn-map/climatology-at-observations/observations2024-v2"
)
_OBSERVATIONS_SET_NAME = "observations2024-v2"
CLIMATOLOGY_DATASET_ATTRIBUTE = "climatology_dataset"
CLIMATOLOGY_AT_OBSERVATIONS_VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
    Variable.SEA_WATER_SALINITY,
    Variable.NORTHWARD_SEA_WATER_VELOCITY,
    Variable.EASTWARD_SEA_WATER_VELOCITY,
]
_KEY_NAMES = [Dimension.TIME.key(), Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
_VALUE_NAME = "climatology"
_MISSING_TABLE_EXCEPTIONS = (KeyError, FileNotFoundError)
_STAGE_DIRECTORY_NAME = f"climatology-at-observations-{_OBSERVATIONS_SET_NAME}"
_LOGGER = logging.getLogger(__name__)


class ClimatologyAtObservationsMismatchError(ValueError):
    pass


def _table_name_of_day(day: numpy.datetime64) -> str:
    return f"{pandas.Timestamp(day).strftime('%Y%m%d')}.zarr"


def climatology_at_observations_path(day: numpy.datetime64) -> str:
    return f"{CLIMATOLOGY_AT_OBSERVATIONS_URL}/{_table_name_of_day(day)}"


def _table_name(variable_key: str, name: str) -> str:
    return f"{variable_key}_{name}"


def _keys(observations: pandas.DataFrame) -> pandas.DataFrame:
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): observations[Dimension.TIME.key()].to_numpy().astype("datetime64[ns]").view("int64"),
            **{name: observations[name].to_numpy(dtype=float) for name in _KEY_NAMES[1:]},
        }
    )


def _variable_table(variable_key: str, observations: pandas.DataFrame, values: numpy.ndarray) -> xarray.Dataset:
    table = _keys(observations).assign(**{_VALUE_NAME: values})
    unique_table = table.drop_duplicates(_KEY_NAMES)
    if len(unique_table) != len(table.drop_duplicates()):
        raise ClimatologyAtObservationsMismatchError(f"Observations of {variable_key} at one key got two values.")
    dimension = _table_name(variable_key, "observations")
    return xarray.Dataset(
        {_table_name(variable_key, name): (dimension, unique_table[name].to_numpy()) for name in unique_table.columns}
    )


def climatology_at_observations_of_day(
    day: numpy.datetime64,
    point_climatology: Callable[[str, pandas.DataFrame], numpy.ndarray],
) -> xarray.Dataset:
    reset_class4_observations_cache()
    observations_dataset = observations_of_day(day)
    tables = [
        _variable_table(variable.key(), observations, point_climatology(variable.key(), observations))
        for variable in CLIMATOLOGY_AT_OBSERVATIONS_VARIABLES
        for observations in [
            create_class4_observations_dataframe(observations_dataset, variable.key(), variable.key(), 1)
        ]
    ]
    reset_class4_observations_cache()
    return xarray.merge(tables).assign_attrs(
        {
            OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: EXPECTED_OBSERVATIONS_BASIS_VERSION,
            CLIMATOLOGY_DATASET_ATTRIBUTE: GLORYS_MONTHLY_CLIMATOLOGY_DATASET_IDENTIFIER,
            "day": pandas.Timestamp(day).strftime("%Y-%m-%d"),
        }
    )


def _checked_table(table: xarray.Dataset, day: numpy.datetime64) -> xarray.Dataset:
    found = {
        OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: table.attrs.get(OBSERVATIONS_BASIS_VERSION_ATTRIBUTE),
        CLIMATOLOGY_DATASET_ATTRIBUTE: table.attrs.get(CLIMATOLOGY_DATASET_ATTRIBUTE),
    }
    expected = {
        OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: EXPECTED_OBSERVATIONS_BASIS_VERSION,
        CLIMATOLOGY_DATASET_ATTRIBUTE: GLORYS_MONTHLY_CLIMATOLOGY_DATASET_IDENTIFIER,
    }
    if found != expected:
        raise ObservationBasisVersionError(
            f"The climatology at the observations of {pandas.Timestamp(day):%Y-%m-%d} was built from {found}, "
            f"expected {expected}."
        )
    return table


def _opened_remote_table(path: str) -> xarray.Dataset | None:
    try:
        return open_remote_zarr(path, consolidated=True, chunks={})
    except _MISSING_TABLE_EXCEPTIONS:
        return None


def _build_staged_table(stage_path: Path, day: numpy.datetime64) -> None:
    table = _opened_remote_table(climatology_at_observations_path(day))
    if table is not None:
        write_dataset_to_local_stage(table, stage_path)


def _opened_staged_table(stage_path: Path, day: numpy.datetime64) -> xarray.Dataset | None:
    ensure_local_stage(stage_path, lambda path: _build_staged_table(path, day))
    return xarray.open_dataset(stage_path, engine="zarr", chunks={}) if stage_path.exists() else None


def _opened_table(day: numpy.datetime64) -> xarray.Dataset | None:
    if not should_stage_locally(LOCAL_STAGE_OBSERVATIONS_KEY):
        return _opened_remote_table(climatology_at_observations_path(day))
    stage_path = local_stage_directory() / _STAGE_DIRECTORY_NAME / _table_name_of_day(day)
    return _opened_staged_table(stage_path, day)


def _unreadable_table_error(location: str, error: Exception) -> PointClimatologyUnavailableError:
    return PointClimatologyUnavailableError(
        f"The climatology at the observations of {_OBSERVATIONS_SET_NAME} could not be read from {location}: "
        f"{error!r}."
    )


def _day_table(day: numpy.datetime64) -> xarray.Dataset | None:
    if day < OBSERVATIONS_FIRST_AVAILABLE_DATE:
        return None
    try:
        table = _opened_table(day)
    except Exception as error:
        raise _unreadable_table_error(climatology_at_observations_path(day), error) from error
    return None if table is None else _checked_table(table, day)


def _stored_values(tables: list[xarray.Dataset], variable_key: str, observations: pandas.DataFrame) -> numpy.ndarray:
    names = [*_KEY_NAMES, _VALUE_NAME]
    selected_tables = [table[[_table_name(variable_key, name) for name in names]] for table in tables]
    try:
        loaded_tables = dask.compute(*selected_tables)
    except Exception as error:
        raise _unreadable_table_error(f"the tables of {len(tables)} observation days", error) from error
    stored = pandas.DataFrame(
        {
            name: numpy.concatenate([table[_table_name(variable_key, name)].values for table in loaded_tables])
            for name in names
        }
    )
    keys = _keys(observations)
    stored_hashes = pandas.Index(pandas.util.hash_pandas_object(stored[_KEY_NAMES], index=False))
    if not stored_hashes.is_unique:
        raise ClimatologyAtObservationsMismatchError(f"The stored climatology of {variable_key} repeats a key.")
    positions = stored_hashes.get_indexer(pandas.util.hash_pandas_object(keys, index=False))
    if (positions < 0).any():
        raise ClimatologyAtObservationsMismatchError(
            f"{int((positions < 0).sum())} of {len(keys)} observations of {variable_key} have no stored climatology, "
            f"the first at {keys[positions < 0].iloc[0].to_dict()}."
        )
    matched = stored.iloc[positions]
    if not all(
        numpy.array_equal(matched[name].to_numpy(), keys[name].to_numpy(), equal_nan=name != Dimension.TIME.key())
        for name in _KEY_NAMES
    ):
        raise ClimatologyAtObservationsMismatchError(f"The stored climatology of {variable_key} matched a wrong key.")
    return matched[_VALUE_NAME].to_numpy()


def _readable_day_table(day: numpy.datetime64) -> xarray.Dataset | None:
    try:
        return _day_table(day)
    except PointClimatologyUnavailableError:
        return None


def stored_point_climatology_reader(days: numpy.ndarray) -> Callable[[str, pandas.DataFrame], numpy.ndarray]:
    """Open the table of each day once, up to the first day without a readable table, and return the function
    that reads the stored climatology at observations. A day not opened here is opened when observations need it."""
    opened_tables = dict(
        itertools.takewhile(
            lambda day_and_table: day_and_table[1] is not None,
            ((day, _readable_day_table(day)) for day in numpy.asarray(days, dtype="datetime64[D]")),
        )
    )

    def point_climatology(variable_key: str, observations: pandas.DataFrame) -> numpy.ndarray:
        days = numpy.unique(observations[Dimension.TIME.key()].to_numpy().astype("datetime64[D]"))
        tables = [opened_tables[day] if day in opened_tables else _day_table(day) for day in days]
        missing_days = [day for day, table in zip(days, tables) if table is None]
        if missing_days:
            raise PointClimatologyUnavailableError(
                f"The climatology at the observations of {_OBSERVATIONS_SET_NAME} has no table for "
                f"{len(missing_days)} of {len(days)} observation days, the first is "
                f"{climatology_at_observations_path(missing_days[0])}."
            )
        return _stored_values(tables, variable_key, observations)

    return point_climatology


def stage_climatology_at_observations(observations: xarray.Dataset) -> None:
    for day in numpy.unique(observations[Dimension.TIME.key()].values.astype("datetime64[D]")):
        try:
            _day_table(day)
        except PointClimatologyUnavailableError as error:
            _LOGGER.warning("%s The other climatology tables of these observations are not staged.", error)
            return
