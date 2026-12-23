# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
The Class IV match-ups as files: the observations once, and the errors of each challenger apart.

Row N of an error file belongs to row N of the observation file of the same start date and variable::

    matchups/<region>/observations/<start date>/<variable>.parquet
    matchups/<region>/errors/<challenger>/<start date>/<variable>.parquet

A row group is one part: one lead day and one scoring layer. The file metadata names the version of the
observations and lists the parts, each with a checksum of its observations: two files go together only where
the checksums are equal. Numbers are whole numbers of a fixed step. Each folder has an ``index.json`` with its
start dates.
"""

import hashlib
import json
import shutil
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy
import pandas
import pyarrow
import pyarrow.parquet

from oceanbench.core.classIV_matchups import Class4Matchups
from oceanbench.core.dataset_utils import DEPTH_BIN_DISPLAY_ORDER, Dimension
from oceanbench.core.references.observations import (
    EXPECTED_OBSERVATIONS_BASIS_VERSION,
    OBSERVATIONS_URL,
    OBSERVED_PLACE_KEYS,
    observation_platforms,
)

MATCHUPS_DIRECTORY = "matchups"
METADATA_KEY = b"oceanbench"
_FORMAT = 1
_OBSERVATIONS_SOURCE = {"address": OBSERVATIONS_URL, "version": EXPECTED_OBSERVATIONS_BASIS_VERSION}
_INDEX_FILENAME = "index.json"
_VALUE_STEP = 0.001
_OBSERVATION_STEPS = {
    Dimension.LATITUDE.key(): 0.0001,
    Dimension.LONGITUDE.key(): 0.0001,
    Dimension.DEPTH.key(): 0.01,
    Dimension.TIME.key(): 1,
    "observation": _VALUE_STEP,
}
_ERROR_STEPS = {"error": _VALUE_STEP}
_PLATFORM_COLUMNS = ["platform", "instrument"]
_COMPRESSION_LEVEL = 9


def observations_directory(directory: Path, region_id: str) -> Path:
    return directory / MATCHUPS_DIRECTORY / region_id / "observations"


def errors_directory(directory: Path, region_id: str, challenger_name: str) -> Path:
    return directory / MATCHUPS_DIRECTORY / region_id / "errors" / challenger_name


def _whole_steps(values: numpy.ndarray, step: float) -> pyarrow.Array:
    is_missing = ~numpy.isfinite(values)
    whole_steps = numpy.rint(numpy.where(is_missing, 0, values) / step).astype("int32")
    return pyarrow.array(whole_steps, mask=is_missing)


def _observation_columns(rows: pandas.DataFrame) -> dict[str, pyarrow.Array]:
    values = rows.assign(
        **{
            Dimension.TIME.key(): (rows[Dimension.TIME.key()] - rows["first_day"]).dt.total_seconds(),
            "observation": rows["observation_value"],
        }
    )
    return {key: _whole_steps(values[key].to_numpy("float64"), step) for key, step in _OBSERVATION_STEPS.items()}


def _error_columns(rows: pandas.DataFrame) -> dict[str, pyarrow.Array]:
    errors = (rows["model_value"] - rows["observation_value"]).to_numpy("float64")
    return {"error": _whole_steps(errors, _VALUE_STEP)}


def _checksum(rows: pandas.DataFrame) -> str:
    missing_value = numpy.iinfo("int32").min
    columns = _observation_columns(rows).values()
    content = b"".join(column.fill_null(missing_value).to_numpy().astype("<i4").tobytes() for column in columns)
    return hashlib.sha256(content).hexdigest()[:16]


def _parts(matchups: Class4Matchups, variable: str, first_day: pandas.Timestamp) -> list[pandas.DataFrame]:
    lead_day_rows = [matchups.part(variable, lead_day, first_day) for lead_day in matchups.lead_days(variable)]
    return [
        rows[rows["depth_bin"] == layer]
        for rows in lead_day_rows
        for layer in sorted(rows["depth_bin"].unique(), key=DEPTH_BIN_DISPLAY_ORDER.get)
    ]


def _write_parts(
    path: Path,
    region_id: str,
    variable: str,
    parts: list[pandas.DataFrame],
    tables: list[pyarrow.Table],
    steps: dict[str, float],
) -> None:
    if not parts:
        return
    metadata = {
        "format": _FORMAT,
        "region": region_id,
        "start_date": path.parent.name,
        "variable": variable,
        "source": _OBSERVATIONS_SOURCE,
        "steps": steps,
        "parts": [
            {
                "lead_day": int(rows["lead_day"].iloc[0]) + 1,
                "layer": str(rows["depth_bin"].iloc[0]),
                "rows": len(rows),
                "checksum": _checksum(rows),
            }
            for rows in parts
        ],
    }
    schema = tables[0].schema.with_metadata({METADATA_KEY: json.dumps(metadata, separators=(",", ":"))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with pyarrow.parquet.ParquetWriter(
        path,
        schema,
        compression="zstd",
        compression_level=_COMPRESSION_LEVEL,
        use_dictionary=[name for name in _PLATFORM_COLUMNS if name in schema.names],
        column_encoding={name: "DELTA_BINARY_PACKED" for name in steps},
    ) as writer:
        for table in tables:
            writer.write_table(table.cast(schema), row_group_size=len(table))


def _platform_columns(
    rows: pandas.DataFrame, read_platforms: Callable[[pandas.Timestamp], pandas.DataFrame]
) -> dict[str, pyarrow.Array]:
    variable = rows["variable"].iloc[0]
    day = rows["first_day"].iloc[0].normalize() + pandas.Timedelta(days=int(rows["lead_day"].iloc[0]))
    # The file of the next day can hold observations of this one.
    for days in ([day], [day, day + pandas.Timedelta(days=1)]):
        daily_platforms = [read_platforms(file_day) for file_day in days]
        platforms = pandas.concat(
            [daily[daily["variable"] == variable].drop(columns="variable") for daily in daily_platforms]
        ).drop_duplicates(OBSERVED_PLACE_KEYS)
        described = rows[OBSERVED_PLACE_KEYS].merge(platforms, on=OBSERVED_PLACE_KEYS, how="left")
        if described["platform"].notna().all():
            return {name: pyarrow.array(described[name].astype(str), pyarrow.string()) for name in _PLATFORM_COLUMNS}
    raise ValueError(
        f"{described['platform'].isna().sum()} observations of {variable} on {day.date()} have no platform"
    )


def _write_index(directory: Path, region_id: str, lead_days_count: int, **details: str) -> None:
    paths = sorted(directory.glob("*/*.parquet"))
    document = {
        "format": _FORMAT,
        "region": region_id,
        **details,
        "start_dates": sorted({path.parent.name for path in paths}),
        "lead_days": lead_days_count,
        "variables": sorted({path.stem for path in paths}),
        "source": _OBSERVATIONS_SOURCE,
    }
    (directory / _INDEX_FILENAME).write_text(json.dumps(document, indent=1) + "\n")


def _start_directory(directory: Path, first_day: pandas.Timestamp) -> Path:
    return directory / first_day.date().isoformat()


def write_observations(matchups: Class4Matchups, directory: Path, region_id: str, lead_days_count: int) -> None:
    """Write the observations of every start date of ``matchups`` and their index into ``directory``."""
    for first_day in matchups.first_days():
        read_platforms = lru_cache(maxsize=None)(observation_platforms)
        for variable in matchups.variables():
            parts = _parts(matchups, variable, first_day)
            tables = [
                pyarrow.table({**_observation_columns(rows), **_platform_columns(rows, read_platforms)})
                for rows in parts
            ]
            path = _start_directory(directory, first_day) / f"{variable}.parquet"
            _write_parts(path, region_id, variable, parts, tables, _OBSERVATION_STEPS)
    _write_index(directory, region_id, lead_days_count)


def write_errors(matchups: Class4Matchups, directory: Path, region_id: str, lead_days_count: int, dataset: str) -> None:
    """Write the errors of every start date of ``matchups`` and their index into ``directory``."""
    for first_day in matchups.first_days():
        for variable in matchups.variables():
            parts = _parts(matchups, variable, first_day)
            tables = [pyarrow.table(_error_columns(rows)) for rows in parts]
            path = _start_directory(directory, first_day) / f"{variable}.parquet"
            _write_parts(path, region_id, variable, parts, tables, _ERROR_STEPS)
    _write_index(directory, region_id, lead_days_count, dataset=dataset)


def merge_shards(
    shard_directories: Sequence[Path], directory: Path, region_id: str, lead_days_count: int, **details: str
) -> None:
    """Gather the files of ``write_observations`` or ``write_errors`` of several shards of start dates."""
    filled_directories = [shard_directory for shard_directory in shard_directories if shard_directory.is_dir()]
    for shard_directory in filled_directories:
        shutil.copytree(shard_directory, directory, dirs_exist_ok=True)
    if filled_directories:
        _write_index(directory, region_id, lead_days_count, **details)
