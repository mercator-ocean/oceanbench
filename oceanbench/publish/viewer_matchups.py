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
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy
import pandas
import pyarrow
import pyarrow.parquet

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


def _checksum(observation_columns: dict[str, pyarrow.Array]) -> str:
    missing_value = numpy.iinfo("int32").min
    content = b"".join(
        column.fill_null(missing_value).to_numpy().astype("<i4").tobytes() for column in observation_columns.values()
    )
    return hashlib.sha256(content).hexdigest()[:16]


def _parts(matchups: pandas.DataFrame) -> list[pandas.DataFrame]:
    return [
        rows[rows["depth_bin"] == layer]
        for _, rows in matchups.groupby("lead_day")
        for layer in sorted(rows["depth_bin"].unique(), key=DEPTH_BIN_DISPLAY_ORDER.get)
    ]


def _write_parts(path: Path, region_id: str, parts: list[dict], tables: list[pyarrow.Table], steps: dict) -> None:
    metadata = {
        "format": _FORMAT,
        "region": region_id,
        "start_date": path.parent.name,
        "variable": path.stem,
        "source": _OBSERVATIONS_SOURCE,
        "steps": steps,
        "parts": parts,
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


def _folders(challenger_name: str) -> dict[str, dict[str, str]]:
    return {"observations": {}, f"errors/{challenger_name}": {"dataset": challenger_name}}


def write_matchups(
    matchups_directory: Path, directory: Path, region_id: str, lead_days_count: int, challenger_name: str
) -> None:
    """
    Write the observations, the errors of the challenger and their indexes into ``directory``.

    ``matchups_directory`` holds the match-ups of the scores, one ``<start date>/<variable>.arrow`` table each.
    """
    region_directory = directory / MATCHUPS_DIRECTORY / region_id
    start_directories = sorted(matchups_directory.iterdir())
    for start_directory in start_directories:
        read_platforms = lru_cache(maxsize=None)(observation_platforms)
        for matchups_path in sorted(start_directory.iterdir()):
            rows_of_parts = _parts(pandas.read_feather(matchups_path))
            observations = [_observation_columns(rows) for rows in rows_of_parts]
            parts = [
                {
                    "lead_day": int(rows["lead_day"].iloc[0]) + 1,
                    "layer": str(rows["depth_bin"].iloc[0]),
                    "rows": len(rows),
                    "checksum": _checksum(columns),
                }
                for rows, columns in zip(rows_of_parts, observations)
            ]
            tables = {
                "observations": [
                    pyarrow.table({**columns, **_platform_columns(rows, read_platforms)})
                    for rows, columns in zip(rows_of_parts, observations)
                ],
                f"errors/{challenger_name}": [pyarrow.table(_error_columns(rows)) for rows in rows_of_parts],
            }
            for folder, steps in (("observations", _OBSERVATION_STEPS), (f"errors/{challenger_name}", _ERROR_STEPS)):
                path = region_directory / folder / start_directory.name / f"{matchups_path.stem}.parquet"
                _write_parts(path, region_id, parts, tables[folder], steps)
    if start_directories:
        for folder, details in _folders(challenger_name).items():
            _write_index(region_directory / folder, region_id, lead_days_count, **details)


def merge_shards(
    shard_directories: list[Path], directory: Path, region_id: str, lead_days_count: int, challenger_name: str
) -> None:
    """Gather the files ``write_matchups`` gave for several shards of start dates."""
    for folder, details in _folders(challenger_name).items():
        matchups_folder = Path(MATCHUPS_DIRECTORY) / region_id / folder
        filled_directories = [
            shard / matchups_folder for shard in shard_directories if (shard / matchups_folder).is_dir()
        ]
        for filled_directory in filled_directories:
            shutil.copytree(filled_directory, directory / matchups_folder, dirs_exist_ok=True)
        if filled_directories:
            _write_index(directory / matchups_folder, region_id, lead_days_count, **details)
