# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Yearly forecast errors at each observed position, and the instruments that measured in each map cell.

The ocean viewer reads the positions where a drawn area cuts a map cell. Each instrument has a number from 1 in its
variable, layer and lead day, 0 when it is not known. The instrument of the sea level is the satellite mission.
"""

import gzip
from concurrent.futures import Executor
from pathlib import Path

import numpy
import pyarrow.parquet

from helpers.matchup_files import Part, open_matchups, read_errors, read_indexes
from helpers.ocean_areas import CELL_COLUMNS, CELL_COUNT, CELL_DEGREES, cell_numbers
from helpers.yearly_errors import packed

POSITION_STEP = 0.0001
ERROR_STEP = 0.001
LARGEST_NUMBER = 65535
SATELLITE_VARIABLE = "sea_surface_height_above_geoid"

OpenMatchups = tuple[pyarrow.parquet.ParquetFile, dict[Part, tuple[int, str]], dict[str, float]]


def build_position_errors(matchups: str, output: Path, executor: Executor) -> None:
    """Write one folder per variable, layer and lead day, with one compressed block per map cell in each file."""
    index, models = read_indexes(matchups)
    starts = index["start_dates"]
    parts = [
        (variable, part)
        for variable in index["variables"]
        for part in open_matchups(Path(matchups) / "observations" / starts[0] / f"{variable}.parquet")[1]
    ]
    for _ in executor.map(
        write_part,
        [matchups] * len(parts),
        [output] * len(parts),
        [list(models)] * len(parts),
        [starts] * len(parts),
        *zip(*parts),
    ):
        pass


def write_part(matchups: str, output: Path, models: list[str], starts: list[str], variable: str, part: Part) -> None:
    """Write the positions, the error of each model there, the length of each block, and the instruments."""
    folder = Path(matchups)
    files = [open_matchups(folder / "observations" / start / f"{variable}.parquet") for start in starts]
    numbers = _instrument_numbers(files, variable, part)
    by_start = [
        _tables_of_start(_errors_of_start(folder, models, start, variable, part, numbers) | {"start": number})
        for number, (start, (_, parts, _)) in enumerate(zip(starts, files))
        if part in parts
    ]
    cells = numpy.concatenate([tables["cells"] for tables in by_start])
    order = numpy.argsort(cells, kind="stable")
    edges = numpy.searchsorted(cells[order], numpy.arange(CELL_COUNT + 1))
    instruments = numpy.concatenate([tables["instruments"] for tables in by_start], axis=1)
    lead_day, layer = part
    directory = output / variable / layer / str(lead_day)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "instruments.bin").write_bytes(_block(instruments[:, numpy.argsort(instruments[0], kind="stable")]))
    lengths = []
    for name in ["positions", *(f"error.{model}" for model in models if f"error.{model}" in by_start[0])]:
        table = numpy.concatenate([tables[name] for tables in by_start], axis=1)[:, order]
        blocks = [_block(table[:, start:end]) for start, end in zip(edges[:-1], edges[1:])]
        (directory / f"{name}.bin").write_bytes(b"".join(blocks))
        lengths.append([len(block) for block in blocks])
    (directory / "lengths.bin").write_bytes(packed(numpy.array(lengths).T))


def _instrument_column(variable: str) -> str:
    return "instrument" if variable == SATELLITE_VARIABLE else "platform"


def _instrument_numbers(files: list[OpenMatchups], variable: str, part: Part) -> dict[str, int]:
    column = _instrument_column(variable)
    names = {
        name
        for file, parts, _ in files
        if part in parts
        for name in file.read_row_group(parts[part][0], columns=[column])[column].unique().to_pylist()
    }
    return {name: number for number, name in enumerate(sorted(names - {None}), start=1)}


def _errors_of_start(
    matchups: Path, models: list[str], start: str, variable: str, part: Part, numbers: dict[str, int]
) -> dict[str, numpy.ndarray]:
    file, parts, steps = open_matchups(matchups / "observations" / start / f"{variable}.parquet")
    row_group, checksum = parts[part]
    error_files = {
        model: open_matchups(matchups / "errors" / model / start / f"{variable}.parquet") for model in models
    }
    errors = {
        f"error.{model}": read_errors(error_file, error_parts[part], checksum, error_steps["error"])
        for model, (error_file, error_parts, error_steps) in error_files.items()
        if part in error_parts
    }
    column = _instrument_column(variable)
    rows = file.read_row_group(row_group, columns=["latitude", "longitude", column])
    latitude, longitude = (rows[name].to_numpy() * steps[name] for name in ("latitude", "longitude"))
    cells = cell_numbers(latitude, longitude)
    cell_rows, cell_columns = numpy.divmod(cells, CELL_COLUMNS)
    return {
        "cell": cells,
        "latitude": _steps(latitude + 90 - cell_rows * CELL_DEGREES, POSITION_STEP),
        "longitude": _steps((longitude + 180) % 360 - cell_columns * CELL_DEGREES, POSITION_STEP),
        "instrument": rows[column].to_pandas().map(numbers).fillna(0).to_numpy(int),
    } | errors


def _tables_of_start(columns: dict[str, numpy.ndarray]) -> dict[str, numpy.ndarray]:
    """The instruments of each cell, and one row per position with its cell, its number of observations and its errors.

    A position has the observations of all its depths and hours for which every model has a value.
    """
    errors = {name: column for name, column in columns.items() if name.startswith("error.")}
    in_all_models = numpy.all([numpy.isfinite(error) for error in errors.values()], axis=0)
    keys = numpy.stack([columns[name][in_all_models] for name in ("cell", "latitude", "longitude", "instrument")])
    order = numpy.lexsort(keys[::-1])
    keys = keys[:, order]
    first = numpy.flatnonzero(numpy.any(numpy.diff(keys, axis=1, prepend=-1), axis=0))
    count = numpy.diff(first, append=len(order))
    cell, latitude, longitude, instrument = keys[:, first]
    start = numpy.full(len(first), columns["start"])
    return {
        "cells": cell,
        "instruments": _instruments(columns),
        "positions": _sixteen_bits(numpy.stack([start, latitude, longitude, count, instrument])),
        **{
            name: _sixteen_bits(_steps(_root_mean_square(error[in_all_models][order], first, count), ERROR_STEP)[None])
            for name, error in errors.items()
        },
    }


def _instruments(columns: dict[str, numpy.ndarray]) -> numpy.ndarray:
    """The cell, start date and number of each known instrument, once for each cell."""
    is_known = columns["instrument"] > 0
    cell, instrument = numpy.unique(numpy.stack([columns["cell"], columns["instrument"]])[:, is_known], axis=1)
    return _sixteen_bits(numpy.stack([cell, numpy.full(len(cell), columns["start"]), instrument]))


def _root_mean_square(errors: numpy.ndarray, first: numpy.ndarray, count: numpy.ndarray) -> numpy.ndarray:
    """The mean over the rows of each position, which begin at `first`."""
    return numpy.sqrt(numpy.add.reduceat(errors**2, first) / count) if len(first) else errors


def _steps(values: numpy.ndarray, step: float) -> numpy.ndarray:
    return numpy.rint(values / step).astype(int)


def _sixteen_bits(columns: numpy.ndarray) -> numpy.ndarray:
    if columns.size and (columns.min() < 0 or columns.max() > LARGEST_NUMBER):
        raise ValueError("A number does not fit in 16 bits.")
    return columns.astype("<u2")


def _block(columns: numpy.ndarray) -> bytes:
    """Compressed 16-bit numbers, column after column, with all low bytes of a column before its high bytes."""
    if columns.shape[1] == 0:
        return b""
    byte_table = numpy.ascontiguousarray(columns).view("u1").reshape(*columns.shape, 2)
    return gzip.compress(byte_table.transpose(0, 2, 1).tobytes(), compresslevel=9, mtime=0)
