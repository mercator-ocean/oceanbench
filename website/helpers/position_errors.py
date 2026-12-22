# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Yearly forecast errors at each observed position, read by the ocean viewer where a drawn area cuts a map cell.

The same observations are kept as in the yearly sums, so both can be added.
"""

import gzip
from concurrent.futures import Executor
from pathlib import Path

import numpy

from helpers.matchup_files import Part, open_matchups, read_errors, read_indexes
from helpers.ocean_areas import CELL_COLUMNS, CELL_COUNT, CELL_DEGREES, cell_numbers
from helpers.yearly_errors import packed

POSITION_STEP = 0.0001
ERROR_STEP = 0.001
LARGEST_NUMBER = 65535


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
    """Write the positions, the error of each model there, and the length of each block."""
    by_start = [_errors_of_start(matchups, models, start, variable, part) for start in starts]
    measured = [(number, errors) for number, errors in enumerate(by_start) if errors]
    columns = {
        "start": numpy.concatenate([numpy.full(len(errors["cell"]), number) for number, errors in measured]),
        **{name: numpy.concatenate([errors[name] for _, errors in measured]) for name in measured[0][1]},
    }
    cells, tables = _by_position(columns)
    edges = numpy.searchsorted(cells, numpy.arange(CELL_COUNT + 1))
    lead_day, layer = part
    directory = output / variable / layer / str(lead_day)
    directory.mkdir(parents=True, exist_ok=True)
    blocks = {
        name: [_block(table[:, start:end]) for start, end in zip(edges[:-1], edges[1:])]
        for name, table in tables.items()
    }
    for name, table_blocks in blocks.items():
        (directory / f"{name}.bin").write_bytes(b"".join(table_blocks))
    lengths = numpy.array([[len(block) for block in table_blocks] for table_blocks in blocks.values()])
    (directory / "lengths.bin").write_bytes(packed(lengths.T))


def _errors_of_start(
    matchups: str, models: list[str], start: str, variable: str, part: Part
) -> dict[str, numpy.ndarray] | None:
    file, parts, steps = open_matchups(Path(matchups) / "observations" / start / f"{variable}.parquet")
    if part not in parts:
        return None
    row_group, checksum = parts[part]
    error_files = {
        model: open_matchups(Path(matchups) / "errors" / model / start / f"{variable}.parquet") for model in models
    }
    errors = {
        model: read_errors(error_file, error_parts[part], checksum, error_steps["error"])
        for model, (error_file, error_parts, error_steps) in error_files.items()
        if part in error_parts
    }
    in_all_models = numpy.all([numpy.isfinite(error) for error in errors.values()], axis=0)
    positions = file.read_row_group(row_group, columns=["latitude", "longitude"])
    latitude, longitude = (
        positions[name].to_numpy()[in_all_models] * steps[name] for name in ("latitude", "longitude")
    )
    cells = cell_numbers(latitude, longitude)
    rows, columns = numpy.divmod(cells, CELL_COLUMNS)
    return {
        "cell": cells,
        "latitude": _steps(latitude + 90 - rows * CELL_DEGREES, POSITION_STEP),
        "longitude": _steps((longitude + 180) % 360 - columns * CELL_DEGREES, POSITION_STEP),
        **{f"error.{model}": error[in_all_models] for model, error in errors.items()},
    }


def _by_position(columns: dict[str, numpy.ndarray]) -> tuple[numpy.ndarray, dict[str, numpy.ndarray]]:
    """Join the depths and hours of one position and start date. Returns the cell of each position and the tables."""
    keys = numpy.stack([columns[name] for name in ("cell", "start", "latitude", "longitude")])
    order = numpy.lexsort(keys[::-1])
    keys = keys[:, order]
    first = numpy.flatnonzero(numpy.any(numpy.diff(keys, axis=1, prepend=-1), axis=0))
    count = numpy.diff(first, append=len(order))
    errors = {name: column[order] for name, column in columns.items() if name.startswith("error.")}
    return keys[0, first], {
        "positions": numpy.stack([*keys[1:, first], count]),
        **{
            name: _steps(numpy.sqrt(numpy.add.reduceat(error**2, first) / count), ERROR_STEP)[numpy.newaxis]
            for name, error in errors.items()
        },
    }


def _steps(values: numpy.ndarray, step: float) -> numpy.ndarray:
    return numpy.rint(values / step).astype(int)


def _block(columns: numpy.ndarray) -> bytes:
    """Compressed 16-bit numbers, column after column, with all low bytes of a column before its high bytes."""
    if columns.shape[1] == 0:
        return b""
    if columns.min() < 0 or columns.max() > LARGEST_NUMBER:
        raise ValueError("A number does not fit in 16 bits.")
    byte_table = numpy.ascontiguousarray(columns, "<u2").view("u1").reshape(*columns.shape, 2)
    return gzip.compress(byte_table.transpose(0, 2, 1).tobytes(), compresslevel=9, mtime=0)
