# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Errors of a model written in the order of the observations of another folder of match-ups.

Two evaluation runs read the same observations, but not always in the same order.
"""

import json
from concurrent.futures import Executor
from itertools import repeat
from pathlib import Path

import numpy
import pandas
import pyarrow
import pyarrow.compute
import pyarrow.parquet

from helpers.matchup_files import Part, open_matchups, read_errors
from helpers.matchup_update import _checksum, _read_day, _write_parts

PLACE = ["latitude", "longitude", "depth", "time"]
MISSING = -(2**31)


def align_errors(source: Path, model: str, target: Path, executor: Executor) -> None:
    """Write the errors of a model of the folder `source` in the folder `target`."""
    index = json.loads((source / "errors" / model / "index.json").read_text())
    target_index = json.loads((target / "observations" / "index.json").read_text())
    different = [name for name in ("region", "start_dates", "variables") if index[name] != target_index[name]]
    if different:
        raise ValueError(f"{model}: the {' and '.join(different)} are not those of the other models.")
    starts = index["start_dates"]
    list(executor.map(_align_start, repeat(source), repeat(model), repeat(target), starts))
    index_file = target / "errors" / model / "index.json"
    index_file.write_text(json.dumps(index | {"source": target_index["source"]}, indent=1) + "\n")


def use_averages(source: Path, target: Path, store: str, executor: Executor) -> int:
    """Give the observations of `target` the value of the evaluation where it averaged drifters of one place and time.

    The errors of all models in `target` follow. Each average is checked against the store of the observations.
    """
    starts = json.loads((target / "observations" / "index.json").read_text())["start_dates"]
    return sum(executor.map(_use_averages_of_start, repeat(source), repeat(target), repeat(store), starts))


def _use_averages_of_start(source: Path, target: Path, store: str, start: str) -> int:
    changed = 0
    for path in sorted((target / "observations" / start).glob("*.parquet")):
        target_file, target_parts, steps = open_matchups(path)
        source_file, source_parts, _ = open_matchups(source / "observations" / start / path.name)
        changes = {}
        for part, (row_group, checksum) in target_parts.items():
            if source_parts[part][1] != checksum:
                rows = _observations(source_file, source_parts[part][0]), _observations(target_file, row_group)
                change = _change_to_averages(*rows, store, start, part, path.stem, steps)
                if change.any():
                    changes[part] = change
        if changes:
            changed += sum(int((change != 0).sum()) for change in changes.values())
            _write_changes(target, start, path.name, changes)
    return changed


def _change_to_averages(
    source: pandas.DataFrame, target: pandas.DataFrame, store: str, start: str, part: Part, variable: str, steps: dict
) -> numpy.ndarray:
    if not _is_same_order(source, target):
        source, target = (rows.sort_values([*PLACE, "observation"], kind="stable") for rows in (source, target))
    if not numpy.array_equal(source[PLACE[:2]], target[PLACE[:2]]):
        raise ValueError(f"{start} {variable} {part}: the observations are not at the same places.")
    difference = source["observation"].to_numpy() - target["observation"].to_numpy()
    is_far = numpy.abs(difference) > 1
    change = numpy.zeros(len(target), dtype="int64")
    if is_far.any():
        day, _ = _read_day(store, start, part[0], [variable], steps)
        groups = day.dropna(subset=[variable]).groupby(PLACE)[variable].agg(["mean", "size"])
        found = groups.reindex(pandas.MultiIndex.from_frame(source.loc[is_far, PLACE]))
        is_average = (found["size"] > 1) & ((found["mean"] - source["observation"][is_far].to_numpy()).abs() <= 1)
        if not is_average.all():
            raise ValueError(f"{start} {variable} {part}: {(~is_average).sum()} observations have another value.")
        change[target.index[is_far]] = difference[is_far]
    return change


def _write_changes(target: Path, start: str, name: str, changes: dict[Part, numpy.ndarray]) -> None:
    def changed_tables(path: Path, column: str, sign: int) -> tuple:
        file, parts, steps = open_matchups(path)
        tables = {part: file.read_row_group(row_group) for part, (row_group, _) in parts.items()}
        for part in changes.keys() & tables.keys():  # a model of 7 days has no later parts
            change = changes[part]
            values = pyarrow.compute.add(tables[part][column], pyarrow.array(sign * change, pyarrow.int32()))
            tables[part] = tables[part].set_column(tables[part].schema.get_field_index(column), column, values)
        return file, tables, {part: checksum for part, (_, checksum) in parts.items()}, steps

    path = target / "observations" / start / name
    file, tables, checksums, steps = changed_tables(path, "observation", 1)
    checksums |= {part: _checksum(tables[part], steps) for part in changes}
    _write_parts(path, file, tables, checksums)
    for path in sorted(target.glob(f"errors/*/{start}/{name}")):
        file, tables, _, _ = changed_tables(path, "error", -1)
        _write_parts(path, file, tables, {part: checksums[part] for part in tables})


def _align_start(source: Path, model: str, target: Path, start: str) -> None:
    for path in sorted((source / "errors" / model / start).glob("*.parquet")):
        errors_file, error_parts, _ = open_matchups(path)
        source_file, source_parts, _ = open_matchups(source / "observations" / start / path.name)
        target_file, target_parts, _ = open_matchups(target / "observations" / start / path.name)
        tables = {}
        for part, error_part in error_parts.items():
            source_group, source_checksum = source_parts[part]
            target_group, target_checksum = target_parts[part]
            errors = read_errors(errors_file, error_part, source_checksum, 1)
            if source_checksum != target_checksum:
                observations = _observations(source_file, source_group), _observations(target_file, target_group)
                errors = _in_target_order(errors, *observations, f"{model} {start} {path.stem} {part}")
            tables[part] = pyarrow.table({"error": pyarrow.array(errors, pyarrow.int32(), from_pandas=True)})
        checksums = {part: target_parts[part][1] for part in error_parts}
        _write_errors(target / "errors" / model / start / path.name, errors_file, tables, checksums)


def _observations(file: pyarrow.parquet.ParquetFile, row_group: int) -> pandas.DataFrame:
    table = file.read_row_group(row_group, columns=[*PLACE, "observation"])
    return pandas.DataFrame({name: table[name].fill_null(MISSING).to_numpy() for name in table.column_names})


def _in_target_order(
    errors: numpy.ndarray, source: pandas.DataFrame, target: pandas.DataFrame, name: str
) -> numpy.ndarray:
    """The errors in the order of the target. Where an observation was rounded the other way, the error follows it."""
    if not _is_same_order(source, target):
        source, target = (rows.sort_values([*PLACE, "observation"], kind="stable") for rows in (source, target))
        if not numpy.array_equal(source[PLACE], target[PLACE]):
            raise ValueError(f"{name}: the observations are not those of the other models.")
    difference = source["observation"].to_numpy() - target["observation"].to_numpy()
    if numpy.abs(difference).max(initial=0) > 1:
        raise ValueError(f"{name}: an observation has another value than for the other models.")
    aligned = numpy.empty(len(target))
    aligned[target.index] = errors[source.index] + difference
    return aligned


def _is_same_order(source: pandas.DataFrame, target: pandas.DataFrame) -> bool:
    """Averaged currents may have no depth and time in one of the two files: these are not compared."""
    if not numpy.array_equal(source[PLACE[:2]], target[PLACE[:2]]):
        return False
    left, right = source[PLACE[2:]].to_numpy(), target[PLACE[2:]].to_numpy()
    return bool(((left == right) | (left == MISSING) | (right == MISSING)).all())


def _write_errors(
    path: Path, like: pyarrow.parquet.ParquetFile, tables: dict[Part, pyarrow.Table], checksums: dict[Part, str]
) -> None:
    description = json.loads(like.schema_arrow.metadata[b"oceanbench"])
    for part in description["parts"]:
        part["checksum"] = checksums[(part["lead_day"], part["layer"])]
    schema = like.schema_arrow.with_metadata({"oceanbench": json.dumps(description, separators=(",", ":"))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with pyarrow.parquet.ParquetWriter(
        path,
        schema,
        compression="zstd",
        compression_level=9,
        use_dictionary=False,
        column_encoding={"error": "DELTA_BINARY_PACKED"},
    ) as writer:
        for table in tables.values():
            writer.write_table(table.cast(schema), row_group_size=max(1, len(table)))
