# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Yearly sums of forecast errors per map cell, and largest errors, read by the ocean viewer.

An observation is counted only when every model with that lead day has a value there. The page can then
show any choice of models without changing a number.
"""

import gzip
import json
from concurrent.futures import Executor
from pathlib import Path

import numpy
import pandas
import pyarrow.parquet

from helpers.challenger_metadata import challenger_label
from helpers.ocean_areas import AREAS, CELL_COUNT, CELL_DEGREES, cell_numbers, cells_in

LARGEST_COUNT = 10
NO_AREA = "elsewhere"
KEPT_MANTISSA_BITS = 7
FLOAT32_MANTISSA_BITS = 23

Part = tuple[int, str]


def rounded(values: numpy.ndarray) -> numpy.ndarray:
    """Keep 7 bits of each number, an error below 0.4 %, so that the file is small."""
    unit = 1 << (FLOAT32_MANTISSA_BITS - KEPT_MANTISSA_BITS)
    bits = values.astype("<f4").view("<u4")
    return ((bits + unit // 2) & ~numpy.uint32(unit - 1)).view("<f4")


def packed(values: numpy.ndarray) -> bytes:
    """Compressed 32-bit floats, with all first bytes together, then all second bytes, and so on."""
    byte_table = numpy.ascontiguousarray(values, "<f4").view("u1").reshape(-1, 4)
    return gzip.compress(byte_table.T.tobytes(), compresslevel=9, mtime=0)


def sums_of_start(matchups: str, models: list[str], start: str, variable: str) -> dict[Part, dict]:
    """Sums per cell and largest errors of one start date and variable, for each lead day and layer."""
    observations_file, observation_parts, steps = _open(Path(matchups) / "observations" / start / f"{variable}.parquet")
    areas = _area_of_cells()
    error_files = {model: _open(Path(matchups) / "errors" / model / start / f"{variable}.parquet") for model in models}
    sums = {}
    for part, (row_group, checksum) in observation_parts.items():
        errors = {
            model: _errors(file, parts[part], checksum, error_steps["error"])
            for model, (file, parts, error_steps) in error_files.items()
            if part in parts
        }
        observations = _observations(observations_file, row_group, steps)
        cells = cell_numbers(observations["latitude"].to_numpy(), observations["longitude"].to_numpy())
        in_all_models = numpy.all([numpy.isfinite(error) for error in errors.values()], axis=0)
        in_areas = observations.assign(area=areas[cells], start=start)
        largest = {
            model: _largest_errors(in_areas.assign(error=error)[in_all_models]) for model, error in errors.items()
        }
        sums[part] = _part_sums(cells, errors, in_all_models) | {"largest": largest}
    return sums


def build_yearly_errors(matchups: str, output: Path, executor: Executor) -> None:
    """Write the catalog and the sums of all models found in a match-ups folder."""
    index = json.loads((Path(matchups) / "observations" / "index.json").read_text())
    models = {
        path.parent.name: json.loads(path.read_text()) for path in sorted(Path(matchups).glob("errors/*/index.json"))
    }
    starts = index["start_dates"]
    layers = {}
    for variable in index["variables"]:
        by_start = list(
            executor.map(
                sums_of_start,
                [matchups] * len(starts),
                [list(models)] * len(starts),
                starts,
                [variable] * len(starts),
            )
        )
        layers[variable] = _write_variable(output / variable, by_start)
    catalog = {
        "format": 1,
        "region": index["region"],
        "cell_degrees": CELL_DEGREES,
        "areas": AREAS,
        "start_dates": starts,
        "models": [
            {"name": model, "label": challenger_label(model), "last_lead_day": details["lead_days"]}
            for model, details in models.items()
        ],
        "layers": layers,
        "source": index["source"],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "catalog.json").write_text(json.dumps(catalog, separators=(",", ":")) + "\n")


def _open(path: Path) -> tuple[pyarrow.parquet.ParquetFile, dict[Part, tuple[int, str]], dict[str, float]]:
    file = pyarrow.parquet.ParquetFile(path)
    description = json.loads(file.schema_arrow.metadata[b"oceanbench"])
    parts = {
        (part["lead_day"], part["layer"]): (row_group, part["checksum"])
        for row_group, part in enumerate(description["parts"])
    }
    return file, parts, description["steps"]


def _area_of_cells() -> numpy.ndarray:
    inside = [cells_in(area["boxes"]) > 0 for area in AREAS.values()]
    return numpy.select(inside, list(AREAS), default=NO_AREA).astype(object)


def _observations(file: pyarrow.parquet.ParquetFile, row_group: int, steps: dict[str, float]) -> pandas.DataFrame:
    observations = file.read_row_group(row_group).to_pandas(strings_to_categorical=True)
    return observations.assign(**{name: observations[name] * step for name, step in steps.items()})


def _errors(
    file: pyarrow.parquet.ParquetFile, part: tuple[int, str], observations_checksum: str, step: float
) -> numpy.ndarray:
    row_group, checksum = part
    if checksum != observations_checksum:
        raise ValueError("The errors were not computed with these observations.")
    return file.read_row_group(row_group)["error"].to_numpy().astype(float) * step


def _largest_errors(observations: pandas.DataFrame) -> pandas.DataFrame:
    """The largest errors of each area. A platform is there once for each start date, a broken float fills no list."""
    return (
        observations.sort_values("error", key=numpy.abs, ascending=False, kind="stable")
        .drop_duplicates(["area", "platform", "start"])
        .groupby("area")
        .head(LARGEST_COUNT)
    )


def _part_sums(cells: numpy.ndarray, errors: dict[str, numpy.ndarray], in_all_models: numpy.ndarray) -> dict:
    common_cells = cells[in_all_models]
    return {
        "count": _cell_sums(common_cells),
        "error": {model: _cell_sums(common_cells, error[in_all_models]) for model, error in errors.items()},
        "squared": {model: _cell_sums(common_cells, error[in_all_models] ** 2) for model, error in errors.items()},
        "own_count": {model: int(numpy.isfinite(error).sum()) for model, error in errors.items()},
        "own_squared": {model: float(numpy.nansum(error**2)) for model, error in errors.items()},
    }


def _cell_sums(cells: numpy.ndarray, values: numpy.ndarray | None = None) -> numpy.ndarray:
    return numpy.bincount(cells, weights=values, minlength=CELL_COUNT).astype(float)


def _write_variable(directory: Path, by_start: list[dict[Part, dict]]) -> dict[str, dict]:
    parts = sorted({part for sums in by_start for part in sums})
    layers = list(dict.fromkeys(layer for _, layer in parts))
    return {
        layer: _write_layer(
            directory / layer,
            {
                lead_day: _write_lead_day(directory / layer / str(lead_day), by_start, (lead_day, layer))
                for lead_day in sorted(lead_day for lead_day, part_layer in parts if part_layer == layer)
            },
        )
        for layer in layers
    }


def _write_lead_day(directory: Path, by_start: list[dict[Part, dict]], part: Part) -> dict:
    """Write one number per cell and start date, and the largest errors. Returns the sums over the year."""
    sums = [start_sums.get(part) for start_sums in by_start]
    models = list(next(start_sums for start_sums in sums if start_sums)["error"])
    zeros = numpy.zeros(CELL_COUNT)
    tables = {"count": numpy.stack([start_sums["count"] if start_sums else zeros for start_sums in sums], axis=1)}
    for kind in ("error", "squared"):
        for model in models:
            tables[f"{kind}.{model}"] = numpy.stack(
                [start_sums[kind][model] if start_sums else zeros for start_sums in sums], axis=1
            )
    _write_tables(directory, tables)
    largest = {
        model: _largest_errors(pandas.concat([start_sums["largest"][model] for start_sums in sums if start_sums]))
        for model in models
    }
    _write_largest_errors(directory / "largest.json.gz", largest)
    return {
        "tables": {name: table.sum(axis=1) for name, table in tables.items()},
        "published": {
            model: _published(
                sum(start_sums["own_count"][model] for start_sums in sums if start_sums),
                sum(start_sums["own_squared"][model] for start_sums in sums if start_sums),
            )
            for model in models
        },
    }


def _write_largest_errors(path: Path, largest: dict[str, pandas.DataFrame]) -> None:
    records = {model: errors.round(4).astype(object).to_dict("records") for model, errors in largest.items()}
    path.write_bytes(gzip.compress(json.dumps(records, separators=(",", ":")).encode(), mtime=0))


def _published(count: int, squared: float) -> dict:
    return {"count": count, "error": round((squared / count) ** 0.5, 6) if count else None}


def _write_layer(directory: Path, by_lead_day: dict[int, dict]) -> dict:
    """Write one number per cell and lead day. Returns the whole-ocean score of each model on its own observations."""
    names = list(by_lead_day[min(by_lead_day)]["tables"])
    zeros = numpy.zeros(CELL_COUNT)
    _write_tables(
        directory / "year",
        {
            name: numpy.stack([sums["tables"].get(name, zeros) for sums in by_lead_day.values()], axis=1)
            for name in names
        },
    )
    return {
        "lead_days": list(by_lead_day),
        "published": {
            model: [sums["published"][model] for sums in by_lead_day.values() if model in sums["published"]]
            for model in by_lead_day[min(by_lead_day)]["published"]
        },
    }


def _write_tables(directory: Path, tables: dict[str, numpy.ndarray]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        (directory / f"{name}.bin").write_bytes(packed(table if name == "count" else rounded(table)))
