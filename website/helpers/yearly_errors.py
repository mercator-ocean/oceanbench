# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Yearly sums of forecast errors per map cell, read by the ocean viewer.

Each model has the sums over all observations where it has a value, as in its published scores. Almost
always these are the same observations for all models: `count` holds their number, and a model with fewer
has a table `count.<model>` of its own.
"""

import gzip
import json
from concurrent.futures import Executor
from pathlib import Path

import numpy
import pyarrow.parquet

from helpers.challenger_metadata import CHALLENGERS, challenger_label
from helpers.matchup_files import Part, open_matchups, read_errors, read_indexes
from helpers.ocean_areas import AREAS, CELL_COUNT, CELL_DEGREES, cell_numbers

Sums = dict[str, numpy.ndarray]

KEPT_MANTISSA_BITS = 7
FLOAT32_MANTISSA_BITS = 23


def rounded(values: numpy.ndarray) -> numpy.ndarray:
    """Keep 7 bits of each number, an error below 0.4 %, so that the file is small."""
    unit = 1 << (FLOAT32_MANTISSA_BITS - KEPT_MANTISSA_BITS)
    bits = values.astype("<f4").view("<u4")
    return ((bits + unit // 2) & ~numpy.uint32(unit - 1)).view("<f4")


def packed(values: numpy.ndarray) -> bytes:
    """Compressed 32-bit floats, with all first bytes together, then all second bytes, and so on."""
    byte_table = numpy.ascontiguousarray(values, "<f4").view("u1").reshape(-1, 4)
    return gzip.compress(byte_table.T.tobytes(), compresslevel=9, mtime=0)


def sums_of_start(matchups: str, models: list[str], start: str, variable: str) -> dict[Part, Sums]:
    """Sums per cell of one start date and variable, for each lead day and layer."""
    observations_file, observation_parts, steps = open_matchups(
        Path(matchups) / "observations" / start / f"{variable}.parquet"
    )
    error_files = {
        model: open_matchups(Path(matchups) / "errors" / model / start / f"{variable}.parquet") for model in models
    }
    sums = {}
    for part, (row_group, checksum) in observation_parts.items():
        errors = {
            model: read_errors(file, parts[part], checksum, error_steps["error"])
            for model, (file, parts, error_steps) in error_files.items()
            if part in parts
        }
        sums[part] = _part_sums(_observed_cells(observations_file, row_group, steps), errors)
    return sums


def build_yearly_errors(matchups: str, output: Path, executor: Executor) -> None:
    """Write the catalog and the sums of all models found in a match-ups folder."""
    index, models = read_indexes(matchups)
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
        "format": 2,
        "region": index["region"],
        "cell_degrees": CELL_DEGREES,
        "areas": AREAS,
        "start_dates": starts,
        "models": [
            {
                "name": model,
                "label": challenger_label(model),
                "last_lead_day": details["lead_days"],
                "last_level": CHALLENGERS.get(model, {}).get("last_level"),
            }
            for model, details in models.items()
        ],
        "layers": layers,
        "source": index["source"],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "catalog.json").write_text(json.dumps(catalog, separators=(",", ":")) + "\n")


def _observed_cells(file: pyarrow.parquet.ParquetFile, row_group: int, steps: dict[str, float]) -> numpy.ndarray:
    positions = file.read_row_group(row_group, columns=["latitude", "longitude"])
    return cell_numbers(*(positions[name].to_numpy() * steps[name] for name in ("latitude", "longitude")))


def _part_sums(cells: numpy.ndarray, errors: dict[str, numpy.ndarray]) -> Sums:
    has_value = {model: numpy.isfinite(error) for model, error in errors.items()}
    return {
        "count": _cell_sums(cells[numpy.any(list(has_value.values()), axis=0)]),
        **{f"count.{model}": _cell_sums(cells[kept]) for model, kept in has_value.items()},
        **{f"error.{model}": _cell_sums(cells[kept], errors[model][kept]) for model, kept in has_value.items()},
        **{f"squared.{model}": _cell_sums(cells[kept], errors[model][kept] ** 2) for model, kept in has_value.items()},
    }


def _cell_sums(cells: numpy.ndarray, values: numpy.ndarray | None = None) -> numpy.ndarray:
    return numpy.bincount(cells, weights=values, minlength=CELL_COUNT).astype(float)


def _write_variable(directory: Path, by_start: list[dict[Part, Sums]]) -> dict[str, dict]:
    parts = sorted({part for sums in by_start for part in sums})
    layers = {layer: [lead_day for lead_day, other in parts if other == layer] for _, layer in parts}
    return {
        layer: _described_layer(
            {
                lead_day: _write_lead_day(directory / layer / str(lead_day), by_start, (lead_day, layer))
                for lead_day in days
            }
        )
        for layer, days in layers.items()
    }


def _write_lead_day(directory: Path, by_start: list[dict[Part, Sums]], part: Part) -> dict[str, dict]:
    """Write one number per cell and start date. Returns the whole-ocean score of each model."""
    sums = [start_sums.get(part, {}) for start_sums in by_start]
    names = next(list(start_sums) for start_sums in sums if start_sums)
    zeros = numpy.zeros(CELL_COUNT)
    tables = {name: numpy.stack([start_sums.get(name, zeros) for start_sums in sums], axis=1) for name in names}
    models = [name.removeprefix("count.") for name in names if name.startswith("count.")]
    with_own_count = [model for model in models if not numpy.array_equal(tables[f"count.{model}"], tables["count"])]
    counts = ["count", *(f"count.{model}" for model in with_own_count)]
    directory.mkdir(parents=True, exist_ok=True)
    for name in counts:
        (directory / f"{name}.bin").write_bytes(packed(tables[name]))
    for name in names:
        if not name.startswith("count"):
            (directory / f"{name}.bin").write_bytes(packed(rounded(tables[name])))
    return {
        model: _score(tables[f"count.{model}"], tables[f"squared.{model}"])
        | ({"has_own_count": True} if model in with_own_count else {})
        for model in models
    }


def _score(counts: numpy.ndarray, squared: numpy.ndarray) -> dict:
    count = int(counts.sum())
    return {"count": count, "error": round((float(squared.sum()) / count) ** 0.5, 6) if count else None}


def _described_layer(by_lead_day: dict[int, dict[str, dict]]) -> dict:
    models = by_lead_day[min(by_lead_day)]
    return {
        "lead_days": list(by_lead_day),
        "published": {model: [scores[model] for scores in by_lead_day.values() if model in scores] for model in models},
    }
