# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Reading of a folder of match-ups: observations, and forecast errors in the same order."""

import json
from pathlib import Path

import numpy
import pyarrow.parquet

Part = tuple[int, str]
OpenMatchups = tuple[pyarrow.parquet.ParquetFile, dict[Part, tuple[int, str]], dict[str, float]]


def read_indexes(matchups: str) -> tuple[dict, dict[str, dict]]:
    """Index of the observations, and index of the errors of each model."""
    return json.loads((Path(matchups) / "observations" / "index.json").read_text()), {
        path.parent.name: json.loads(path.read_text()) for path in sorted(Path(matchups).glob("errors/*/index.json"))
    }


def open_matchups(path: Path) -> OpenMatchups:
    """The file, the row group and checksum of each lead day and layer, and the step of each column."""
    file = pyarrow.parquet.ParquetFile(path)
    description = json.loads(file.schema_arrow.metadata[b"oceanbench"])
    parts = {
        (part["lead_day"], part["layer"]): (row_group, part["checksum"])
        for row_group, part in enumerate(description["parts"])
    }
    return file, parts, description["steps"]


def open_start(
    matchups: str, models: list[str], start: str, variable: str
) -> tuple[OpenMatchups, dict[str, OpenMatchups]]:
    """The observations of one start date and variable, and the errors of each model."""
    name = f"{start}/{variable}.parquet"
    return open_matchups(Path(matchups) / "observations" / name), {
        model: open_matchups(Path(matchups) / "errors" / model / name) for model in models
    }


def errors_of_part(files: dict[str, OpenMatchups], part: Part, checksum: str) -> dict[str, numpy.ndarray]:
    """The errors of each model that forecasts this lead day and layer."""
    return {
        model: read_errors(file, parts[part], checksum, steps["error"])
        for model, (file, parts, steps) in files.items()
        if part in parts
    }


def read_errors(
    file: pyarrow.parquet.ParquetFile, part: tuple[int, str], observations_checksum: str, step: float
) -> numpy.ndarray:
    """Errors of one lead day and layer, checked against the observations they belong to."""
    row_group, checksum = part
    if checksum != observations_checksum:
        raise ValueError("The errors were not computed with these observations.")
    return file.read_row_group(row_group)["error"].to_numpy().astype(float) * step
