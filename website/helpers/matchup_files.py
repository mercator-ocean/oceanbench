# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Reading of a folder of match-ups: observations, and forecast errors in the same order."""

import json
from pathlib import Path

import numpy
import pyarrow.parquet

Part = tuple[int, str]


def read_indexes(matchups: str) -> tuple[dict, dict[str, dict]]:
    """Index of the observations, and index of the errors of each model."""
    return json.loads((Path(matchups) / "observations" / "index.json").read_text()), {
        path.parent.name: json.loads(path.read_text()) for path in sorted(Path(matchups).glob("errors/*/index.json"))
    }


def open_matchups(
    path: Path,
) -> tuple[pyarrow.parquet.ParquetFile, dict[Part, tuple[int, str]], dict[str, float]]:
    """The file, the row group and checksum of each lead day and layer, and the step of each column."""
    file = pyarrow.parquet.ParquetFile(path)
    description = json.loads(file.schema_arrow.metadata[b"oceanbench"])
    parts = {
        (part["lead_day"], part["layer"]): (row_group, part["checksum"])
        for row_group, part in enumerate(description["parts"])
    }
    return file, parts, description["steps"]


def read_errors(
    file: pyarrow.parquet.ParquetFile, part: tuple[int, str], observations_checksum: str, step: float
) -> numpy.ndarray:
    """Errors of one lead day and layer, checked against the observations they belong to."""
    row_group, checksum = part
    if checksum != observations_checksum:
        raise ValueError("The errors were not computed with these observations.")
    return file.read_row_group(row_group)["error"].to_numpy().astype(float) * step
