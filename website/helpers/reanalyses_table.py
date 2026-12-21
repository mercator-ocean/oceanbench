# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from html import escape
from pathlib import Path

from helpers.challenger_metadata import REANALYSES
from helpers.s3_discovery import (
    DOWNLOADED_SCORES_DIRECTORY,
    default_version,
    reanalyses_for_version,
    reanalysis_scores_file_name,
)

_DEPTH_LAYERS = ["0-5m", "5-100m", "100-300m", "300-600m"]
_COLUMN_GROUPS = [
    ("Temperature (°C)", "sea_water_potential_temperature", ["surface", *_DEPTH_LAYERS]),
    ("Salinity (PSU)", "sea_water_salinity", _DEPTH_LAYERS),
    ("Sea level anomaly (m)", "sea_surface_height_above_geoid", ["surface"]),
    ("Zonal current (m/s)", "eastward_sea_water_velocity", ["15m"]),
    ("Meridional current (m/s)", "northward_sea_water_velocity", ["15m"]),
]
_COLUMNS = [(standard_name, depth) for _, standard_name, depths in _COLUMN_GROUPS for depth in depths]
_RESOLUTION_LABELS = {"twelfth_degree": "1/12°", "quarter_degree": "1/4°", "one_degree": "1°"}
_ASSIMILATED_MARKS = {True: "", False: "*", None: "?"}
_NO_SCORES = "No reanalysis scores are published yet.\n"


def _header() -> str:
    product_cells = "".join(f'<th rowspan="2">{title}</th>' for title in ["Product", "Resolution", "Days"])
    group_cells = "".join(f'<th colspan="{len(depths)}">{title}</th>' for title, _, depths in _COLUMN_GROUPS)
    depth_cells = "".join(f"<th>{depth}</th>" for _, depth in _COLUMNS)
    return f"<thead>\n<tr>{product_cells}{group_cells}</tr>\n<tr>{depth_cells}</tr>\n</thead>"


def _score_cell(row: dict | None) -> str:
    if row is None or row["value"] is None:
        return "<td></td>"
    return f"<td>{row['value']:.3f}{_ASSIMILATED_MARKS[row['assimilated']]}</td>"


def _product_cell(name: str) -> str:
    metadata = REANALYSES.get(name)
    if metadata is None:
        return f"<td>{escape(name)}</td>"
    return f'<td><a href="{metadata["url"]}">{metadata["label"]}</a></td>'


def _product_row(document: dict) -> str:
    rows = {(row["standard_name"], row["depth"]): row for row in document["rows"]}
    score_cells = "".join(_score_cell(rows.get(column)) for column in _COLUMNS)
    resolution = _RESOLUTION_LABELS[document["resolution"]]
    return (
        f"<tr>{_product_cell(document['challenger'])}<td>{resolution}</td>"
        f"<td>{document['days_count']}</td>{score_cells}</tr>"
    )


def reanalyses_table_of(documents: list[dict]) -> str:
    """The table of the given reanalysis scores documents, one line per product."""
    if not documents:
        return _NO_SCORES
    rows = "\n".join(map(_product_row, documents))
    table = f'<table class="reanalyses-table">\n{_header()}\n<tbody>\n{rows}\n</tbody>\n</table>'
    return f'```{{=html}}\n<div class="challengers-table-wrap">\n{table}\n</div>\n```\n'


def reanalyses_table() -> str:
    """The table of the reanalyses that have downloaded scores in the default version."""
    version = default_version()
    directory = Path(DOWNLOADED_SCORES_DIRECTORY) / version
    return reanalyses_table_of(
        [
            json.loads((directory / reanalysis_scores_file_name(name)).read_text(encoding="utf-8"))
            for name in reanalyses_for_version(version)
        ]
    )
