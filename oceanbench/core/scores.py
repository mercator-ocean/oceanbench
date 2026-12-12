# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Convert the score tables returned by the ``oceanbench.metrics`` functions into a scores file.

Each table has one row per variable and depth, labelled ``"{Display name} ({unit}) [{standard_name}]{{depth}}"``,
one ``"Lead day N"`` column per lead day, and optionally ``"Missing fraction"`` (gridded RMSD) or
``"Observations"`` and ``"Missing"`` (Class IV) columns. The scores file stores one row per number.
A metric that could not be computed returns a one-column ``"Message"`` table instead and has no rows.
Each Class IV row may also carry a ``"captured_drawn"`` field computed from the per start sums of the Class IV
anomalies: the captured and drawn shares of that variable, depth and lead day.
"""

from datetime import datetime, timezone
import json
import math
import re

import pandas
import xarray

from oceanbench.core.anomaly_statistics import captured_drawn_by_cell, captured_drawn_start_dates
from oceanbench.core.classIV_support import MISSING_COUNT_COLUMN, OBSERVATION_COUNT_COLUMN
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.metrics import MESSAGE_COLUMN
from oceanbench.core.regions import RegionSpec, region_to_dict
from oceanbench.core.rmsd import MISSING_FRACTION_COLUMN
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.start_date_selection import StartDateSelection
from oceanbench.core.version import __version__

SCORES_SCHEMA_VERSION = 1
CLASS4_METRIC_FUNCTION_NAME = "rmsd_of_variables_compared_to_observations"
SELECTED_START_DATES_FIELD = "selected_start_dates"
CAPTURED_DRAWN_ROW_FIELD = "captured_drawn"
CAPTURED_DRAWN_START_DATES_FIELD = "captured_drawn_start_dates"
METRIC_FUNCTION_NAMES = [
    "rmsd_of_variables_compared_to_glorys_reanalysis",
    "rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis",
    "rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis",
    CLASS4_METRIC_FUNCTION_NAME,
    "deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis",
    "rmsd_of_variables_compared_to_glo12_analysis",
    "rmsd_of_mixed_layer_depth_compared_to_glo12_analysis",
    "rmsd_of_geostrophic_currents_compared_to_glo12_analysis",
    "deviation_of_lagrangian_trajectories_compared_to_glo12_analysis",
]
GRIDDED_METRIC_FUNCTION_NAMES = [
    name for name in METRIC_FUNCTION_NAMES if name.startswith("rmsd_of_") and name != CLASS4_METRIC_FUNCTION_NAME
]

LAGRANGIAN_METRIC_FUNCTION_NAMES = [
    name for name in METRIC_FUNCTION_NAMES if name.startswith("deviation_of_lagrangian")
]

_LABEL_PATTERN = re.compile(r"^(.*?) \(([^)]*)\) \[([^\]]*)\]\{([^}]+)\}$")
_LEAD_DAY_PATTERN = re.compile(r"^Lead day (\d+)$")
_ROW_COLUMN_FIELDS = {
    MISSING_FRACTION_COLUMN: ("missing_fraction", float),
    OBSERVATION_COUNT_COLUMN: ("observations", int),
    MISSING_COUNT_COLUMN: ("missing", int),
}


def scores_file_name(challenger_name: str, region: RegionSpec) -> str:
    return f"{challenger_name}.{region.id}.scores.json"


def _json_number(value, number_type: type) -> float | int | None:
    return None if math.isnan(value) else number_type(value)


def metric_and_reference(metric_function_name: str) -> tuple[str, str]:
    metric, reference = metric_function_name.split("_compared_to_")
    return metric, reference


def score_rows(metric_function_name: str, table: pandas.DataFrame) -> list[dict]:
    if MESSAGE_COLUMN in table.columns:
        return []
    metric, reference = metric_and_reference(metric_function_name)
    lead_day_columns = {
        column: int(match.group(1)) for column in table.columns if (match := _LEAD_DAY_PATTERN.match(column))
    }
    rows = []
    for label in table.index:
        display_name, unit, standard_name, depth = _LABEL_PATTERN.match(label).groups()
        row_fields = {
            field: _json_number(table.at[label, column], number_type)
            for column, (field, number_type) in _ROW_COLUMN_FIELDS.items()
            if column in table.columns
        }
        rows += [
            {
                "metric": metric,
                "reference": reference,
                "variable": display_name.lower(),
                "standard_name": standard_name or None,
                "depth": depth,
                "unit": unit,
                "lead_day": lead_day,
                "value": _json_number(table.at[label, column], float),
            }
            | row_fields
            for column, lead_day in lead_day_columns.items()
        ]
    return rows


def selected_start_dates_field(challenger_dataset: xarray.Dataset, selection: StartDateSelection) -> dict:
    if selection == StartDateSelection():
        return {}
    return {
        SELECTED_START_DATES_FIELD: [
            pandas.Timestamp(value).date().isoformat()
            for value in challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
        ]
    }


def _is_class4_row(row: dict) -> bool:
    return row["metric"] == "rmsd_of_variables" and row["reference"] == "observations"


def rows_with_captured_drawn(rows: list[dict], statistics_by_variable: dict[str, pandas.DataFrame]) -> list[dict]:
    """
    The rows, each Class IV row with the captured and drawn field of its variable, depth and lead day when the
    per start sums of the Class IV anomalies ``statistics_by_variable`` have that cell.
    """
    cells = captured_drawn_by_cell(statistics_by_variable)
    return [
        (
            row | {CAPTURED_DRAWN_ROW_FIELD: cells[key]}
            if _is_class4_row(row) and (key := (row["standard_name"], row["depth"], row["lead_day"] - 1)) in cells
            else row
        )
        for row in rows
    ]


def document_with_captured_drawn(document: dict, statistics_by_variable: dict[str, pandas.DataFrame] | None) -> dict:
    """
    The scores document, its Class IV rows with the captured and drawn field (``rows_with_captured_drawn``) and the
    start dates of their per start error sums, when the per start sums ``statistics_by_variable`` are given.
    """
    if statistics_by_variable is None:
        return document
    return document | {
        "rows": rows_with_captured_drawn(document["rows"], statistics_by_variable),
        CAPTURED_DRAWN_START_DATES_FIELD: captured_drawn_start_dates(statistics_by_variable),
    }


def scores_document(
    challenger_name: str,
    challenger_python_code: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    tables: dict[str, pandas.DataFrame],
    timings: dict[str, float],
    class4_anomaly_statistics: dict[str, pandas.DataFrame] | None = None,
    selection: StartDateSelection = StartDateSelection(),
) -> dict:
    rows = [row for metric_function_name, table in tables.items() for row in score_rows(metric_function_name, table)]
    document = document_with_captured_drawn(
        {
            "schema_version": SCORES_SCHEMA_VERSION,
            "oceanbench_version": __version__,
            "challenger": challenger_name,
            "region": region_to_dict(region),
            "lead_days_count": challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()],
            **selected_start_dates_field(challenger_dataset, selection),
            "challenger_code": challenger_python_code,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "timings": timings,
            "rows": rows,
        },
        class4_anomaly_statistics,
    )
    validate_against_schema(document, f"scores-v{SCORES_SCHEMA_VERSION}")
    return document


# Indented JSON breaks lines only between tokens, never inside a string, so these patterns match arrays only.
_JSON_NUMBER = r"(?:-?[0-9][0-9.eE+-]*|null)"
_MULTILINE_NUMBER_ARRAY = re.compile(rf"\[\n *({_JSON_NUMBER}(?:,\n *{_JSON_NUMBER})*)\n *\]")


def _with_number_arrays_on_one_line(text: str) -> str:
    return _MULTILINE_NUMBER_ARRAY.sub(lambda match: "[" + re.sub(r",\n *", ", ", match.group(1)) + "]", text)


def write_scores_file(document: dict, path: str) -> None:
    """The scores document as indented JSON, each array of numbers on one line."""
    with open(path, "w", encoding="utf-8") as file:
        file.write(_with_number_arrays_on_one_line(json.dumps(document, indent=2)) + "\n")
