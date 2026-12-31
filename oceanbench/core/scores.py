# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Convert the score tables returned by the ``oceanbench.metrics`` functions into a scores file.

Each table has one row per variable and depth, labelled ``"{Display name} ({unit}) [{standard_name}]{{depth}}"``,
one ``"Lead day N"`` column per lead day, and optionally ``"Missing fraction"`` (gridded RMSD) or
``"Observations on day N"`` and ``"Missing on day N"`` (Class IV) columns.
The scores file stores one row per number.
A metric that could not be computed returns a one-column ``"Message"`` table instead and has no rows.
"""

from datetime import datetime, timezone
import json
import math
import re

import pandas
import xarray

from oceanbench.core.classIV_support import MISSING_COUNT_COLUMN, OBSERVATION_COUNT_COLUMN, lead_day_count_column
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.metrics import MESSAGE_COLUMN, Class4StartSums
from oceanbench.core.regions import RegionSpec, region_to_dict
from oceanbench.core.rmsd import MISSING_FRACTION_COLUMN
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.start_date_selection import StartDateSelection
from oceanbench.core.taylor_diagram import with_taylor_statistics
from oceanbench.core.version import __version__

SCORES_SCHEMA_VERSION = 1
CLASS4_METRIC_FUNCTION_NAME = "rmsd_of_variables_compared_to_observations"
SELECTED_START_DATES_FIELD = "selected_start_dates"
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


def scores_file_name(challenger_name: str, region: RegionSpec) -> str:
    return f"{challenger_name}.{region.id}.scores.json"


def _json_number(value, number_type: type) -> float | int | None:
    return None if math.isnan(value) else number_type(value)


def metric_and_reference(metric_function_name: str) -> tuple[str, str]:
    metric, reference = metric_function_name.split("_compared_to_")
    return metric, reference


def _row_fields(table: pandas.DataFrame, label: str, lead_day: int) -> dict:
    if MISSING_FRACTION_COLUMN in table.columns:
        return {"missing_fraction": _json_number(table.at[label, MISSING_FRACTION_COLUMN], float)}
    if OBSERVATION_COUNT_COLUMN in table.columns:
        return {
            field: int(table.at[label, lead_day_count_column(count_column, lead_day)])
            for field, count_column in (("observations", OBSERVATION_COUNT_COLUMN), ("missing", MISSING_COUNT_COLUMN))
        }
    return {}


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
            | _row_fields(table, label, lead_day)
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


def scores_document(
    challenger_name: str,
    challenger_python_code: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    tables: dict[str, pandas.DataFrame],
    timings: dict[str, float],
    selection: StartDateSelection = StartDateSelection(),
    class4_sums: Class4StartSums | None = None,
) -> dict:
    rows = [row for metric_function_name, table in tables.items() for row in score_rows(metric_function_name, table)]
    document = {
        "schema_version": SCORES_SCHEMA_VERSION,
        "oceanbench_version": __version__,
        "challenger": challenger_name,
        "region": region_to_dict(region),
        "lead_days_count": challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()],
        **selected_start_dates_field(challenger_dataset, selection),
        "challenger_code": challenger_python_code,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings": timings,
        "rows": rows if class4_sums is None else with_taylor_statistics(rows, class4_sums.sums),
    }
    validate_against_schema(document, f"scores-v{SCORES_SCHEMA_VERSION}")
    return document


def write_scores_file(document: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(document, file, indent=2)
        file.write("\n")
