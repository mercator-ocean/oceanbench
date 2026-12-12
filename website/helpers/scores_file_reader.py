# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json

from helpers.metric_definitions import DEPTH_VARIABLE_METRICS, METRIC_PATTERNS
from helpers.type import ModelScore

_CAPTURED_DRAWN_ROW_FIELD = "captured_drawn"
_CAPTURED_DRAWN_START_DATES_FIELD = "captured_drawn_start_dates"

# A scores file row names its metric function by "metric" and "reference", the notebook cell by its call.
_METRIC_KEYS = {
    pattern.removeprefix("oceanbench.metrics."): metric_key for metric_key, pattern in METRIC_PATTERNS.items()
}


def _depth_key(metric_key: str, depth: str) -> str:
    return depth.capitalize() if metric_key in DEPTH_VARIABLE_METRICS else "flat"


def get_all_model_scores_from_scores_file(scores_file_path: str, challenger_name: str) -> dict[str, ModelScore]:
    """Read a scores file into the same scores the notebook parser reads from a report notebook."""
    with open(scores_file_path, encoding="utf-8") as file:
        scores = json.load(file)
    # A metric that was run but has no rows, like Class IV without observations, still gets an empty score,
    # as its empty table does in a report notebook.
    depths_by_metric = {
        _METRIC_KEYS[function_name]: {} for function_name in scores["timings"] if function_name in _METRIC_KEYS
    }
    for row in scores["rows"]:
        metric_key = _METRIC_KEYS.get(f"{row['metric']}_compared_to_{row['reference']}")
        if metric_key is None:
            continue
        depth = depths_by_metric.setdefault(metric_key, {}).setdefault(
            _depth_key(metric_key, row["depth"]), {"variables": {}}
        )
        variable = depth["variables"].setdefault(
            row["variable"], {"standard_name": row["standard_name"] or "", "unit": row["unit"], "data": {}}
        )
        variable["data"][str(row["lead_day"])] = row["value"]
    return {
        metric_key: ModelScore.model_validate({"name": challenger_name, "depths": depths})
        for metric_key, depths in depths_by_metric.items()
    }


def get_captured_drawn_from_scores_file(scores_file_path: str) -> list[dict]:
    """
    The captured and drawn field of each Class IV row of a scores file, with its variable, depth and lead day, and
    the start dates of its per start sums when the file has them. Empty for a scores file without these fields,
    written before they existed or by an evaluation without a table of the climatology at the observations.
    """
    with open(scores_file_path, encoding="utf-8") as file:
        scores = json.load(file)
    start_dates = scores.get(_CAPTURED_DRAWN_START_DATES_FIELD)
    return [
        {"variable": row["variable"], "depth": row["depth"], "lead_day": row["lead_day"]}
        | ({"start_dates": start_dates} if start_dates else {})
        | row[_CAPTURED_DRAWN_ROW_FIELD]
        for row in scores["rows"]
        if _CAPTURED_DRAWN_ROW_FIELD in row
    ]
