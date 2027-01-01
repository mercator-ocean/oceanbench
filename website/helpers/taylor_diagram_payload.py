# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json

import requests
from helpers.challenger_metadata import challenger_category, challenger_label
from helpers.metric_definitions import SECTIONS
from helpers.s3_discovery import (
    DOWNLOADED_SCORES_DIRECTORY,
    discover_downloaded_scores_files,
)
from helpers.scores_export import ONE_DEGREE_SUFFIX

_REGION = "global"
# Only for the test site: the published scores do not have the sums of the diagram yet.
_SCORES_WITH_TAYLOR = (
    "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/benchmark/julien-test-glonet3-090/evaluation-reports-090"
)


def _depths_by_variable() -> dict[str, list[str]]:
    groups = sorted(SECTIONS["observations"]["depth_groups"], key=lambda group: group["depths"] != ["Surface"])
    variables = dict.fromkeys(variable for group in groups for variable in group["variables"])
    return {
        variable: [depth for group in groups if variable in group["variables"] for depth in group["depths"]]
        for variable in variables
    }


def _four_digits(value: float | list[float] | None) -> float | list[float] | None:
    if isinstance(value, list):
        return [_four_digits(element) for element in value]
    return None if value is None else float(f"{value:.4g}")


def _positions(version: str, challenger_name: str) -> dict[str, dict]:
    response = requests.get(f"{_SCORES_WITH_TAYLOR}/{version}/{challenger_name}.{_REGION}.scores.json", timeout=60)
    response.raise_for_status()
    rows = response.json()["rows"]
    return {
        f"{row['variable']}|{row['depth'].capitalize()}|{row['lead_day']}": {
            name: _four_digits(value) for name, value in row["taylor"].items()
        }
        for row in rows
        if "taylor" in row
    }


def taylor_diagram_payload(version: str) -> str:
    challenger_names = discover_downloaded_scores_files(DOWNLOADED_SCORES_DIRECTORY, version).get(_REGION, [])
    challengers = [
        {
            "name": challenger_name,
            "label": challenger_label(challenger_name),
            "category": challenger_category(challenger_name),
            "positions": positions,
        }
        for challenger_name in challenger_names
        if not challenger_name.endswith(ONE_DEGREE_SUFFIX) and (positions := _positions(version, challenger_name))
    ]
    return json.dumps(
        {"depths_by_variable": _depths_by_variable(), "challengers": challengers}, separators=(",", ":")
    ).replace("</", "<\\/")
