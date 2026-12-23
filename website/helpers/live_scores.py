# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import os
from itertools import groupby
from xml.etree import ElementTree

import requests

from helpers.challenger_metadata import challenger_label
from helpers.s3_discovery import S3_BASE_URL

_LIVE_PREFIX = os.environ.get("OCEANBENCH_LIVE_PREFIX", "dev/benchmark/live").strip("/")
_LEAD_DAYS = range(1, 11)
_HEADER = (
    f"| Variable | Depth | System | {' | '.join(f'Day {lead_day}' for lead_day in _LEAD_DAYS)} |\n"
    f"|---|---|---|{'---|' * len(_LEAD_DAYS)}\n"
)


def _get(url: str) -> requests.Response:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response


def published_live_scores() -> list[dict]:
    listing = ElementTree.fromstring(_get(f"{S3_BASE_URL}?list-type=2&prefix={_LIVE_PREFIX}/scores/").content)
    keys = [element.text for element in listing.findall("{*}Contents/{*}Key")]
    return [{**_get(f"{S3_BASE_URL}/{key}").json(), "challenger": key.split("/")[-1].split(".")[0]} for key in keys]


def _row(line: tuple[str, str, str], challenger_scores: dict[str, dict]) -> str:
    variable, depth, unit = line
    return "\n".join(
        f"| {variable.capitalize()} ({unit}) | {depth.capitalize()} | {challenger_label(challenger_name)} | "
        f"{' | '.join(values.get((*line, lead_day), '') for lead_day in _LEAD_DAYS)} |"
        for challenger_name, values in challenger_scores.items()
    )


def _values(scores: dict) -> dict[tuple, str]:
    return {
        (row["variable"], row["depth"], row["unit"], row["lead_day"]): f"{row['value']:.3f}"
        for row in scores["rows"]
        if row["value"] is not None
    }


def _forecast_section(forecast_date: str, forecast_scores: list[dict]) -> str:
    status = "final" if all(scores["live"]["status"] == "final" for scores in forecast_scores) else "provisional"
    challenger_scores = {scores["challenger"]: _values(scores) for scores in forecast_scores}
    lines = dict.fromkeys(key[:3] for values in challenger_scores.values() for key in values)
    rows = "\n".join(_row(line, challenger_scores) for line in lines)
    return (
        f'## Forecast of {forecast_date} <span class="live-status live-status-{status}">{status}</span>\n\n'
        f"Scored on {max(scores['live']['scored_on'] for scores in forecast_scores)}.\n\n"
        f'<div class="challengers-table-wrap">\n\n{_HEADER}{rows}\n\n</div>\n'
    )


def live_scores_sections(published_scores: list[dict]) -> str:
    """The Markdown tables of the live scores, the latest forecast first."""

    def forecast_date(scores: dict) -> str:
        return scores["live"]["forecast_date"]

    forecasts = groupby(sorted(published_scores, key=forecast_date, reverse=True), key=forecast_date)
    return "\n".join(_forecast_section(day, list(scores)) for day, scores in forecasts) or "No live scores yet.\n"
