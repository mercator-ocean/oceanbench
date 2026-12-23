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
_DECIMALS = 3
_TABLE_HEAD = (
    '<thead><tr><th class="model-col lead-day-label">Lead days</th>'
    f'{"".join(f"<th>{lead_day}</th>" for lead_day in _LEAD_DAYS)}</tr></thead>'
)


def _get(url: str) -> requests.Response:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response


def published_live_scores() -> list[dict]:
    listing = ElementTree.fromstring(_get(f"{S3_BASE_URL}?list-type=2&prefix={_LIVE_PREFIX}/scores/").content)
    keys = [element.text for element in listing.findall("{*}Contents/{*}Key")]
    return [{**_get(f"{S3_BASE_URL}/{key}").json(), "challenger": key.split("/")[-1].split(".")[0]} for key in keys]


def _values(scores: dict) -> dict[tuple, float]:
    return {
        (row["variable"], row["depth"], row["unit"], row["lead_day"]): round(row["value"], _DECIMALS)
        for row in scores["rows"]
        if row["value"] is not None
    }


def _cell(value: float | None, lowest: float | None) -> str:
    text = "" if value is None else f"{value:.{_DECIMALS}f}"
    return f'<td class="score-value-cell">{f"<strong>{text}</strong>" if text and value == lowest else text}</td>'


def _block(line: tuple[str, str, str], challenger_values: dict[str, dict]) -> str:
    variable, depth, unit = line
    cells = [(*line, lead_day) for lead_day in _LEAD_DAYS]
    lowest = {
        cell: min((values[cell] for values in challenger_values.values() if cell in values), default=None)
        for cell in cells
    }
    rows = "".join(
        f'<tr><th class="model-col">{challenger_label(challenger_name)}</th>'
        f'{"".join(_cell(values.get(cell), lowest[cell]) for cell in cells)}</tr>'
        for challenger_name, values in challenger_values.items()
    )
    return (
        f'<tr class="depth-separator"><th class="depth-separator-cell" colspan="{len(cells) + 1}">'
        f"{variable.capitalize()} ({unit}), {depth}</th></tr>{rows}"
    )


def _forecast_section(forecast_date: str, forecast_scores: list[dict]) -> str:
    status = "final" if all(scores["live"]["status"] == "final" for scores in forecast_scores) else "provisional"
    challenger_values = {scores["challenger"]: _values(scores) for scores in forecast_scores}
    lines = dict.fromkeys(key[:3] for values in challenger_values.values() for key in values)
    blocks = "".join(_block(line, challenger_values) for line in lines)
    return (
        f'## Forecast of {forecast_date} <span class="live-status live-status-{status}">{status}</span>\n\n'
        f"Scored on {max(scores['live']['scored_on'] for scores in forecast_scores)}.\n\n"
        '<div class="score-table-wrapper at-right-end">'
        f'<table class="score-table">{_TABLE_HEAD}<tbody>{blocks}</tbody></table></div>\n'
    )


def live_scores_sections(published_scores: list[dict]) -> str:
    """The tables of the live scores, the latest forecast first."""

    def forecast_date(scores: dict) -> str:
        return scores["live"]["forecast_date"]

    forecasts = groupby(sorted(published_scores, key=forecast_date, reverse=True), key=forecast_date)
    return "\n".join(_forecast_section(day, list(scores)) for day, scores in forecasts) or "No live scores yet.\n"
