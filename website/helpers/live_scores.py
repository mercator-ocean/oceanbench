# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import os
from datetime import date, timedelta
from xml.etree import ElementTree

import requests

from helpers.challenger_metadata import challenger_label
from helpers.s3_discovery import S3_BASE_URL

_LIVE_PREFIX = os.environ.get("OCEANBENCH_LIVE_PREFIX", "dev/benchmark/julien-test-live/live").strip("/")
_OCTO_BUCKET_URL = "https://s3.waw3-1.cloudferro.com/moiai-octo-bucket"
_LABELS = {"glonet3": "GLONET 3"}
_MODELS = ("glonet", "glonet3", "wenhai", "xihe", "langya")
_LEAD_DAYS = range(1, 11)
_SHOWN_PERIOD = timedelta(days=100)


def _get(url: str) -> requests.Response:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response


def _names_in_folder(bucket_url: str, folder: str, listed_element: str) -> list[str]:
    listing = ElementTree.fromstring(_get(f"{bucket_url}?list-type=2&delimiter=/&prefix={folder}/").content)
    return [element.text.strip("/").split("/")[-1] for element in listing.findall(listed_element)]


def _published_scores(today: date) -> list[dict]:
    folder = f"{_LIVE_PREFIX}/scores"
    first_shown_start = (today - _SHOWN_PERIOD).isoformat()
    file_names = _names_in_folder(S3_BASE_URL, folder, "{*}Contents/{*}Key")
    return [_get(f"{S3_BASE_URL}/{folder}/{name}").json() for name in file_names if name >= first_shown_start]


def _last_forecast_date(model: str) -> str:
    folder = f"public/octo/v0/ai-gallery/octo-{model}-p1d"
    return max(_names_in_folder(_OCTO_BUCKET_URL, folder, "{*}CommonPrefixes/{*}Prefix"), default="")


def _series(row: dict) -> tuple[str, str, str]:
    return row["variable"], row["depth"], row["unit"]


def _all_series(published_scores: list[dict]) -> list[tuple[str, str, str]]:
    final_scores_first = sorted(published_scores, key=lambda start: start["status"] != "final")
    return list(dict.fromkeys(_series(row) for start in final_scores_first for row in _rows(start)))


def _rows(start: dict) -> list[dict]:
    return [row for scores in start["models"].values() for row in scores["rows"]]


def _by_series_and_lead_day(rows: list[dict], field: str, all_series: list[tuple]) -> list[list[float | None]]:
    fields = {(_series(row), row["lead_day"]): round(row[field], 5) for row in rows if row["value"] is not None}
    return [[fields.get((series, lead_day)) for lead_day in _LEAD_DAYS] for series in all_series]


def _compact_start(start: dict, all_series: list[tuple]) -> dict:
    return {
        "forecast_date": start["forecast_date"],
        "status": start["status"],
        "values": {
            model: _by_series_and_lead_day(scores["rows"], "value", all_series)
            for model, scores in start["models"].items()
        },
        "observations": _by_series_and_lead_day(_rows(start), "observations", all_series),
    }


def compact_live_scores(published_scores: list[dict], last_forecast_dates: dict[str, str], today: date) -> dict:
    all_series = _all_series(published_scores)
    return {
        "today": today.isoformat(),
        "models": [
            {
                "name": model,
                "label": _LABELS.get(model) or challenger_label(model),
                "last_forecast_date": last_forecast_dates[model],
            }
            for model in _MODELS
        ],
        "series": [{"variable": variable, "depth": depth, "unit": unit} for variable, depth, unit in all_series],
        "starts": [
            _compact_start(start, all_series)
            for start in sorted(published_scores, key=lambda start: start["forecast_date"])
        ],
    }


def _page_block(scores: dict) -> str:
    return (
        "```{=html}\n"
        f'<script type="application/json" id="live-scores-data">{json.dumps(scores, separators=(",", ":"))}</script>\n'
        "```\n"
    )


def live_scores_block() -> str:
    today = date.today()
    last_forecast_dates = {model: _last_forecast_date(model) for model in _MODELS}
    return _page_block(compact_live_scores(_published_scores(today), last_forecast_dates, today))
