# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import sys
from pathlib import Path

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "website"))

from helpers import live_scores  # noqa: E402
from helpers.live_scores import live_scores_sections, published_live_scores  # noqa: E402

LISTING = b"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<Contents><Key>dev/benchmark/live/scores/2026-12-17/glonet.json</Key></Contents></ListBucketResult>"""


class _Response:
    content = LISTING

    def json(self) -> dict:
        return {"rows": []}


def _scores(challenger_name: str, forecast_date: str, status: str, values: list[float | None]) -> dict:
    rows = [
        {"variable": "temperature", "depth": "surface", "unit": "°C", "lead_day": lead_day, "value": value}
        for lead_day, value in enumerate(values, start=1)
    ]
    live = {"forecast_date": forecast_date, "status": status, "scored_on": "2026-12-23"}
    return {"challenger": challenger_name, "live": live, "rows": rows}


def _headings(sections: str) -> list[str]:
    return [line for line in sections.splitlines() if line.startswith("## ")]


def test_the_published_scores_are_read_from_the_bucket_listing(monkeypatch):
    monkeypatch.setattr(live_scores, "_get", lambda url: _Response())

    assert published_live_scores() == [{"rows": [], "challenger": "glonet"}]


def test_each_forecast_shows_its_status_and_the_latest_comes_first():
    sections = live_scores_sections(
        [_scores("glonet", "2026-10-28", "final", [0.5]), _scores("glonet", "2026-12-09", "provisional", [0.5])]
    )

    assert _headings(sections) == [
        '## Forecast of 2026-12-09 <span class="live-status live-status-provisional">provisional</span>',
        '## Forecast of 2026-10-28 <span class="live-status live-status-final">final</span>',
    ]


def test_a_forecast_with_one_provisional_system_is_provisional():
    sections = live_scores_sections(
        [_scores("glonet", "2026-10-28", "final", [0.5]), _scores("wenhai", "2026-10-28", "provisional", [0.5])]
    )

    assert len(_headings(sections)) == 1
    assert ">provisional<" in _headings(sections)[0]


def test_a_day_without_score_is_an_empty_cell():
    sections = live_scores_sections([_scores("glonet", "2026-12-17", "provisional", [0.5, None])])

    assert f"| Temperature (°C) | Surface | GLONET | 0.500 |{'  |' * 9}" in sections


def test_the_page_without_live_scores_says_so():
    assert live_scores_sections([]) == "No live scores yet.\n"
