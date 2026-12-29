# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

WEBSITE_DIRECTORY = Path(__file__).resolve().parents[1] / "website"
sys.path.insert(0, str(WEBSITE_DIRECTORY))

from helpers import live_scores  # noqa: E402
from helpers.live_scores import compact_live_scores  # noqa: E402

TODAY = date(2027, 2, 12)
MODELS = ("glonet", "glonet3", "wenhai", "xihe", "langya")
LISTING = b"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<Contents><Key>dev/benchmark/live/scores/2026-09-30.json</Key></Contents>
<Contents><Key>dev/benchmark/live/scores/2027-02-05.json</Key></Contents>
<CommonPrefixes><Prefix>public/octo/2027-02-10/</Prefix></CommonPrefixes>
<CommonPrefixes><Prefix>public/octo/2027-02-11/</Prefix></CommonPrefixes></ListBucketResult>"""
NODE_SCRIPT = """
globalThis.d3 = require(process.argv[2]);
const page = require(process.argv[1]);
const data = JSON.parse(require("fs").readFileSync(0, "utf8"));
const leadDay = Number(process.argv[3]);
const averages = page.averagesByLeadDay(data, 0);
const shortLines = (lines) => Object.fromEntries(lines.map(({ model, points }) => [model.name, points]));
process.stdout.write(JSON.stringify({
  averaged: page.averagedText(averages),
  ranking: page.rankedModels(data, averages, leadDay).map(({ model, value }) => [model.name, value]),
  absences: Object.fromEntries(data.models.map((model) => [model.name, page.absenceText(data, model, 0, leadDay)])),
  lastScored: page.lastScoredText(data, Date.parse(data.today) / 86400000),
  lastReceived: page.lastReceivedText(data),
  chart: page.chartMarkup(page.predictedDayChart(data, 0, leadDay, 800), 800),
  leadDayChart: page.chartMarkup(page.leadDayChart(data, averages, 0, leadDay), 800),
  subtitle: page.subtitleText(page.predictedDayChart(data, 0, leadDay, 800), leadDay),
  curves: page.linesByPredictedDay(data, 0, leadDay)[0]?.curves,
  byPredictedDay: shortLines(page.linesByPredictedDay(data, 0, leadDay)),
  byLeadDay: shortLines(averages.lines),
}));
"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


class _Response:
    content = LISTING

    def __init__(self, url: str) -> None:
        self.url = url

    def json(self) -> str:
        return self.url.split("/")[-1]


def _rows(values: list[float | None]) -> list[dict]:
    series = {"variable": "temperature", "depth": "surface", "unit": "°C", "observations": 3000}
    return [series | {"lead_day": lead_day, "value": value} for lead_day, value in enumerate(values, start=1)]


def _start(forecast_date: date, status: str, values: dict[str, list[float | None]]) -> dict:
    models = {model: {"rows": _rows(model_values)} for model, model_values in values.items()}
    return {"forecast_date": forecast_date.isoformat(), "status": status, "models": models}


def _daily_starts(count: int, status: str, values: dict[str, list[float | None]]) -> list[dict]:
    return [_start(TODAY - timedelta(days=age), status, values) for age in range(4, 4 + count)]


def _compact(starts: list[dict]) -> dict:
    return compact_live_scores(starts, dict.fromkeys(MODELS, "2027-02-11") | {"glonet": "2027-02-12"}, TODAY)


def _in_the_browser_code(starts: list[dict], lead_day: int = 1) -> dict:
    paths = [str(WEBSITE_DIRECTORY / name) for name in ("live-scores.js", "vendor/d3-array.v3.min.js")]
    completed = subprocess.run(
        ["node", "-e", NODE_SCRIPT, *paths, str(lead_day)],
        input=json.dumps(_compact(starts)),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def test_only_the_scores_of_the_shown_period_are_read(monkeypatch):
    monkeypatch.setattr(live_scores, "_get", _Response)

    assert live_scores._published_scores(TODAY) == ["2027-02-05.json"]


def test_the_last_forecast_is_the_latest_folder_of_octo(monkeypatch):
    monkeypatch.setattr(live_scores, "_get", _Response)

    assert live_scores._last_forecast_date("glonet") == "2027-02-11"


def test_the_page_data_has_ten_days_per_series_with_nothing_for_a_missing_score():
    data = _compact([_start(date(2027, 2, 5), "provisional", {"glonet": [0.5, None]})])

    assert data["series"] == [{"variable": "temperature", "depth": "surface", "unit": "°C"}]
    assert data["starts"][0]["values"] == {"glonet": [[0.5] + [None] * 9]}
    assert data["starts"][0]["observations"] == [[3000] + [None] * 9]


@needs_node
def test_the_models_go_from_the_smallest_average_error_to_the_largest():
    page = _in_the_browser_code(_daily_starts(2, "final", {"glonet": [0.8], "wenhai": [0.7]}))

    assert page["ranking"][:2] == [["wenhai", 0.7], ["glonet", 0.8]]
    assert page["averaged"] == "Average of 2 final forecasts, started 7 February to 8 February."


@needs_node
def test_a_model_without_an_average_stays_in_the_list_with_the_reason():
    values = {"glonet": [0.8] * 10, "langya": [0.7] * 7}
    page = _in_the_browser_code(_daily_starts(2, "final", values), lead_day=8)

    assert page["ranking"][0] == ["glonet", 0.8]
    assert ["langya", None] in page["ranking"]
    assert page["absences"]["langya"] == "Forecasts 7 days only"
    assert page["absences"]["xihe"] == "Too few scores yet"


@needs_node
def test_the_average_only_uses_forecasts_that_every_model_has():
    common = _daily_starts(10, "final", {"glonet": [0.5], "wenhai": [0.25]})
    page = _in_the_browser_code([_start(TODAY - timedelta(days=20), "final", {"glonet": [0.0]}), *common])

    assert page["averaged"].startswith("Average of 10 final forecasts")
    assert page["ranking"][:2] == [["wenhai", 0.25], ["glonet", 0.5]]


@needs_node
def test_a_new_model_does_not_change_the_averages_of_the_others():
    values = {"glonet": [0.8] * 10, "wenhai": [0.7] * 10}
    starts = _daily_starts(20, "final", values)
    with_new_model = [*starts[:18], *_daily_starts(20, "final", values | {"glonet3": [0.1] * 10})[18:]]
    before, after = _in_the_browser_code(starts), _in_the_browser_code(with_new_model)

    assert after["averaged"] == before["averaged"]
    assert after["byLeadDay"] == before["byLeadDay"]
    assert ["glonet3", None] in after["ranking"]
    assert len(after["byPredictedDay"]["glonet3"]) == 2


@needs_node
def test_each_score_is_drawn_on_the_day_that_was_predicted():
    points = _in_the_browser_code([_start(date(2027, 2, 5), "provisional", {"glonet": [0.5, 0.6]})], lead_day=2)

    predicted_day = date(1970, 1, 1) + timedelta(days=points["byPredictedDay"]["glonet"][0]["x"])
    assert predicted_day == date(2027, 2, 7)


@needs_node
def test_a_missing_day_stays_a_gap_and_a_provisional_part_is_dashed():
    final_days = [_start(date(2027, 1, day), "final", {"glonet": [0.5]}) for day in (1, 2)]
    provisional_days = [_start(date(2027, 1, day), "provisional", {"glonet": [0.7]}) for day in (4, 5)]
    page = _in_the_browser_code([*final_days, *provisional_days])

    assert [len(curve["points"]) for curve in page["curves"]] == [2, 2]
    assert page["chart"].count('<path d="M') == 1
    assert page["chart"].count('<path stroke-dasharray="4 5" d="M') == 1


@needs_node
def test_a_long_run_of_days_is_drawn_as_its_average_over_seven_days():
    starts = [_start(date(2027, 1, day), "final", {"glonet": [0.1 * day]}) for day in range(1, 10)]

    [short_run] = _in_the_browser_code(starts[:7])["curves"]
    single_days, average = _in_the_browser_code(starts)["curves"]

    assert [point["value"] for point in short_run["points"]] == pytest.approx([0.1 * day for day in range(1, 8)])
    assert [point["value"] for point in average["points"]] == pytest.approx([0.4, 0.5, 0.6])
    assert len(single_days["marks"]) == 9


@needs_node
def test_a_day_that_one_model_misses_is_in_no_average_over_seven_days():
    starts = [
        _start(date(2027, 1, day), "final", {"glonet": [0.1 * day]} | ({} if day == 5 else {"glonet3": [0.2 * day]}))
        for day in range(1, 10)
    ]

    page = _in_the_browser_code(starts)
    _, average = page["curves"]

    assert [point["value"] for point in average["points"]] == pytest.approx([2.3 / 6, 3.0 / 6, 3.7 / 6])
    assert 'class="live-name" data-model="glonet3"' in page["chart"]


@needs_node
def test_no_line_is_an_average_over_seven_days_while_one_model_has_too_few_days():
    glonet_only, both = {"glonet": [0.1]}, {"glonet": [0.1], "wenhai": [0.5]}
    starts = [_start(date(2027, 1, day), "final", glonet_only if day < 4 else both) for day in range(1, 10)]

    [run] = _in_the_browser_code(starts)["curves"]

    assert not run["isSmoothed"]
    assert len(run["points"]) == 9


@needs_node
def test_a_run_too_short_for_the_average_has_points_but_no_line_and_no_name():
    glonet_missing, both = {"wenhai": [0.5]}, {"glonet": [0.1], "wenhai": [0.5]}
    starts = [_start(date(2027, 1, day), "final", glonet_missing if day in (10, 11) else both) for day in range(1, 17)]

    page = _in_the_browser_code(starts)
    single_days, average = page["curves"]

    assert len(average["points"]) == 4
    assert len(single_days["marks"]) == 14
    assert 'class="live-name" data-model="wenhai"' in page["chart"]
    assert 'class="live-name" data-model="glonet"' not in page["chart"]


@needs_node
def test_a_model_with_fewer_days_ahead_keeps_its_name():
    page = _in_the_browser_code(_daily_starts(2, "final", {"glonet": [0.8] * 10, "langya": [0.7] * 7}))

    assert 'class="live-name" data-model="langya"' in page["leadDayChart"]


@needs_node
def test_days_without_provisional_scores_say_when_they_come():
    starts = [_start(date(2027, 2, 5), "provisional", {"glonet": [0.5]})]

    assert "Available after" not in _in_the_browser_code(starts, lead_day=1)["chart"]
    assert "Available after" in _in_the_browser_code(starts, lead_day=8)["chart"]


@needs_node
def test_the_average_by_days_ahead_only_uses_complete_final_forecasts():
    complete, partial = {"glonet": [0.5, 0.6], "wenhai": [0.5, 0.6]}, {"glonet": [0.5, 0.6], "wenhai": [0.5]}
    starts = [
        _start(date(2027, 1, 1), "final", complete),
        _start(date(2027, 1, 2), "final", partial),
        _start(date(2027, 2, 5), "provisional", complete),
    ]

    assert _in_the_browser_code(starts)["averaged"] == "Average of 1 final forecast, started 1 January."


@needs_node
def test_provisional_forecasts_are_averaged_until_there_is_a_final_one():
    page = _in_the_browser_code(_daily_starts(2, "provisional", {"glonet": [0.5]}))

    assert page["averaged"] == "Average of 2 provisional forecasts, started 7 February to 8 February."


@needs_node
def test_the_last_forecast_is_shown_with_its_age():
    page = _in_the_browser_code(_daily_starts(1, "provisional", {"glonet": [0.5]}))

    assert page["lastScored"] == "Last forecast scored: 8 February, 4 days ago"
    assert page["lastReceived"] == (
        "Last forecast received: GLONET on 12 February, GLONET 3, WenHai, XiHe and LangYa on 11 February."
    )
