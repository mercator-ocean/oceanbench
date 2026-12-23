# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl

import numpy
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))

from helpers.ocean_areas import AREAS  # noqa: E402
from helpers.position_errors import build_position_errors  # noqa: E402
from helpers.yearly_errors import build_yearly_errors  # noqa: E402
from generate_pages import _viewer_models_block  # noqa: E402
from test_website_yearly_errors import VARIABLE, _matchups  # noqa: E402

VIEWER_DIRECTORY = Path(__file__).resolve().parents[1] / "website" / "viewer"
START_COUNT = 52
CELL_COUNT = 40
CATALOG = {
    "start_dates": ["2024-01-03", "2024-01-10"],
    "models": [{"name": "glonet", "last_lead_day": 10}, {"name": "glo12", "last_lead_day": 10}],
    "layers": {
        "sea_surface_height_above_geoid": {"surface": {"lead_days": [1, 5, 10]}},
        "sea_water_potential_temperature": {layer: {"lead_days": [1, 5]} for layer in ("surface", "0-5m", "100-300m")},
    },
    "areas": AREAS,
}

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture
def run_in_node(tmp_path):
    for file in VIEWER_DIRECTORY.glob("*.js"):
        shutil.copy(file, tmp_path)
    (tmp_path / "package.json").write_text('{"type": "module"}', encoding="utf-8")

    def run(module: str, expression: str, given: dict):
        (tmp_path / "run.js").write_text(
            f'import * as api from "./{module}";\n'
            'import { readFileSync } from "node:fs";\n'
            'const given = JSON.parse(readFileSync(0, "utf8"));\n'
            f"process.stdout.write(JSON.stringify({expression}));\n",
            encoding="utf-8",
        )
        completed = subprocess.run(
            ["node", "run.js"], cwd=tmp_path, input=json.dumps(given), capture_output=True, text=True, check=True
        )
        return json.loads(completed.stdout)

    return run


def _sums(count: numpy.ndarray, **squared: numpy.ndarray) -> dict:
    """The tables of models with the same observations, as the page loads them."""
    flat = {name: numpy.ravel(table).tolist() for name, table in squared.items()}
    return {"counts": {name: numpy.ravel(count).tolist() for name in squared}, "squared": flat}


def _expected_difference(first: float, second: float) -> float:
    return numpy.sqrt(first / second) - 1 if first < second else 1 - numpy.sqrt(second / first)


def _expected_comparison(first: numpy.ndarray, second: numpy.ndarray, count: numpy.ndarray) -> tuple[float, float]:
    difference = (first - second).reshape(-1, 4).sum(axis=1)
    weights = count.reshape(-1, 4).sum(axis=1)
    mean = difference.sum() / weights.sum()
    residuals = difference - mean * weights
    block_count = (weights > 0).sum()
    standard_error = numpy.sqrt((residuals**2).sum() * block_count / (block_count - 1)) / weights.sum()
    return (
        _expected_difference(first.sum(), second.sum()),
        2 * stats.t.sf(abs(mean / standard_error), block_count - 1),
    )


def test_student_values_match_scipy(run_in_node):
    cases = [[t, degrees] for t in (0, 0.3, 1.5, 4, 30) for degrees in (1, 5, 12, 100)]
    probabilities = run_in_node(
        "statistics.js", "given.map(([t, degrees]) => api.studentProbability(t, degrees))", cases
    )
    limits = run_in_node("statistics.js", "given.map((degrees) => api.studentLimit(degrees))", [5, 12])

    numpy.testing.assert_allclose(probabilities, [2 * stats.t.sf(*case) for case in cases], rtol=1e-8, atol=1e-14)
    numpy.testing.assert_allclose(limits, stats.t.ppf(0.975, [5, 12]), rtol=1e-6)


def test_false_calls_are_limited_like_scipy(run_in_node):
    probabilities = numpy.random.default_rng(1).uniform(size=200) ** 3
    certain = run_in_node("statistics.js", "api.benjaminiHochberg([...given, NaN], 0.1)", probabilities.tolist())

    assert certain == [*(stats.false_discovery_control(probabilities) <= 0.1).tolist(), False]


def test_cells_are_compared_with_blocks_of_four_start_dates(run_in_node):
    generator = numpy.random.default_rng(2)
    count = generator.integers(0, 6, (CELL_COUNT, START_COUNT)).astype(float)
    count[0] = 0
    first, second = (count * generator.gamma(4, scale, count.shape) for scale in (1.0, 1.2))
    compared = run_in_node(
        "statistics.js",
        "api.compareModels(given.sums, given.start_count)",
        {"sums": _sums(count, first=first, second=second), "start_count": START_COUNT},
    )

    assert compared[0] is None
    numpy.testing.assert_allclose(
        [[cell["difference"], cell["probability"]] for cell in compared[1:]],
        [_expected_comparison(first[cell], second[cell], count[cell]) for cell in range(1, CELL_COUNT)],
        rtol=1e-8,
    )


def test_models_are_ranked_from_the_smallest_error(run_in_node):
    counts = [2] * START_COUNT
    ranked = run_in_node(
        "statistics.js",
        "api.rankModels(given)",
        _sums(counts, worse=[8] * START_COUNT, better=[2] * START_COUNT),
    )

    assert [(model["name"], model["error"]) for model in ranked] == [("better", 1), ("worse", 2)]
    assert ranked[1]["range"] == pytest.approx([2, 2])


def test_the_gap_to_the_first_model_has_the_test_of_the_map_cells(run_in_node):
    generator = numpy.random.default_rng(3)
    count = numpy.full(START_COUNT, 20.0)
    # The first model has nearly all of its error in two blocks, where the second is as bad.
    bad_weeks = numpy.isin(numpy.arange(START_COUNT) // 4, [0, 1])
    first = numpy.where(bad_weeks, 30.0, 1.0) * generator.uniform(0.9, 1.1, START_COUNT)
    second = first + generator.uniform(10, 30, START_COUNT)
    alike = first + generator.normal(0.5, 5, START_COUNT)

    ranked = run_in_node(
        "statistics.js",
        "api.rankModels(given)",
        _sums(count, first=first, second=second, alike=alike),
    )
    expected = {
        name: _expected_comparison(values, first, count) for name, values in [("second", second), ("alike", alike)]
    }

    assert [model["name"] for model in ranked] == ["first", "alike", "second"]
    assert expected["second"][1] < 0.05 < expected["alike"][1]
    for model in ranked[1:]:
        assert model["isCertain"] == (expected[model["name"]][1] < 0.05)


def test_a_period_gives_the_scores_of_its_start_dates_alone(run_in_node):
    generator = numpy.random.default_rng(5)
    counts = numpy.full(START_COUNT, 30.0)
    better = counts * generator.uniform(0.9, 1.1, START_COUNT)
    worse = better + generator.uniform(10, 20, START_COUNT)
    first, last = 8, 39
    period, alone, year, short, single = run_in_node(
        "statistics.js",
        "[[given.first, given.last], undefined, undefined, [3, 14], [3, 3]].map((period, index) => {"
        " return api.scoresOf(index === 1 ? given.alone : given.whole, period); })",
        {
            "whole": _sums(counts, worse=worse, better=better),
            "alone": _sums(counts[first : last + 1], worse=worse[first : last + 1], better=better[first : last + 1]),
            "first": first,
            "last": last,
        },
    )
    chosen = slice(first, last + 1)

    assert period == alone
    assert (period["winner"], period["reason"], period["weeks"]) == ("better", "", 32)
    assert [model["error"] for model in period["models"]] == pytest.approx(
        [numpy.sqrt(values[chosen].sum() / counts[chosen].sum()) for values in (better, worse)]
    )
    assert (year["winner"], year["weeks"], year["observations"]) == ("better", START_COUNT, 30 * START_COUNT)
    for scores, weeks in [(short, 12), (single, 1)]:
        assert (scores["winner"], scores["reason"], scores["weeks"]) == (None, "weeks", weeks)
        assert [model["name"] for model in scores["models"]] == ["better", "worse"]


def test_the_cells_of_a_period_are_compared_on_its_start_dates_alone(run_in_node):
    generator = numpy.random.default_rng(6)
    count = numpy.full((CELL_COUNT, START_COUNT), 5.0)
    first, second = (count * generator.gamma(4, scale, count.shape) for scale in (1.0, 1.3))
    of_period, alone, short = run_in_node(
        "statistics.js",
        "[api.compareModels(given.whole, given.starts, [8, 39]), api.compareModels(given.cut, 32),"
        " api.compareModels(given.whole, given.starts, [8, 19])]",
        {
            "whole": _sums(count, first=first, second=second),
            "cut": _sums(count[:, 8:40], first=first[:, 8:40], second=second[:, 8:40]),
            "starts": START_COUNT,
        },
    )

    assert of_period == alone
    assert any(cell["certain"] for cell in of_period)
    assert all(cell["probability"] is None and not cell["certain"] and cell["difference"] for cell in short)


def test_each_model_has_its_own_score_and_the_test_is_on_the_same_observations(run_in_node):
    # The second model misses one of the three observations of the second start date in the first cell.
    sums = {
        "counts": {"first": [2, 3, 4, 5], "second": [2, 2, 4, 5]},
        "squared": {"first": [2, 12, 4, 5], "second": [8, 2, 16, 20]},
    }
    shared, scores = run_in_node(
        "statistics.js",
        "await (async () => { const shared = api.sharedSums(given);"
        " const [shown, tested] = [given, shared].map((tables) => api.sumsIn(tables, 2, [0, 1]));"
        " return [shared, api.scoresOf(shown, [0, 1], tested)]; })()",
        sums,
    )

    assert shared == {
        "counts": {"first": [2, 0, 4, 5], "second": [2, 0, 4, 5]},
        "squared": {"first": [2, 0, 4, 5], "second": [8, 0, 16, 20]},
    }
    assert scores["observations"] == 14
    assert {model["name"]: model["error"] for model in scores["models"]} == pytest.approx(
        {"first": (23 / 14) ** 0.5, "second": (46 / 13) ** 0.5}
    )


@pytest.mark.parametrize(
    "scores, text",
    [
        ({"reason": "observations", "observations": 7, "weeks": 5}, "Only 7 observations, too few to compare models"),
        (
            {"reason": "weeks", "observations": 70, "weeks": 12},
            "Not tested (12 weeks with data, the test needs 24)",
        ),
        ({"reason": "", "observations": 700, "weeks": 52}, ""),
    ],
)
def test_the_page_says_why_there_is_no_winner(run_in_node, scores, text):
    assert run_in_node("texts.js", "api.fewText(given)", scores) == text


def test_weeks_without_observations_do_not_count_for_the_test(run_in_node):
    # All 13 blocks of the year have observations, but only 23 of its weeks.
    count = numpy.zeros((CELL_COUNT, START_COUNT))
    count[:, ::2] = 5
    count[:, [0, 8, 16]] = 0
    count[1:, 1] = 5
    first = count * numpy.random.default_rng(9).uniform(0.9, 1.1, count.shape)
    cells, area = run_in_node(
        "statistics.js",
        "[api.compareModels(given.cells, given.starts), api.scoresOf(given.area)]",
        {
            "cells": _sums(count, first=first, second=2 * first),
            "area": _sums(count[0], first=first[0], second=2 * first[0]),
            "starts": START_COUNT,
        },
    )

    assert [(cell["weeks"], cell["certain"]) for cell in cells] == [(23, False)] + [(24, True)] * (CELL_COUNT - 1)
    assert (area["winner"], area["reason"], area["weeks"]) == (None, "weeks", 23)
    assert not any(model.get("range") for model in area["models"])


def test_shares_count_the_measured_squares(run_in_node):
    equator, sixty_north = 18 * 72, 30 * 72
    compared = [
        [equator, {"difference": -0.2, "certain": True}],
        [sixty_north, {"difference": 0.3, "certain": True}],
        [equator + 1, {"difference": 0.4, "certain": False}],
        [equator + 3, {"difference": -0.4, "certain": True}],
    ]

    first, second = run_in_node(
        "statistics.js",
        "api.certainShares(Object.fromEntries(given.compared), given.cells)",
        {"compared": compared, "cells": [equator, equator + 1, equator + 2, sixty_north]},
    )

    assert (first, second) == pytest.approx((1 / 3, 1 / 3))


def test_both_models_count_alike_when_they_are_swapped(run_in_node):
    generator = numpy.random.default_rng(4)
    count = numpy.full((CELL_COUNT, START_COUNT), 5.0)
    first, second = (count * generator.gamma(4, scale, count.shape) for scale in (1.0, 1.3))
    compared, swapped, colors = run_in_node(
        "statistics.js",
        "[api.compareModels(given.sums, given.start_count), api.compareModels(given.swapped, given.start_count),"
        " await import('./scales.js').then(({ CLOSER_COLORS, pixelColor }) => Object.values(CLOSER_COLORS)"
        ".flatMap(([first, second]) => first.map((color, index) => [color, second[index]].map(pixelColor))))]",
        {
            "sums": _sums(count, first=first, second=second),
            "swapped": _sums(count, second=second, first=first),
            "start_count": START_COUNT,
        },
    )

    assert [cell["difference"] for cell in swapped] == [-cell["difference"] for cell in compared]
    assert [cell["certain"] for cell in swapped] == [cell["certain"] for cell in compared]
    assert len(colors) == 4
    for pair in colors:
        assert _lightness(pair[0]) == pytest.approx(_lightness(pair[1]), abs=0.012)


def _lightness(pixel: int) -> float:
    """Lightness of a canvas pixel as it is seen (OKLab)."""
    coded = numpy.array([pixel & 255, pixel >> 8 & 255, pixel >> 16 & 255]) / 255
    linear = numpy.where(coded <= 0.04045, coded / 12.92, ((coded + 0.055) / 1.055) ** 2.4)
    cones = numpy.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    return float(numpy.cbrt(cones @ linear) @ [0.2104542553, 0.793617785, -0.0040720468])


def test_the_proof_says_whether_the_difference_is_certain_and_names_what_was_measured(run_in_node):
    models = [{"name": "one", "error": 1.0, "range": [0.9, 1.25]}, {"name": "two", "error": 1.2, "range": [1.1, 1.4]}]
    alone = [{"name": "one", "error": 1.0}, {"name": "two", "error": 1.2}]
    certain, unsure, short, nothing = run_in_node(
        "texts.js",
        "given.map((scores) => api.proofText({ label: (name) => name, period: [0, 51], area: { label: 'Whole ocean' },"
        " catalog: { layers: {}, start_dates: Array.from({ length: 52 }, () => '2024-01-03') },"
        " state: { a: 'two', b: 'one', lead: '3', layer: '15m', start: '2024-01-03' },"
        " variable: { unit: 'm/s', label: 'Current', layers: { '15m': '15m' }, mapLayer: '15m',"
        " measuredBy: [['circle', 'Drifter'], ['diamond', 'Argo float']] } }, scores))",
        [
            {"models": models, "winner": "one", "reason": "", "observations": 1234, "weeks": 52},
            {"models": models, "winner": None, "reason": "", "observations": 1234, "weeks": 52},
            {"models": alone, "winner": None, "reason": "weeks", "observations": 1234, "weeks": 5},
            None,
        ],
    )

    assert "The difference is certain." in certain and "1.100 to 1.400" in certain and "95 % range" in certain
    assert certain.index("two") < certain.index("one"), "the models keep the order of the maps"
    assert (
        "1,234 observations by drifters and Argo floats" in certain
        and "day 3" in certain
        and "--error:85.7%" in certain
    )
    assert "The difference is not certain." in unsure
    assert "ertain" not in short and "5 weeks with data, the test needs 24" in short and "95 %" not in short
    assert nothing == ""


def test_the_sources_of_the_observations_are_named_as_they_are_marked(run_in_node):
    drifters = [["circle", "Drifter"]]
    several = [["diamond", "Argo float"], *drifters]
    texts = run_in_node(
        "texts.js",
        "given.map(([count, layer, measuredBy]) => "
        "api.sourcesText(count, { state: { layer }, variable: { measuredBy } })"
        ".replaceAll('\u00a0', ' '))",
        [
            [14, "surface", several],
            [1, "0-5m", several],
            [3, "5-100m", several],
            [1, "15m", drifters],
            [0, "surface", several],
        ],
    )

    assert texts == [" from 14 instruments", " from 1 instrument", " from 3 floats", " from 1 drifter", ""]


def test_an_instrument_counts_once_in_an_area_over_a_period(run_in_node):
    rows = {"start": [0, 1, 1, 2, 2, 3], "number": [7, 7, 5, 5, 0, 9]}
    found = run_in_node(
        "statistics.js",
        "[[0, 3], [1, 2]].map((period) => api.instrumentsIn(given, period, (row) => row !== 2))",
        rows,
    )

    assert found == [[7, 5, 9], [7, 5]]


def test_instruments_are_counted_in_each_square_and_once_in_an_area(run_in_node):
    cells, starts, numbers = [4, 4, 4, 9, 9, 30], [0, 1, 1, 1, 2, 1], [7, 7, 5, 5, 0, 8]
    found = run_in_node(
        "statistics.js",
        "given.periods.map((period) => api.instrumentsOf(given.columns, period, [4, 9]))"
        ".map(({ inSquares, numbers }) => [[4, 9, 30, 31].map((cell) => inSquares[cell]), numbers])",
        {"columns": [cells, starts, numbers], "periods": [[0, 2], [2, 2]]},
    )

    assert found == [[[2, 1, 1, 0], [7, 5]], [[0, 0, 0, 0], []]]


def test_a_single_instrument_decides_nothing(run_in_node):
    generator = numpy.random.default_rng(8)
    count = numpy.full((CELL_COUNT, START_COUNT), 5.0)
    first = count * generator.uniform(0.9, 1.1, count.shape)
    known, few = [2] * CELL_COUNT, [1] + [2] * (CELL_COUNT - 1)
    unlimited, enough, limited, area, single, unknown = run_in_node(
        "statistics.js",
        "[null, given.known, given.few].map((instruments) => "
        "api.compareModels(given.cells, given.starts, undefined, instruments).map(({ certain }) => certain))"
        ".concat([2, 1, null].map((instruments) => "
        "{ const { winner, reason } = api.scoresOf(given.area, undefined, undefined, instruments);"
        " return [winner, reason]; }))",
        {
            "cells": _sums(count, first=first, second=2 * first),
            "area": _sums(count[0], first=first[0], second=2 * first[0]),
            "starts": START_COUNT,
            "known": known,
            "few": few,
        },
    )

    assert unlimited == enough == [True] * CELL_COUNT
    assert limited == [False] + [True] * (CELL_COUNT - 1)
    assert [area, single, unknown] == [["first", ""], [None, "instruments"], ["first", ""]]


def test_the_errors_of_a_square_come_from_its_single_observations(run_in_node):
    START_COUNT = 4
    random = numpy.random.default_rng(4)
    dates = random.integers(0, START_COUNT, 60)
    cells = random.integers(0, 2, 60)
    errors = random.normal(0.2, 1, 60)

    def table(values):
        sums = numpy.zeros((3, START_COUNT))
        numpy.add.at(sums, (cells, dates), values)
        return sums.ravel().tolist()

    shown, without_signs = run_in_node(
        "statistics.js",
        "[given.errors, null].map((errors) => api.cellErrors(given.squared, errors, given.count, 4, [1, 2]))",
        {"squared": table(errors**2), "errors": table(errors), "count": table(numpy.ones(60))},
    )

    assert shown[2] is None
    assert without_signs == [cell and {**cell, "direction": None} for cell in shown]
    for cell in (0, 1):
        inside = errors[(cells == cell) & (dates >= 1) & (dates <= 2)]
        assert shown[cell]["observations"] == len(inside)
        assert shown[cell]["size"] == pytest.approx(numpy.sqrt((inside**2).mean()))
        assert shown[cell]["direction"] == pytest.approx(inside.mean())


def test_the_sums_of_a_period_keep_its_last_short_block(run_in_node):
    table = numpy.arange(12)

    whole, blocks = run_in_node(
        "statistics.js",
        "[api.periodSums(given, 6, [1, 5]), api.periodSums(given, 6, [1, 5], 2)].map((sums) => Array.from(sums))",
        table.tolist(),
    )

    assert whole == [15, 45]
    assert blocks == [3, 7, 5, 15, 19, 11]


def test_the_speed_of_the_current_keeps_the_observations_without_a_time(run_in_node):
    speed, other = run_in_node(
        "data.js",
        "[[0, Number.NaN], [0, 60]].map((time) => {"
        "  try { return api.speedMatchups([{ ...given.east, time: [0, Number.NaN] }, { ...given.north, time }]); }"
        "  catch (error) { return error.message; } })",
        {
            "east": {
                "rows": 2,
                "latitude": [1, 2],
                "longitude": [3, 4],
                "observation": [3, 0],
                "errors": {"one": [0, 1]},
            },
            "north": {
                "rows": 2,
                "latitude": [1, 2],
                "longitude": [3, 4],
                "observation": [4, 1],
                "errors": {"one": [0, -1]},
            },
        },
    )

    assert speed["observation"] == [5, 1]
    assert speed["errors"] == {"one": [0, 0]}
    assert other == "The two components of the current have different observations."


def test_an_observation_without_a_time_says_so(run_in_node):
    texts = run_in_node("texts.js", "[3600, Number.NaN].map((seconds) => api.timeText(given, seconds))", "2024-11-13")

    assert texts == ["2024-11-13 01:00 UTC", "time not known"]


def test_the_line_under_a_model_says_how_far_off(run_in_node):
    lines = run_in_node(
        "texts.js",
        "given.names.map((name) => api.modelText(name, given.context, given.scores))",
        {
            "names": ["one", "two", "three", "glo12_analysis"],
            "context": {
                "state": {"lead": 9},
                "variable": {"unit": "m"},
                "models": ["one", "two"],
                "methods": {"one": "ML-based", "two": "Physics-based", "three": "ML-based"},
            },
            "scores": {"models": [{"name": "one", "error": 1.018}]},
        },
    )

    assert [line.replace("\u00a0", " ") for line in lines] == [
        "<b>1.02 m</b> error",
        "nothing measured here",
        "no forecast for day 9",
        "not a forecast",
    ]


def test_the_answer_names_a_model_only_when_the_difference_is_certain(run_in_node):
    sure = {"winner": "one", "reason": "", "observations": 1234, "weeks": 52}
    answers = run_in_node(
        "texts.js",
        "given.map((scores) => api.answerText({ label: (name) => name, period: [0, 1],"
        " catalog: { start_dates: ['2024-01-03', '2024-01-10'] },"
        " variable: { label: 'Temperature', mapDepth: 'surface' },"
        " state: { a: 'one', b: 'two', layer: 'surface', lead: 10, area: 'whole-ocean' } }, scores))",
        [
            sure,
            {**sure, "winner": None},
            {**sure, "winner": None, "reason": "weeks", "weeks": 2},
            {"winner": None, "observations": 0},
            {**sure, "winner": None, "reason": "instruments"},
        ],
    )

    certain, unsure, short, nothing, single = [re.sub("<[^>]*>", "|", answer) for answer in answers]
    assert "Surface temperature, 10 days ahead: one is closer to real measurements than two|" in certain
    assert "Past forecasts, 2024, 1,234 measurements" in certain
    assert "10 days ahead: no certain difference between one and two" in unsure and "closer" not in unsure
    assert "not tested (2 weeks with data, the test needs 24)" in short and "closer" not in short
    assert "Nothing was measured here" in nothing
    assert "only one instrument, too few to compare models" in single


def test_the_depths_go_down_from_the_surface_with_both_errors_on_one_scale(run_in_node):
    waiting, loaded = run_in_node(
        "texts.js",
        "await (async () => { const { VARIABLES } = await import('./variables.js');"
        " const context = { state: { a: 'one', b: 'two', layer: '5-100m' }, variable: VARIABLES.temperature };"
        " return [{}, given].map((scores) => api.depthsText(context, scores)); })()",
        {
            "surface": {"models": [{"name": "one", "error": 1}, {"name": "two", "error": 2}]},
            "5-100m": {"models": [{"name": "two", "error": 0.5}]},
            "300-600m": {"models": []},
        },
    )

    depths = ["Surface", "0-5\u00a0m", "5-100\u00a0m", "100-300\u00a0m", "300-600\u00a0m"]
    assert re.findall("<b>(.*?)</b>", waiting) == re.findall("<b>(.*?)</b>", loaded) == depths
    assert "width" not in waiting
    assert re.findall('class="([ab])" style="width:(.*?)%"></i><span>(.*?)<', loaded) == [
        ("a", "50.0", "1.00"),
        ("b", "100.0", "2.00"),
        ("b", "25.0", "0.50"),
    ]
    assert re.findall('value="([^"]*)" aria-pressed="true"', loaded) == ["5-100m"]
    assert loaded.count("Too few observations") == 1


def test_the_observations_of_the_numbers_say_when_they_cover_another_time_than_the_map(run_in_node):
    lines = run_in_node(
        "texts.js",
        "given.cases.map(([view, period, observations, area]) => {"
        " const [from, to] = period.map((index) => given.starts[index]);"
        " const context = { state: { view, from, to, start: given.starts[1], lead: 5 }, period: area ? [1, 1] : period,"
        " catalog: { start_dates: given.starts }, hasPeriods: !area,"
        " variable: { measuredBy: [['diamond', 'Argo float']] } };"
        " return api.basisText(context, { observations, instruments: 1 }); })",
        {
            "starts": ["2024-01-03", "2024-01-10", "2024-01-17"],
            "cases": [
                ["forecasts", [1, 1], 1, False],
                ["errors", [0, 2], 9, False],
                ["errors", [0, 2], 9, True],
                ["errors", [0, 2], 0, False],
            ],
        },
    )

    plain = [re.sub("<[^>]*>", "", line).replace("\u00a0", " ") for line in lines]
    assert plain[0] == "1 observation from 1 float"
    assert plain[1] == "9 observations from 1 float"
    assert plain[2].startswith("9 observations from 1 float, ")
    assert plain[3] == ""


def test_an_address_always_gives_a_state_that_can_be_shown(run_in_node):
    addresses = [
        {},
        {"variable": "temperature", "layer": "0-5m", "view": "forecasts", "lead": "10"},
        {"variable": "temperature", "layer": "100-300m", "view": "forecasts", "b": "glo12_analysis"},
        {"variable": "temperature", "layer": "100-300m", "view": "forecasts", "a": "xihe", "b": "glo12_analysis"},
        {"a": "glo12", "b": "glo12", "area": "-12,31,3,44", "start": "0024-01-01"},
        {"area": "baltic"},
        {"area": "toString"},
        {"view": "errors", "error": "signed"},
        {"view": "errors", "area": "-60,30,-50,30,-55,40"},
        {"area": "171,95,-172.5,4"},
        {"area": "180,0,-170,5"},
        {"area": "10,0,10,5"},
    ]
    models = [*CATALOG["models"], {"name": "xihe", "last_lead_day": 10}]
    opening, near_the_surface, half_mapped, unmapped, repaired, named, unknown, sign, drawn, across, edge, empty = (
        run_in_node(
            "state.js",
            "given.addresses.map((address) => api.validState(address, given.catalog))",
            {"addresses": addresses, "catalog": {**CATALOG, "models": models}},
        )
    )

    assert (opening["view"], opening["a"], opening["b"], opening["lead"]) == ("errors", "glonet", "glo12", 5)
    assert (opening["observations"], opening["area"], opening["start"]) == (
        "on",
        "whole-ocean",
        CATALOG["start_dates"][-1],
    )
    assert [near_the_surface[key] for key in ("view", "layer", "lead")] == ["errors", "0-5m", 5]
    assert [state["view"] for state in (half_mapped, unmapped)] == ["forecasts", "errors"]
    assert (sign["view"], sign["error"]) == ("errors", "size")
    assert (drawn["view"], drawn["area"]) == ("errors", "-60,30,-50,30,-55,40")
    assert (named["area"], unknown["area"]) == ("baltic", "whole-ocean")
    assert (repaired["a"], repaired["b"], repaired["area"]) == ("glo12", "glonet", "-12,31,3,44")
    assert [across["area"], edge["area"], empty["area"]] == ["171,4,-172.5,90", "-180,0,-170,5", "whole-ocean"]
    assert repaired["start"] == "2024-01-03"


def test_an_address_keeps_the_colours_and_the_place_of_a_map(run_in_node):
    addresses = [
        {"view": "forecasts", "colors": "-0.8,0.8", "position": "30.125,-37.5,5.507"},
        {"view": "forecasts", "colors": "24,8", "position": "30,-37"},
        {"view": "forecasts", "colors": "8"},
        {"view": "errors", "colors": "8,24"},
    ]
    states = run_in_node(
        "state.js",
        "given.addresses.map((address) => api.validState(address, given.catalog))",
        {"addresses": addresses, "catalog": CATALOG},
    )

    assert [state["colors"] for state in states] == ["-0.8,0.8", "", "", ""]
    assert [state["position"] for state in states] == ["30.125,-37.5,5.507", "", "", ""]


def test_two_maps_stand_side_by_side_unless_the_address_asks_for_the_swipe(run_in_node):
    states = run_in_node(
        "state.js",
        "given.addresses.map((address) => { const state = api.validState(address, given.catalog);"
        " return [state.maps, api.isPair(state)]; })",
        {
            "addresses": [
                {},
                {"maps": "swipe"},
                {"maps": "one"},
                {"maps": "toString"},
                {"maps": "side", "view": "errors"},
                {"maps": "swipe", "view": "closer"},
                {"maps": "side", "view": "closer"},
            ],
            "catalog": CATALOG,
        },
    )

    assert states == [
        ["side", True],
        ["swipe", False],
        ["side", True],
        ["side", True],
        ["side", True],
        ["swipe", False],
        ["side", False],
    ]


def test_the_address_keeps_the_open_card(run_in_node):
    cards = ["-39.512345,42.7,1", "", "10,95,0", "10,45", "10,45,2", "a,b,0", "10,45,0,3"]
    states = run_in_node(
        "state.js",
        "given.cards.map((card) => { const state = api.validState({ card }, given.catalog);"
        " return [state.card, api.addressOf(state).includes('card=')]; })",
        {"cards": cards, "catalog": CATALOG},
    )

    assert states == [["-39.512345,42.7,1", True], *[["", False]] * 6]


def test_an_address_always_has_a_period_in_its_order_and_the_forecasts_view_shows_one_forecast_of_it(run_in_node):
    catalog = {**CATALOG, "start_dates": ["2024-01-03", "2024-01-10", "2024-01-17"]}
    periods = run_in_node(
        "state.js",
        "given.addresses.map((address) => { const state = api.validState(address, given.catalog);"
        " return [state.from, state.to, ...api.periodOf(state, given.catalog)]; })",
        {
            "addresses": [
                {"view": "closer", "from": "2024-01-17", "to": "2024-01-10"},
                {"view": "closer", "from": "2024-01-03", "to": "2024-01-17"},
                {"view": "closer", "from": "2023-01-03", "to": "2024-01-17"},
                {"view": "forecasts", "from": "2024-01-03", "to": "2024-01-10", "start": "2024-01-17"},
                {"view": "forecasts", "start": "2024-01-10"},
                {"view": "closer", "from": "2024-01-03", "to": "2024-01-17", "area": "-12,31,3,44"},
            ],
            "catalog": catalog,
        },
    )

    assert periods == [
        ["2024-01-10", "2024-01-17", 1, 2],
        ["2024-01-03", "2024-01-17", 0, 2],
        ["2024-01-03", "2024-01-17", 0, 2],
        ["2024-01-03", "2024-01-10", 2, 2],
        ["2024-01-03", "2024-01-17", 1, 1],
        ["2024-01-03", "2024-01-17", 0, 2],
    ]


def test_a_chosen_time_moves_the_forecast_only_when_it_has_to(run_in_node):
    catalog = {"start_dates": ["2024-01-03", "2024-01-10", "2024-01-17"]}
    changes = run_in_node(
        "state.js",
        "given.cases.map(([state, period]) =>"
        " api.timeChanges({ variable: 'temperature', ...state }, period, given.catalog))",
        {
            "cases": [
                [{"view": "closer", "start": "2024-01-03"}, [1, 1]],
                [{"view": "closer", "start": "2024-01-17"}, [1, 2]],
                [{"view": "closer", "start": "2024-01-03"}, [1, 2]],
                [{"view": "forecasts", "from": "2024-01-03", "to": "2024-01-17"}, [1, 1]],
            ],
            "catalog": catalog,
        },
    )

    assert changes == [
        {"start": "2024-01-10", "from": "2024-01-10", "to": "2024-01-10"},
        {"start": "2024-01-17", "from": "2024-01-10", "to": "2024-01-17"},
        {"start": "2024-01-10", "from": "2024-01-10", "to": "2024-01-17"},
        {"start": "2024-01-10"},
    ]


def test_the_direct_choices_of_time_are_the_year_and_its_quarters(run_in_node):
    starts = ["2024-01-03", "2024-03-27", "2024-04-03", "2024-07-03", "2024-12-25"]

    choices = run_in_node("time.js", "api.periodChoices(given)", starts)

    assert choices == [
        ["All 2024", [0, 4]],
        ["Jan-Mar", [0, 1]],
        ["Apr-Apr", [2, 2]],
        ["Jul-Jul", [3, 3]],
        ["Dec-Dec", [4, 4]],
    ]


def test_the_points_are_small_and_without_a_ring_on_the_world(run_in_node):
    close, world = run_in_node("scales.js", "[0.05, 0.6].map(api.pointsAt)", None)

    assert close == {"size": 1, "hasRing": True}
    assert world["size"] < 0.5 and not world["hasRing"]


def test_the_largest_errors_come_first(run_in_node):
    errors = [[0.1, -2.5, 0.2, None, 0.3], [0.1, 0.4, -3.1, 1.2, None]]
    order = run_in_node("statistics.js", "Object.values(api.largestFirst(given))", errors)

    assert order == [2, 1, 3, 4, 0]


def test_a_new_view_keeps_the_question(run_in_node):
    question = {
        "variable": "temperature",
        "layer": "surface",
        "lead": 1,
        "area": "baltic",
        "from": "2024-01-03",
        "to": "2024-01-10",
        "start": "2024-01-10",
    }
    states = run_in_node(
        "state.js",
        "given.views.map((view) =>"
        " api.validState({ ...api.validState(given.question, given.catalog), view }, given.catalog))",
        {
            "views": ["forecasts", "errors", "closer"],
            "question": {**question, "lead": "1", "view": "errors"},
            "catalog": CATALOG,
        },
    )

    assert [state["view"] for state in states] == ["forecasts", "errors", "closer"]
    assert all({key: state[key] for key in question} == question for state in states)


def test_a_view_that_cannot_show_the_choice_says_why(run_in_node):
    reasons = run_in_node(
        "texts.js",
        "given.map(([view, variable, layer, b]) => api.missingText({ view, variable, layer, a: 'glonet', b }))",
        [
            ["forecasts", "temperature", "surface", "glo12"],
            ["forecasts", "temperature", "100-300m", "glo12"],
            ["forecasts", "temperature", "0-5m", "glo12"],
            ["errors", "temperature", "100-300m", "glo12"],
            ["errors", "current-speed", "15m", "glo12"],
            ["closer", "current-speed", "15m", "glo12"],
            ["closer", "temperature", "surface", "glo12_analysis"],
        ],
    )

    assert [bool(reason) for reason in reasons] == [False, False, True, False, False, True, True]


def test_small_errors_and_land_stand_out_from_the_empty_sea(run_in_node):
    small_errors, land, sea = run_in_node(
        "scales.js",
        "[Object.keys(api.SEA_COLORS).map((theme) => api.scaleOf('size', {}, theme, [0, 1]).colorOf(0)),"
        " ...[api.LAND_COLORS, api.SEA_COLORS].map((colors) => Object.values(colors).map(api.pixelColor))]",
        None,
    )

    for stronger in (small_errors, land):
        assert all(
            abs(_lightness(color) - _lightness(empty)) > 0.15 for color, empty in zip(stronger, sea, strict=True)
        )


def test_the_memory_of_the_page_lets_go_of_what_was_used_longest_ago(run_in_node):
    reads = run_in_node(
        "read.js",
        "await (async () => { const memory = api.createMemory(2, 4), reads = [];"
        " const read = (key) => api.once(key, async () => { reads.push(key); if (key === 'broken') throw 0; }, memory);"
        " for (const key of given) await read(key).catch(() => {});"
        " return reads; })()",
        ["a", "b", "a", "c", "a", "b", "broken", "broken"],
    )

    assert reads == ["a", "b", "c", "b", "broken", "broken"]


def test_the_year_curve_has_a_knob_on_one_forecast_and_two_ends_on_a_longer_period(run_in_node):
    curves = run_in_node(
        "time.js",
        "given.periods.map((chosen) => api.curveOf({ ...given, series: [], chosen, width: 242 }))",
        {"starts": ["2024-01-03", "2024-01-10"], "periods": [[0, 1], [1, 1]]},
    )

    assert [curve.count('<circle class="marker"') for curve in curves] == [0, 1]
    assert [curve.count('class="handle"') for curve in curves] == [2, 0]


def test_the_card_of_a_square_has_its_numbers_and_the_errors_of_its_year(run_in_node):
    card = run_in_node(
        "pictures.js",
        "(() => { const table = (value) => new Float64Array(2592 * 2).fill(value);"
        " const sums = { counts: { glonet: table(4), glo12: table(4) }, squared: { glonet: table(1), glo12: table(4) },"
        " error: { glonet: table(0), glo12: table(0) } };"
        " return api.squareDetail(given, sums, ['glonet', 'glo12'], 1300, 'NUMBERS'); })()",
        {
            "state": {"a": "glonet", "b": "glo12", "variable": "temperature", "layer": "surface", "view": "errors"},
            "catalog": {
                "start_dates": ["2024-01-03", "2024-01-10"],
                "areas": {"global": {"label": "Whole ocean", "boxes": [[-180, -90, 180, 90]]}},
                "models": [],
            },
        },
    )

    assert "NUMBERS" in card
    assert card.count('class="handle"') == 0
    assert "<svg" in card


def test_the_two_numbers_of_the_year_curve_never_touch(run_in_node):
    curves = run_in_node(
        "time.js",
        "given.map((errors) => api.curveOf({ starts: ['2024-01-03', '2024-01-10'], chosen: [0, 1], width: 242,"
        " series: [{ mark: 'a', errors }] }))",
        [[0, 1], [0.79, 0.81], [0.95, 1.2], [3, 40]],
    )

    for curve in curves:
        places = [float(place) for place in re.findall(r'y="([0-9.]+)" text-anchor="end"', curve)]
        assert places
        assert len(places) == 1 or abs(places[0] - places[1]) >= 12


def test_a_drag_on_the_year_curve_resizes_moves_or_draws_a_period(run_in_node):
    chosen = run_in_node(
        "time.js",
        "given.map(({ week, ...press }) => { const gesture = api.gestureOf({ count: 52, reach: 0.5, ...press });"
        " return [gesture.cursor, ...gesture.weeksAt(week)]; })",
        [
            {"chosen": [10, 19], "place": 10.1, "week": 5},
            {"chosen": [10, 19], "place": 19.9, "week": 30},
            {"chosen": [10, 19], "place": 19.9, "week": 4},
            {"chosen": [10, 19], "place": 15.5, "week": 18},
            {"chosen": [10, 19], "place": 15.5, "week": 51},
            {"chosen": [10, 19], "place": 15.5, "week": 0},
            {"chosen": [10, 19], "place": 30.5, "week": 25},
            {"chosen": [0, 51], "place": 30.5, "week": 35},
            {"chosen": [8, 8], "place": 8.5, "week": 12},
            {"chosen": [8, 8], "place": 20.5, "week": 24},
            {"chosen": [8, 8], "isOne": True, "place": 20.5, "week": 24},
        ],
    )

    assert chosen == [
        ["ew-resize", 5, 19],
        ["ew-resize", 10, 30],
        ["ew-resize", 4, 10],
        ["grab", 13, 22],
        ["grab", 42, 51],
        ["grab", 0, 9],
        ["crosshair", 25, 30],
        ["crosshair", 30, 35],
        ["grab", 12, 12],
        ["crosshair", 20, 24],
        ["pointer", 24, 24],
    ]


def test_the_curve_of_the_forecast_days_has_each_day_above_its_stop_of_the_slider(run_in_node):
    errors = [1 + day / 10 for day in range(10)]

    curve, empty = run_in_node(
        "time.js",
        "[api.dayCurveOf(given, 196), api.dayCurveOf([], 196)]",
        [{"mark": "a", "errors": errors}, {"mark": "b", "errors": errors[:7] + [None] * 3}],
    )

    assert curve.count("<path") == 2
    assert [curve.count(f"{position},") for position in ("M8.0", "L188.0")] == [2, 1]
    assert empty == ""


def test_the_menu_groups_models_by_kind_and_grid(run_in_node):
    models = json.loads(re.search(r">(\{.*\})<", _viewer_models_block())[1])

    kinds = run_in_node("texts.js", "given.map(api.kindText)", [models["glonet"], models["njord"], models["glo12"]])

    assert kinds == ["AI model, 1/4°", "AI model, 1/4°", "Physical model, 1/12°"]


def test_the_viewer_knows_the_grid_of_each_public_model():
    block = _viewer_models_block()
    models = json.loads(re.search(r">(\{.*\})<", block)[1])

    assert models["njord"]["label"] == "Njord"
    assert {models[name]["resolution"] for name in ("glonet", "xihe")} == {"1/4°", "1/12°"}
    assert not [name for name in models if name.endswith("_1_degree")]


def test_an_observation_without_a_source_is_a_place_of_its_own(run_in_node):
    places, source = run_in_node(
        "floats.js",
        "[api.placesOf(given), (await import('./texts.js')).instrumentText(null, null)]",
        {
            "instrument": [None, "argo", "argo", "drifter"],
            "platform": [None, "69", "69", "13"],
            "time": [None, 3600, 3600, 0],
            "depth": [None, 10, 20, 15],
            "longitude": [1, 2, 2, 3],
            "latitude": [1, 2, 2, 3],
            "observation": [0.5, 10, 20, 0.1],
            "errors": {"glonet": [0.1, 1, 2, 0.3]},
        },
    )

    assert places["floatCount"] == 1
    assert places["longitude"] == [2, 1, 3]
    assert places["errors"]["glonet"] == [1.5, 0.1, 0.3]
    assert source == "Source not known"


def test_a_map_below_the_surface_shows_the_measurements_close_to_its_depth(run_in_node):
    name, title, places = run_in_node(
        "texts.js",
        """await (async () => {
            const { VARIABLES, mapOf } = await import("./variables.js");
            const { placesOf } = await import("./floats.js");
            const context = { variable: VARIABLES.temperature, state: { layer: "5-100m" } };
            const map = mapOf(context.variable, "5-100m");
            return [map.name, api.mapText(context), placesOf(given, map.depth)];
        })()""",
        {
            "instrument": ["argo", "argo", "argo", "drifter"],
            "platform": ["69", "69", "70", "13"],
            "time": [3600, 3600, 0, 0],
            "depth": [80, 95, 40, 15],
            "longitude": [2, 2, 3, 4],
            "latitude": [2, 2, 3, 4],
            "observation": [10, 20, 30, 40],
            "errors": {"glonet": [1, 2, 3, 4]},
        },
    )

    assert name == "sea_water_potential_temperature_92m"
    assert title == "Temperature at 92\u00a0m"
    assert (places["observation"], places["errors"]["glonet"], places["floatCount"]) == ([20], [2], 1)


def test_a_profile_shows_no_forecast_below_the_last_level_of_a_model(run_in_node):
    values = run_in_node(
        "floats.js",
        "[0, 1].map((row) => api.valuesAt(given, row, ['glonet', 'langya'], [Infinity, 541.1])"
        ".map((value) => value || null))",
        {"observation": [10, 8], "depth": [500, 580], "errors": {"glonet": [1, 2], "langya": [-1, -2]}},
    )

    assert values == [[10, 11, 9], [8, 10, None]]


def test_the_speed_of_a_current_comes_from_both_components(run_in_node):
    observed = {"eastward": [0.3, -0.6], "northward": [0.4, 0.8]}
    errors = {"eastward": [0.3, 0.6], "northward": [0.4, -0.8]}
    components = [
        {
            "rows": 2,
            "latitude": [1, 2],
            "longitude": [3, 4],
            "time": [5, 6],
            "observation": observed[name],
            "errors": {"glonet": errors[name], "glo12": None},
        }
        for name in ("eastward", "northward")
    ]
    speeds = run_in_node("data.js", "api.speedMatchups(given)", components)
    numpy.testing.assert_allclose(speeds["observation"], [0.5, 1.0])
    numpy.testing.assert_allclose(speeds["errors"]["glonet"], [0.5, -1.0])
    assert "glo12" not in speeds["errors"]

    moved = [components[0], {**components[1], "time": [5, 7]}]
    with pytest.raises(subprocess.CalledProcessError):
        run_in_node("data.js", "api.speedMatchups(given)", moved)


def test_the_speed_map_keeps_the_land_and_the_values_of_each_cell(run_in_node):
    speeds = run_in_node(
        "data.js",
        """await (async () => {
            const tilesOf = (values) => new Map([[0, Uint16Array.from(values)]]);
            const fieldOf = (values) => ({ scale: 0.1, offset: -1, levels: [{ columns: 3, tiles: tilesOf(values) }] });
            const speed = api.speedField(given.map(fieldOf));
            const steps = await speed.levels[0].read(null, { row: 0, column: 0, number: 0 });
            return [...steps].map((step) => (step === 65535 ? null : step * speed.scale + speed.offset));
        })()""",
        [[13, 65535, 4], [14, 3, 2]],
    )
    assert speeds[1] is None
    numpy.testing.assert_allclose([speeds[0], speeds[2]], [0.5, 1.0], atol=1e-4)


def test_a_week_under_a_moving_hand_reads_one_coarse_tile_for_each_map(run_in_node):
    weeks, tiles = run_in_node(
        "pictures.js",
        """await (async () => {
            const createImageData = (columns, rows) => ({ data: new Uint8Array(4 * columns * rows) });
            const getContext = () => ({ createImageData, putImageData: () => {} });
            globalThis.document = { createElement: () => ({ getContext }) };
            const tiles = [];
            globalThis.fetch = async (address) => {
              if (address.endsWith("manifest.json")) return new Response(JSON.stringify(given.manifest));
              if (address.endsWith(".zarray")) return new Response(JSON.stringify({ chunks: [1, 1, 180, 360] }));
              tiles.push(address.split(".zarr/")[1]);
              return new Response(null, { status: 404 });
            };
            const { VARIABLES } = await import("./variables.js");
            const context = { variable: VARIABLES.temperature, theme: "light", models: ["glonet", "glo12"] };
            const state = { a: "glonet", b: "glo12", layer: "surface", lead: 5, colors: "0,30" };
            const weekOf = (start) => api.coarseMaps({ ...context, state: { ...state, start } });
            const countOf = (map) => map.images(0.1, [-180, -90, 180, 90]).length;
            const weeks = [];
            for (const start of given.starts) weeks.push((await weekOf(start))?.map(countOf) || null);
            return [weeks, tiles];
        })()""",
        {
            "starts": ["2024-01-10", "2024-01-17"],
            "manifest": {
                "variables": {"sea_water_potential_temperature": {"scale_factor": 0.001, "add_offset": 0}},
                "start_dates": ["2024-01-03", "2024-01-10"],
                "lead_days": [1, 5],
                "bounds": {"minimum_longitude": -180, "minimum_latitude": -90},
                "levels": [
                    {"level": level, "latitude_size": 720 // 2**level, "longitude_size": 1440 // 2**level}
                    for level in range(3)
                ],
            },
        },
    )

    assert weeks == [[1, 1], None]
    assert tiles == ["level/2/sea_water_potential_temperature/1.1.0.0"] * 2


def test_a_period_has_its_year_once_unless_it_covers_two(run_in_node):
    periods = run_in_node(
        "texts.js",
        "given.periods.map((period) => api.periodText({ catalog: { start_dates: given.starts }, period }))",
        {"starts": ["2024-01-03", "2024-01-10", "2025-01-01", "2025-01-08"], "periods": [[0, 1], [1, 2], [1, 1]]},
    )

    assert periods == ["3 Jan to 10 Jan 2024", "10 Jan 2024 to 1 Jan 2025", "forecast from 10 Jan 2024"]


def test_a_title_has_the_depth_and_the_day_with_its_year(run_in_node):
    titles = run_in_node(
        "texts.js",
        "await (async () => { const { VARIABLES } = await import('./variables.js');"
        " return given.map((state) => api.titleOf({ state, variable: VARIABLES[state.variable],"
        " area: { label: 'Whole ocean' } })); })()",
        [
            {"variable": name, "view": "forecasts", "layer": layer, "start": "2024-12-25", "lead": lead}
            for name, layer, lead in [
                ("salinity", "0-5m", 7),
                ("salinity", "0-5m", 8),
                ("eastward-current", "15m", 10),
                ("sea-level", "surface", 1),
            ]
        ],
    )

    assert [title.replace("\u00a0", " ") for title in titles] == [
        "Salinity, 0-5 m, Whole ocean, 31 Dec 2024",
        "Salinity, 0-5 m, Whole ocean, 1 Jan 2025",
        "Eastward current, 15 m, Whole ocean, 3 Jan 2025",
        "Sea level, Whole ocean, 25 Dec 2024",
    ]


def test_cells_of_a_box_hold_the_positions_inside_it(run_in_node):
    cells, number, box = run_in_node(
        "variables.js",
        "[api.areaOf(given.area, given.catalog).cells, api.cellNumber(-47, 22), api.cellBox(1610)]",
        {"area": "-50,20,-40,25", "catalog": CATALOG},
    )

    assert cells == [1610, 1611]
    assert number == 1610
    assert box == [-50, 20, -45, 25]
    assert run_in_node("variables.js", "api.cellsInBox(given)", [-48, 21, -44, 25]) == [1610, 1611]


def test_a_drawn_area_holds_what_is_inside_its_corners(run_in_node):
    cells, cut_cells, outlines, inside = run_in_node(
        "variables.js",
        "((area) => [area.cells.map(api.cellBox), area.cutCells.map(api.cellBox), area.outlines,"
        " given.positions.map(([x, y]) => api.isInArea(area, x, y))])"
        "(api.areaOf(given.area, given.catalog))",
        {"area": "-60,30,-50,30,-60,40", "positions": [[-59, 31], [-51, 39], [-61, 31]], "catalog": CATALOG},
    )

    assert cells == [[-60, 30, -55, 35], *cut_cells]
    assert cut_cells == [[-55, 30, -50, 35], [-60, 35, -55, 40]]
    assert outlines == [[[-60, 30], [-50, 30], [-60, 40]]]
    assert inside == [True, False, False]


def test_a_box_between_the_cell_edges_keeps_its_shape(run_in_node):
    cells, outlines, inside = run_in_node(
        "variables.js",
        "((area) => [area.cells, area.outlines, given.positions.map(([x, y]) => api.isInArea(area, x, y))])"
        "(api.areaOf(given.area, given.catalog))",
        {"area": "171,1,-172,4", "positions": [[172, 2], [-173, 2], [170.5, 2], [172, 4.5]], "catalog": CATALOG},
    )

    assert len(cells) == 4
    assert outlines == [
        [[171, 1], [180, 1], [180, 4], [171, 4]],
        [[-180, 1], [-172, 1], [-172, 4], [-180, 4]],
    ]
    assert inside == [True, True, False, False]


def test_only_the_cells_under_the_edge_of_a_shape_are_cut(run_in_node):
    cells, cut_cells = run_in_node(
        "variables.js",
        "((area) => [area.cells, area.cutCells])(api.areaOf(given.area, given.catalog))",
        {"area": "-9,1,-1,1,-1,15,-9,15", "catalog": CATALOG},
    )

    assert len(cells) == 6
    assert cut_cells == cells
    assert run_in_node("variables.js", "api.areaOf('0,0,20,0,20,20,0,20', given).cutCells", CATALOG) == []


FILES_OF_A_FOLDER = """
          globalThis.fetch = async (address, { headers } = {}) => {
            const place = address.split("/viewer-v2/")[1].split("/").slice(1).join("/");
            const [start, end] = headers?.Range.match(/[0-9]+/g).map(Number) || [0, Infinity];
            return new Response(readFileSync(`${given.folder}/${place}`).subarray(start, end + 1));
          };"""


def _build_errors(tmp_path):
    matchups = _matchups(tmp_path / "matchups")
    with ThreadPoolExecutor(1) as executor:
        build_yearly_errors(matchups, tmp_path, executor)
        build_position_errors(matchups, tmp_path / "positions", executor)
    return json.loads((tmp_path / "catalog.json").read_text())


def test_a_large_square_shows_the_measurements_of_the_period(tmp_path, run_in_node):
    catalog = _build_errors(tmp_path)
    measurements = run_in_node(
        "data.js",
        "await (async () => {"
        + FILES_OF_A_FOLDER
        + """
          const variable = { name: given.variable };
        const context = { ...given, variable, state: { layer: "0-5m", lead: 1 }, period: [1, 1] };
          const { errors, ...places } = await api.loadMeasurements(context, ["glonet", "langya"], given.cells);
          return Object.entries({ ...places, ...errors }).map(([name, values]) => [name, ...values]);
        })()""",
        {"folder": str(tmp_path), "catalog": catalog, "variable": VARIABLE, "cells": [28 * 72 + 38]},
    )

    assert measurements == [
        ["longitude", 12.5],
        ["latitude", 52.5],
        ["start", 1],
        ["count", 1],
        ["glonet", 0.2],
        ["langya", 0.4],
    ]


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ("11,51,14,51,14,54", [1, 1]),
        ("11,51,14,51,11,53.5", [0, 0]),
        ("11,53,14,54", [0, 0]),
        ("10,50,15,55", [1, 1]),
    ],
)
def test_a_drawn_area_has_the_errors_of_the_observations_inside(tmp_path, run_in_node, shape, expected):
    catalog = _build_errors(tmp_path)
    sums = run_in_node(
        "data.js",
        "await (async () => {"
        + FILES_OF_A_FOLDER
        + """
          const { areaOf } = await import("./variables.js");
          const { columnSums } = await import("./statistics.js");
          const area = areaOf(given.shape, given.catalog);
          const variable = { name: given.variable };
          const context = { catalog: given.catalog, variable, area, state: { layer: "0-5m", lead: 1 } };
          const { counts, squared } = await api.loadAreaSums(context, ["glonet", "langya"]);
          return [counts.glonet, squared.glonet, squared.langya].map((table) => [...columnSums(table, 2, area.cells)]);
        })()""",
        {"folder": str(tmp_path), "shape": shape, "catalog": catalog, "variable": VARIABLE},
    )

    assert sums[0] == expected
    assert sums[1] == pytest.approx([0.2**2 * count for count in expected], rel=0.01)
    assert sums[2] == pytest.approx([0.4**2 * count for count in expected], rel=0.01)


def test_a_box_can_cross_the_date_line(run_in_node):
    crossing = run_in_node(
        "variables.js",
        "api.areaOf(given.area, given.catalog).cells.map(api.cellBox)",
        {"area": "170,0,-175,5", "catalog": CATALOG},
    )

    assert crossing == [[-180, 0, -175, 5], [170, 0, 175, 5], [175, 0, 180, 5]]


def test_the_line_around_an_area_has_no_side_between_its_cells(run_in_node):
    lines = run_in_node("variables.js", "api.edgesOf({ cells: given })", [1610, 1611])

    assert len(lines) == 6
    assert [[-45, 20], [-45, 25]] not in lines


def test_neighbours_in_a_row_of_cells_make_one_box(run_in_node):
    boxes = run_in_node("variables.js", "api.rowsOf(given)", [1609, 1610, 1611, 1613, 1655, 1656])

    assert boxes == [[-55, 20, -40, 25], [-35, 20, -30, 25], [175, 20, 180, 25], [-180, 25, -175, 30]]


def test_the_land_seen_from_far_has_no_corners_close_together(run_in_node):
    corners = [[0, 0], [0.1, 0], [0.6, 0], [0.7, 0.9], [180, 5], [180, 5.1], [0.6, 0.1]]

    kept = run_in_node(
        "land.js",
        "given.steps.map((step) => api.thinned(given.corners, step))",
        {"steps": [0, 0.5], "corners": corners},
    )

    assert kept == [corners, [corner for corner in corners if corner != [0.1, 0]]]


def test_the_box_around_an_area_can_go_over_the_date_line(run_in_node):
    boxes = run_in_node(
        "variables.js",
        "given.map(api.boxAround)",
        [[[160, -10, 180, 0], [-180, -20, -170, 0]], [[-20, 0, 0, 10], [0, 0, 20, 10]], [[-180, -90, 180, 90]]],
    )

    assert boxes == [[160, -20, 190, 0], [-20, 0, 20, 10], [-180, -90, 180, 90]]


def test_the_colours_fit_the_area_unless_it_is_a_small_part_of_the_screen(run_in_node):
    parts = run_in_node(
        "variables.js",
        "given.screens.map((boxes) => api.partInside(boxes, given.area))",
        {"area": {"boxes": [[0, 0, 20, 10]]}, "screens": [[[10, 0, 40, 10]], [[-180, -90, 180, 90]]]},
    )

    assert parts == [[[10, 0, 20, 10]], [[-180, -90, 180, 90]]]


@pytest.mark.parametrize(
    "place, reach, expected",
    [
        ([22, -38], 1, "agulhas"),
        ([-30, -30], 1, "south-atlantic"),
        ([20, 58], 1, "baltic"),
        ([4, 58], 1, "north-atlantic"),
        ([4, 58], 40, "baltic"),
        ([0, -89], 1, "southern-ocean"),
    ],
)
def test_the_smallest_area_under_the_pointer_is_chosen_and_a_small_one_is_easier_to_reach(
    run_in_node, place, reach, expected
):
    chosen = run_in_node(
        "variables.js",
        "api.areaAt(Object.keys(api.areasOf(given.catalog)).filter((name) => name !== 'whole-ocean')"
        ".map((name) => ({ name, ...api.areaOf(name, given.catalog) }))"
        ".sort((one, other) => one.cells.length - other.cells.length), given.place, given.reach)?.name",
        {"catalog": CATALOG, "place": place, "reach": reach},
    )

    assert chosen == expected


def test_the_areas_of_the_page_share_the_whole_ocean(run_in_node):
    cells = run_in_node(
        "variables.js",
        "Object.fromEntries(Object.keys(api.areasOf(given)).map((name) => [name, api.areaOf(name, given).cells]))",
        CATALOG,
    )
    parts = [cell for name in AREAS for cell in cells[name]]

    assert list(cells) == ["whole-ocean", *AREAS, "gulf-stream", "kuroshio", "agulhas"]
    assert cells["whole-ocean"] == list(range(36 * 72))
    assert len(parts) == len(set(parts))
    for name, area in AREAS.items():
        expected = [cell for cell in range(36 * 72) if _is_in_boxes(cell, area["boxes"])]
        assert cells[name] == expected


def _is_in_boxes(cell: int, boxes: list) -> bool:
    longitude, latitude = cell % 72 * 5 - 177.5, cell // 72 * 5 - 87.5
    return any(west < longitude < east and south < latitude < north for west, south, east, north in boxes)


def test_the_legend_has_round_values_and_a_tip_where_values_go_beyond_the_colours(run_in_node):
    legend = run_in_node(
        "legend.js",
        "api.legendOf({ title: 'Salinity',"
        " scale: { minimum: 33.1, maximum: 36.2, gradient: 'ramp', endColors: ['low', 'high'] },"
        " isBeyond: [false, true], marks: [['diamond', 'Argo float'], ['patch', 'Land', 'grey']] })",
        None,
    )

    assert re.findall(r'%">(\d+)<', legend) == ["34", "35", "36"]
    assert "background: low" not in legend and "background: high" in legend
    assert '<i class="diamond"></i>Argo float' in legend
    assert '<i class="patch" style="background-color: grey"></i>Land' in legend


def test_the_legend_of_two_models_shows_who_is_closer_and_whether_it_is_certain(run_in_node):
    legend = run_in_node(
        "legend.js",
        "api.legendOf({ pairs: [['GLONET', 'blue', 'pale'], ['GLO12', 'red', 'pink']], marks: [['patch', 'None']] })",
        None,
    )

    assert re.findall(r"<th>(.*?)</th>", legend) == ["certain", "not certain", "GLONET closer", "GLO12 closer"]
    assert re.findall(r"background: (\w+)", legend) == ["blue", "pale", "red", "pink"]
    assert "None" in legend


def test_the_help_tells_the_share_of_certain_squares_only_when_there_is_one(run_in_node):
    with_shares, without = run_in_node(
        "texts.js",
        "[[0.1, 0.25], []].map((shares) => api.helpOf({ state: { view: 'closer', a: 'first', b: 'second' },"
        " variable: {}, area: { label: 'Whole ocean' }, label: (name) => name.toUpperCase() }, shares))",
        None,
    )

    assert "FIRST is closer for certain in 10 %" in with_shares.replace("\u00a0", " ")
    assert "SECOND in 25 %" in with_shares.replace("\u00a0", " ")
    assert "for certain" not in without


def test_the_layers_have_the_names_of_the_score_table(run_in_node):
    variables = run_in_node("variables.js", "api.VARIABLES", {})

    names = {layer for variable in variables.values() for layer in variable["layers"]}
    assert names == {"surface", "0-5m", "5-100m", "100-300m", "300-600m", "15m"}


SEA_LEVEL = "sea_surface_height_above_geoid"
TEMPERATURE = "sea_water_potential_temperature"
PUBLISHED_CATALOG = {
    **CATALOG,
    "region": "global",
    "layers": {
        SEA_LEVEL: {
            "surface": {
                "lead_days": [1, 5],
                "published": {
                    "glonet": [{"count": 9, "error": 0.05}, {"count": 9, "error": 0.07}],
                    "glo12": [{"count": 9, "error": 0.06}, {"count": 9, "error": 0.08}],
                    "langya": [{"count": 9, "error": 0.09}],
                },
            }
        },
        TEMPERATURE: {
            "100-300m": {"lead_days": [1, 5], "published": {"glonet": [{"count": 9, "error": 0.9}] * 2}},
            "surface": {"lead_days": [1, 5], "published": {}},
        },
    },
}


LAST_WEEK = len(PUBLISHED_CATALOG["start_dates"]) - 1


def _score(model: str, value: float, **changes) -> dict:
    score = {"region": "global", "model": model, "standardName": SEA_LEVEL, "depth": "Surface", "leadDay": "1"}
    return {**score, "value": value, **changes}


def test_a_score_opens_the_view_that_shows_it(run_in_node):
    scores = [
        _score("glonet", 0.050000004),
        _score("glo12", 0.08, leadDay="5"),
        _score("glonet", 0.9, standardName=TEMPERATURE, depth="100-300m"),
    ]
    addresses = run_in_node(
        "score-links.js",
        "given.scores.map((score) => api.scoreAddress(given.catalog, score))",
        {"scores": scores, "catalog": PUBLISHED_CATALOG},
    )
    pages, hashes = zip(*(address.split("#") for address in addresses))
    states = [dict(parse_qsl(text)) for text in hashes]
    shown = run_in_node(
        "state.js",
        "given.states.map((state) => api.addressOf(api.validState(state, given.catalog)).slice(1))",
        {"states": states, "catalog": PUBLISHED_CATALOG},
    )

    assert set(pages) == {"viewer/"}
    assert shown == list(hashes)
    assert [(state["variable"], state["layer"], state["lead"], state["a"], state["b"]) for state in states] == [
        ("sea-level", "surface", "1", "glonet", "glo12"),
        ("sea-level", "surface", "5", "glo12", "glonet"),
        ("temperature", "100-300m", "1", "glonet", "glo12"),
    ]
    assert {state["view"] for state in states} == {"errors"}


def test_a_score_keeps_the_model_it_is_compared_with(run_in_node):
    models = [*CATALOG["models"], {"name": "wenhai", "last_lead_day": 10}]
    address = run_in_node(
        "score-links.js",
        "api.scoreAddress(given.catalog, given.score)",
        {"score": _score("glonet", 0.05, baseline="wenhai"), "catalog": {**PUBLISHED_CATALOG, "models": models}},
    )

    assert dict(parse_qsl(address.split("#")[1]))["b"] == "wenhai"


def test_only_a_published_error_leads_to_the_score_table(run_in_node):
    state = {"area": "whole-ocean", "layer": "surface", "lead": 1, "a": "glonet", "b": "glo12"}
    cases = [
        [state, "year", 0.05],
        [state, "year", 0.06],
        [state, "week", 0.05],
        [{**state, "area": "baltic"}, "year", 0.05],
    ]
    addresses = run_in_node(
        "score-links.js",
        """given.cases.map(([state, period, error]) => api.cellAddress({
            state, variable: { name: given.name }, catalog: given.catalog,
            period: [0, period === "year" ? given.catalog.start_dates.length - 1 : 0],
        }, "glonet", error))""",
        {"cases": cases, "name": SEA_LEVEL, "catalog": PUBLISHED_CATALOG},
    )

    page, section = addresses[0].split("#")
    assert section == "comparison-to-observations"
    assert dict(parse_qsl(page.split("?")[1])) == {
        "lead_days": "all",
        "baseline": "glo12",
        "cell": f"glonet,surface,{SEA_LEVEL},1",
    }
    assert addresses[1:] == ["", "", ""]


def test_the_year_of_the_whole_ocean_shows_the_error_of_the_catalog(run_in_node):
    shown = run_in_node(
        "score-links.js",
        """given.cases.map(([area, last, error]) => api.withPublishedErrors({
            state: { area, layer: "surface", lead: 1 }, variable: { name: given.name }, catalog: given.catalog,
            period: [0, last],
        }, { models: [{ name: "glonet", error }] }).models[0].error)""",
        {
            "cases": [["whole-ocean", LAST_WEEK, 0.0501], ["whole-ocean", LAST_WEEK, 0.06], ["whole-ocean", 0, 0.0501]]
            + [["baltic", LAST_WEEK, 0.0501]],
            "name": SEA_LEVEL,
            "catalog": PUBLISHED_CATALOG,
        },
    )

    assert shown == [0.05, 0.06, 0.0501, 0.0501]


def test_a_score_that_the_viewer_does_not_have_gets_no_link(run_in_node):
    scores = [
        _score("glonet", 0.0501),
        _score("glonet_1_degree", 0.05),
        _score("glonet", 0.05, region="ibi"),
        _score("glonet", 0.05, depth="15m"),
        _score("glonet", 0.05, standardName="ocean_mixed_layer_thickness"),
        _score("langya", 0.09, leadDay="5"),
        _score("glonet", 0.07, leadDay="8"),
    ]

    addresses = run_in_node(
        "score-links.js",
        "given.scores.map((score) => api.scoreAddress(given.catalog, score))",
        {"scores": scores, "catalog": PUBLISHED_CATALOG},
    )

    assert addresses == [""] * len(scores)
