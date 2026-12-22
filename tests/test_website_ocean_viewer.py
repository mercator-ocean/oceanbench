# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qsl

import numpy
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))

from helpers.ocean_areas import AREAS  # noqa: E402

VIEWER_DIRECTORY = Path(__file__).resolve().parents[1] / "website" / "ocean-viewer"
START_COUNT = 52
CELL_COUNT = 40
CATALOG = {
    "start_dates": ["2024-01-03", "2024-01-10"],
    "models": [{"name": "glonet", "last_lead_day": 10}, {"name": "glo12", "last_lead_day": 10}],
    "layers": {
        "sea_surface_height_above_geoid": {"surface": {"lead_days": [1, 5, 10]}},
        "sea_water_potential_temperature": {"surface": {"lead_days": [1, 5]}, "100-300m": {"lead_days": [1, 5]}},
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
        "api.compareModels(given.first, given.second, given.count, given.start_count)",
        {
            "first": first.ravel().tolist(),
            "second": second.ravel().tolist(),
            "count": count.ravel().tolist(),
            "start_count": START_COUNT,
        },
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
        "api.rankModels(given.squared, given.counts)",
        {"squared": {"worse": [8] * START_COUNT, "better": [2] * START_COUNT}, "counts": counts},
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
        "api.rankModels(given.squared, given.counts)",
        {
            "squared": {"first": first.tolist(), "second": second.tolist(), "alike": alike.tolist()},
            "counts": count.tolist(),
        },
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
        " const cut = (values) => (index === 1 ? values.slice(given.first, given.last + 1) : values);"
        " return api.scoresOf({ worse: cut(given.worse), better: cut(given.better) }, cut(given.counts), period); })",
        {
            "worse": worse.tolist(),
            "better": better.tolist(),
            "counts": counts.tolist(),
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
    given = [table.ravel().tolist() for table in (first, second, count)]
    cut = [table[:, 8:40].ravel().tolist() for table in (first, second, count)]
    of_period, alone, short = run_in_node(
        "statistics.js",
        "[api.compareModels(...given.whole, given.starts, [8, 39]), api.compareModels(...given.cut, 32),"
        " api.compareModels(...given.whole, given.starts, [8, 19])]",
        {"whole": given, "cut": cut, "starts": START_COUNT},
    )

    assert of_period == alone
    assert any(cell["certain"] for cell in of_period)
    assert all(cell["probability"] is None and not cell["certain"] and cell["difference"] for cell in short)


@pytest.mark.parametrize(
    "scores, text",
    [
        ({"reason": "observations", "observations": 7, "weeks": 5}, "Only 7 observations: too few to compare models."),
        (
            {"reason": "weeks", "observations": 70, "weeks": 12},
            "Observations in only 12 weeks: too few to name a winner.",
        ),
        ({"reason": "", "observations": 700, "weeks": 52}, ""),
    ],
)
def test_the_page_says_why_there_is_no_winner(run_in_node, scores, text):
    assert run_in_node("texts.js", "api.fewText(given)", scores) == text


def test_both_models_count_alike_when_they_are_swapped(run_in_node):
    generator = numpy.random.default_rng(4)
    count = numpy.full((CELL_COUNT, START_COUNT), 5.0)
    first, second = (count * generator.gamma(4, scale, count.shape) for scale in (1.0, 1.3))
    compared, swapped, colours = run_in_node(
        "statistics.js",
        "[api.compareModels(given.first, given.second, given.count, given.start_count),"
        " api.compareModels(given.second, given.first, given.count, given.start_count),"
        " await (async () => { const { scaleOf } = await import('./scales.js');"
        " return ['light', 'dark'].flatMap((theme) => { const { colorOf } = scaleOf('closer', {}, theme);"
        " return [0.01, 0.1, 0.2, 0.3].map((by) => [colorOf(-by), colorOf(by)]); }); })()]",
        {
            "first": first.ravel().tolist(),
            "second": second.ravel().tolist(),
            "count": count.ravel().tolist(),
            "start_count": START_COUNT,
        },
    )

    assert [cell["difference"] for cell in swapped] == [-cell["difference"] for cell in compared]
    assert [cell["certain"] for cell in swapped] == [cell["certain"] for cell in compared]
    for pair in colours:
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


def test_a_sentence_with_a_winner_tells_when_few_squares_are_certain(run_in_node):
    sentences = run_in_node(
        "texts.js",
        "given.squares.map((squares) => api.sentenceOf("
        "{ ...given.context, label: (name) => name }, given.scores, squares))",
        {
            "context": {
                "state": {"a": "one", "b": "two", "lead": 5},
                "catalog": {"start_dates": ["2024-01-03", "2024-01-10"]},
                "period": [0, 1],
                "area": {"label": "Whole ocean", "cells": [0, 1, 2]},
                "models": ["one", "two"],
            },
            "scores": {"observations": 780, "winner": "one"},
            "squares": [
                [{"certain": False}, {"certain": False}, None],
                [{"certain": True}, {"certain": False}, {"certain": False}],
                [{"certain": True}, {"certain": True}, {"certain": False}],
            ],
        },
    )

    start = "one is closer to the measurements on day 5 in the whole ocean, all 2024."
    assert sentences == [
        f"{start} None of its 2 squares is certain on its own.",
        f"{start} Only 1 of its 3 squares is certain on its own.",
        start,
    ]


def test_a_place_with_few_certain_squares_offers_the_whole_world(run_in_node):
    offers = run_in_node(
        "texts.js",
        "given.map((one) => api.worldOffer(one, Array(20).fill({ certain: one.certain }))?.changes || null)",
        [
            {"state": {"view": view, "area": area}, "area": {"cells": list(range(20))}, "certain": certain}
            for view, area, certain in [
                ("closer", "agulhas", False),
                ("closer", "agulhas", True),
                ("closer", "whole-ocean", False),
                ("forecasts", "agulhas", False),
            ]
        ],
    )

    assert offers == [{"area": "whole-ocean", "position": ""}, None, None, None]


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


def test_the_line_under_a_model_says_what_it_is_and_how_far_off(run_in_node):
    lines = run_in_node(
        "texts.js",
        "given.names.map((name) => api.modelText(name, given.context, given.scores))",
        {
            "names": ["one", "two", "three", "glo12_analysis"],
            "context": {
                "state": {"lead": 9},
                "variable": {"digits": 2, "unit": "m"},
                "models": ["one", "two"],
                "methods": {"one": "ML-based", "two": "Physics-based", "three": "ML-based"},
            },
            "scores": {"models": [{"name": "one", "error": 1.018}]},
        },
    )

    assert [line.replace("\u00a0", " ") for line in lines] == [
        "AI, off by 1.02 m",
        "physics, nothing measured here",
        "AI, no forecast for day 9",
        "not a forecast",
    ]


def test_the_number_of_a_model_comes_with_its_area_and_its_observations(run_in_node):
    context = {"area": {"label": "Indian Ocean, north of 45 S"}, "models": ["one"]}

    lines = run_in_node(
        "texts.js",
        "given.cases.map(([name, scores]) => api.basisOf(name, given.context, scores))",
        {"context": context, "cases": [["one", {"observations": 1}], ["two", {"observations": 1}], ["one", None]]},
    )

    assert lines == ["Indian Ocean, <b>1</b><span> observation</span>", "", ""]


def test_an_address_always_gives_a_state_that_can_be_shown(run_in_node):
    addresses = [
        {},
        {"variable": "temperature", "layer": "100-300m", "view": "date", "dateMap": "side", "lead": "10"},
        {"a": "glo12", "b": "glo12", "area": "-12,31,3,44", "cell": "9999", "start": "0024-01-01"},
        {"view": "date", "dateMap": "difference"},
        {"area": "baltic"},
        {"area": "toString"},
        {"view": "year", "yearMap": "bias"},
        {"view": "errors", "area": "-60,30,-50,30,-55,40"},
        {"area": "171,95,-172.5,4"},
        {"area": "180,0,-170,5"},
        {"area": "10,0,10,5"},
    ]
    opening, below_the_surface, repaired, removed, named, unknown, sign, drawn, across, edge, empty = run_in_node(
        "state.js",
        "given.addresses.map((address) => api.validState(address, given.catalog))",
        {"addresses": addresses, "catalog": CATALOG},
    )

    assert (opening["view"], opening["a"], opening["b"], opening["lead"]) == ("forecasts", "glonet", "glo12", 5)
    assert (opening["observations"], opening["area"], opening["start"]) == ("on", "agulhas", CATALOG["start_dates"][-1])
    assert [below_the_surface[key] for key in ("view", "layer", "lead")] == ["forecasts", "surface", 5]
    assert removed["view"] == "forecasts"
    assert [sign[key] for key in ("view", "observations")] == ["forecasts", "on"]
    assert (drawn["view"], drawn["area"]) == ("forecasts", "-60,30,-50,30,-55,40")
    assert (named["area"], unknown["area"]) == ("baltic", "whole-ocean")
    assert (repaired["a"], repaired["b"], repaired["area"]) == ("glo12", "glonet", "-12,31,3,44")
    assert [across["area"], edge["area"], empty["area"]] == ["171,4,-172.5,90", "-180,0,-170,5", "whole-ocean"]
    assert repaired["start"] == "2024-01-03"


def test_an_old_link_to_the_errors_opens_the_forecasts_with_the_points(run_in_node):
    states = run_in_node(
        "state.js",
        "given.addresses.map((address) => api.validState(address, given.catalog))",
        {
            "addresses": [
                {"view": "errors", "variable": "sea-level", "area": "baltic", "observations": "off"},
                {"view": "errors", "time": "year", "errors": "typical"},
                {"view": "year", "yearMap": "closer"},
            ],
            "catalog": CATALOG,
        },
    )

    assert [state["view"] for state in states] == ["forecasts", "forecasts", "closer"]
    assert (states[0]["variable"], states[0]["area"], states[0]["observations"]) == ("sea-level", "baltic", "on")
    assert not {"time", "errors", "yearMap"} & set(states[1])


def test_two_maps_stand_side_by_side_unless_the_address_asks_for_the_swipe_or_one_model(run_in_node):
    states = run_in_node(
        "state.js",
        "given.addresses.map((address) => { const state = api.validState(address, given.catalog);"
        " return [state.maps, api.isPair(state), api.isAlone(state)]; })",
        {
            "addresses": [
                {},
                {"maps": "swipe"},
                {"maps": "one"},
                {"maps": "toString"},
                {"maps": "side", "view": "difference"},
                {"maps": "one", "view": "closer"},
            ],
            "catalog": CATALOG,
        },
    )

    assert states == [
        ["side", True, False],
        ["swipe", False, False],
        ["one", False, True],
        ["side", True, False],
        ["side", False, False],
        ["one", False, False],
    ]


def test_a_period_keeps_its_order_and_the_whole_year_has_none(run_in_node):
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
            ],
            "catalog": catalog,
        },
    )

    assert periods == [
        ["2024-01-10", "2024-01-17", 1, 2],
        ["", "", 0, 2],
        ["", "", 0, 2],
        ["2024-01-03", "2024-01-10", 2, 2],
    ]


def test_the_points_are_small_on_the_world_and_all_come_back_close_up(run_in_node):
    close, usual, world = run_in_node("scales.js", "[0.0125, 0.05, 0.6].map(api.pointsAt)", None)

    assert close == {"width": 1, "spacing": 0.5}
    assert usual == {"width": 1, "spacing": 1}
    assert world["width"] < 0.5 and world["spacing"] > 1.5


def test_a_choice_goes_to_the_view_that_can_show_it(run_in_node):
    state = {"view": "forecasts", "variable": "temperature", "layer": "surface"}
    closer = {**state, "view": "closer"}
    deep = {"variable": "temperature", "layer": "100-300m"}
    speed = {"variable": "current-speed", "layer": "15m"}
    choices = [
        [state, {"lead": 3}],
        [state, {"from": "2024-01-03", "to": "2024-01-03"}],
        [state, deep],
        [closer, speed],
        [closer, {"from": "2024-01-03", "to": "2024-01-03"}],
    ]
    views = run_in_node(
        "state.js",
        "given.map(([state, changes]) => api.followed(state, changes, null).changes.view)",
        choices,
    )

    assert views == ["forecasts", "closer", "closer", "forecasts", "closer"]


def test_a_depth_without_a_map_comes_back_with_the_view_that_shows_it(run_in_node):
    deep = {"variable": "temperature", "layer": "100-300m"}
    speed = {"variable": "current-speed", "layer": "15m"}
    shown, back, other = run_in_node(
        "state.js",
        """(() => {
            const surface = { view: "forecasts", variable: "temperature", layer: "surface" };
            const shown = api.followed({ ...given.deep, view: "closer" }, { view: "forecasts" }, null);
            const then = (changes) => api.followed(surface, changes, shown.kept);
            return [shown, then({ view: "closer" }), then(given.speed)];
        })()""",
        {"deep": deep, "speed": speed},
    )

    assert shown == {"changes": {**deep, "view": "forecasts"}, "kept": deep}
    assert back == {"changes": {**deep, "view": "closer"}, "kept": None}
    assert other == {"changes": {**speed, "view": "forecasts"}, "kept": None}


def test_a_difference_agrees_with_the_two_numbers_above_it(run_in_node):
    forecasts, difference, without_the_average = run_in_node(
        "texts.js",
        """[
            given.errors.map((error) => api.forecastAt(given.observed, error, given)),
            api.differenceOf(given.errors.map((error) => api.forecastAt(given.observed, error, given)), 0, given),
            api.differenceOf([0.512, 0.301], 0.105, { digits: 3 }),
        ]""",
        {"observed": 22.504, "errors": [0.816, 0.446], "digits": 2},
    )

    assert forecasts == [23.32, 22.95]
    assert difference == 0.37
    assert without_the_average == 0.106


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


def test_a_title_has_the_depth_and_the_year_of_a_day_in_another_year(run_in_node):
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
        "Surface salinity, Whole ocean, 31 Dec",
        "Surface salinity, Whole ocean, 1 Jan 2025",
        "Eastward current, 15 m, Whole ocean, 3 Jan 2025",
        "Sea level, Whole ocean, 25 Dec",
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


def test_a_drawn_area_holds_what_is_inside_its_corners(run_in_node):
    cells, outlines, inside = run_in_node(
        "variables.js",
        "((area) => [area.cells, area.outlines, given.positions.map(([x, y]) => api.isInArea(area, x, y))])"
        "(api.areaOf(given.area, given.catalog))",
        {"area": "-60,30,-50,30,-60,40", "positions": [[-59, 31], [-51, 39], [-61, 31]], "catalog": CATALOG},
    )

    assert (cells, outlines) == ([], [[[-60, 30], [-50, 30], [-60, 40]]])
    assert inside == [True, False, False]


def test_a_box_between_the_cell_edges_keeps_its_shape(run_in_node):
    cells, outlines, inside = run_in_node(
        "variables.js",
        "((area) => [area.cells, area.outlines, given.positions.map(([x, y]) => api.isInArea(area, x, y))])"
        "(api.areaOf(given.area, given.catalog))",
        {"area": "171,1,-172,4", "positions": [[172, 2], [-173, 2], [170.5, 2], [172, 4.5]], "catalog": CATALOG},
    )

    assert cells == []
    assert outlines == [
        [[171, 1], [180, 1], [180, 4], [171, 4]],
        [[-180, 1], [-172, 1], [-172, 4], [-180, 4]],
    ]
    assert inside == [True, True, False, False]


def test_only_a_shape_between_the_cells_lacks_the_numbers_of_the_year(run_in_node):
    offers = run_in_node(
        "texts.js",
        "given.map((one) => api.areaOffer(one)?.changes || null)",
        [
            {"state": {"start": "2024-01-10"}, "area": area, "period": period}
            for period, area in [([0, 1], {"outlines": [[]]}), ([1, 1], {"outlines": [[]]}), ([0, 1], {"cells": [1]})]
        ],
    )

    assert offers == [{"from": "2024-01-10", "to": "2024-01-10"}, None, None]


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
    assert '<i class="patch" style="background: grey"></i>Land' in legend


def test_the_table_of_the_areas_marks_an_error_only_where_the_difference_is_certain(run_in_node):
    starts = [f"start {number}" for number in range(52)]
    clear, unclear = 100, 200
    count = [10 if cell in (clear, unclear) else 0 for cell in range(2592) for _ in starts]
    # The first model is always better in one cell. In the other one the better model changes every four weeks.
    worse = [30 if cell == clear else 19 if start // 4 % 2 else 1 for cell in range(2592) for start in range(52)]
    table = run_in_node(
        "drawer.js",
        "api.areasTable({ state: { a: 'one', b: 'two', layer: 'surface', lead: '1', view: 'closer' },"
        " variable: { digits: 2, unit: '°C', label: 'Temperature' }, models: ['one', 'two'], label: (name) => name,"
        " period: [0, 51], area: { label: 'Whole ocean' }, catalog: { start_dates: given.starts, areas: {"
        " clear: { label: 'Clear', boxes: [[-40, -85, -35, -80]] },"
        " unclear: { label: 'Unclear', boxes: [[100, -80, 105, -75]] } } } },"
        " { count: given.count, squared: { one: given.count, two: given.worse } })",
        {"starts": starts, "count": count, "worse": worse},
    )
    rows = {re.search(r">([^<]+)</a>", row)[1]: row for row in table.split("</tr>")[1:-1]}

    assert '<b class="a">1.00</b>' in rows["Clear"]
    assert "<b" not in rows["Unclear"] and "1.00" in rows["Unclear"]
    assert "520" in rows["Unclear"]


def test_the_layers_have_the_names_of_the_score_table(run_in_node):
    variables = run_in_node("variables.js", "api.VARIABLES", {})
    names = {layer: name for variable in variables.values() for layer, name in variable["layers"].items()}

    assert {layer: name.split(" (")[0] for layer, name in names.items()} == {
        "surface": "Surface",
        "0-5m": "0-5m",
        "5-100m": "5-100m",
        "100-300m": "100-300m",
        "300-600m": "300-600m",
        "15m": "15m",
    }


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

    assert set(pages) == {"ocean-viewer/"}
    assert shown == list(hashes)
    assert [(state["variable"], state["layer"], state["lead"], state["a"], state["b"]) for state in states] == [
        ("sea-level", "surface", "1", "glonet", "glo12"),
        ("sea-level", "surface", "5", "glo12", "glonet"),
        ("temperature", "100-300m", "1", "glonet", "glo12"),
    ]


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
