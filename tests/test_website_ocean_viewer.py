# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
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
    assert all(not cell["isLongEnough"] and not cell["certain"] and cell["difference"] for cell in short)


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
    counts = [[5] * START_COUNT] * 3
    sentences = run_in_node(
        "texts.js",
        "given.squares.map((squares) => api.sentenceOf("
        "{ ...given.context, label: (name) => name }, given.sums, squares))",
        {
            "context": {
                "state": {"a": "one", "b": "two", "lead": 5},
                "variable": {"digits": 2, "unit": "m"},
                "catalog": {"start_dates": ["2024-01-03"] * START_COUNT},
                "area": {"label": "Whole ocean", "cells": [0, 1, 2]},
                "models": ["one", "two"],
            },
            "sums": {
                "count": sum(counts, []),
                "squared": {"one": [5] * 3 * START_COUNT, "two": [20 + start % 4 for start in range(START_COUNT)] * 3},
            },
            "squares": [
                [{"certain": False}, {"certain": False}, None],
                [{"certain": True}, {"certain": False}, {"certain": False}],
                [{"certain": True}, {"certain": True}, {"certain": False}],
            ],
        },
    )

    start = "one is closer to observations on day 5 in the whole ocean."
    assert [sentence.replace("\u00a0", " ") for sentence in sentences] == [
        f"{start} None of its 2 squares is certain on its own. Error: one 1.00 m, two 2.07 m.",
        f"{start} Only 1 of its 3 squares is certain on its own. Error: one 1.00 m, two 2.07 m.",
        f"{start} Error: one 1.00 m, two 2.07 m.",
    ]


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
    assert (opening["time"], opening["area"], opening["start"]) == ("week", "gulf-stream", CATALOG["start_dates"][-1])
    assert [below_the_surface[key] for key in ("view", "layer", "time", "lead")] == ["forecasts", "surface", "week", 5]
    assert (removed["view"], removed["time"]) == ("forecasts", "week")
    assert [sign[key] for key in ("view", "time", "errors")] == ["errors", "year", "sign"]
    assert drawn["area"] == "-60,30,-50,30,-55,40"
    assert (named["area"], unknown["area"]) == ("baltic", "whole-ocean")
    assert (repaired["a"], repaired["b"], repaired["area"]) == ("glo12", "glonet", "-12,31,3,44")
    assert [across["area"], edge["area"], empty["area"]] == ["171,4,-172.5,90", "-180,0,-170,5", "whole-ocean"]
    assert repaired["start"] == "2024-01-03"


def test_a_view_never_changes_by_itself(run_in_node):
    state = {"view": "forecasts", "time": "week", "variable": "temperature", "layer": "surface", "start": "2024-01-03"}
    year = {**state, "view": "errors", "time": "year"}
    choices = [
        [state, {"lead": 3}],
        [state, {"time": "year"}],
        [state, {"layer": "100-300m"}],
        [year, {"view": "closer"}],
        [year, {"view": "difference"}],
        [{**year, "layer": "100-300m"}, {"view": "forecasts"}],
        [{**year, "time": "week", "layer": "100-300m"}, {"view": "forecasts"}],
        [{**year, "time": "week"}, {"view": "closer"}],
        [{**year, "view": "closer"}, {"time": "week", "start": "2024-01-10"}],
    ]
    refusals = run_in_node(
        "texts.js",
        "given.choices.map(([state, changes]) => api.refusalOf(state, changes, given.catalog))",
        {"choices": choices, "catalog": CATALOG},
    )

    assert [refusal and refusal["changes"] for refusal in refusals] == [
        None,
        {"time": "year", "view": "closer"},
        {"layer": "100-300m", "view": "errors"},
        None,
        {"view": "difference", "time": "week"},
        {"view": "forecasts", "time": "week", "layer": "surface"},
        {"view": "forecasts", "layer": "surface"},
        {"view": "closer", "time": "year"},
        {"time": "week", "start": "2024-01-10", "view": "errors"},
    ]
    assert [refusals[index]["choice"] for index in (1, 2, 4, 5, 6, 7, 8)] == [
        "Show who is closer",
        "Show the errors of 3 Jan",
        "Show one week",
        "Show one week at the surface",
        "Show the surface",
        "Show all 2024",
        "Show the errors of 10 Jan",
    ]
    assert refusals[1]["text"] == "Forecast maps show one week, not the whole year."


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
            const steps = await speed.levels[0].read(null, 0, 0);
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
        " return given.map((state) => api.titleOf({ state, variable: VARIABLES[state.variable], catalog: {} })); })()",
        [
            {"variable": name, "view": view, "layer": layer, "time": "week", "start": "2024-12-25", "lead": lead}
            for name, view, layer, lead in [
                ("salinity", "forecasts", "0-5m", 7),
                ("salinity", "errors", "0-5m", 8),
                ("eastward-current", "difference", "15m", 10),
                ("sea-level", "forecasts", "surface", 1),
            ]
        ],
    )

    assert [title.replace("\u00a0", " ") for title in titles] == [
        "Salinity, surface, 31 Dec",
        "Salinity, 0 to 5 m, 1 Jan 2025",
        "Eastward current, 15 m, 3 Jan 2025",
        "Sea level, 25 Dec",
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
            {"state": {"time": time}, "area": area}
            for time, area in [("year", {"outlines": [[]]}), ("week", {"outlines": [[]]}), ("year", {"cells": [1]})]
        ],
    )

    assert offers == [{"time": "week", "view": "errors"}, None, None]


def test_a_box_can_cross_the_date_line(run_in_node):
    crossing = run_in_node(
        "variables.js",
        "api.areaOf(given.area, given.catalog).cells.map(api.cellBox)",
        {"area": "170,0,-175,5", "catalog": CATALOG},
    )

    assert crossing == [[-180, 0, -175, 5], [170, 0, 175, 5], [175, 0, 180, 5]]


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


def test_the_shares_of_the_areas_add_up_to_the_whole_difference(run_in_node):
    sums = [
        {"name": "large", "count": 10, "first": 9, "second": 3},
        {"name": "empty", "count": 0, "first": 0, "second": 0},
        {"name": "other", "count": 90, "first": 5, "second": 7},
        {"name": "same", "count": 5, "first": 1, "second": 1},
    ]
    shared, balanced = run_in_node(
        "statistics.js",
        "[api.shareDifference(given), api.shareDifference(given.map((area) => "
        "area.name === 'other' ? { ...area, second: 10.9 } : area))]",
        sums,
    )
    shares = {area["name"]: area["share"] for area in shared["areas"]}

    assert shares == pytest.approx({"large": 1.5, "same": 0, "other": -0.5})
    assert [area["name"] for area in shared["areas"]] == ["large", "same", "other"]
    assert (shared["cancels"], balanced["cancels"]) == (False, True)
    assert sum(area["share"] for area in balanced["areas"]) == pytest.approx(1)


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
