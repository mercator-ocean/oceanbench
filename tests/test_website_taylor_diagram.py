# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import html
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy
import pytest

WEBSITE_DIRECTORY = Path(__file__).resolve().parents[1] / "website"
sys.path.insert(0, str(WEBSITE_DIRECTORY))

from helpers.taylor_diagram_data import (  # noqa: E402
    taylor_diagram_data,
    map_challengers,
    page_cells,
)
from helpers.challenger_metadata import CHALLENGERS  # noqa: E402
from helpers.scores_file_reader import get_captured_drawn_from_scores_file  # noqa: E402

ASSETS_DIRECTORY = Path(__file__).resolve().parents[1] / "assets"
PAGE_SCRIPT = WEBSITE_DIRECTORY / "taylor-diagram" / "taylor-diagram.js"
NODE_SCRIPT = """
const api = require(process.argv[1]);
const call = JSON.parse(require("fs").readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(api[call.function](...call.arguments)));
"""
PAGE_SOURCE = WEBSITE_DIRECTORY / "taylor-diagram" / "index.qmd"
STYLES = WEBSITE_DIRECTORY / "styles.css"
BROWSER = next(
    filter(
        None,
        map(
            shutil.which,
            ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome-headless-shell"],
        ),
    ),
    None,
)
PAGE_LAYERS = (
    [("sea level anomaly", "surface")]
    + [
        (variable, depth)
        for variable in ("temperature", "salinity")
        for depth in ("surface", "0-5m", "5-100m", "100-300m", "300-600m")
    ]
    + [("zonal current", "15m"), ("meridional current", "15m")]
)
PAGE_MODELS = {"glonet3": "GLONET 3", "wenhai": "WenHai", "langya": "LangYa"}
PAGE_LEAD_DAYS = list(range(1, 11))
SWEPT_LEAD_DAYS = [1, 5, 10]
OFFSET_SWEEP_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const started = performance.now();
  const map = document.getElementById("taylor-map");
  const offsets = [];
  const measure = () => offsets.push(map.getBoundingClientRect().top + window.scrollY);
  const select = document.getElementById("taylor-layer");
  const allCurves = () => document.getElementById("taylor-all-curves");
  const curves = () => document.querySelectorAll("#taylor-map polyline.taylor-curve").length;
  const slide = (leadDay, type) => {
    const slider = document.getElementById("taylor-lead-day");
    const stop = [...slider.list.options].find((option) => option.label === `Day ${leadDay}`);
    slider.value = stop.value;
    slider.dispatchEvent(new Event(type));
  };
  const hoverPaths = () => ({
    curves: document.querySelectorAll("#taylor-hover polyline.taylor-curve").length,
    amplitudeLines: document.querySelectorAll("#taylor-hover line.taylor-amplitude").length,
  });
  const checks = {
    referenceCurves: [],
    selectedCurves: [],
    allCurves: [],
    hovered: [],
    unhovered: [],
    stops: [],
    keyboardDays: [],
  };
  const hover = () => {
    const target = [...document.querySelectorAll("#taylor-map .taylor-target")].find((circle) =>
      circle.getAttribute("aria-label").startsWith("GLO12,"),
    );
    target.dispatchEvent(new FocusEvent("focus"));
    measure();
    checks.hovered.push(hoverPaths());
    target.dispatchEvent(new FocusEvent("blur"));
    checks.unhovered.push(document.getElementById("taylor-hover").childElementCount);
  };
  const target = (label) =>
    [...document.querySelectorAll("#taylor-map .taylor-target")].find((circle) =>
      circle.getAttribute("aria-label").startsWith(`${label},`),
    );
  const press = (label) => target(label).dispatchEvent(new MouseEvent("click", { bubbles: true }));
  const readout = () => document.querySelector("#taylor-lead-days output").textContent;
  [...select.options].forEach((option) => {
    select.value = option.value;
    select.dispatchEvent(new Event("change"));
    const slider = document.getElementById("taylor-lead-day");
    checks.stops.push([...slider.list.options].map((stop) => stop.label));
    slider.value = "0";
    slider.dispatchEvent(new Event("change"));
    const days = [readout()];
    [...slider.list.options].slice(1).forEach(() => {
      document.getElementById("taylor-lead-day").stepUp();
      document.getElementById("taylor-lead-day").dispatchEvent(new Event("change"));
      days.push(readout());
    });
    checks.keyboardDays.push(days);
    LEAD_DAYS.forEach((leadDay) => {
      slide(leadDay, "input");
      measure();
      slide(leadDay, "change");
      measure();
      checks.referenceCurves.push([
        allCurves().getAttribute("aria-pressed"),
        document.querySelectorAll("#taylor-map polyline.taylor-curve-reference").length,
      ]);
      hover();
      const pointLabels = [...document.querySelectorAll("#taylor-map .taylor-target")].map(
        (circle) => circle.getAttribute("aria-label").split(",")[0],
      );
      pointLabels.forEach((label) => {
        press(label);
        measure();
        checks.selectedCurves.push(curves());
        allCurves().click();
        measure();
        checks.allCurves.push(curves());
        allCurves().click();
        measure();
        hover();
        press(label);
      });
    });
  });
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  const seconds = (performance.now() - started) / 1000;
  output.textContent = JSON.stringify({ width: window.innerWidth, offsets, seconds, ...checks });
  window.parent.document.body.append(output);
});
"""
SWEEP_SECONDS_LIMIT = 60
SEA_LEVEL = {"variable": "sea level anomaly", "depth": "surface"}
TEMPERATURE = {"variable": "temperature", "depth": "surface"}

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _in_the_page_script(function_name: str, *arguments):
    completed = subprocess.run(
        ["node", "-e", NODE_SCRIPT, str(PAGE_SCRIPT)],
        input=json.dumps({"function": function_name, "arguments": list(arguments)}),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def _cell(layer: dict, lead_day: int, captured: list, drawn: list) -> dict:
    widths = [0, 15, 30, 45, 60, 90][: len(captured)]
    return layer | {"lead_day": lead_day, "smoothing_widths_km": widths, "captured": captured, "drawn": drawn}


def _page_data() -> dict:
    return {
        "version": "1.0.0",
        "reference": "glo12_persistence",
        "labels": {"glo12": "GLO12", "glo12_persistence": "GLO12 persistence", "model_a": "Model A"},
        "cells": {
            "glo12": [_cell(TEMPERATURE, 1, [0.9], [1.0])]
            + [_cell(SEA_LEVEL, lead_day, [0.8, 0.79, 0.76, 0.72], [1.0, 0.9, 0.8, 0.7]) for lead_day in (1, 5, 9)],
            "glo12_persistence": [_cell(SEA_LEVEL, lead_day, [0.78], [0.99]) for lead_day in (1, 5, 9)],
            "model_a": [_cell(SEA_LEVEL, lead_day, [0.77], [0.85]) for lead_day in (1, 5, 9)]
            + [_cell({"variable": "salinity", "depth": "0-5m"}, 1, [None], [None])],
        },
    }


def test_layers_put_sea_level_first_and_skip_layers_without_values():
    layers = _in_the_page_script("availableLayers", _page_data())

    assert layers == [SEA_LEVEL, TEMPERATURE]


def test_default_layer_is_sea_level_else_the_first_layer():
    assert _in_the_page_script("defaultLayer", [TEMPERATURE, SEA_LEVEL]) == SEA_LEVEL
    assert _in_the_page_script("defaultLayer", [TEMPERATURE]) == TEMPERATURE
    assert _in_the_page_script("defaultLayer", []) is None


def test_default_lead_day_is_day_five_else_the_middle_day():
    assert _in_the_page_script("defaultLeadDay", [1, 5, 9]) == 5
    assert _in_the_page_script("defaultLeadDay", [1, 2, 3, 4]) == 2
    assert _in_the_page_script("defaultLeadDay", []) is None


def test_lead_days_of_a_layer():
    assert _in_the_page_script("availableLeadDays", _page_data(), SEA_LEVEL) == [1, 5, 9]
    assert _in_the_page_script("availableLeadDays", _page_data(), TEMPERATURE) == [1]


def test_map_point_distances_are_the_rmsd_and_the_square_root_of_drawn():
    captured, drawn = 0.7, 0.9

    point = _in_the_page_script("mapPoint", captured, drawn)

    assert point["x"] == captured
    assert math.hypot(point["x"] - 1, point["y"]) == pytest.approx(math.sqrt(1 + drawn - 2 * captured))
    assert math.hypot(point["x"], point["y"]) == pytest.approx(math.sqrt(drawn))
    assert point["error"] == pytest.approx(math.sqrt(1 + drawn - 2 * captured))


def test_map_point_sits_on_the_spoke_of_its_correlation_and_the_arc_of_its_standard_deviation_ratio():
    captured, drawn = 0.7, 0.9

    point = _in_the_page_script("mapPoint", captured, drawn)

    assert point["ratio"] == pytest.approx(math.sqrt(drawn))
    assert point["correlation"] == pytest.approx(captured / math.sqrt(drawn))
    assert math.atan2(point["y"], point["x"]) == pytest.approx(math.acos(captured / math.sqrt(drawn)))
    assert point["captured"] == pytest.approx(point["correlation"] * point["ratio"])


def test_the_standard_deviation_ratio_range_is_the_square_root_of_the_drawn_range():
    lower, upper = _in_the_page_script("standardDeviationRatioRange", [0.81, 1.21])

    assert (lower, upper) == pytest.approx((0.9, 1.1))
    assert _in_the_page_script("standardDeviationRatioRange", None) is None
    assert _in_the_page_script("standardDeviationRatioRange", [None, 1.0]) is None
    assert _in_the_page_script("standardDeviationRatioRange", [-0.01, 1.0]) is None


def test_the_whole_map_has_the_spokes_and_rings_of_the_textbook_diagram():
    assert _in_the_page_script("correlationSpokes", 1.45) == [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
    assert _in_the_page_script("ratioArcs", 1.45) == [0.5]


@pytest.mark.parametrize("span", [0.8, 0.5, 0.2, 0.08])
def test_cropped_views_add_finer_spokes_arcs_and_rings(span):
    whole_spokes = _in_the_page_script("correlationSpokes", 1.45)
    spokes = _in_the_page_script("correlationSpokes", span)
    step = _in_the_page_script("ratioStep", span)
    arcs = _in_the_page_script("ratioArcs", span)
    errors = _in_the_page_script("errorRings", span)

    assert spokes == sorted(set(spokes))
    assert len(spokes) > len(whole_spokes)
    assert all(0 < spoke < 1 for spoke in spokes)
    assert step < 0.5
    assert 1 not in arcs and all(0 < arc < 1.2 for arc in arcs)
    assert sorted(arcs + [1]) == pytest.approx([step * index for index in range(1, len(arcs) + 2)])
    assert errors[0] < 0.25 and errors[-1] <= 1.6


def test_a_polar_point_sits_at_its_ratio_on_the_spoke_of_its_correlation():
    point = _in_the_page_script("polarPoint", 1.2, 0.6)

    assert point["x"] == pytest.approx(0.72)
    assert point["y"] == pytest.approx(0.96)


def test_map_point_below_the_dashed_half_circle_stays_on_the_axis():
    point = _in_the_page_script("mapPoint", 0.9, 0.5)

    assert point["y"] == 0


def test_model_points_of_a_cell_with_their_kind():
    points = _in_the_page_script("modelPoints", _page_data(), SEA_LEVEL, 5)

    assert [(point["name"], point["label"], point["kind"]) for point in points] == [
        ("glo12", "GLO12", "other"),
        ("glo12_persistence", "GLO12 persistence", "reference"),
        ("model_a", "Model A", "other"),
    ]
    assert points[0]["captured"] == 0.8
    assert points[0]["drawn"] == 1.0


def test_blur_curve_has_every_width_of_the_challenger():
    curve = _in_the_page_script("blurCurve", _page_data(), SEA_LEVEL, 5, "glo12")

    assert [point["width"] for point in curve] == [0, 15, 30, 45]
    assert [point["captured"] for point in curve] == [0.8, 0.79, 0.76, 0.72]


def test_blur_curve_of_a_model_with_fewer_widths():
    data = _page_data()
    data["cells"]["model_a"] = [_cell(SEA_LEVEL, 5, [0.77, 0.76, 0.74], [0.85, 0.78, 0.7])]

    curve = _in_the_page_script("blurCurve", data, SEA_LEVEL, 5, "model_a")

    assert [point["width"] for point in curve] == [0, 15, 30]
    assert [point["captured"] for point in curve] == [0.77, 0.76, 0.74]
    assert _in_the_page_script("blurCurve", data, TEMPERATURE, 1, "model_a") == []


def _real_curve(captured: list, drawn: list) -> list:
    data = _page_data()
    data["cells"]["model_a"] = [_cell(SEA_LEVEL, 9, captured, drawn)]
    return _in_the_page_script("blurCurve", data, SEA_LEVEL, 9, "model_a")


WENHAI_SEA_LEVEL_DAY_9 = (
    [0.7128, 0.6944, 0.6465, 0.5836, 0.518, 0.4036],
    [0.9149, 0.8588, 0.7493, 0.6377, 0.5433, 0.4133],
)
GLO12_1_DEGREE_SEA_LEVEL_DAY_9 = (
    [0.616, 0.5993, 0.568, 0.5244, 0.4764, 0.387],
    [0.7632, 0.7276, 0.6614, 0.584, 0.5128, 0.4062],
)
WENHAI_1_DEGREE_SEA_LEVEL_DAY_9 = (
    [0.6111, 0.594, 0.5616, 0.5166, 0.467, 0.3748],
    [0.7015, 0.6702, 0.6129, 0.5447, 0.4807, 0.3834],
)


def test_best_blur_of_real_version_0_7_0_scores():
    lower = _in_the_page_script("bestBlur", _real_curve(*WENHAI_SEA_LEVEL_DAY_9))
    barely = _in_the_page_script("bestBlur", _real_curve(*GLO12_1_DEGREE_SEA_LEVEL_DAY_9))
    raises = _in_the_page_script("bestBlur", _real_curve(*WENHAI_1_DEGREE_SEA_LEVEL_DAY_9))

    assert lower["width"] == 30
    assert lower["change"] == pytest.approx(-0.034, abs=0.001)
    assert barely["width"] == 30
    assert -0.01 < barely["change"] < 0
    assert raises == {"width": 0, "change": 0}


def test_blur_curves_choice_defaults_to_the_selected_model():
    assert _in_the_page_script("curvesChoice", "all") == "all"
    assert _in_the_page_script("curvesChoice", "selected") == "selected"
    assert _in_the_page_script("curvesChoice", "none") == "selected"
    assert _in_the_page_script("curvesChoice", "unknown") == "selected"
    assert _in_the_page_script("curvesChoice", None) == "selected"


def test_blur_curve_names_of_each_choice():
    plotted = ["glo12", "glo12_persistence", "model_a"]

    def names(curves: str, compared=None) -> list:
        return _in_the_page_script("blurCurveNames", plotted, compared, curves, "glo12_persistence")

    assert names("selected", "model_a") == ["model_a"]
    assert names("selected") == []
    assert names("selected", "glo12_persistence") == ["glo12_persistence"]
    assert names("all", "model_a") == ["model_a", "glo12_persistence", "glo12"]
    assert names("all") == ["glo12_persistence", "glo12", "model_a"]
    assert _in_the_page_script("blurCurveNames", ["glo12"], "model_a", "selected", "glo12_persistence") == []


def test_any_challenger_of_the_data_can_be_compared_the_reference_included():
    assert _in_the_page_script("comparedChallenger", _page_data(), "model_a") == "model_a"
    assert _in_the_page_script("comparedChallenger", _page_data(), "glo12") == "glo12"
    assert _in_the_page_script("comparedChallenger", _page_data(), "glo12_persistence") == "glo12_persistence"
    assert _in_the_page_script("comparedChallenger", _page_data(), "unknown") is None
    assert _in_the_page_script("comparedChallenger", _page_data(), None) is None


GLONET_3_SEA_LEVEL_DAY_9 = (
    [0.7175, 0.699, 0.652, 0.59, 0.5251, 0.4112],
    [0.8434, 0.7994, 0.7041, 0.6018, 0.513, 0.3884],
)
GLO12_SEA_LEVEL_DAY_9 = (
    [0.7155, 0.6976, 0.651, 0.5902, 0.5267, 0.4158],
    [1.0199, 0.9515, 0.8194, 0.69, 0.584, 0.4415],
)


GLO12_PERSISTENCE_SEA_LEVEL_DAY_9 = (
    [0.6879, 0.6705, 0.6252, 0.5654, 0.5027, 0.3928],
    [0.989, 0.9269, 0.8041, 0.6806, 0.5775, 0.4374],
)
SEA_LEVEL_DAY_9_OBSERVED_VARIANCE = 0.008349900450009438
SEA_LEVEL_DAY_9_PUBLISHED_RMSD_AND_BIAS = {
    "glonet3": (0.05962850487412459, 0.01208153141347812),
    "glo12": (0.0705093478896047, 0.007387878579135962),
    "glo12_persistence": (0.07195434243109623, 0.0075298228992464605),
}


def _real_sea_level_day_9_data() -> dict:
    rows = {
        "glonet3": GLONET_3_SEA_LEVEL_DAY_9,
        "glo12": GLO12_SEA_LEVEL_DAY_9,
        "glo12_persistence": GLO12_PERSISTENCE_SEA_LEVEL_DAY_9,
    }
    return {
        "version": "0.7.0",
        "reference": "glo12_persistence",
        "labels": {"glonet3": "GLONET 3", "glo12": "GLO12", "glo12_persistence": "GLO12 persistence"},
        "cells": {name: [_cell(SEA_LEVEL, 9, captured, drawn)] for name, (captured, drawn) in rows.items()},
    }


def test_the_ring_and_the_hover_card_compare_with_glo12_persistence_on_a_real_cell():
    points = {
        point["name"]: point for point in _in_the_page_script("modelPoints", _real_sea_level_day_9_data(), SEA_LEVEL, 9)
    }
    reference = points["glo12_persistence"]

    for name, (published_rmsd, bias) in SEA_LEVEL_DAY_9_PUBLISHED_RMSD_AND_BIAS.items():
        rmsd = math.sqrt(SEA_LEVEL_DAY_9_OBSERVED_VARIANCE * points[name]["error"] ** 2 + bias**2)
        assert rmsd == pytest.approx(published_rmsd, rel=1e-3)
    assert reference["kind"] == "reference"
    assert points["glo12"]["kind"] == "other"
    assert _in_the_page_script("errorComparedWithReference", points["glonet3"], reference) == "−18 %"
    assert _in_the_page_script("errorComparedWithReference", points["glo12"], reference) == "−2 %"


def test_the_blurred_glo12_persistence_curve_is_drawn_from_its_real_row_when_all_curves_are_shown():
    data = _real_sea_level_day_9_data()

    curve = _in_the_page_script("blurCurve", data, SEA_LEVEL, 9, "glo12_persistence")

    assert [point["width"] for point in curve] == [0, 15, 30, 45, 60, 90]
    for point, captured, drawn in zip(curve, *GLO12_PERSISTENCE_SEA_LEVEL_DAY_9):
        expected = _in_the_page_script("mapPoint", captured, drawn)
        assert (point["x"], point["y"]) == pytest.approx((expected["x"], expected["y"]))
    plotted = list(data["cells"])
    assert "glo12_persistence" in _in_the_page_script("blurCurveNames", plotted, None, "all", data["reference"])
    assert _in_the_page_script("blurCurveNames", plotted, None, "selected", data["reference"]) == []


def test_the_page_has_no_reading_notes_and_no_glo12_style():
    page = PAGE_SOURCE.read_text()
    styles = STYLES.read_text()
    script = PAGE_SCRIPT.read_text()

    assert "taylor-read" not in page and "taylor-read" not in styles
    assert not re.search(r"\borange\b", (page + script).lower())
    assert not re.search(r"taylor-[a-z-]*glo12", page + styles + script)


@pytest.mark.parametrize(
    "captured, drawn, amplitude",
    [
        (GLONET_3_SEA_LEVEL_DAY_9[0][0], GLONET_3_SEA_LEVEL_DAY_9[1][0], 0.851),
        (GLO12_SEA_LEVEL_DAY_9[0][0], GLO12_SEA_LEVEL_DAY_9[1][0], 0.702),
    ],
)
def test_the_amplitude_line_crosses_the_dashed_half_circle_at_captured_over_drawn(captured, drawn, amplitude):
    point = _in_the_page_script("mapPoint", captured, drawn)

    crossing = _in_the_page_script("amplitudeCrossing", point)

    assert crossing["amplitude"] == pytest.approx(amplitude, abs=0.0005)
    assert math.hypot(crossing["x"] - 0.5, crossing["y"]) == pytest.approx(0.5)
    assert crossing["x"] * point["y"] == pytest.approx(crossing["y"] * point["x"])
    scaled = _in_the_page_script("mapPoint", crossing["amplitude"] * captured, crossing["amplitude"] ** 2 * drawn)
    assert scaled["x"] == pytest.approx(crossing["x"])
    assert scaled["y"] == pytest.approx(crossing["y"])
    assert scaled["error"] == pytest.approx(
        min(math.sqrt(1 + a * a * drawn - 2 * a * captured) for a in [index / 1000 for index in range(2001)]),
        abs=1e-4,
    )


def test_the_amplitude_line_runs_from_the_corner_through_the_point_to_the_frame():
    point = _in_the_page_script("mapPoint", *[values[0] for values in GLONET_3_SEA_LEVEL_DAY_9])
    whole_map = {"x0": 0, "x1": 1.45, "y0": 0, "y1": 1.45 * 600 / 640}

    segment = _in_the_page_script("amplitudeSegment", point, whole_map)

    assert segment["from"] == {"x": 0, "y": 0}
    assert math.hypot(segment["to"]["x"], segment["to"]["y"]) == pytest.approx(1.2)
    assert segment["to"]["y"] * point["x"] == pytest.approx(segment["to"]["x"] * point["y"])
    narrow = {"x0": 0, "x1": 0.5, "y0": 0, "y1": 0.5 * 600 / 640}
    assert _in_the_page_script("amplitudeSegment", point, narrow)["to"]["x"] == pytest.approx(0.5)
    cropped = {"x0": 0.6, "x1": 0.9, "y0": 0.3, "y1": 0.6}
    clipped = _in_the_page_script("amplitudeSegment", point, cropped)
    for end in (clipped["from"], clipped["to"]):
        assert end["x"] * point["y"] == pytest.approx(end["y"] * point["x"])
        assert cropped["x0"] - 1e-9 <= end["x"] <= cropped["x1"] + 1e-9
        assert cropped["y0"] - 1e-9 <= end["y"] <= cropped["y1"] + 1e-9
    assert _in_the_page_script("amplitudeSegment", point, {"x0": 0.9, "x1": 1.0, "y0": 0.0, "y1": 0.1}) is None
    assert _in_the_page_script("amplitudeCrossing", _in_the_page_script("mapPoint", 0, 0)) is None


def test_rmsd_compared_with_the_reference():
    reference = {"name": "glo12_persistence", "error": 0.5}

    assert _in_the_page_script("errorComparedWithReference", {"name": "a", "error": 0.55}, reference) == "+10 %"
    assert _in_the_page_script("errorComparedWithReference", {"name": "a", "error": 0.45}, reference) == "−10 %"
    assert _in_the_page_script("errorComparedWithReference", {"name": "a", "error": 0.501}, reference) == "0 %"
    assert _in_the_page_script("errorComparedWithReference", {"name": "a", "error": 0.45}, None) == "–"


def test_error_bars_read_as_ranges():
    assert _in_the_page_script("valueWithRange", 0.72, [0.7, 0.74]) == "0.72 (0.70 to 0.74)"
    assert _in_the_page_script("valueWithRange", 0.72, [0.71, 0.76]) == "0.72 (0.71 to 0.76)"
    assert _in_the_page_script("valueWithRange", 0.72, None) == "0.72"
    assert _in_the_page_script("valueWithRange", 0.72, [None, None]) == "0.72"
    assert _in_the_page_script("rangeComparedWithReference", {"comparedWithReference": [-0.154, -0.134]}) == (
        "−15 to −13"
    )
    assert _in_the_page_script("rangeComparedWithReference", {"comparedWithReference": [-0.151, -0.149]}) == (
        "−15.1 to −14.9"
    )
    assert _in_the_page_script("rangeComparedWithReference", {"comparedWithReference": [-0.018, 0.01]}) == "−2 to +1"
    assert _in_the_page_script("rangeComparedWithReference", {"comparedWithReference": None}) is None


def test_the_card_gives_the_rmsd_against_the_reference_and_its_range_on_one_line():
    reference = {"name": "glo12_persistence", "error": 0.5}
    point = {"name": "a", "error": 0.41, "comparedWithReference": [-0.197, -0.172]}

    assert _in_the_page_script("comparedWithReferenceText", point, reference) == "−18 % (−20 to −17)"
    assert _in_the_page_script("comparedWithReferenceText", point | {"comparedWithReference": None}, reference) == (
        "−18 %"
    )
    assert _in_the_page_script("comparedWithReferenceText", point, None) == "–"


def test_a_model_is_too_close_to_tell_apart_from_the_reference_when_its_range_includes_zero():
    assert _in_the_page_script("tooCloseToReference", {"comparedWithReference": [-0.018, 0.01]})
    assert _in_the_page_script("tooCloseToReference", {"comparedWithReference": [0.0, 0.0]})
    assert not _in_the_page_script("tooCloseToReference", {"comparedWithReference": [-0.154, -0.134]})
    assert not _in_the_page_script("tooCloseToReference", {"comparedWithReference": None})


def test_the_ellipse_has_the_axes_and_the_angle_of_the_covariance():
    scale = 4.0
    pixels = 100.0

    flat = _in_the_page_script("ellipseShape", [0.0004, 0.0, 0.0001], scale, pixels)
    tilted = _in_the_page_script("ellipseShape", [0.0002, 0.0001, 0.0002], scale, pixels)

    assert (flat["radiusAlong"], flat["radiusAcross"], flat["angle"]) == pytest.approx((4.0, 2.0, 0.0))
    assert tilted["radiusAlong"] == pytest.approx(math.sqrt(0.0003 * scale) * pixels)
    assert tilted["radiusAcross"] == pytest.approx(math.sqrt(0.0001 * scale) * pixels)
    assert tilted["angle"] == pytest.approx(-45.0)
    assert _in_the_page_script("ellipseShape", [1e-12, 0.0, 1e-12], scale, pixels) is None
    assert _in_the_page_script("ellipseShape", None, scale, pixels) is None


def test_the_ellipse_extent_is_its_half_width_and_half_height_and_zero_without_a_scale():
    assert _in_the_page_script("ellipseExtent", [0.04, 0.01, 0.09], 4) == {"x": 0.4, "y": 0.6}
    assert _in_the_page_script("ellipseExtent", [0.04, 0.01, 0.09], None) == {"x": 0, "y": 0}
    assert _in_the_page_script("ellipseExtent", None, 4) == {"x": 0, "y": 0}


def test_label_place_is_the_first_free_place_else_the_least_covered():
    def place(x: int) -> dict:
        return {"x": x, "box": {"x": x, "y": 0, "w": 10, "h": 10}}

    taken = [{"x": 0, "y": 0, "w": 10, "h": 10}, {"x": 20, "y": 0, "w": 4, "h": 10}]

    assert _in_the_page_script("leastCoveredPlace", [place(0), place(40), place(60)], taken)["x"] == 40
    assert _in_the_page_script("leastCoveredPlace", [place(0), place(20)], taken)["x"] == 20
    assert _in_the_page_script("leastCoveredPlace", [], taken) is None


def test_compared_label_places_move_away_from_the_point():
    places = _in_the_page_script("pointLabelPlaces", 0)
    farther_places = _in_the_page_script("pointLabelPlaces", 6)

    assert [11, 4, "start"] in places
    assert [-11, 4, "end"] in places
    assert [17, 4, "start"] in farther_places
    assert [-17, 4, "end"] in farther_places
    assert [0, -16, "middle"] in farther_places
    assert [0, 26, "middle"] in farther_places
    assert all(
        abs(farther[0]) >= abs(near[0]) + (6 if near[0] else 0) and abs(farther[1] - 4) >= abs(near[1] - 4)
        for near, farther in zip(places, farther_places)
    )


def test_a_label_box_crosses_a_circle_only_when_the_line_runs_through_it():
    def box(x: float, y: float) -> dict:
        return {"x": x, "y": y, "w": 20, "h": 10}

    assert _in_the_page_script("boxCrossesCircle", box(95, -5), 0, 0, 100)
    assert _in_the_page_script("boxCrossesCircle", box(-10, -105), 0, 0, 100)
    assert not _in_the_page_script("boxCrossesCircle", box(102, -5), 0, 0, 100)
    assert not _in_the_page_script("boxCrossesCircle", box(-10, -120), 0, 0, 100)
    assert not _in_the_page_script("boxCrossesCircle", box(-10, -5), 0, 0, 100)


def test_a_segment_crosses_a_box_only_when_it_runs_through_it():
    box = {"x": 0, "y": 0, "w": 10, "h": 10}

    assert _in_the_page_script("segmentCrossesBox", {"x": -5, "y": 5}, {"x": 15, "y": 5}, box)
    assert _in_the_page_script("segmentCrossesBox", {"x": 2, "y": 2}, {"x": 3, "y": 3}, box)
    assert _in_the_page_script("segmentCrossesBox", {"x": -5, "y": 15}, {"x": 15, "y": -5}, box)
    assert not _in_the_page_script("segmentCrossesBox", {"x": -5, "y": 12}, {"x": 15, "y": 12}, box)
    assert not _in_the_page_script("segmentCrossesBox", {"x": -10, "y": 5}, {"x": -1, "y": 5}, box)
    assert not _in_the_page_script("segmentCrossesBox", {"x": 5, "y": 25}, {"x": 25, "y": 5}, box)


def test_depth_and_variable_labels():
    assert _in_the_page_script("depthLabel", "surface") == "Surface"
    assert _in_the_page_script("depthLabel", "0-5m") == "0–5 m"
    assert _in_the_page_script("depthLabel", "15m") == "15 m"
    assert _in_the_page_script("variableLabel", "sea level anomaly") == "Sea level"
    assert _in_the_page_script("variableLabel", "zonal current") == "Eastward current"


ONE_DEGREE_CHALLENGERS = [
    "glo12_1_degree",
    "glo12_persistence_1_degree",
    "glonet_1_degree",
    "hclimrep_1_degree",
    "langya_1_degree",
    "wenhai_1_degree",
    "xihe_1_degree",
]


def test_the_map_leaves_out_every_one_degree_challenger():
    names = list(CHALLENGERS) + ["unknown_1_degree", "unknown"]

    kept = map_challengers(names)

    assert sorted(set(names) - set(kept)) == sorted(ONE_DEGREE_CHALLENGERS + ["unknown_1_degree"])
    assert "glo12" in kept and "glo12_persistence" in kept and "glonet" in kept


def test_page_data_has_glo12_persistence_as_reference_and_no_one_degree_challenger(monkeypatch):
    import helpers.taylor_diagram_data as taylor_diagram_data_module

    cell = {
        "variable": "sea level anomaly",
        "depth": "surface",
        "lead_day": 1,
        "smoothing_widths_km": [0],
        "captured": [0.7],
        "drawn": [0.9],
    }
    monkeypatch.setattr(
        taylor_diagram_data_module,
        "discover_downloaded_scores_files",
        lambda directory, version: {taylor_diagram_data_module.GLOBAL_REGION_NAME: list(CHALLENGERS)},
    )
    monkeypatch.setattr(taylor_diagram_data_module, "get_captured_drawn_from_scores_file", lambda path: [cell])

    data = taylor_diagram_data("1.0.0")

    assert data["reference"] == "glo12_persistence"
    assert data["labels"]["glo12_persistence"] == "GLO12 persistence"
    assert data["labels"]["glonet"] == "GLONET"
    assert not set(ONE_DEGREE_CHALLENGERS) & set(data["cells"])
    assert not set(ONE_DEGREE_CHALLENGERS) & set(data["labels"])


def _per_start_cell(seed: int, error_scale: float, start_dates: list[str]) -> dict:
    generator = numpy.random.default_rng(seed)
    observed = generator.normal(size=(len(start_dates), 100))
    forecast = 0.8 * observed + generator.normal(scale=error_scale, size=observed.shape)
    error = forecast - observed
    per_start = {
        "count": [100] * len(start_dates),
        "observed_sum": observed.sum(axis=1).tolist(),
        "observed_square_sum": (observed**2).sum(axis=1).tolist(),
        "error_sum": error.sum(axis=1).tolist(),
        "error_square_sum": (error**2).sum(axis=1).tolist(),
    }
    error_bars = {"map_covariance": [1e-4, 0.0, 1e-4], "captured": [0.7, 0.8], "drawn": [0.8, 0.9], "rmsd": [0.4, 0.5]}
    return _cell(SEA_LEVEL, 5, [0.8], [0.9]) | {
        "start_dates": start_dates,
        "per_start": per_start,
        "error_bars": error_bars,
    }


START_DATES = [f"2024-01-{day:02d}" for day in range(1, 31)]


def test_page_cells_compare_each_model_with_the_reference_on_the_same_start_dates():
    reference = _per_start_cell(1, 0.6, START_DATES)
    cells = {
        "glo12_persistence": [reference],
        "better": [_per_start_cell(1, 0.3, START_DATES)],
        "old": [_cell(SEA_LEVEL, 5, [0.8], [0.9])],
    }

    page = page_cells(cells)

    assert page["glo12_persistence"][0]["compared_with_reference"] is None
    low, high = page["better"][0]["compared_with_reference"]
    assert low < high < 0
    assert page["better"][0]["error_bars"] == {
        "map_covariance": [1e-4, 0.0, 1e-4],
        "captured": [0.7, 0.8],
        "drawn": [0.8, 0.9],
    }
    assert page["old"][0]["compared_with_reference"] is None and page["old"][0]["error_bars"] is None
    assert "per_start" not in page["better"][0]


def test_a_model_on_fewer_start_dates_is_compared_with_zeros_where_it_has_none():
    reference = _per_start_cell(2, 0.6, START_DATES)
    same = reference | {"start_dates": START_DATES}

    assert page_cells({"glo12_persistence": [reference], "same": [same]})["same"][0]["compared_with_reference"] == [
        0.0,
        0.0,
    ]
    shorter = _per_start_cell(3, 0.3, START_DATES[:20])
    assert page_cells({"glo12_persistence": [reference], "shorter": [shorter]})["shorter"][0]["compared_with_reference"]


def test_sample_scores_give_a_point_for_every_layer_and_lead_day():
    cells = get_captured_drawn_from_scores_file(str(ASSETS_DIRECTORY / "glo12_sample.global.scores.json"))
    data = {
        "version": "sample",
        "reference": "glo12_persistence",
        "labels": {"glo12": "GLO12"},
        "cells": page_cells({"glo12": cells}),
    }

    layers = _in_the_page_script("availableLayers", data)
    first_layer = _in_the_page_script("defaultLayer", layers)
    lead_days = _in_the_page_script("availableLeadDays", data, first_layer)
    curve = _in_the_page_script("blurCurve", data, first_layer, lead_days[0], "glo12")

    assert len(layers) == len({(cell["variable"], cell["depth"]) for cell in cells})
    assert first_layer == SEA_LEVEL
    assert len(curve) == len(cells[0]["smoothing_widths_km"])


def _full_page_data() -> dict:
    def cells(captured: float, drawn: float, widths: int) -> list:
        return [
            _cell(
                {"variable": variable, "depth": depth},
                lead_day,
                [captured - 0.01 * width for width in range(widths)],
                [drawn - 0.1 * width for width in range(widths)],
            )
            for variable, depth in PAGE_LAYERS
            for lead_day in PAGE_LEAD_DAYS
        ]

    return {
        "version": "1.0.0",
        "reference": "glo12_persistence",
        "labels": {"glo12": "GLO12", "glo12_persistence": "GLO12 persistence"} | PAGE_MODELS,
        "cells": {"glo12": cells(0.8, 1.0, 6), "glo12_persistence": cells(0.7, 1.0, 6)}
        | {name: cells(0.78 - 0.02 * index, 0.8, 6) for index, name in enumerate(PAGE_MODELS)},
    }


def _run_the_page_in_a_browser(directory: Path, data: dict, script: str, width: int, height: int = 20000) -> dict:
    page_html = re.search(r"```\{=html\}\n(.*?)\n```", PAGE_SOURCE.read_text(), re.DOTALL).group(1)
    data_html = f'<script type="application/json" id="taylor-diagram-data">{json.dumps(data)}</script>'
    framed_page = (
        f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="{STYLES.as_uri()}"></head>'
        f'<body>{data_html}{page_html}<script src="{PAGE_SCRIPT.as_uri()}"></script>'
        f"<script>{script}</script></body></html>"
    )
    page = directory / "page.html"
    page.write_text(
        '<!doctype html><html><body style="margin: 0">'
        f'<iframe style="width: {width}px; height: {height}px; border: 0" srcdoc="{html.escape(framed_page)}"></iframe>'
        "</body></html>"
    )
    dumped = subprocess.run(
        [
            BROWSER,
            "--headless",
            "--no-sandbox",
            "--disable-gpu",
            "--allow-file-access-from-files",
            f"--user-data-dir={directory / 'profile'}",
            "--window-size=1600,900",
            "--dump-dom",
            page.as_uri(),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    ).stdout
    return json.loads(html.unescape(re.search(r'<pre id="measured">(.*?)</pre>', dumped, re.DOTALL).group(1)))


def _map_offsets_at_width(directory: Path, width: int) -> dict:
    sweep_script = OFFSET_SWEEP_SCRIPT.replace("LEAD_DAYS", json.dumps(SWEPT_LEAD_DAYS))
    return _run_the_page_in_a_browser(directory, _full_page_data(), sweep_script, width)


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_the_map_stays_in_place_whatever_is_chosen_and_the_sweep_stays_fast(tmp_path, width):
    points_on_the_map = 2 + len(PAGE_MODELS)
    views_of_each_point = 4
    views = len(PAGE_LAYERS) * len(SWEPT_LEAD_DAYS) * (3 + views_of_each_point * points_on_the_map)

    measured = _map_offsets_at_width(tmp_path, width)

    assert measured["width"] == width
    assert measured["seconds"] < SWEEP_SECONDS_LIMIT
    assert len(measured["offsets"]) == views
    assert max(measured["offsets"]) - min(measured["offsets"]) == 0
    assert measured["stops"] == [[f"Day {day}" for day in PAGE_LEAD_DAYS]] * len(PAGE_LAYERS)
    assert measured["keyboardDays"] == [[f"Day {day}" for day in PAGE_LEAD_DAYS]] * len(PAGE_LAYERS)
    assert measured["referenceCurves"] == [["false", 0]] * (len(PAGE_LAYERS) * len(SWEPT_LEAD_DAYS))
    selections = len(PAGE_LAYERS) * len(SWEPT_LEAD_DAYS) * points_on_the_map
    assert measured["selectedCurves"] == [1] * selections
    assert measured["allCurves"] == [points_on_the_map] * selections
    hovers = len(PAGE_LAYERS) * len(SWEPT_LEAD_DAYS) * (1 + points_on_the_map)
    glo12_selected_and_hovered = len(PAGE_LAYERS) * len(SWEPT_LEAD_DAYS)
    assert len(measured["hovered"]) == hovers
    assert [paths["curves"] for paths in measured["hovered"]].count(1) == hovers - glo12_selected_and_hovered
    assert [paths["amplitudeLines"] for paths in measured["hovered"]].count(1) == hovers - glo12_selected_and_hovered
    assert measured["unhovered"] == [0] * hovers


LABEL_CHECK_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const GLYPH_MIDDLE = 4;
  const svg = document.getElementById("taylor-map");
  const shown = (node) => !node.closest('[display="none"]');
  const circle = (selector) => {
    const node = svg.querySelector(selector);
    return { x: +node.getAttribute("cx"), y: +node.getAttribute("cy"), r: +node.getAttribute("r") };
  };
  const circleOf = (text, node) => {
    if (text === "as variable as observed") return circle("circle.taylor-observed");
    if (text === "lowest RMSD amplitude") return circle("circle.taylor-places-what-it-draws");
    if (text.startsWith("RMSD of ")) return circle("circle.taylor-ring-reference");
    const observed = circle("circle.taylor-observed");
    const value = Number(text.match(/([0-9.]+) × obs std$/)[1]);
    const ring = [...svg.querySelectorAll("circle.taylor-ring:not(.taylor-ring-reference)")].find(
      (node) => Math.abs(+node.getAttribute("r") - value * observed.r) < 0.01,
    );
    return { x: +ring.getAttribute("cx"), y: +ring.getAttribute("cy"), r: +ring.getAttribute("r") };
  };
  const glyphs = (node) =>
    [...Array(node.getNumberOfChars()).keys()]
      .filter((index) => node.textContent[index] !== " ")
      .map((index) => {
        const start = node.getStartPositionOfChar(index);
        const end = node.getEndPositionOfChar(index);
        const angle = (node.getRotationOfChar(index) * Math.PI) / 180;
        const along = { x: Math.cos(angle), y: Math.sin(angle) };
        return { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2, along };
      });
  const segments = (node) => {
    const points = node.tagName === "line"
      ? [[+node.getAttribute("x1"), +node.getAttribute("y1")], [+node.getAttribute("x2"), +node.getAttribute("y2")]]
      : node.getAttribute("points").trim().split(/\\s+/).map((pair) => pair.split(",").map(Number));
    return points.slice(-2);
  };
  const straightFit = ([[x1, y1], [x2, y2]], placed) => {
    const length = Math.hypot(x2 - x1, y2 - y1);
    const direction = { x: (x2 - x1) / length, y: (y2 - y1) / length };
    return {
      tilt: Math.max(...placed.map((glyph) => Math.abs(glyph.along.x * direction.y - glyph.along.y * direction.x))),
      offsets: placed.map((glyph) => Math.abs((glyph.x - x1) * direction.y - (glyph.y - y1) * direction.x)),
      beyond: Math.min(...placed.map((glyph) => (glyph.x - x2) * direction.x + (glyph.y - y2) * direction.y)),
    };
  };
  const inHover = (node) => !!node.closest("#taylor-hover");
  const pathLabels = () =>
    [...svg.querySelectorAll("text")].filter((node) => node.querySelector("textPath") && shown(node)).map((node) => {
      const text = node.textContent;
      const placed = glyphs(node);
      const leftToRight = placed.every((glyph) => glyph.along.x > -0.01);
      if (node.classList.contains("taylor-amplitude-label")) {
        const line = [...svg.querySelectorAll("line.taylor-amplitude")]
          .find((other) => inHover(other) === inHover(node));
        const fit = straightFit(segments(line), placed);
        const origin = circle("circle.taylor-observed");
        const toOrigin = (index) => Math.hypot(placed[index].x - origin.x, placed[index].y - origin.y);
        const arrows = text.replace(/ /g, "");
        return {
          kind: "amplitude", text, leftToRight, tilt: fit.tilt, offsets: fit.offsets,
          weakerTowardTheOrigin: toOrigin(arrows.indexOf("←")) < toOrigin(arrows.indexOf("→")),
        };
      }
      if (node.classList.contains("taylor-spoke-label")) {
        const origin = circle("circle.taylor-observed");
        const frame = circle("circle.taylor-frame");
        const angle = Math.acos(Number(text.split(" ").pop()));
        const direction = { x: Math.cos(angle), y: -Math.sin(angle) };
        return {
          kind: "spoke", text, leftToRight,
          tilt: Math.max(...placed.map((glyph) => Math.abs(glyph.along.x * direction.y - glyph.along.y * direction.x))),
          offsets: placed.map((glyph) => (glyph.x - origin.x) * direction.y - (glyph.y - origin.y) * direction.x),
          beyondTheFrame: placed.every((glyph) => Math.hypot(glyph.x - origin.x, glyph.y - origin.y) > frame.r),
        };
      }
      if (node.classList.contains("taylor-curve-label")) {
        const fits = [...svg.querySelectorAll("polyline.taylor-curve")]
          .filter((line) => inHover(line) === inHover(node))
          .map((line) => straightFit(segments(line), placed));
        const misfit = (fit) => Math.max(...fit.offsets.map((offset) => Math.abs(offset - GLYPH_MIDDLE)));
        const fit = fits.sort((first, second) => misfit(first) - misfit(second))[0];
        return { kind: "curve", text, leftToRight, tilt: fit.tilt, offsets: fit.offsets, beyond: fit.beyond };
      }
      const centre = circleOf(text, node);
      return {
        kind: "line", text, leftToRight,
        tilt: Math.max(...placed.map((glyph) => {
          const distance = Math.hypot(glyph.x - centre.x, glyph.y - centre.y);
          return Math.abs(((glyph.x - centre.x) * glyph.along.x + (glyph.y - centre.y) * glyph.along.y) / distance);
        })),
        offsets: placed.map((glyph) => Math.hypot(glyph.x - centre.x, glyph.y - centre.y) - centre.r),
      };
    });
  const fontSize = (node) => getComputedStyle(node).fontSize;
  const tip = document.getElementById("taylor-tip");
  const toView = () => svg.getScreenCTM().inverse();
  const boxOf = (node) => {
    const matrix = toView().multiply(node.getScreenCTM());
    const box = node.getBBox();
    const first = new DOMPoint(box.x, box.y).matrixTransform(matrix);
    const second = new DOMPoint(box.x + box.width, box.y + box.height).matrixTransform(matrix);
    return {
      x: Math.min(first.x, second.x), y: Math.min(first.y, second.y),
      w: Math.abs(second.x - first.x), h: Math.abs(second.y - first.y),
    };
  };
  const glyphBoxesOf = (node) => {
    const matrix = toView().multiply(node.getScreenCTM());
    return Array.from({ length: node.getNumberOfChars() }, (unused, index) => {
      const glyph = node.getExtentOfChar(index);
      const corners = [
        [glyph.x, glyph.y], [glyph.x + glyph.width, glyph.y],
        [glyph.x, glyph.y + glyph.height], [glyph.x + glyph.width, glyph.y + glyph.height],
      ].map(([x, y]) => new DOMPoint(x, y).matrixTransform(matrix));
      const xs = corners.map((corner) => corner.x);
      const ys = corners.map((corner) => corner.y);
      const left = Math.min(...xs);
      const top = Math.min(...ys);
      return { x: left, y: top, w: Math.max(...xs) - left, h: Math.max(...ys) - top };
    });
  };
  const tipCheck = () => {
    if (tip.hidden) return null;
    const frame = tip.getBoundingClientRect();
    const corner = new DOMPoint(frame.left, frame.top).matrixTransform(toView());
    const far = new DOMPoint(frame.right, frame.bottom).matrixTransform(toView());
    const box = { x: corner.x, y: corner.y, w: far.x - corner.x, h: far.y - corner.y };
    const covers = (other) =>
      other.x < box.x + box.w && other.x + other.w > box.x && other.y < box.y + box.h && other.y + other.h > box.y;
    const ownTexts = [
      "text.taylor-label",
      "#taylor-hover .taylor-amplitude-label",
      "#taylor-hover .taylor-curve-label",
    ].join(", ");
    const plot = svg.querySelector("rect.taylor-plot");
    return {
      text: tip.textContent,
      coveredPoints: [...svg.querySelectorAll("circle.taylor-point")]
        .filter((node) => shown(node) && covers(boxOf(node))).length,
      coveredTexts: [...svg.querySelectorAll(ownTexts)]
        .filter((node) => shown(node) && glyphBoxesOf(node).some(covers))
        .map((node) => node.textContent),
      inPlot:
        box.x >= +plot.getAttribute("x") && box.y >= +plot.getAttribute("y") &&
        box.x + box.w <= +plot.getAttribute("x") + +plot.getAttribute("width") &&
        box.y + box.h <= +plot.getAttribute("y") + +plot.getAttribute("height"),
    };
  };
  const crossesBox = ([x1, y1], [x2, y2], box) => {
    let low = 0;
    let high = 1;
    const sides = [
      [x1 - x2, x1 - box.x],
      [x2 - x1, box.x + box.w - x1],
      [y1 - y2, y1 - box.y],
      [y2 - y1, box.y + box.h - y1],
    ];
    for (const [direction, room] of sides) {
      if (direction === 0) {
        if (room < 0) return false;
        continue;
      }
      if (direction < 0) low = Math.max(low, room / direction);
      else high = Math.min(high, room / direction);
      if (low > high) return false;
    }
    return true;
  };
  const hoverSegments = () =>
    [...svg.querySelectorAll("#taylor-hover polyline, #taylor-hover line")].flatMap((node) => {
      const points = node.tagName === "line"
        ? [[+node.getAttribute("x1"), +node.getAttribute("y1")], [+node.getAttribute("x2"), +node.getAttribute("y2")]]
        : node.getAttribute("points").trim().split(" ").map((pair) => pair.split(",").map(Number));
      return points.slice(1).map((point, index) => [points[index], point]);
    });
  const nearestTo = (box, x, y) =>
    Math.hypot(x - Math.max(box.x, Math.min(x, box.x + box.w)), y - Math.max(box.y, Math.min(y, box.y + box.h)));
  const pointLabels = () =>
    [...svg.querySelectorAll("text.taylor-label")].filter(shown).map((node) => {
      const dot = [...svg.querySelectorAll(".taylor-target")]
        .find((other) => other.getAttribute("aria-label").startsWith(`${node.textContent},`));
      const x = +dot.getAttribute("cx");
      const y = +dot.getAttribute("cy");
      return {
        text: node.textContent,
        selected: dot.getAttribute("aria-pressed") === "true",
        distance: nearestTo(boxOf(node), x, y),
      };
    });
  const overlappingTexts = () => {
    const placed = [...svg.querySelectorAll("text")]
      .filter((node) => shown(node) && node.textContent.trim())
      .map((node) => ({
        text: node.textContent,
        glyphs: glyphBoxesOf(node)
          .filter((glyph, index) => node.textContent[index] && node.textContent[index].trim())
          .map((glyph) => ({ x: glyph.x + 1, y: glyph.y + 1, w: glyph.w - 2, h: glyph.h - 2 })),
      }));
    const hit = (first, second) =>
      first.x < second.x + second.w && first.x + first.w > second.x &&
      first.y < second.y + second.h && first.y + first.h > second.y;
    return placed.flatMap((first, index) =>
      placed.slice(index + 1)
        .filter((second) => first.glyphs.some((glyph) => second.glyphs.some((other) => hit(glyph, other))))
        .map((second) => [first.text, second.text]),
    );
  };
  const view = (name) => ({
    name,
    labelsOnHoverLines: [...svg.querySelectorAll("text.taylor-label")]
      .filter(shown)
      .filter((node) => hoverSegments().some(([start, end]) => crossesBox(start, end, boxOf(node))))
      .map((node) => node.textContent),
    labels: pathLabels(),
    hoverAmplitudeLabels: [...svg.querySelectorAll("#taylor-hover .taylor-amplitude-label")]
      .map((node) => node.textContent),
    amplitudeLabels: [...svg.querySelectorAll("#taylor-line-labels .taylor-amplitude-label")]
      .map((node) => node.textContent),
    pointLabels: pointLabels(),
    overlappingTexts: overlappingTexts(),
    amplitudeFontSizes: [...svg.querySelectorAll(".taylor-amplitude-label")].filter(shown).map(fontSize),
    noteFontSize: fontSize(svg.querySelector("text.taylor-note")),
    tip: tipCheck(),
    grid: {
      spokes: svg.querySelectorAll("line.taylor-spoke").length,
      arcs: svg.querySelectorAll("circle.taylor-arc").length,
      rings: svg.querySelectorAll("circle.taylor-ring:not(.taylor-ring-reference)").length,
      frames: svg.querySelectorAll("circle.taylor-frame").length,
      spokeTicks: svg.querySelectorAll("line.taylor-spoke-tick").length,
      observationsCross: svg.querySelectorAll(".taylor-observations line.taylor-perfect").length,
      observationsEdge: [...svg.querySelectorAll(".taylor-observations-edge")].map((node) => node.textContent),
      correlationTitles: [...svg.querySelectorAll(".taylor-correlation-title")].map((node) => node.textContent),
      spokeLabels: [...svg.querySelectorAll(".taylor-spoke-label")].map((node) => node.textContent),
      curveEnds: [...svg.querySelectorAll(".taylor-curve-label")]
        .filter(shown)
        .map((node) => node.textContent)
        .filter((text) => /blurred \\d+ km$/.test(text)),
      outsideTheMap: [...svg.querySelectorAll(".taylor-spoke-label, .taylor-correlation-title, .taylor-axis-title")]
        .filter((node) => {
          const box = boxOf(node);
          const [, , width, height] = svg.getAttribute("viewBox").split(" ").map(Number);
          return box.x < 0 || box.y < 0 || box.x + box.w > width || box.y + box.h > height;
        })
        .map((node) => node.textContent),
    },
  });
  const target = (label) =>
    [...svg.querySelectorAll(".taylor-target")].find((node) => node.getAttribute("aria-label").startsWith(`${label},`));
  const hovered = (name, label) => {
    target(label).dispatchEvent(new FocusEvent("focus"));
    const measured = view(name);
    target(label).dispatchEvent(new FocusEvent("blur"));
    return measured;
  };
  const views = [view("default"), hovered("GLONET 3 hovered", "GLONET 3")];
  target("GLONET 3").dispatchEvent(new MouseEvent("click", { bubbles: true }));
  views.push(view("GLONET 3 selected"), hovered("GLONET 3 selected, GLO12 hovered", "GLO12"));
  document.getElementById("taylor-all-curves").click();
  views.push(view("GLONET 3 selected, all curves"));
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({
    axisTitles: [...svg.querySelectorAll(".taylor-axis-title")].map((node) => node.textContent),
    captions: document.querySelectorAll("#taylor-caption, .taylor-caption").length,
    views,
  });
  window.parent.document.body.append(output);
});
"""
RATIO_AXIS_TITLE = "standard deviation ratio"
AMPLITUDE_LABEL = "less ← → more variable"
LABEL_BESIDE_ITS_POINT = 15
SELECTED_LABEL_BESIDE_ITS_POINT = 21
HOVERED_VIEWS = {"GLONET 3 hovered": "GLONET 3", "GLONET 3 selected, GLO12 hovered": "GLO12"}
SELECTED_VIEWS = ("GLONET 3 selected", "GLONET 3 selected, GLO12 hovered", "GLONET 3 selected, all curves")


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_the_line_labels_follow_their_lines_on_a_real_cell(tmp_path, width):
    measured = _run_the_page_in_a_browser(tmp_path, _real_sea_level_day_9_data(), LABEL_CHECK_SCRIPT, width)
    views = {view["name"]: view for view in measured["views"]}
    labels = [label for view in measured["views"] for label in view["labels"]]
    default_texts = [label["text"] for label in views["default"]["labels"]]
    selected_texts = [label["text"] for label in views["GLONET 3 selected"]["labels"]]

    assert measured["axisTitles"] == [RATIO_AXIS_TITLE, RATIO_AXIS_TITLE]
    assert measured["captions"] == 0
    persistence_ring_names = {"RMSD of GLO12 persistence", "RMSD of persistence"}
    phone_map = width < 500
    assert "as variable as observed" in default_texts or phone_map
    assert not persistence_ring_names & set(default_texts)
    assert views["default"]["amplitudeLabels"] == []
    assert persistence_ring_names & set(selected_texts) or phone_map
    for view in measured["views"]:
        ring_texts = [label["text"] for label in view["labels"] if label["text"].endswith("× obs std")]
        assert ring_texts, view["name"]
        assert all(re.fullmatch(r"(RMSD = )?\d+(\.\d+)? × obs std", text) for text in ring_texts)
        assert any(text.startswith("RMSD = ") for text in ring_texts)
    if not phone_map:
        assert views["GLONET 3 hovered"]["hoverAmplitudeLabels"] == [AMPLITUDE_LABEL]
        assert views["GLONET 3 selected"]["amplitudeLabels"] == [AMPLITUDE_LABEL]
        assert views["GLONET 3 selected, GLO12 hovered"]["amplitudeLabels"] == [AMPLITUDE_LABEL]
        assert views["GLONET 3 selected, GLO12 hovered"]["hoverAmplitudeLabels"] == []
    assert {"line", "spoke"} <= {label["kind"] for label in labels} <= {"line", "amplitude", "curve", "spoke"}
    assert views["default"]["grid"]["curveEnds"] == []
    assert all(
        re.fullmatch(r"((GLONET 3|GLO12|GLO12 persistence) )?blurred 90 km", text)
        for name in SELECTED_VIEWS
        for text in views[name]["grid"]["curveEnds"]
    )
    assert all(label["leftToRight"] for label in labels)
    assert all(label["tilt"] < 0.02 for label in labels)
    assert all("  " not in label["text"] for label in labels)
    for view in measured["views"]:
        assert all(size == view["noteFontSize"] for size in view["amplitudeFontSizes"])
        assert view["overlappingTexts"] == [], view["name"]
        assert view["pointLabels"]
        for label in view["pointLabels"]:
            beside = SELECTED_LABEL_BESIDE_ITS_POINT if label["selected"] else LABEL_BESIDE_ITS_POINT
            assert label["distance"] <= beside, (view["name"], label)
    for name, hovered_label in HOVERED_VIEWS.items():
        assert views[name]["tip"]["text"].startswith(hovered_label)
        assert views[name]["labelsOnHoverLines"] == []
        assert "Dotted ring" not in views[name]["tip"]["text"]
        if width > 560:
            assert views[name]["tip"]["inPlot"]
            assert views[name]["tip"]["coveredPoints"] == 0
            assert views[name]["tip"]["coveredTexts"] == []
    for label in labels:
        if label["kind"] == "line":
            assert all(abs(offset - 5) < 0.6 for offset in label["offsets"]) or all(
                abs(offset + 12) < 0.6 for offset in label["offsets"]
            )
        if label["kind"] == "amplitude":
            assert label["weakerTowardTheOrigin"]
            assert all(abs(offset - 5) < 0.6 for offset in label["offsets"]) or all(
                abs(offset - 12) < 0.6 for offset in label["offsets"]
            )
        if label["kind"] == "curve":
            assert all(abs(offset - 4) < 0.6 for offset in label["offsets"])
            assert label["beyond"] > 0
        if label["kind"] == "spoke":
            assert (label["beyondTheFrame"] and all(abs(offset + 4) < 0.6 for offset in label["offsets"])) or all(
                abs(offset - 5) < 0.6 for offset in label["offsets"]
            )


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_the_cropped_view_has_finer_spokes_and_marks_the_observations_at_its_edge(tmp_path, width):
    measured = _run_the_page_in_a_browser(tmp_path, _real_sea_level_day_9_data(), LABEL_CHECK_SCRIPT, width)
    whole_map_spokes = len(_in_the_page_script("correlationSpokes", 1.45))

    for view in measured["views"]:
        grid = view["grid"]
        assert grid["spokes"] > whole_map_spokes
        assert grid["arcs"] > 1
        assert grid["frames"] == 1
        assert grid["spokeTicks"] == grid["spokes"]
        assert len(grid["spokeLabels"]) >= 3
        assert len(grid["observationsEdge"]) == 1
        assert grid["observationsEdge"][0].startswith("observations")
        assert grid["outsideTheMap"] == []
        titled = grid["correlationTitles"] == ["correlation"]
        prefixed = [text for text in grid["spokeLabels"] if text.startswith("correlation ")]
        assert (titled and prefixed == []) or (not titled and len(prefixed) == 1)


HOVER_CARD_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const tip = document.getElementById("taylor-tip");
  const target = (label) =>
    [...document.querySelectorAll("#taylor-map .taylor-target")].find((node) =>
      node.getAttribute("aria-label").startsWith(`${label},`),
    );
  const card = () =>
    tip.hidden
      ? null
      : [...tip.children].filter((line) => !line.classList.contains("taylor-tip-close")).map((line) =>
          line.children.length ? [...line.children].map((part) => part.textContent) : line.textContent,
        );
  const hovered = (label) => {
    target(label).dispatchEvent(new FocusEvent("focus"));
    const shown = card();
    target(label).dispatchEvent(new FocusEvent("blur"));
    return shown;
  };
  const cards = Object.fromEntries(["GLONET 3", "GLO12", "GLO12 persistence"].map((label) => [label, hovered(label)]));
  target("GLONET 3").dispatchEvent(new MouseEvent("click", { bubbles: true }));
  const rows = [...tip.querySelectorAll(".taylor-tip-row")];
  const fits = {
    rowsOnOneLine: rows.every((row) => {
      const parts = [...row.children].map((part) => part.getClientRects());
      const tops = new Set(parts.map((rects) => Math.round(rects[0].top)));
      return parts.every((rects) => rects.length === 1) && tops.size === 1;
    }),
    insideTheWindow: tip.getBoundingClientRect().right <= document.documentElement.clientWidth,
  };
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({ cards, tapped: card(), fits });
  window.parent.document.body.append(output);
});
"""


def _with_error_bars(cell: dict, captured: list, drawn: list, compared_with_reference) -> dict:
    error_bars = {"map_covariance": [1e-5, 0.0, 1e-5], "captured": captured, "drawn": drawn}
    return cell | {"error_bars": error_bars, "compared_with_reference": compared_with_reference}


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_the_hover_card_carries_the_error_bars_and_the_range_against_glo12_persistence(tmp_path, width):
    data = _real_sea_level_day_9_data()
    bars = {
        "glonet3": ([0.71, 0.73], [0.83, 0.85], [-0.197, -0.172]),
        "glo12": ([0.709, 0.721], [1.01, 1.03], [-0.018, 0.01]),
        "glo12_persistence": ([0.68, 0.70], [0.98, 1.0], None),
    }
    cells = {name: [_with_error_bars(data["cells"][name][0], *bars[name])] for name in bars}

    measured = _run_the_page_in_a_browser(tmp_path, data | {"cells": cells}, HOVER_CARD_SCRIPT, width)

    glonet_3_card = [
        "GLONET 3",
        ["Correlation", "0.78"],
        ["Std ratio", "0.92 (0.91 to 0.92)"],
        ["RMSD vs GLO12 persistence", "−18 % (−20 to −17)"],
    ]
    assert measured["cards"] == {
        "GLONET 3": glonet_3_card,
        "GLO12": [
            "GLO12",
            ["Correlation", "0.71"],
            ["Std ratio", "1.01 (1.00 to 1.01)"],
            ["RMSD vs GLO12 persistence", "−2 % (−2 to +1)"],
            "Cannot be told apart from GLO12 persistence",
        ],
        "GLO12 persistence": [
            "GLO12 persistence",
            ["Correlation", "0.69"],
            ["Std ratio", "0.99 (0.99 to 1.00)"],
        ],
    }
    rows = {label: [line for line in card if isinstance(line, list)] for label, card in measured["cards"].items()}
    assert {label: len(lines) for label, lines in rows.items()} == {"GLONET 3": 3, "GLO12": 3, "GLO12 persistence": 2}
    assert measured["tapped"] == glonet_3_card
    assert measured["fits"] == {"rowsOnOneLine": True, "insideTheWindow": True}


OVERLAP_TAP_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const tip = document.getElementById("taylor-tip");
  const target = (label) =>
    [...document.querySelectorAll("#taylor-map .taylor-target")].find((node) =>
      node.getAttribute("aria-label").startsWith(`${label},`),
    );
  const tapOnTheCentreOf = (label) => {
    const box = target(label).getBoundingClientRect();
    const x = box.left + box.width / 2;
    const y = box.top + box.height / 2;
    const hit = document.elementFromPoint(x, y);
    hit.dispatchEvent(new MouseEvent("click", { bubbles: true, clientX: x, clientY: y }));
    return {
      hit: hit.getAttribute("aria-label").split(",")[0],
      card: tip.hidden ? null : tip.querySelector(":scope > b").textContent,
      alsoListed: [...tip.querySelectorAll(".taylor-tip-close > b")].map((node) => node.textContent),
    };
  };
  const taps = Object.fromEntries(["GLO12", "GLO12 persistence"].map((label) => [label, tapOnTheCentreOf(label)]));
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify(taps);
  window.parent.document.body.append(output);
});
"""


def _glo12_a_few_pixels_from_glo12_persistence() -> dict:
    data = _real_sea_level_day_9_data()
    persistence = data["cells"]["glo12_persistence"][0]
    glo12 = data["cells"]["glo12"][0]
    near = glo12 | {
        "captured": [persistence["captured"][0] + 0.0008, *glo12["captured"][1:]],
        "drawn": [persistence["drawn"][0], *glo12["drawn"][1:]],
    }
    return data | {"cells": data["cells"] | {"glo12": [near]}}


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_a_tap_on_two_overlapping_points_reaches_the_nearest_and_the_card_lists_both(tmp_path, width):
    taps = _run_the_page_in_a_browser(tmp_path, _glo12_a_few_pixels_from_glo12_persistence(), OVERLAP_TAP_SCRIPT, width)

    assert taps == {
        "GLO12": {"hit": taps["GLO12"]["hit"], "card": "GLO12", "alsoListed": ["GLO12 persistence"]},
        "GLO12 persistence": {
            "hit": taps["GLO12 persistence"]["hit"],
            "card": "GLO12 persistence",
            "alsoListed": ["GLO12"],
        },
    }
    assert any(tap["hit"] != label for label, tap in taps.items())


LEGEND_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const map = document.getElementById("taylor-map");
  const entry = (label) =>
    [...document.querySelectorAll(".taylor-legend-entry")].find((node) => node.textContent.trim() === label);
  const drawn = () => ({
    pressed: [...document.querySelectorAll(".taylor-legend-entry")]
      .filter((node) => node.getAttribute("aria-pressed") === "true")
      .map((node) => node.textContent.trim()),
    allCurves: document.getElementById("taylor-all-curves").getAttribute("aria-pressed"),
    curves: [...map.querySelectorAll("polyline.taylor-curve")].filter((node) => !node.closest("#taylor-hover")).length,
    ellipses: [...map.querySelectorAll(".taylor-ellipse")].filter((node) => !node.closest("#taylor-hover")).length,
    halfCircles: map.querySelectorAll("circle.taylor-places-what-it-draws").length,
    referenceRings: map.querySelectorAll("circle.taylor-ring-reference").length,
  });
  const legend = [...document.querySelectorAll(".taylor-legend-entry")].map((node) => node.textContent.trim());
  const measured = { legend };
  measured.first = drawn();
  entry("GLONET 3").click();
  measured.selected = drawn();
  document.getElementById("taylor-all-curves").click();
  measured.allCurves = drawn();
  document.getElementById("taylor-all-curves").click();
  entry("GLONET 3").click();
  measured.deselected = drawn();
  entry("GLO12").click();
  measured.otherSelected = drawn();
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify(measured);
  window.parent.document.body.append(output);
});
"""


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
def test_a_legend_click_selects_its_model_and_draws_its_curve_ellipse_and_half_circle(tmp_path):
    data = _real_sea_level_day_9_data()
    data["cells"]["glonet3"][0]["error_bars"] = {"map_covariance": [1e-4, 0, 1e-4]}
    data["ellipse_scale"] = 5.99

    measured = _run_the_page_in_a_browser(tmp_path, data, LEGEND_SCRIPT, 1280)

    assert set(measured["legend"]) == {"GLONET 3", "GLO12", "GLO12 persistence"}
    assert measured["first"] == {
        "pressed": [],
        "allCurves": "false",
        "curves": 0,
        "ellipses": 0,
        "halfCircles": 0,
        "referenceRings": 0,
    }
    assert measured["selected"] == {
        "pressed": ["GLONET 3"],
        "allCurves": "false",
        "curves": 1,
        "ellipses": 1,
        "halfCircles": 1,
        "referenceRings": 1,
    }
    assert measured["allCurves"]["allCurves"] == "true"
    assert measured["allCurves"]["curves"] == 3
    assert measured["deselected"] == measured["first"]
    assert measured["otherSelected"]["pressed"] == ["GLO12"]
    assert measured["otherSelected"]["curves"] == 1


MODEL_COLOURS_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const colours = () =>
    Object.fromEntries(
      [...document.querySelectorAll("#taylor-map circle.taylor-point")].map((node) => [
        node.getAttribute("class"),
        getComputedStyle(node).fill === "none" ? getComputedStyle(node).stroke : getComputedStyle(node).fill,
      ]),
    );
  const swatches = () =>
    [...document.querySelectorAll(".taylor-legend-entry .taylor-swatch")].map((node) => getComputedStyle(node).color);
  const light = { points: colours(), swatches: swatches() };
  document.body.classList.add("quarto-dark");
  const dark = { points: colours(), swatches: swatches() };
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({ light, dark });
  window.parent.document.body.append(output);
});
"""


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
def test_each_model_has_its_own_colour_in_both_themes(tmp_path):
    measured = _run_the_page_in_a_browser(tmp_path, _full_page_data(), MODEL_COLOURS_SCRIPT, 1280)
    models = len(_full_page_data()["cells"])

    for theme in ("light", "dark"):
        assert len(measured[theme]["points"]) == models, theme
        assert len(set(measured[theme]["points"].values())) == models, theme
        assert len(measured[theme]["swatches"]) == models, theme
        assert len(set(measured[theme]["swatches"])) == models, theme
    assert measured["light"]["swatches"] != measured["dark"]["swatches"]


def _sample_and_spread_page_data() -> dict:
    samples = {
        name: page_cells(
            {name: get_captured_drawn_from_scores_file(str(ASSETS_DIRECTORY / f"{name}_sample.global.scores.json"))}
        )[name]
        for name in ("glo12", "glo36v1", "glonet", "hclimrep", "langya", "wenhai", "xihe")
    }
    spread = [
        _cell(layer, lead_day, [0.4 + 0.04 * index + 0.01 * lead_day], [0.4 + 0.05 * index + 0.03 * lead_day])
        | {"error_bars": {"map_covariance": [0.0002 * lead_day, 0, 0.0004 * lead_day]}}
        for index, layer in enumerate({"variable": variable, "depth": depth} for variable, depth in PAGE_LAYERS)
        for lead_day in PAGE_LEAD_DAYS
    ]
    return {
        "version": "sample",
        "reference": "glo12",
        "ellipse_scale": 5.99,
        "labels": {},
        "cells": samples | {"spread": spread},
    }


CROP_CHECK_SCRIPT = """
const api = require(process.argv[1]);
const data = JSON.parse(require("fs").readFileSync(0, "utf8"));
const heightRatio = 600 / 640;
const layers = api.availableLayers(data).map((layer) => {
  const crop = api.layerCrop(data, layer);
  const outside = api
    .availableLeadDays(data, layer)
    .flatMap((leadDay) =>
      api.modelPoints(data, layer, leadDay).map((point) => {
        const cell = data.cells[point.name].find(
          (other) => other.variable === layer.variable && other.depth === layer.depth && other.lead_day === leadDay,
        );
        const extent = api.ellipseExtent(cell.error_bars && cell.error_bars.map_covariance, data.ellipse_scale);
        const inside =
          crop.x0 - 1e-9 <= point.x - extent.x &&
          point.x + extent.x <= crop.x0 + crop.span + 1e-9 &&
          crop.y0 - 1e-9 <= point.y - extent.y &&
          point.y + extent.y <= crop.y0 + crop.span * heightRatio + 1e-9;
        return inside ? null : [point.name, leadDay];
      }),
    )
    .filter(Boolean);
  return { layer, leadDays: api.availableLeadDays(data, layer).length, outside };
});
process.stdout.write(JSON.stringify(layers));
"""


def test_the_crop_of_a_layer_holds_every_point_and_ellipse_of_every_lead_day():
    layers = json.loads(
        subprocess.run(
            ["node", "-e", CROP_CHECK_SCRIPT, str(PAGE_SCRIPT)],
            input=json.dumps(_sample_and_spread_page_data()),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )

    assert len(layers) == len(PAGE_LAYERS)
    for layer in layers:
        assert layer["leadDays"] > 1, layer["layer"]
        assert layer["outside"] == [], layer["layer"]


PAGE_HEIGHT_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const filters = document.querySelector(".taylor-filters").getBoundingClientRect();
  const hint = document.querySelector(".taylor-hint").getBoundingClientRect();
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({
    height: hint.bottom - filters.top,
    horizontalScroll: document.documentElement.scrollWidth > document.documentElement.clientWidth,
  });
  window.parent.document.body.append(output);
});
"""


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width, height", [(1280, 800), (390, 844)])
def test_the_controls_the_map_and_the_hint_fit_one_screen(tmp_path, width, height):
    measured = _run_the_page_in_a_browser(tmp_path, _full_page_data(), PAGE_HEIGHT_SCRIPT, width, height)

    assert 0 < measured["height"] <= height
    assert not measured["horizontalScroll"]


PHONE_LAYOUT_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const svg = document.getElementById("taylor-map");
  const tip = document.getElementById("taylor-tip");
  const hint = document.querySelector(".taylor-hint");
  const target = (label) =>
    [...svg.querySelectorAll(".taylor-target")].find((node) => node.getAttribute("aria-label").startsWith(`${label},`));
  const hintTop = () => hint.getBoundingClientRect().top;
  const mapTop = () => svg.getBoundingClientRect().top;
  const before = { hint: hintTop(), map: mapTop() };
  target("GLONET 3").dispatchEvent(new MouseEvent("click", { bubbles: true }));
  const tipBox = tip.getBoundingClientRect();
  const hintBox = hint.getBoundingClientRect();
  const tapped = {
    inFlow: tip.classList.contains("taylor-tip-in-flow"),
    tipHeight: tipBox.height,
    tipBelowTheMap: tipBox.top >= svg.getBoundingClientRect().bottom,
    hintShift: hintBox.top - before.hint,
    mapShift: mapTop() - before.map,
    tipCoversTheHint: tipBox.bottom > hintBox.top && tipBox.top < hintBox.bottom,
  };
  target("GLONET 3").dispatchEvent(new FocusEvent("blur"));
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({ tapped, hintShiftOnceHidden: hintTop() - before.hint, hidden: tip.hidden });
  window.parent.document.body.append(output);
});
"""


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_on_a_phone_the_card_takes_its_own_place_under_the_map_and_pushes_the_help_text_down(tmp_path, width):
    measured = _run_the_page_in_a_browser(tmp_path, _real_sea_level_day_9_data(), PHONE_LAYOUT_SCRIPT, width)
    tapped = measured["tapped"]

    assert not tapped["tipCoversTheHint"]
    assert tapped["mapShift"] == 0
    assert measured["hidden"]
    assert measured["hintShiftOnceHidden"] == 0
    if width > 560:
        assert not tapped["inFlow"]
        assert tapped["hintShift"] == 0
    else:
        assert tapped["inFlow"]
        assert tapped["tipBelowTheMap"]
        assert tapped["hintShift"] >= tapped["tipHeight"]


TAP_OUTSIDE_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const tip = document.getElementById("taylor-tip");
  const shown = () => !tip.hidden;
  const press = (node) => node.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, pointerType: "touch" }));
  [...document.querySelectorAll("#taylor-map .taylor-target")]
    .find((node) => node.getAttribute("aria-label").startsWith("GLONET 3,"))
    .dispatchEvent(new MouseEvent("click", { bubbles: true }));
  const afterTheTap = shown();
  press(tip.querySelector("b"));
  const afterATapOnTheCard = shown();
  press(document.querySelector(".taylor-hint"));
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({ afterTheTap, afterATapOnTheCard, afterATapOutsideTheMap: shown() });
  window.parent.document.body.append(output);
});
"""


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [820, 390])
def test_a_tap_outside_the_map_and_the_card_closes_the_card(tmp_path, width):
    measured = _run_the_page_in_a_browser(tmp_path, _real_sea_level_day_9_data(), TAP_OUTSIDE_SCRIPT, width)

    assert measured == {"afterTheTap": True, "afterATapOnTheCard": True, "afterATapOutsideTheMap": False}


GRID_THEME_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  const svg = document.getElementById("taylor-map");
  const selectors = {
    frame: ["circle.taylor-frame", "stroke"],
    spoke: ["line.taylor-spoke", "stroke"],
    arc: ["circle.taylor-arc", "stroke"],
    ring: ["circle.taylor-ring", "stroke"],
    observationsCross: ["line.taylor-perfect", "stroke"],
    spokeLabel: [".taylor-spoke-label", "fill"],
    axisTitle: [".taylor-axis-title", "fill"],
    observationsEdge: [".taylor-observations-edge", "fill"],
  };
  const surfaceProbe = Object.assign(document.createElement("div"), { style: "background: var(--taylor-surface)" });
  svg.parentElement.append(surfaceProbe);
  const colours = () => ({
    surface: getComputedStyle(surfaceProbe).backgroundColor,
    grid: Object.fromEntries(
      Object.entries(selectors).map(([name, [selector, property]]) => [
        name,
        getComputedStyle(svg.querySelector(selector))[property],
      ]),
    ),
  });
  const light = colours();
  document.body.classList.add("quarto-dark");
  const dark = colours();
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({ light, dark });
  window.parent.document.body.append(output);
});
"""


def _lightness(colour: str) -> float:
    red, green, blue = (int(value) for value in re.findall(r"\d+", colour)[:3])
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
@pytest.mark.parametrize("width", [1280, 390])
def test_the_grid_is_darker_than_the_surface_in_light_and_lighter_in_dark(tmp_path, width):
    measured = _run_the_page_in_a_browser(tmp_path, _real_sea_level_day_9_data(), GRID_THEME_SCRIPT, width)
    light, dark = measured["light"], measured["dark"]

    assert _lightness(dark["surface"]) < 60 < 200 < _lightness(light["surface"])
    for name in light["grid"]:
        assert _lightness(light["grid"][name]) < _lightness(light["surface"]), name
        assert _lightness(dark["grid"][name]) > _lightness(dark["surface"]), name


def test_the_page_moved_from_captured_drawn_to_taylor_diagram():
    website = Path(__file__).parent.parent / "website"
    sources = [
        path for path in website.rglob("*") if path.is_file() and path.suffix in {".qmd", ".yml", ".js", ".py", ".css"}
    ]

    assert (website / "taylor-diagram" / "index.qmd").exists()
    assert not (website / "captured-drawn").exists()
    assert "taylor-diagram/index.qmd" in (website / "_quarto.yml").read_text()
    assert "../taylor-diagram/index.qmd" in (website / "evaluation-methods" / "index.qmd").read_text()
    assert [path for path in sources if "captured-drawn" in path.read_text()] == []


DARK_COLOURS_SCRIPT = """
document.addEventListener("DOMContentLoaded", () => {
  document.body.classList.add("quarto-dark");
  const value = (node, name) => getComputedStyle(node).getPropertyValue(name).trim();
  const page = document.querySelector(".taylor-page");
  const pageNames = [...document.styleSheets[0].cssRules]
    .filter((rule) => rule.selectorText === ".taylor-page")
    .flatMap((rule) => [...rule.style].filter((name) => name.startsWith("--taylor-")));
  const siteNames = [...document.styleSheets[0].cssRules]
    .filter((rule) => rule.selectorText === "body.quarto-dark")
    .flatMap((rule) => [...rule.style].filter((name) => name.startsWith("--ob-")));
  const output = Object.assign(document.createElement("pre"), { id: "measured" });
  output.textContent = JSON.stringify({
    page: Object.fromEntries(pageNames.map((name) => [name, value(page, name)])),
    site: Object.fromEntries(siteNames.map((name) => [name, value(document.body, name)])),
  });
  window.parent.document.body.append(output);
});
"""


@pytest.mark.skipif(BROWSER is None, reason="no headless browser is installed")
def test_in_the_dark_theme_every_colour_of_the_page_is_a_colour_of_the_site(tmp_path):
    measured = _run_the_page_in_a_browser(tmp_path, _real_sea_level_day_9_data(), DARK_COLOURS_SCRIPT, 1280)

    assert len(measured["page"]) == 7
    assert len(measured["site"]) > 10
    assert {name: value for name, value in measured["page"].items() if value not in measured["site"].values()} == {}
