# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from pathlib import Path
import sys

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
WEBSITE_DIRECTORY = REPOSITORY_DIRECTORY / "website"
sys.path.insert(0, str(WEBSITE_DIRECTORY))

from helpers.taylor_diagram_data import page_cells  # noqa: E402
from helpers.scores_file_reader import (  # noqa: E402
    get_all_model_scores_from_scores_file,
    get_captured_drawn_from_scores_file,
)

SCORES_FILE_PATH = REPOSITORY_DIRECTORY / "assets" / "glonet_sample.global.scores.json"


def test_reader_gives_a_score_for_each_metric_of_the_scores_file():
    scores = get_all_model_scores_from_scores_file(str(SCORES_FILE_PATH), "glonet_sample")

    assert len(scores) == 9
    assert scores["rmsd_variables_glorys"].depths["Surface"].variables["temperature"].unit


def test_reader_gives_an_empty_score_for_a_metric_without_rows(tmp_path):
    scores_file = json.loads(SCORES_FILE_PATH.read_text(encoding="utf-8"))
    scores_file["rows"] = [row for row in scores_file["rows"] if row["reference"] != "observations"]
    scores_file_path = tmp_path / "glonet_sample.global.scores.json"
    scores_file_path.write_text(json.dumps(scores_file), encoding="utf-8")

    scores = get_all_model_scores_from_scores_file(str(scores_file_path), "glonet_sample")

    assert scores["rmsd_variables_observations"].depths == {}


def _scores_file_with_captured_drawn_on_the_first_class4_row(tmp_path) -> tuple[Path, dict]:
    scores_file = json.loads(SCORES_FILE_PATH.read_text(encoding="utf-8"))
    rows = [{key: value for key, value in row.items() if key != "captured_drawn"} for row in scores_file["rows"]]
    first_class4_index = next(index for index, row in enumerate(rows) if row["reference"] == "observations")
    captured_drawn = {
        "count": 10,
        "observed_variance": 2.0,
        "bias": 0.1,
        "smoothing_widths_km": [0.0, 30.0],
        "captured": [0.8, 0.7],
        "drawn": [0.9, 0.6],
    }
    rows[first_class4_index] = rows[first_class4_index] | {"captured_drawn": captured_drawn}
    scores_file_path = tmp_path / "glonet_sample.global.scores.json"
    scores_file_path.write_text(json.dumps(scores_file | {"rows": rows}), encoding="utf-8")
    return scores_file_path, rows[first_class4_index]


def test_reader_gives_the_captured_drawn_field_of_each_class4_row(tmp_path):
    scores_file_path, row = _scores_file_with_captured_drawn_on_the_first_class4_row(tmp_path)

    cells = get_captured_drawn_from_scores_file(str(scores_file_path))

    start_dates = json.loads(scores_file_path.read_text(encoding="utf-8"))["captured_drawn_start_dates"]
    location = {"variable": row["variable"], "depth": row["depth"], "lead_day": row["lead_day"]}
    assert cells == [location | {"start_dates": start_dates} | row["captured_drawn"]]


def test_reader_gives_no_captured_drawn_for_an_older_scores_file(tmp_path):
    scores_file = json.loads(SCORES_FILE_PATH.read_text(encoding="utf-8"))
    rows = [{key: value for key, value in row.items() if key != "captured_drawn"} for row in scores_file["rows"]]
    scores_file_path = tmp_path / "glonet_sample.global.scores.json"
    scores_file_path.write_text(json.dumps(scores_file | {"rows": rows}), encoding="utf-8")

    assert get_captured_drawn_from_scores_file(str(scores_file_path)) == []
    assert len(get_all_model_scores_from_scores_file(str(scores_file_path), "glonet_sample")) == 9


def test_the_page_keeps_every_smoothing_width_of_every_challenger():
    cell = {
        "variable": "sea_surface_height_above_geoid",
        "depth": "surface",
        "lead_day": 1,
        "count": 10,
        "observed_variance": 2.0,
        "bias": 0.1,
        "smoothing_widths_km": [0.0, 30.0],
        "captured": [0.8, 0.7],
        "drawn": [0.9, 0.6],
    }
    location = {"variable": cell["variable"], "depth": cell["depth"], "lead_day": 1}

    cells = page_cells({"glo12": [cell], "glonet": [cell]})

    every_width = {"smoothing_widths_km": [0.0, 30.0], "captured": [0.8, 0.7], "drawn": [0.9, 0.6]}
    without_error_bars = {"error_bars": None, "compared_with_reference": None}
    assert cells == {
        "glo12": [location | every_width | without_error_bars],
        "glonet": [location | every_width | without_error_bars],
    }
