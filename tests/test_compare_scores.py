# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import copy
import importlib.util
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_compare_scores_module():
    module_path = Path(__file__).with_name("compare_scores.py")
    spec = importlib.util.spec_from_file_location("compare_scores", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare_scores = _load_compare_scores_module()

REFERENCE_SCORES = json.loads((PROJECT_ROOT / "assets" / "glonet_sample.global.scores.json").read_text("utf-8"))


def _scores_with_first_row(**fields) -> dict:
    scores = copy.deepcopy(REFERENCE_SCORES)
    scores["rows"][0] |= fields
    return scores


def test_identical_scores_have_no_difference() -> None:
    assert compare_scores.scores_differences(REFERENCE_SCORES, copy.deepcopy(REFERENCE_SCORES)) == []


def test_tolerates_drift_in_the_last_printed_decimal() -> None:
    value = REFERENCE_SCORES["rows"][0]["value"]

    assert compare_scores.scores_differences(REFERENCE_SCORES, _scores_with_first_row(value=value + 1e-6)) == []


def test_rejects_material_value_changes() -> None:
    value = REFERENCE_SCORES["rows"][0]["value"]

    differences = compare_scores.scores_differences(REFERENCE_SCORES, _scores_with_first_row(value=value + 1e-4))

    assert len(differences) == 1
    assert "value" in differences[0]


def test_rejects_a_missing_value_and_a_changed_observation_count() -> None:
    observation_row_index = next(
        index for index, row in enumerate(REFERENCE_SCORES["rows"]) if row["reference"] == "observations"
    )
    scores = _scores_with_first_row(value=None)
    scores["rows"][observation_row_index]["observations"] += 1

    assert len(compare_scores.scores_differences(REFERENCE_SCORES, scores)) == 2


def test_reports_missing_rows_and_header_changes() -> None:
    scores = copy.deepcopy(REFERENCE_SCORES)
    removed_row = scores["rows"].pop()
    scores["lead_days_count"] = 5
    scores["captured_drawn_start_dates"] = scores["captured_drawn_start_dates"][1:]

    differences = compare_scores.scores_differences(REFERENCE_SCORES, scores)

    assert differences[0].startswith("lead_days_count:")
    assert differences[1].startswith("captured_drawn_start_dates:")
    assert differences[2] == f"missing row {tuple(removed_row[field] for field in compare_scores.ROW_KEY_FIELDS)}"


def _captured_drawn(captured: float, count: int = 10) -> dict:
    return {
        "count": count,
        "observed_variance": 0.5,
        "bias": 0.1,
        "captured": captured,
        "drawn": 0.9,
    }


def test_tolerates_float_noise_in_the_captured_drawn_field_but_not_a_change() -> None:
    reference = _scores_with_first_row(captured_drawn=_captured_drawn(0.8))
    noisy = _scores_with_first_row(captured_drawn=_captured_drawn(0.8 + 1e-12))
    changed = _scores_with_first_row(captured_drawn=_captured_drawn(0.81))
    other_count = _scores_with_first_row(captured_drawn=_captured_drawn(0.8, count=11))
    missing = _scores_with_first_row()

    assert compare_scores.scores_differences(reference, noisy) == []
    assert compare_scores.scores_differences(reference, changed) != []
    assert compare_scores.scores_differences(reference, other_count) != []
    assert compare_scores.scores_differences(reference, missing) != []


def test_tolerates_a_change_in_the_last_kept_digit_of_the_per_start_sums_only() -> None:
    def with_per_start(error_square_sum: float) -> dict:
        return _scores_with_first_row(
            captured_drawn=_captured_drawn(0.8) | {"per_start": {"count": [10], "error_square_sum": [error_square_sum]}}
        )

    reference = with_per_start(123456.0)

    assert compare_scores.scores_differences(reference, with_per_start(123457.0)) == []
    assert compare_scores.scores_differences(reference, with_per_start(123470.0)) != []
    assert (
        compare_scores.scores_differences(_scores_with_first_row(value=1.0), _scores_with_first_row(value=1.00001))
        != []
    )


def test_rejects_a_run_without_captured_drawn_against_a_reference_with_them() -> None:
    without_captured_drawn = {
        key: value for key, value in REFERENCE_SCORES.items() if key != "captured_drawn_start_dates"
    } | {
        "rows": [
            {key: value for key, value in row.items() if key != "captured_drawn"} for row in REFERENCE_SCORES["rows"]
        ]
    }
    rows_with_captured_drawn = [row for row in REFERENCE_SCORES["rows"] if "captured_drawn" in row]

    differences = compare_scores.scores_differences(REFERENCE_SCORES, without_captured_drawn)

    assert rows_with_captured_drawn
    assert differences[0].startswith("captured_drawn_start_dates:")
    assert len(differences) == 1 + len(rows_with_captured_drawn)
