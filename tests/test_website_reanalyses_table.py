# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "website"))

from helpers import reanalyses_table, s3_discovery  # noqa: E402

SAMPLE_SCORES_FILE = PROJECT_ROOT / "assets" / "reanalysis_sample.global.reanalysis-scores.json"
SAMPLE = json.loads(SAMPLE_SCORES_FILE.read_text(encoding="utf-8"))


def _score_cells(table: str) -> list[str]:
    return table.split("<tbody>")[1].split("<td>")[4:]


def test_a_product_has_one_line_with_every_score():
    table = reanalyses_table.reanalyses_table_of([SAMPLE, SAMPLE | {"challenger": "glorys12"}])

    assert table.split("<tbody>")[1].count("<tr>") == 2
    assert "<td>reanalysis_sample</td><td>1/4°</td><td>7</td>" in table
    assert ">GLORYS12 reanalysis</a>" in table


def test_scores_are_marked_by_what_the_product_assimilated():
    cells = _score_cells(reanalyses_table.reanalyses_table_of([SAMPLE]))

    assert len(cells) == len(SAMPLE["rows"]) == 12
    assert cells[0].startswith("0.757?<")
    assert cells[1].startswith("0.522<")
    assert "*<" in cells[10] and "*<" in cells[11]


def test_a_missing_score_leaves_an_empty_cell():
    cells = _score_cells(reanalyses_table.reanalyses_table_of([SAMPLE | {"rows": SAMPLE["rows"][1:]}]))

    assert cells[0] == "</td>"


def test_the_page_lists_the_reanalyses_of_the_index(tmp_path, monkeypatch):
    index = {"versions": {"1.0.0": {"challengers": [], "reanalyses": ["reanalysis_sample"]}}}
    monkeypatch.setattr(s3_discovery, "_evaluation_index_cache", index)
    monkeypatch.setattr(reanalyses_table, "DOWNLOADED_SCORES_DIRECTORY", str(tmp_path))
    (tmp_path / "1.0.0").mkdir()
    (tmp_path / "1.0.0" / SAMPLE_SCORES_FILE.name).write_text(json.dumps(SAMPLE), encoding="utf-8")

    assert "reanalysis_sample" in reanalyses_table.reanalyses_table()


def test_the_page_has_no_table_before_the_first_publication(monkeypatch):
    monkeypatch.setattr(s3_discovery, "_evaluation_index_cache", {"versions": {"1.0.0": {"challengers": []}}})

    assert reanalyses_table.reanalyses_table() == "No reanalysis scores are published yet.\n"
