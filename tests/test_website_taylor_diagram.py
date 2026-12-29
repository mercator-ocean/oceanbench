# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from pathlib import Path

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "website"))

from helpers import taylor_diagram_payload as taylor_diagram_payload_module  # noqa: E402

ROW = {"variable": "temperature", "depth": "surface", "lead_day": 1}
TAYLOR = {"correlation": 0.812345, "standard_deviation_ratio": 0.9, "uncertainty": [0.000123456, 0.0, 0.0002]}


def test_the_diagram_holds_the_twelfth_degree_challengers_with_taylor_statistics(tmp_path, monkeypatch):
    rows_by_challenger = {
        "glonet": [ROW | {"taylor": TAYLOR}, ROW | {"lead_day": 2}],
        "glo12_1_degree": [ROW | {"taylor": TAYLOR}],
        "xihe": [ROW],
    }
    for challenger_name, rows in rows_by_challenger.items():
        (tmp_path / challenger_name).write_text(json.dumps({"rows": rows}), encoding="utf-8")
    monkeypatch.setattr(
        taylor_diagram_payload_module,
        "discover_downloaded_scores_files",
        lambda directory, version: {"global": list(rows_by_challenger)},
    )
    monkeypatch.setattr(
        taylor_diagram_payload_module,
        "downloaded_scores_file_path",
        lambda directory, version, challenger_name, region: tmp_path / challenger_name,
    )

    payload = json.loads(taylor_diagram_payload_module.taylor_diagram_payload("0.0.0"))

    assert payload["depths_by_variable"]["temperature"][0] == "Surface"
    assert [challenger["name"] for challenger in payload["challengers"]] == ["glonet"]
    assert payload["challengers"][0]["positions"] == {
        "temperature|Surface|1": {
            "correlation": 0.8123,
            "standard_deviation_ratio": 0.9,
            "uncertainty": [0.0001235, 0.0, 0.0002],
        }
    }
