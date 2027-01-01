# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "website"))

from helpers import taylor_diagram_payload as taylor_diagram_payload_module  # noqa: E402

ROW = {"variable": "temperature", "depth": "surface", "lead_day": 1}
TAYLOR = {"correlation": 0.812345, "standard_deviation_ratio": 0.9, "uncertainty": [0.000123456, 0.0, 0.0002]}


def test_the_diagram_holds_the_twelfth_degree_challengers_with_taylor_statistics(monkeypatch):
    rows_by_challenger = {
        "glonet": [ROW | {"taylor": TAYLOR}, ROW | {"lead_day": 2}],
        "glo12_1_degree": [ROW | {"taylor": TAYLOR}],
        "xihe": [ROW],
    }
    monkeypatch.setattr(
        taylor_diagram_payload_module,
        "discover_downloaded_scores_files",
        lambda directory, version: {"global": list(rows_by_challenger)},
    )

    def get(url, timeout):
        challenger_name = url.rsplit("/", 1)[-1].removesuffix(".global.scores.json")
        return SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"rows": rows_by_challenger[challenger_name]}
        )

    monkeypatch.setattr(taylor_diagram_payload_module.requests, "get", get)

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
