# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import sys
from pathlib import Path

import pytest

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "website"))

from helpers import challengers_table as challengers_table_module  # noqa: E402


@pytest.fixture
def published_challengers(monkeypatch):
    def publish(challenger_names: list[str]) -> None:
        monkeypatch.setattr(challengers_table_module, "default_version", lambda: "0.0.0")
        monkeypatch.setattr(
            challengers_table_module,
            "discover_downloaded_scores_files",
            lambda scores_directory, version: {"global": challenger_names},
        )

    return publish


def _table_rows(row_start: str) -> list[str]:
    return [line for line in challengers_table_module.challengers_table().splitlines() if line.startswith(row_start)]


def test_a_challenger_with_one_organisation_links_its_name(published_challengers):
    published_challengers(["glo12"])

    glo12_rows = _table_rows("| [GLO12]")

    assert len(glo12_rows) == 1
    assert "| [Mercator Ocean](https://mercator-ocean.eu) |" in glo12_rows[0]


def test_the_resolutions_of_a_system_share_its_row(published_challengers):
    published_challengers(["glo12", "glo12_1_degree", "glo12_persistence", "glo12_persistence_1_degree"])

    glo12_rows = _table_rows("| [GLO12")

    assert len(glo12_rows) == 2
    assert "{#glo12}[]{#glo12_1_degree} |" in glo12_rows[0]
    assert "| 1/12° and 1° |" in glo12_rows[0]
    assert "{#glo12_persistence}[]{#glo12_persistence_1_degree} |" in glo12_rows[1]


def test_a_challenger_with_two_organisations_links_each_name(published_challengers):
    published_challengers(["njord", "njord_1_degree"])

    njord_rows = _table_rows("| [Njord]")

    assert len(njord_rows) == 1
    assert (
        "| [University of Helsinki](https://www.helsinki.fi/en), [Linköping University](https://liu.se/en) |"
        in njord_rows[0]
    )
