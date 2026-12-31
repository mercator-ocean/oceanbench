# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
# SPDX-License-Identifier: EUPL-1.2

import sys
from pathlib import Path

WEBSITE_DIRECTORY = Path(__file__).resolve().parents[1] / "website"
sys.path.insert(0, str(WEBSITE_DIRECTORY))

from download_scores import _version_already_downloaded  # noqa: E402


def test_version_is_not_current_when_a_published_score_is_missing(monkeypatch, tmp_path):
    published = {"global": {"glo12": "glo12.global.scores.json", "glonet": "glonet.global.scores.json"}, "ibi": {}}
    monkeypatch.setattr("download_scores.discover_published_scores_files", lambda _: published)
    monkeypatch.setattr("download_scores.discover_downloaded_scores_files", lambda *_: {"global": ["glo12"], "ibi": []})

    assert not _version_already_downloaded("2025")


def test_version_is_current_when_all_published_scores_are_downloaded(monkeypatch, tmp_path):
    published = {"global": {"glo12": "glo12.global.scores.json", "glonet": "glonet.global.scores.json"}, "ibi": {}}
    monkeypatch.setattr("download_scores.discover_published_scores_files", lambda _: published)
    monkeypatch.setattr(
        "download_scores.discover_downloaded_scores_files", lambda *_: {"global": ["glo12", "glonet"], "ibi": []}
    )

    assert _version_already_downloaded("2025")
