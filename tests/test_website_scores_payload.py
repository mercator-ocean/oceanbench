# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from pathlib import Path
import sys

WEBSITE_DIRECTORY = Path(__file__).resolve().parents[1] / "website"
sys.path.insert(0, str(WEBSITE_DIRECTORY))

from helpers.scores_payload import scores_payload  # noqa: E402

METRIC_TITLES = {"rmsd_variables_glorys": "RMSD of variables compared to GLORYS"}
SECTIONS = {"reanalysis": {"depth_metric": "rmsd_variables_glorys", "flat_metrics": []}}


def _version_bundle(score: float) -> dict:
    return {
        "regions": {
            "global": {
                "display_name": "Global",
                "challengers": {
                    "glonet": {
                        "rmsd_variables_glorys": {
                            "name": "glonet",
                            "depths": {
                                "Surface": {
                                    "variables": {
                                        "temperature": {"unit": "°C", "data": {"1": score, "2": score * 2}},
                                    }
                                }
                            },
                        }
                    }
                },
                "challenger_names": ["glonet"],
            }
        },
        "region_order": ["global"],
    }


def _payload(version_bundles: dict, default_version: str):
    return scores_payload(version_bundles, default_version, METRIC_TITLES, SECTIONS, {"0.6.1": "0.6.0"})


def test_page_embeds_only_the_default_version_and_lists_all_versions():
    payload = _payload({"0.6.0": _version_bundle(0.5), "0.5.0": _version_bundle(0.4)}, "0.6.0")

    embedded = json.loads(payload.embedded)

    assert list(embedded["versions"]) == ["0.6.0"]
    assert embedded["version_order"] == ["0.6.0", "0.5.0"]
    assert embedded["default_version"] == "0.6.0"
    assert embedded["metric_titles"] == METRIC_TITLES
    assert embedded["sections"] == SECTIONS
    assert embedded["compatible_versions"] == {"0.6.1": "0.6.0"}


def test_other_versions_are_published_separately():
    payload = _payload({"0.6.0": _version_bundle(0.5), "0.5.0": _version_bundle(0.4)}, "0.6.0")

    assert list(payload.deferred) == ["0.5.0"]
    assert json.loads(payload.deferred["0.5.0"]) == _version_bundle(0.4)


def test_scores_are_published_unchanged():
    payload = _payload({"0.6.0": _version_bundle(9.764688), "0.5.0": _version_bundle(110.239433)}, "0.6.0")

    assert json.loads(payload.embedded)["versions"]["0.6.0"] == _version_bundle(9.764688)
    assert json.loads(payload.deferred["0.5.0"]) == _version_bundle(110.239433)


def _compact(serialized: str) -> str:
    return json.dumps(json.loads(serialized), separators=(",", ":"))


def test_published_json_has_no_insignificant_whitespace():
    payload = _payload({"0.6.0": _version_bundle(0.5), "0.5.0": _version_bundle(0.4)}, "0.6.0")

    assert payload.embedded == _compact(payload.embedded)
    assert payload.deferred["0.5.0"] == _compact(payload.deferred["0.5.0"])


def test_a_version_bundle_carries_the_source_of_each_challenger_from_the_index(monkeypatch):
    from helpers import s3_discovery, version_bundles

    sources = {"glonet": "this branch", "glo12": "from main", "absent": "this branch"}
    index = {"default": "0.7.0", "versions": {"0.7.0": {"challengers": ["glo12", "glonet"], "sources": sources}}}
    monkeypatch.setattr(s3_discovery, "_evaluation_index_cache", index)
    monkeypatch.setattr(version_bundles, "discover_downloaded_scores_files", lambda *_: {"global": ["glo12", "glonet"]})
    monkeypatch.setattr(version_bundles, "_load_scores", lambda *_: {"metric": {}})
    bundle = version_bundles._version_bundle("0.7.0", strict=True)
    assert bundle["challenger_sources"] == {"glonet": "this branch", "glo12": "from main"}
    del index["versions"]["0.7.0"]["sources"]
    assert version_bundles._version_bundle("0.7.0", strict=True)["challenger_sources"] == {}


def test_years_are_grouped_under_their_own_library_versions(monkeypatch):
    from helpers import version_bundles

    library_versions = {"2024": "0.8.0", "2025": "0.10.0"}

    def fake_version_bundle(version, strict):
        return {"library_version": library_versions.get(version, version), "region_order": ["global"]}

    monkeypatch.setattr(version_bundles, "_version_bundle", fake_version_bundle)
    monkeypatch.setattr(version_bundles, "_canonicalize_bundle", lambda bundle: bundle)
    monkeypatch.setattr(version_bundles, "available_versions", lambda: ("0.7.0",))
    monkeypatch.setattr(version_bundles, "default_version", lambda: "0.7.0")

    bundles, default_bundle, metadata = version_bundles.version_bundles()

    assert "2024-2025" not in bundles
    assert metadata["library_year_bundles"] == {"0.8.0": {"2024": "2024"}, "0.10.0": {"2025": "2025"}}
    assert default_bundle == "2024"
