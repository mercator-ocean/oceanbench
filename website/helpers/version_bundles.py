# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
from copy import deepcopy

from helpers.challenger_metadata import challenger_category, challenger_label, challenger_note
from helpers.published_regions import (
    published_region_ids_with_scores_files,
    published_region_label,
    published_region_metadata,
)
from helpers.s3_discovery import (
    DOWNLOADED_SCORES_DIRECTORY,
    challenger_sources,
    discover_downloaded_scores_files,
    downloaded_scores_file_path,
    available_versions,
    default_version,
    version_sort_key,
)
from helpers.scores_file_reader import get_all_model_scores_from_scores_file
from helpers.published_versions import (
    COMBINED_VERSION,
    COMBINED_VERSION_LABEL,
    DISPLAYED_YEAR_VERSIONS,
)
from helpers.score_aggregation import averaged_version_bundle


COMBINED_CHALLENGER_ALIASES = {
    "langyaV2": "langya",
    "langyaV2_1_degree": "langya_1_degree",
}


def _canonicalize_combined_bundle(bundle: dict) -> dict:
    """Use stable challenger keys when averaging reports produced in different years."""
    return _canonicalize_bundle(bundle)


def _canonicalize_bundle(bundle: dict) -> dict:
    """Use stable challenger keys when score indexes contain legacy aliases."""
    result = deepcopy(bundle)
    for region in result["regions"].values():
        challengers = {}
        for challenger_name, scores in region["challengers"].items():
            canonical_name = COMBINED_CHALLENGER_ALIASES.get(challenger_name, challenger_name)
            # Prefer the canonical score when an index still exposes a legacy alias.
            if canonical_name not in challengers or challenger_name not in COMBINED_CHALLENGER_ALIASES:
                challengers[canonical_name] = scores
        region["challengers"] = challengers
        region["challenger_names"] = list(challengers)
    for metadata_key in ("challenger_labels", "challenger_notes", "challenger_sources", "challenger_categories"):
        metadata = result.get(metadata_key, {})
        canonical_metadata = {}
        for challenger_name, value in metadata.items():
            canonical_name = COMBINED_CHALLENGER_ALIASES.get(challenger_name, challenger_name)
            if canonical_name not in canonical_metadata or challenger_name not in COMBINED_CHALLENGER_ALIASES:
                canonical_metadata[canonical_name] = value
        result[metadata_key] = canonical_metadata
    return result


def _load_scores(version: str, challenger_name: str, region_id: str, strict: bool) -> dict | None:
    local_path = downloaded_scores_file_path(DOWNLOADED_SCORES_DIRECTORY, version, challenger_name, region_id)
    if local_path is None:
        return None
    try:
        scores = get_all_model_scores_from_scores_file(local_path, challenger_name)
    except Exception as error:
        if strict:
            raise
        print(f"Skipping {version}/{challenger_name}.{region_id}: {error}")
        return None
    if not scores:
        if strict:
            raise RuntimeError(f"No scores parsed for {version}/{challenger_name}.{region_id}.")
        return None
    return {metric_key: score.model_dump() for metric_key, score in scores.items()}


def _region_bundle(version: str, region_id: str, challenger_names: list[str], strict: bool) -> dict | None:
    challengers = {
        challenger_name: scores
        for challenger_name in challenger_names
        if (scores := _load_scores(version, challenger_name, region_id, strict))
    }
    if not challengers:
        return None
    return {
        "display_name": published_region_label(region_id),
        "challengers": challengers,
        "challenger_names": list(challengers.keys()),
    }


def _version_bundle(version: str, strict: bool) -> dict:
    published_scores_files = discover_downloaded_scores_files(DOWNLOADED_SCORES_DIRECTORY, version)
    region_bundles = {
        region_id: region_bundle
        for region_id in published_region_ids_with_scores_files(published_scores_files)
        if (region_bundle := _region_bundle(version, region_id, published_scores_files[region_id], strict))
    }
    region_ids = list(region_bundles.keys())
    challenger_names = [
        challenger_name for region in region_bundles.values() for challenger_name in region["challenger_names"]
    ]
    library_version = version
    if version in DISPLAYED_YEAR_VERSIONS:
        first_score = next(
            (
                downloaded_scores_file_path(DOWNLOADED_SCORES_DIRECTORY, version, challenger_name, region_id)
                for region_id, challenger_names in published_scores_files.items()
                for challenger_name in challenger_names
                if downloaded_scores_file_path(DOWNLOADED_SCORES_DIRECTORY, version, challenger_name, region_id)
            ),
            None,
        )
        if first_score:
            with open(first_score, encoding="utf-8") as file:
                library_version = json.load(file).get("oceanbench_version", version)

    return {
        "library_version": library_version,
        "regions": region_bundles,
        "region_order": region_ids,
        "region_labels": {region_id: published_region_label(region_id) for region_id in region_ids},
        "region_metadata": {region_id: published_region_metadata(region_id) for region_id in region_ids},
        "challenger_labels": {
            challenger_name: challenger_label(challenger_name) for challenger_name in challenger_names
        },
        "challenger_notes": {
            challenger_name: note for challenger_name in challenger_names if (note := challenger_note(challenger_name))
        },
        "challenger_sources": {
            challenger_name: source
            for challenger_name, source in challenger_sources(version).items()
            if challenger_name in challenger_names
        },
        "challenger_categories": {
            challenger_name: challenger_category(challenger_name) for challenger_name in challenger_names
        },
    }


def version_bundles() -> tuple[dict[str, dict], str, dict[str, object]]:
    """The scores and the explicit library-version/year selector metadata."""
    all_versions = tuple(dict.fromkeys((*DISPLAYED_YEAR_VERSIONS, *available_versions())))
    bundles = {version: _version_bundle(version, strict=True) for version in all_versions}
    bundles = {
        version: _canonicalize_bundle(bundle) if version in DISPLAYED_YEAR_VERSIONS else bundle
        for version, bundle in bundles.items()
    }
    bundles = {version: bundle for version, bundle in bundles.items() if bundle["region_order"]}

    year_bundles = {version: bundles[version] for version in DISPLAYED_YEAR_VERSIONS if version in bundles}
    combined_bundle = None
    if all(version in year_bundles for version in DISPLAYED_YEAR_VERSIONS):
        library_versions = {year_bundles[version]["library_version"] for version in DISPLAYED_YEAR_VERSIONS}
        if len(library_versions) == 1:
            combined_sources = {
                version: _canonicalize_combined_bundle(year_bundles[version]) for version in DISPLAYED_YEAR_VERSIONS
            }
            combined_bundle = averaged_version_bundle(
                combined_sources,
                DISPLAYED_YEAR_VERSIONS,
                COMBINED_VERSION_LABEL,
            )
    bundles = {COMBINED_VERSION: combined_bundle, **bundles}
    bundles = {version: bundle for version, bundle in bundles.items() if bundle is not None}

    library_year_bundles: dict[str, dict[str, str]] = {}
    available_year_bundles = {year: year for year in DISPLAYED_YEAR_VERSIONS if year in bundles}
    if COMBINED_VERSION in bundles:
        available_year_bundles[COMBINED_VERSION] = COMBINED_VERSION

    # The publication index also contains evaluation-year entries. They are data
    # selectors, not OceanBench library releases, so never expose them as versions.
    year_library_versions = {
        bundle["library_version"] for bundle in year_bundles.values() if bundle.get("library_version")
    }
    library_versions = sorted(
        {version for version in available_versions() if version not in DISPLAYED_YEAR_VERSIONS} | year_library_versions,
        key=version_sort_key,
        reverse=True,
    )
    # Evaluation years are grouped under the OceanBench version used to score them.
    selected_library_version = year_bundles.get("2024", {}).get("library_version", "")
    if not selected_library_version:
        selected_library_version = default_version()
    if selected_library_version:
        library_year_bundles[selected_library_version] = available_year_bundles
    selected_years = library_year_bundles.get(selected_library_version, {})
    selected_year = "2024" if "2024" in selected_years else next(iter(selected_years), "")
    selected_bundle = selected_years.get(selected_year, selected_library_version)
    metadata = {
        "library_version_order": library_versions,
        "default_library_version": selected_library_version,
        "library_year_bundles": library_year_bundles,
        "library_default_bundles": {
            version: (years.get("2024") or next(iter(years.values()), version))
            for version, years in library_year_bundles.items()
        },
    }
    default_bundle = selected_bundle if selected_bundle in bundles else next(iter(bundles), "")
    return bundles, default_bundle, metadata
