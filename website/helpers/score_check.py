# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Comparison of the yearly files of the ocean viewer with the scores files of the same models."""

import json
from pathlib import Path

LARGEST_ROUNDING = 0.00005
LARGEST_MISSING_SHARE = 0.0001


def compared_scores(catalog: dict, scores: Path) -> list[dict]:
    """Every whole ocean score of the catalog, with the number of observations and the error of the scores files."""
    return [
        {
            "model": model,
            "variable": variable,
            "layer": layer,
            "lead_day": lead_day,
            "built": (built["count"], built["error"]),
            "published": published.get((variable, layer, lead_day)),
        }
        for model in [details["name"] for details in catalog["models"]]
        if (published := _published_scores(scores / f"{model}.{catalog['region']}.scores.json"))
        for variable, layers in catalog["layers"].items()
        for layer, described in layers.items()
        for lead_day, built in zip(described["lead_days"], described["published"].get(model, []))
    ]


def is_equal(score: dict) -> bool:
    """Whether the error is the same up to the rounding of the files, and the number of observations too.

    The scores files also count the few observations where the model has no value.
    """
    if score["published"] is None:
        return False
    (count, error), (published_count, published_error) = score["built"], score["published"]
    same_count = 0 <= published_count - count <= LARGEST_MISSING_SHARE * published_count
    return same_count and abs(error - published_error) <= LARGEST_ROUNDING


def with_published_errors(catalog: dict, scores: list[dict]) -> dict:
    """The catalog with the errors of the scores files where both are equal, so that both pages show the same digits."""
    errors = {
        (score["model"], score["variable"], score["layer"], score["lead_day"]): {"error": score["published"][1]}
        for score in scores
        if is_equal(score)
    }
    layers = {
        variable: {
            layer: {
                **described,
                "published": {
                    model: [
                        built | errors.get((model, variable, layer, lead_day), {})
                        for lead_day, built in zip(described["lead_days"], built_scores)
                    ]
                    for model, built_scores in described["published"].items()
                },
            }
            for layer, described in layers.items()
        }
        for variable, layers in catalog["layers"].items()
    }
    return {**catalog, "layers": layers}


def _published_scores(path: Path) -> dict[tuple[str, str, int], tuple[int, float]]:
    if not path.exists():
        return {}
    return {
        (row["standard_name"], row["depth"], row["lead_day"]): (row["observations"], row["value"])
        for row in json.loads(path.read_text())["rows"]
        if row["reference"] == "observations" and row["metric"] == "rmsd_of_variables"
    }
