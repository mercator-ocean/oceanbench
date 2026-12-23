# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Comparison of the catalog of the ocean viewer with the scores files of the same models."""

import copy
import json
from itertools import zip_longest
from pathlib import Path

LARGEST_ROUNDING = 0.00005


def with_published_errors(catalog: dict, scores: Path) -> tuple[dict, list[str]]:
    """The catalog with the digits of the scores files, and a line for each score that is not the same.

    The scores files count all observations, also those where the model has no value, and repeat the number of the
    first forecast day on all days.
    """
    catalog = copy.deepcopy(catalog)
    published = {
        model["name"]: _published_scores(scores / f"{model['name']}.{catalog['region']}.scores.json")
        for model in catalog["models"]
    }
    different = []
    for variable, layer, lead_day, built_scores in _scores_of_all_days(catalog):
        count = max(built["count"] for built in built_scores.values())
        for model, built in built_scores.items():
            published_count, error = published[model].get((variable, layer, lead_day), (None, None))
            if built["error"] is None and error is None:
                continue
            is_same_error = None not in (built["error"], error) and abs(built["error"] - error) <= LARGEST_ROUNDING
            if is_same_error and (lead_day > 1 or count == published_count):
                built["error"] = error
            else:
                different.append(
                    f"{model} {variable} {layer} day {lead_day}: error {built['error']} on {count} observations, "
                    f"{error} on {published_count} in the scores file"
                )
    return catalog, different


def lost_observations(catalog: dict) -> dict[str, int]:
    """Number of observations without a value of each model on the days it forecasts, all days and layers together."""
    lost = {model["name"]: 0 for model in catalog["models"]}
    for *_, built_scores in _scores_of_all_days(catalog):
        count = max(built["count"] for built in built_scores.values())
        for model, built in built_scores.items():
            lost[model] += count - built["count"]
    return lost


def _scores_of_all_days(catalog: dict) -> list[tuple[str, str, int, dict[str, dict]]]:
    """The scores by model of each variable, layer and forecast day. A model that stops earlier is left out."""
    return [
        (variable, layer, lead_day, {model: built for model, built in zip(described["published"], day) if built})
        for variable, layers in catalog["layers"].items()
        for layer, described in layers.items()
        for lead_day, day in zip(described["lead_days"], zip_longest(*described["published"].values()))
    ]


def _published_scores(path: Path) -> dict[tuple[str, str, int], tuple[int, float]]:
    return {
        (row["standard_name"], row["depth"], row["lead_day"]): (row["observations"], row["value"])
        for row in json.loads(path.read_text())["rows"]
        if row["reference"] == "observations" and row["metric"] == "rmsd_of_variables"
    }
