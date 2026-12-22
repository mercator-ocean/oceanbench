# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Iterable
import re

import numpy
import pandas
import xarray

from oceanbench.core.classIV import (
    ModelVariable,
    class4_model_variables,
    class4_observations_by_start_and_variable,
    class4_population_layers,
    reset_class4_observations_cache,
)
from oceanbench.core.classIV_support import format_class4_results, interpolate_class4_model_to_observations
from oceanbench.core.dataset_utils import Dimension, Variable

ENSEMBLE_SCORE_FUNCTION_NAME = "ensemble_scores_compared_to_observations"
CRPS_METRIC_NAME = "crps_of_variables_compared_to_observations"
ENSEMBLE_MEAN_METRIC_NAME = "rmsd_of_ensemble_mean_compared_to_observations"
SINGLE_MEMBERS_METRIC_NAME = "rmsd_of_single_members_compared_to_observations"
SPREAD_OVER_ERROR_METRIC_NAME = "spread_over_error_compared_to_observations"

_GROUP_COLUMNS = ["challenger", "member_count", "variable", "depth_bin", "lead_day"]
_SCORE_SUM_COLUMNS = ["crps", "ensemble_mean_squared_error", "single_members_squared_error", "member_variance"]
_COUNT_COLUMNS = ["scored", "count", "missing"]
ENSEMBLE_SUM_COLUMNS = ["first_day", *_GROUP_COLUMNS, *_SCORE_SUM_COLUMNS, *_COUNT_COLUMNS]

# Provisional. Standard deviation of what a quarter degree field cannot hold inside one cell, from the GLORYS12
# reanalysis at 1/12 degree, then standard deviation of the instrument error. Same units as the variable.
_REPRESENTATIVENESS_AND_INSTRUMENT_ERRORS: dict[tuple[str, str], tuple[float, float]] = {
    (Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(), "surface"): (0.0126, 0.010),
    (Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), "surface"): (0.172, 0.05),
    (Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), "0-5m"): (0.178, 0.002),
    (Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), "5-100m"): (0.202, 0.002),
    (Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), "100-300m"): (0.189, 0.002),
    (Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(), "300-600m"): (0.134, 0.002),
    (Variable.SEA_WATER_SALINITY.key(), "0-5m"): (0.066, 0.010),
    (Variable.SEA_WATER_SALINITY.key(), "5-100m"): (0.052, 0.010),
    (Variable.SEA_WATER_SALINITY.key(), "100-300m"): (0.031, 0.010),
    (Variable.SEA_WATER_SALINITY.key(), "300-600m"): (0.021, 0.010),
    (Variable.EASTWARD_SEA_WATER_VELOCITY.key(), "15m"): (0.037, 0.004),
    (Variable.NORTHWARD_SEA_WATER_VELOCITY.key(), "15m"): (0.034, 0.004),
}


def observation_error(variable_key: str, depth_bin: str) -> float:
    return float(
        numpy.hypot(*_REPRESENTATIVENESS_AND_INSTRUMENT_ERRORS.get((variable_key, depth_bin), (numpy.nan, numpy.nan)))
    )


def fair_crps(member_values: numpy.ndarray, observation_values: numpy.ndarray) -> numpy.ndarray:
    member_count = len(member_values)
    mean_absolute_error = numpy.abs(member_values - observation_values).mean(axis=0)
    if member_count == 1:
        return mean_absolute_error
    rank_weights = 2 * numpy.arange(1, member_count + 1) - member_count - 1
    half_mean_pair_distance = rank_weights @ numpy.sort(member_values, axis=0) / (member_count * (member_count - 1))
    return mean_absolute_error - half_mean_pair_distance


def unbiased_member_variance(member_values: numpy.ndarray) -> numpy.ndarray:
    if len(member_values) == 1:
        return numpy.full(member_values.shape[1], numpy.nan)
    return member_values.var(axis=0, ddof=1)


def spread_over_error(
    mean_member_variance: numpy.ndarray,
    mean_squared_error_of_ensemble_mean: numpy.ndarray,
    member_count: numpy.ndarray,
    observation_error_of_each_score: numpy.ndarray,
) -> numpy.ndarray:
    expected_squared_error = (
        member_count + 1
    ) / member_count * mean_member_variance + observation_error_of_each_score**2
    return numpy.sqrt(expected_squared_error / mean_squared_error_of_ensemble_mean)


def member_datasets(challenger_dataset: xarray.Dataset) -> list[xarray.Dataset]:
    member_dimension = Dimension.ENSEMBLE_MEMBER.key()
    if member_dimension not in challenger_dataset.dims:
        return [challenger_dataset]
    return [
        challenger_dataset.isel({member_dimension: member_index})
        for member_index in range(challenger_dataset.sizes[member_dimension])
    ]


def _require_same_calendar_days(challenger_datasets: dict[str, xarray.Dataset]) -> None:
    lead_days_counts = {
        name: dataset.sizes[Dimension.LEAD_DAY_INDEX.key()] for name, dataset in challenger_datasets.items()
    }
    if len(set(lead_days_counts.values())) != 1:
        raise ValueError(f"The challengers must have the same number of lead days, not {lead_days_counts}")
    first_days = {
        name: dataset[Dimension.FIRST_DAY_DATETIME.key()].values for name, dataset in challenger_datasets.items()
    }
    first_name = next(iter(first_days))
    different = [name for name, days in first_days.items() if not numpy.array_equal(days, first_days[first_name])]
    if different:
        raise ValueError(f"The start dates of {', '.join(different)} are not those of {first_name}")


def _member_values_at_observations(
    member_variables: list[ModelVariable], observations_dataframe: pandas.DataFrame
) -> numpy.ndarray:
    return numpy.stack(
        [
            interpolate_class4_model_to_observations(
                member_variable(), observations_dataframe, read_whole_start=len(member_variables) > 1
            )
            for member_variable in member_variables
        ]
    )


def _challenger_start_sums(
    challenger_name: str,
    member_values: numpy.ndarray,
    observations_dataframe: pandas.DataFrame,
    is_scored: numpy.ndarray,
    variable_key: str,
) -> pandas.DataFrame:
    observation_values = observations_dataframe["observation_value"].to_numpy()
    scores = {
        "crps": fair_crps(member_values, observation_values),
        "ensemble_mean_squared_error": (member_values.mean(axis=0) - observation_values) ** 2,
        "single_members_squared_error": ((member_values - observation_values) ** 2).mean(axis=0),
        "member_variance": unbiased_member_variance(member_values),
    }
    return (
        observations_dataframe[["first_day", "depth_bin", "lead_day"]]
        .assign(
            **{name: numpy.where(is_scored, values, numpy.nan) for name, values in scores.items()},
            scored=is_scored.astype(int),
            count=1,
            missing=(~is_scored).astype(int),
        )
        .groupby(["first_day", "depth_bin", "lead_day"])[_SCORE_SUM_COLUMNS + _COUNT_COLUMNS]
        .sum(min_count=1)
        .reset_index()
        .assign(challenger=challenger_name, member_count=len(member_values), variable=variable_key)[
            ENSEMBLE_SUM_COLUMNS
        ]
    )


def _start_sums(
    observations_dataframe: pandas.DataFrame,
    variable_key: str,
    member_variables: dict[str, list[dict[str, ModelVariable]]],
) -> pandas.DataFrame:
    values_by_challenger = {
        challenger_name: _member_values_at_observations(
            [variables[variable_key] for variables in challenger_member_variables], observations_dataframe
        )
        for challenger_name, challenger_member_variables in member_variables.items()
    }
    is_scored = numpy.logical_and.reduce(
        [numpy.isfinite(member_values).all(axis=0) for member_values in values_by_challenger.values()]
    )
    return pandas.concat(
        [
            _challenger_start_sums(challenger_name, member_values, observations_dataframe, is_scored, variable_key)
            for challenger_name, member_values in values_by_challenger.items()
        ],
        ignore_index=True,
    )


def ensemble_sums_by_start(
    challenger_datasets: dict[str, xarray.Dataset],
    start_observations_datasets: Iterable[xarray.Dataset],
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
) -> pandas.DataFrame:
    _require_same_calendar_days(challenger_datasets)
    reset_class4_observations_cache()
    variable_keys = [variable.key() for variable in variables]
    member_variables = {
        challenger_name: [class4_model_variables(member, variable_keys) for member in member_datasets(dataset)]
        for challenger_name, dataset in challenger_datasets.items()
    }
    lead_days_count = next(iter(challenger_datasets.values())).sizes[Dimension.LEAD_DAY_INDEX.key()]
    sums = [
        _start_sums(observations_dataframe, variable_key, member_variables)
        for variable_key, observations_dataframe in class4_observations_by_start_and_variable(
            start_observations_datasets, variable_keys, lead_days_count, class4_population_layers(ocean_mask)
        )
        if observations_dataframe is not None
    ]
    reset_class4_observations_cache()
    return pandas.concat(sums, ignore_index=True) if sums else pandas.DataFrame(columns=ENSEMBLE_SUM_COLUMNS)


def _scores_from_sums(sums: pandas.DataFrame) -> pandas.DataFrame:
    totals = (
        sums.sort_values("first_day", kind="stable")
        .groupby(_GROUP_COLUMNS)[_SCORE_SUM_COLUMNS + _COUNT_COLUMNS]
        .sum(min_count=1)
        .reset_index()
    )
    means = totals[_SCORE_SUM_COLUMNS].div(totals["scored"], axis=0)
    observation_errors = numpy.array(
        [observation_error(variable, depth_bin) for variable, depth_bin in zip(totals["variable"], totals["depth_bin"])]
    )
    return totals[_GROUP_COLUMNS].assign(
        **{
            "count": totals["count"].astype(int),
            "missing": totals["missing"].astype(int),
            CRPS_METRIC_NAME: means["crps"],
            ENSEMBLE_MEAN_METRIC_NAME: numpy.sqrt(means["ensemble_mean_squared_error"]),
            SINGLE_MEMBERS_METRIC_NAME: numpy.sqrt(means["single_members_squared_error"]),
            SPREAD_OVER_ERROR_METRIC_NAME: spread_over_error(
                means["member_variance"],
                means["ensemble_mean_squared_error"],
                totals["member_count"],
                observation_errors,
            ),
        }
    )


def _metric_table(scores: pandas.DataFrame, metric_name: str, lead_days_count: int) -> pandas.DataFrame:
    table = format_class4_results(
        scores[["variable", "depth_bin", "lead_day", "count", "missing"]].assign(rmsd=scores[metric_name]),
        lead_days_count,
    )
    if metric_name != SPREAD_OVER_ERROR_METRIC_NAME:
        return table
    return table.rename(index=lambda label: re.sub(r" \([^)]*\) \[", " (1) [", label))


def _challenger_tables(scores: pandas.DataFrame, lead_days_count: int) -> dict[str, pandas.DataFrame]:
    metrics_of_every_forecast = [CRPS_METRIC_NAME, ENSEMBLE_MEAN_METRIC_NAME]
    metrics_of_ensembles = [SINGLE_MEMBERS_METRIC_NAME, SPREAD_OVER_ERROR_METRIC_NAME]
    is_ensemble = (scores["member_count"] > 1).all()
    return {
        metric_name: _metric_table(scores, metric_name, lead_days_count)
        for metric_name in metrics_of_every_forecast + (metrics_of_ensembles if is_ensemble else [])
    }


def ensemble_tables_from_sums(sums: pandas.DataFrame, lead_days_count: int) -> dict[str, dict[str, pandas.DataFrame]]:
    return {
        challenger_name: _challenger_tables(scores, lead_days_count)
        for challenger_name, scores in _scores_from_sums(sums).groupby("challenger", sort=False)
    }
