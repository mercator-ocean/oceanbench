# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas

from oceanbench.core.classIV import ANOMALY_SUM_COLUMNS, MEMBER_SUMS_COLUMN

TAYLOR_FIELD = "taylor"
_CONSECUTIVE_START_DATES = 8
_FEWEST_START_DATES_FOR_UNCERTAINTY = _CONSECUTIVE_START_DATES + 1
_BOOTSTRAP_SAMPLES = 2000
_BOOTSTRAP_SEED = 20241231


def _diagram_points(sums: numpy.ndarray) -> numpy.ndarray:
    count, model, observed, model_square, observed_square, product = numpy.moveaxis(sums, -1, 0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        observed_variance = observed_square / count - (observed / count) ** 2
        model_variance = model_square / count - (model / count) ** 2
        covariance = product / count - model * observed / count**2
        horizontal = covariance / observed_variance
        vertical = numpy.sqrt(numpy.maximum(model_variance / observed_variance - horizontal**2, 0))
    return numpy.stack([horizontal, vertical])


def _bootstrap_weights(start_dates_count: int) -> numpy.ndarray:
    blocks_count = -(-start_dates_count // _CONSECUTIVE_START_DATES)
    first_start_dates = numpy.random.default_rng(_BOOTSTRAP_SEED).integers(
        0, start_dates_count, size=(_BOOTSTRAP_SAMPLES, blocks_count)
    )
    drawn_start_dates = (first_start_dates[:, :, None] + numpy.arange(_CONSECUTIVE_START_DATES)) % start_dates_count
    drawn_start_dates = drawn_start_dates.reshape(_BOOTSTRAP_SAMPLES, -1)[:, :start_dates_count]
    return (drawn_start_dates[:, :, None] == numpy.arange(start_dates_count)).sum(axis=1)


def _uncertainty(sums_by_start: numpy.ndarray) -> list[float] | None:
    if len(sums_by_start) < _FEWEST_START_DATES_FOR_UNCERTAINTY:
        return None
    covariance = numpy.cov(_diagram_points(_bootstrap_weights(len(sums_by_start)) @ sums_by_start))
    return covariance[numpy.triu_indices(2)].tolist() if numpy.isfinite(covariance).all() else None


def _correlation_and_ratio(sums: numpy.ndarray) -> list[float] | None:
    horizontal, vertical = _diagram_points(sums)
    standard_deviation_ratio = float(numpy.hypot(horizontal, vertical))
    if not numpy.isfinite(standard_deviation_ratio) or standard_deviation_ratio == 0:
        return None
    return [float(horizontal) / standard_deviation_ratio, standard_deviation_ratio]


def _member_statistics(class4_sums: pandas.DataFrame) -> dict:
    if MEMBER_SUMS_COLUMN not in class4_sums or class4_sums[MEMBER_SUMS_COLUMN].isna().any():
        return {}
    sums_by_member = numpy.array(class4_sums[MEMBER_SUMS_COLUMN].tolist(), dtype=float).sum(axis=0)
    members = [_correlation_and_ratio(member_sums) for member_sums in sums_by_member]
    return {} if None in members else {"members": members}


def _statistics(class4_sums: pandas.DataFrame) -> dict | None:
    sums_by_start = class4_sums[ANOMALY_SUM_COLUMNS].to_numpy(dtype=float)
    correlation_and_ratio = _correlation_and_ratio(sums_by_start.sum(axis=0))
    if correlation_and_ratio is None:
        return None
    correlation, standard_deviation_ratio = correlation_and_ratio
    return {
        "correlation": correlation,
        "standard_deviation_ratio": standard_deviation_ratio,
        "uncertainty": _uncertainty(sums_by_start),
        **_member_statistics(class4_sums),
    }


def with_taylor_statistics(rows: list[dict], class4_sums: pandas.DataFrame) -> list[dict]:
    statistics = {
        (variable, depth_bin, lead_day + 1): _statistics(sums)
        for (variable, depth_bin, lead_day), sums in class4_sums.sort_values("first_day", kind="stable").groupby(
            ["variable", "depth_bin", "lead_day"]
        )
    }
    row_statistics = [
        (
            statistics.get((row["standard_name"], row["depth"], row["lead_day"]))
            if row["reference"] == "observations"
            else None
        )
        for row in rows
    ]
    return [row | ({TAYLOR_FIELD: taylor} if taylor else {}) for row, taylor in zip(rows, row_statistics)]
