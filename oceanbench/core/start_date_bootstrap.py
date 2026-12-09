# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Error bars of the captured and drawn scores: a bootstrap over the start dates of the evaluation.

A redrawn year takes as many start dates as the evaluation has, drawn at random with replacement in blocks of
BLOCK_LENGTH consecutive start dates, since neighbouring weeks are not independent. The blocks wrap around the year
(circular blocks), so every start date is drawn equally often on average, the first and last ones included. The per
start sums of the redrawn year are added and the scores recomputed, RESAMPLES times, from the seed SEED: the same
start dates give the same error bars on any machine.

- On the captured and drawn map, the 95 % ellipse of a point is the Gaussian ellipse of the redrawn points, from
  their covariance, centred on the published point.
- Captured, drawn and RMSD get the 2.5 and 97.5 percentiles of their redrawn values.
- Two challengers are compared on the same redrawn start dates (paired): the interval of the ratio of their errors.

The error bars cover the choice of start dates within the evaluated year only: not other years, nor the noise in the
observations.

This module needs numpy only, so the website build, which does not install oceanbench, can load it from its file.
"""

import numpy

# Two months of weekly start dates: the per start scores of the 2024 evaluation stay correlated over a few weeks, and
# the widths of the error bars stop growing at about eight start dates for most variables.
BLOCK_LENGTH = 8
RESAMPLES = 2000
SEED = 20241231
PERCENTILES = (2.5, 97.5)
# Chi-squared quantile of 95 % with two degrees of freedom, -2 ln(0.05): the 95 % Gaussian ellipse is the set of points
# p with (p - centre)^T inverse(covariance) (p - centre) <= ELLIPSE_SCALE.
ELLIPSE_SCALE = -2.0 * numpy.log(0.05)

# Columns of the per start sums: number of observations and sums of y*y, a*a, y*a, y and a, with y the observed
# anomaly and a the forecast anomaly.
SUM_COLUMNS = ("count", "sum_yy", "sum_aa", "sum_ya", "sum_y", "sum_a")
# Columns of the per start error sums: number of observations, sums of y and y*y, and of d and d*d with d = a - y.
ERROR_SUM_COLUMNS = ("count", "observed_sum", "observed_square_sum", "error_sum", "error_square_sum")


def resampling_weights(
    start_count: int, block_length: int = BLOCK_LENGTH, resamples: int = RESAMPLES, seed: int = SEED
) -> numpy.ndarray:
    """
    How many times each of ``start_count`` start dates is drawn in each redrawn year, shape (resamples, start_count):
    circular blocks of ``block_length`` consecutive start dates (all of them when there are fewer), cut to
    ``start_count`` dates.
    """
    if start_count < 1:
        raise ValueError("No start date to redraw.")
    block_length = min(block_length, start_count)
    block_count = -(-start_count // block_length)
    first_starts = numpy.random.default_rng(seed).integers(0, start_count, size=(resamples, block_count))
    drawn_starts = (first_starts[:, :, None] + numpy.arange(block_length)).reshape(resamples, -1)[:, :start_count]
    weights = numpy.zeros((resamples, start_count), dtype=numpy.int64)
    numpy.add.at(weights, (numpy.arange(resamples)[:, None], drawn_starts % start_count), 1)
    return weights


def _redrawn(per_start_sums: numpy.ndarray, weights: numpy.ndarray) -> numpy.ndarray:
    """The sums of each redrawn year, shape (resamples, columns), from the per start sums, shape (starts, columns)."""
    return weights @ numpy.asarray(per_start_sums, dtype=float)


def captured_drawn_rmsd(sums: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Captured, drawn and RMSD of pooled sums in SUM_COLUMNS order (last axis); NaN without observed variance."""
    count, sum_yy, sum_aa, sum_ya, sum_y, sum_a = numpy.moveaxis(numpy.asarray(sums, dtype=float), -1, 0)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        observed_mean, forecast_mean = sum_y / count, sum_a / count
        observed_variance = sum_yy / count - observed_mean**2
        defined = (count > 0) & (observed_variance > 0)
        captured = numpy.where(defined, (sum_ya / count - observed_mean * forecast_mean) / observed_variance, numpy.nan)
        drawn = numpy.where(defined, (sum_aa / count - forecast_mean**2) / observed_variance, numpy.nan)
        rmsd = numpy.where(count > 0, numpy.sqrt(numpy.maximum(sum_aa - 2 * sum_ya + sum_yy, 0.0) / count), numpy.nan)
    return captured, drawn, rmsd


def map_coordinates(captured: numpy.ndarray, drawn: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """The point of the captured and drawn map: captured across, and the square root of drawn - captured**2 up."""
    return captured, numpy.sqrt(numpy.maximum(drawn - captured**2, 0.0))


def _interval(values: numpy.ndarray) -> list[float | None]:
    values = values[numpy.isfinite(values)]
    return [float(value) for value in numpy.percentile(values, PERCENTILES)] if values.size else [None, None]


def _covariance(across: numpy.ndarray, up: numpy.ndarray) -> list[float] | None:
    defined = numpy.isfinite(across) & numpy.isfinite(up)
    if defined.sum() < 2:
        return None
    covariance = numpy.cov(across[defined], up[defined])
    return [float(covariance[0, 0]), float(covariance[0, 1]), float(covariance[1, 1])]


def error_bars(per_start_sums: numpy.ndarray, weights: numpy.ndarray | None = None) -> dict:
    """
    The error bars of one cell from its per start sums, shape (starts, 6) in SUM_COLUMNS order:
    ``map_covariance``, the covariance [across-across, across-up, up-up] of the redrawn map points, whose 95 % ellipse
    around the published point is given by ELLIPSE_SCALE, and the 95 % intervals ``captured``, ``drawn`` and ``rmsd``.
    """
    per_start_sums = numpy.asarray(per_start_sums, dtype=float)
    if weights is None:
        weights = resampling_weights(len(per_start_sums))
    captured, drawn, rmsd = captured_drawn_rmsd(_redrawn(per_start_sums, weights))
    return {
        "map_covariance": _covariance(*map_coordinates(captured, drawn)),
        "captured": _interval(captured),
        "drawn": _interval(drawn),
        "rmsd": _interval(rmsd),
    }


def error_sums(per_start_sums: numpy.ndarray) -> numpy.ndarray:
    """The per start error sums, in ERROR_SUM_COLUMNS order, of per start sums in SUM_COLUMNS order."""
    count, sum_yy, sum_aa, sum_ya, sum_y, sum_a = numpy.moveaxis(numpy.asarray(per_start_sums, dtype=float), -1, 0)
    return numpy.stack([count, sum_y, sum_yy, sum_a - sum_y, sum_aa - 2 * sum_ya + sum_yy], axis=-1)


def relative_error(sums: numpy.ndarray) -> numpy.ndarray:
    """
    The error of pooled error sums (ERROR_SUM_COLUMNS order, last axis): the standard deviation of forecast minus
    observed over that of the observed anomaly, the square root of 1 + drawn - 2 * captured. NaN when undefined.
    """
    count, observed_sum, observed_square_sum, error_sum, error_square_sum = numpy.moveaxis(
        numpy.asarray(sums, dtype=float), -1, 0
    )
    with numpy.errstate(divide="ignore", invalid="ignore"):
        observed_variance = observed_square_sum / count - (observed_sum / count) ** 2
        error_variance = error_square_sum / count - (error_sum / count) ** 2
        return numpy.where(
            (count > 0) & (observed_variance > 0),
            numpy.sqrt(numpy.maximum(error_variance, 0.0) / observed_variance),
            numpy.nan,
        )


def paired_error_ratio_interval(
    error_sums_by_start: numpy.ndarray,
    reference_error_sums_by_start: numpy.ndarray,
    weights: numpy.ndarray | None = None,
) -> list[float | None]:
    """
    The 95 % interval of error / reference error - 1, both on the same redrawn start dates, from the per start error
    sums of a challenger and of the reference over the same start dates, shape (starts, 5) in ERROR_SUM_COLUMNS
    order (zeros for a start date without observations).
    """
    error_sums_by_start = numpy.asarray(error_sums_by_start, dtype=float)
    reference_error_sums_by_start = numpy.asarray(reference_error_sums_by_start, dtype=float)
    if error_sums_by_start.shape != reference_error_sums_by_start.shape:
        raise ValueError("The challenger and the reference must have the same start dates.")
    if weights is None:
        weights = resampling_weights(len(error_sums_by_start))
    with numpy.errstate(divide="ignore", invalid="ignore"):
        ratio = relative_error(_redrawn(error_sums_by_start, weights)) / relative_error(
            _redrawn(reference_error_sums_by_start, weights)
        )
    return _interval(ratio - 1.0)
