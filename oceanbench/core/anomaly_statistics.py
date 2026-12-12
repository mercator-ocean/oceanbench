# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Captured and drawn shares of the forecast anomaly against Class IV observations.

The forecast and observed anomalies are taken against the GLORYS monthly climatology interpolated in time at each
observation. Per start, lead day and depth bin, six sums are kept: the number of scored observations and the sums of
y*y, a*a, y*a, y and a, with y the observed anomaly and a the forecast anomaly at the observations the Class IV RMSD
scores. Pooled over the starts, with anomalies centred on their pooled mean:

- captured = cov(forecast, observed) / var(observed), the part of the observed anomaly the forecast follows;
- drawn = var(forecast) / var(observed), how much anomaly the forecast draws.

So that RMSD**2 = bias**2 + var(observed) * (1 + drawn - 2 * captured).
"""

import functools
from collections.abc import Callable
from typing import NamedTuple

import dask
import dask.array
import numpy
import pandas
import xarray

from oceanbench.core.classIV_support import (
    bracketing_level_indices,
    interpolate_vertically_bracket,
    mean_dynamic_topography_on_challenger_grid,
    model_data_with_depth_dimension,
)
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension, Variable, is_global_longitude_grid
from oceanbench.core.references.observations import load_mean_dynamic_topography
from oceanbench.core.resolution import get_dataset_resolution
from oceanbench.core.start_date_bootstrap import ERROR_SUM_COLUMNS, error_bars, error_sums, resampling_weights

# REANALYSIS_MEAN_SEA_SURFACE_HEIGHT_SHIFT + 0.0502 m, the 2024 mean gap of global-mean zos, GLORYS minus GLO12.
GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT = -0.0646
STATISTICS_COLUMNS = ["count", "sum_yy", "sum_aa", "sum_ya", "sum_y", "sum_a"]
STATISTICS_KEY_COLUMNS = ["first_day", "lead_day", "depth_bin"]
_CLIMATOLOGY_LEVELS_PER_READ = 4


def _bracketing_level_positions(model_depths: numpy.ndarray, observation_depths: numpy.ndarray) -> numpy.ndarray:
    if len(model_depths) == 1:
        return numpy.arange(1)
    sort_order = numpy.argsort(model_depths)
    lower, upper = bracketing_level_indices(model_depths[sort_order], numpy.unique(observation_depths))
    return numpy.sort(sort_order[numpy.unique(numpy.concatenate([lower, upper]))])


def _mid_month_days(year: int) -> numpy.ndarray:
    month_starts = pandas.date_range(f"{year - 1}-12-01", f"{year + 1}-02-01", freq="MS")
    return (month_starts[:-1] + (month_starts[1:] - month_starts[:-1]) / 2).values


def _monthly_interpolation(
    times: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    timestamps = pandas.DatetimeIndex(times)
    lower_months = numpy.empty(len(timestamps), dtype=int)
    upper_months = numpy.empty(len(timestamps), dtype=int)
    upper_weights = numpy.empty(len(timestamps), dtype=float)
    for year in numpy.unique(timestamps.year):
        is_year = timestamps.year == year
        mid_months = _mid_month_days(year)
        positions = numpy.searchsorted(mid_months, timestamps[is_year].values, side="right") - 1
        lower_months[is_year] = (positions - 1) % 12
        upper_months[is_year] = positions % 12
        upper_weights[is_year] = (timestamps[is_year].values - mid_months[positions]) / (
            mid_months[positions + 1] - mid_months[positions]
        )
    return lower_months, upper_months, upper_weights


def prepare_climatology_variable(
    climatology_variable: xarray.DataArray,
    variable_key: str,
) -> xarray.DataArray:
    """Convert the climatology sea surface height to a sea level anomaly as the Class IV does for GLORYS."""
    if variable_key != Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key():
        return climatology_variable
    resolution = get_dataset_resolution(climatology_variable.to_dataset(name="__resolution__"))
    mean_dynamic_topography = mean_dynamic_topography_on_challenger_grid(
        load_mean_dynamic_topography(resolution),
        climatology_variable,
    )
    return climatology_variable - mean_dynamic_topography - GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT


class _MonthlyClimatology(NamedTuple):
    variable: xarray.DataArray
    encoding: dict
    levels_per_read: int


class _StoredLevels(NamedTuple):
    values: numpy.ndarray
    encoding: dict | None
    dtype: numpy.dtype


def _monthly_climatology(climatology: xarray.Dataset, variable_key: str) -> _MonthlyClimatology:
    time_key, depth_key = Dimension.TIME.key(), Dimension.DEPTH.key()
    prepared = prepare_climatology_variable(climatology[variable_key], variable_key)
    variable = model_data_with_depth_dimension(prepared)
    variable = variable.isel(
        {time_key: numpy.argsort(pandas.DatetimeIndex(variable[time_key].values).month.values)}
    ).transpose(time_key, depth_key, Dimension.LATITUDE.key(), Dimension.LONGITUDE.key())
    depth_chunk = variable.chunksizes.get(depth_key, (1,))[0] if variable.chunks else 1
    return _MonthlyClimatology(
        variable=variable,
        encoding=prepared.encoding,
        levels_per_read=depth_chunk if depth_chunk > 1 else _CLIMATOLOGY_LEVELS_PER_READ,
    )


def _unpacked(stored: _StoredLevels) -> numpy.ndarray:
    if stored.encoding is None:
        return stored.values
    return numpy.where(
        stored.values == stored.encoding["_FillValue"],
        numpy.nan,
        stored.values.astype(stored.dtype) * stored.encoding["scale_factor"] + stored.encoding.get("add_offset", 0.0),
    ).astype(stored.dtype)


def _packed(values: numpy.ndarray | dask.array.Array, encoding: dict) -> _StoredLevels:
    if not {"scale_factor", "_FillValue", "dtype"} <= set(encoding):
        return _StoredLevels(values=numpy.asarray(values), encoding=None, dtype=values.dtype)
    codes = numpy.where(
        numpy.isnan(values),
        encoding["_FillValue"],
        numpy.rint((values - encoding.get("add_offset", 0.0)) / encoding["scale_factor"]),
    ).astype(encoding["dtype"])
    unpacked = _unpacked(_StoredLevels(values=codes, encoding=encoding, dtype=values.dtype))
    is_exact = ((unpacked == values) | (numpy.isnan(unpacked) & numpy.isnan(values))).all()
    # Lazy levels are encoded and checked chunk by chunk, in parallel, as they are read.
    codes, is_exact = dask.compute(codes, is_exact)
    if is_exact:
        return _StoredLevels(values=codes, encoding=encoding, dtype=values.dtype)
    return _StoredLevels(values=numpy.asarray(values), encoding=None, dtype=values.dtype)


def _read_levels(climatology: _MonthlyClimatology, month: int, block: int) -> _StoredLevels:
    first_level = block * climatology.levels_per_read
    return _packed(
        climatology.variable.isel(
            {
                Dimension.TIME.key(): month,
                Dimension.DEPTH.key(): slice(first_level, first_level + climatology.levels_per_read),
            }
        ).data,
        climatology.encoding,
    )


class _GridNeighbours(NamedTuple):
    lower_latitudes: numpy.ndarray
    lower_longitudes: numpy.ndarray
    upper_longitudes: numpy.ndarray
    latitude_weights: numpy.ndarray
    longitude_weights: numpy.ndarray
    is_on_grid: numpy.ndarray


def _lower_neighbours(grid: numpy.ndarray, points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The cell scipy's linear interpolation picks: a point on a grid line takes the cell above it, except on the last.
    lower = numpy.clip(numpy.searchsorted(grid, points, side="right") - 1, 0, len(grid) - 2)
    return lower, (points - grid[lower]) / (grid[lower + 1] - grid[lower])


def _grid_neighbours(
    grid_latitudes: numpy.ndarray,
    grid_longitudes: numpy.ndarray,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
) -> _GridNeighbours:
    # The cells and weights of horizontally_interpolated_profiles, longitude seam included.
    first_longitude, last_longitude = grid_longitudes[0], grid_longitudes[-1]
    is_global = is_global_longitude_grid(grid_longitudes)
    is_within_longitudes = (longitudes >= first_longitude) & (longitudes <= last_longitude)
    wrapped_longitudes = (
        numpy.where(is_within_longitudes, longitudes, first_longitude + (longitudes - first_longitude) % 360)
        if is_global
        else longitudes
    )
    is_in_seam = is_global & (wrapped_longitudes > last_longitude)
    lower_latitudes, latitude_weights = _lower_neighbours(grid_latitudes, latitudes)
    lower_longitudes, longitude_weights = _lower_neighbours(grid_longitudes, wrapped_longitudes)
    return _GridNeighbours(
        lower_latitudes=lower_latitudes,
        lower_longitudes=numpy.where(is_in_seam, len(grid_longitudes) - 1, lower_longitudes),
        upper_longitudes=numpy.where(is_in_seam, 0, lower_longitudes + 1),
        latitude_weights=latitude_weights,
        longitude_weights=numpy.where(
            is_in_seam,
            (wrapped_longitudes - last_longitude) / (first_longitude + 360 - last_longitude),
            longitude_weights,
        ),
        is_on_grid=(latitudes >= grid_latitudes[0])
        & (latitudes <= grid_latitudes[-1])
        & ((wrapped_longitudes >= first_longitude) & (wrapped_longitudes <= last_longitude) | is_in_seam),
    )


def _bilinear_profiles(stored: _StoredLevels, level_rows: numpy.ndarray, neighbours: _GridNeighbours) -> numpy.ndarray:
    # Only the four neighbours of each position are decoded, in scipy's order of terms, so that the values are those
    # of horizontally_interpolated_profiles on the decoded field.
    def corner(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> numpy.ndarray:
        return _unpacked(stored._replace(values=stored.values[level_rows[:, numpy.newaxis], latitudes, longitudes]))

    lower_latitudes, upper_latitudes = neighbours.lower_latitudes, neighbours.lower_latitudes + 1
    latitude_weights, longitude_weights = neighbours.latitude_weights, neighbours.longitude_weights
    profiles = (
        corner(lower_latitudes, neighbours.lower_longitudes) * ((1 - latitude_weights) * (1 - longitude_weights))
        + corner(lower_latitudes, neighbours.upper_longitudes) * ((1 - latitude_weights) * longitude_weights)
        + corner(upper_latitudes, neighbours.lower_longitudes) * (latitude_weights * (1 - longitude_weights))
        + corner(upper_latitudes, neighbours.upper_longitudes) * (latitude_weights * longitude_weights)
    )
    return numpy.where(neighbours.is_on_grid, profiles, numpy.nan)


def _month_at_observations(
    climatology: _MonthlyClimatology,
    stored_blocks: dict[int, _StoredLevels],
    month: int,
    observations: pandas.DataFrame,
) -> numpy.ndarray:
    depth_key, latitude_key, longitude_key = Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()
    depths = climatology.variable[depth_key].values
    observation_depths = observations[depth_key].values
    level_positions = _bracketing_level_positions(depths, observation_depths)
    blocks = level_positions // climatology.levels_per_read
    for block in numpy.unique(blocks):
        if block not in stored_blocks:
            stored_blocks[block] = _read_levels(climatology, month, int(block))
    # The observations of a profile share one position, interpolated once. As complex numbers, the positions are
    # sorted several times faster than as rows of two columns.
    positions, observation_positions = numpy.unique(
        observations[latitude_key].to_numpy(dtype=float) + 1j * observations[longitude_key].to_numpy(dtype=float),
        return_inverse=True,
    )
    neighbours = _grid_neighbours(
        climatology.variable[latitude_key].values,
        climatology.variable[longitude_key].values,
        positions.real,
        positions.imag,
    )
    profiles = numpy.concatenate(
        [
            _bilinear_profiles(
                stored_blocks[block], level_positions[blocks == block] - block * climatology.levels_per_read, neighbours
            )
            for block in numpy.unique(blocks)
        ]
    )
    return interpolate_vertically_bracket(
        profiles[:, observation_positions], depths[level_positions], observation_depths
    )


class PointClimatologyUnavailableError(LookupError):
    pass


def point_climatology_reader(
    climatology_dataset: xarray.Dataset,
) -> Callable[[str, pandas.DataFrame], numpy.ndarray]:
    """
    A function of a Class IV variable key and its observations that gives the monthly climatology at each
    observation: linear in time between mid months, interpolated as the Class IV interpolates a challenger. The
    levels read are kept, in their stored integer codes when these give back the same values, and reused by the
    next calls, while the months a call does not use are dropped: with the start dates in order, at most three
    months of each variable are kept.
    """
    climatology = rename_dataset_with_standard_names(climatology_dataset)
    monthly_climatology = functools.cache(functools.partial(_monthly_climatology, climatology))
    stored_months: dict[str, dict[int, dict[int, _StoredLevels]]] = {}

    def point_climatology(variable_key: str, observations: pandas.DataFrame) -> numpy.ndarray:
        lower_months, upper_months, upper_weights = _monthly_interpolation(observations[Dimension.TIME.key()].values)
        needed_months = numpy.unique(numpy.concatenate([lower_months, upper_months])).tolist()
        stored_months[variable_key] = {
            month: stored_months.get(variable_key, {}).get(month, {}) for month in needed_months
        }
        positions = numpy.arange(len(observations))
        month_values = {
            month: pandas.Series(
                _month_at_observations(
                    monthly_climatology(variable_key),
                    stored_months[variable_key][month],
                    month,
                    observations.iloc[needed_positions],
                ),
                index=needed_positions,
            )
            .reindex(positions)
            .to_numpy()
            for month in needed_months
            for needed_positions in [numpy.flatnonzero((lower_months == month) | (upper_months == month))]
        }
        lower_values = numpy.select([lower_months == month for month in needed_months], list(month_values.values()))
        upper_values = numpy.select([upper_months == month for month in needed_months], list(month_values.values()))
        return lower_values + upper_weights * (upper_values - lower_values)

    return point_climatology


def class4_anomaly_sums(observations_dataframe: pandas.DataFrame, point_climatology: numpy.ndarray) -> pandas.DataFrame:
    """
    The six sums of the forecast and observed anomalies of one Class IV variable per ``first_day``, ``lead_day``
    and ``depth_bin``, from its observations with their ``model_value`` and their ``point_climatology``. The
    observations without an observed value, a model value or a climatology value are not scored.
    """
    observed_values = observations_dataframe["observation_value"].values
    model_values = observations_dataframe["model_value"].values
    is_scored = numpy.isfinite(observed_values) & numpy.isfinite(model_values) & numpy.isfinite(point_climatology)
    observed_anomalies = numpy.where(is_scored, observed_values - point_climatology, 0.0)
    forecast_anomalies = numpy.where(is_scored, model_values - point_climatology, 0.0)
    return (
        observations_dataframe[STATISTICS_KEY_COLUMNS]
        .assign(
            count=is_scored.astype(int),
            sum_yy=observed_anomalies**2,
            sum_aa=forecast_anomalies**2,
            sum_ya=observed_anomalies * forecast_anomalies,
            sum_y=observed_anomalies,
            sum_a=forecast_anomalies,
        )
        .groupby(STATISTICS_KEY_COLUMNS, as_index=False, sort=True)[STATISTICS_COLUMNS]
        .sum()
    )


def canonical_sufficient_statistics(statistics: pandas.DataFrame) -> pandas.DataFrame:
    """The per start sufficient statistics in the order the scores sum them: start, lead day, depth bin."""
    if statistics.duplicated(subset=STATISTICS_KEY_COLUMNS).any():
        raise ValueError("The sufficient statistics hold a start, lead day and depth bin twice")
    return statistics.sort_values(STATISTICS_KEY_COLUMNS, kind="stable").reset_index(drop=True)


def write_sufficient_statistics(statistics_by_variable: dict[str, pandas.DataFrame], path) -> None:
    """The per start sufficient statistics of each variable, in their canonical order, in a lossless npz file."""
    arrays = {"variables": numpy.array(list(statistics_by_variable), dtype=str)}
    for variable_key, statistics in statistics_by_variable.items():
        statistics = canonical_sufficient_statistics(statistics)
        for column in statistics.columns:
            values = statistics[column].to_numpy()
            arrays[f"{variable_key}/{column}"] = (
                values.astype(str)
                if column == "depth_bin"
                else (values.astype("datetime64[ns]") if column == "first_day" else values)
            )
    with open(path, "wb") as file:
        numpy.savez(file, **arrays)


def read_sufficient_statistics(path) -> dict[str, pandas.DataFrame]:
    """The per start sufficient statistics written by ``write_sufficient_statistics``."""
    with numpy.load(path, allow_pickle=False) as arrays:
        return {
            variable_key: pandas.DataFrame(
                {column: arrays[f"{variable_key}/{column}"] for column in STATISTICS_KEY_COLUMNS + STATISTICS_COLUMNS}
            )
            for variable_key in arrays["variables"].tolist()
        }


def merged_sufficient_statistics(statistics_by_shard: list[dict[str, pandas.DataFrame]]) -> dict[str, pandas.DataFrame]:
    """
    The sufficient statistics of all the shards, whatever their order: the statistics of each variable are pooled
    and put in their canonical order, the order of one evaluation of all the starts. The variables keep the order in
    which the shards first hold them.
    """
    return {
        variable_key: canonical_sufficient_statistics(
            pandas.concat(
                [shard[variable_key] for shard in statistics_by_shard if variable_key in shard],
                ignore_index=True,
            )
        )
        for variable_key in dict.fromkeys(key for shard in statistics_by_shard for key in shard)
    }


def observed_variance(pooled_sums: pandas.DataFrame) -> pandas.Series:
    """
    The denominator of captured and drawn, defined here only: the pooled variance of the observed anomaly, the raw
    observations (no correction for their noise), centred on its mean over all starts.
    """
    mean = pooled_sums["sum_y"] / pooled_sums["count"]
    return pooled_sums["sum_yy"] / pooled_sums["count"] - mean**2


def captured_drawn_table(statistics: pandas.DataFrame) -> pandas.DataFrame:
    """
    Captured and drawn shares of one variable, per ``depth_bin`` and ``lead_day``, from its per
    start sums pooled over all starts. Also ``count``, ``observed_variance`` and ``bias`` (forecast minus observed
    mean anomaly). The shares are NaN without a scored observation or without observed variance.
    """
    sums = statistics.groupby(["depth_bin", "lead_day"], sort=True)[STATISTICS_COLUMNS].sum()
    observed_mean = sums["sum_y"] / sums["count"]
    forecast_mean = sums["sum_a"] / sums["count"]
    variance = observed_variance(sums)
    is_defined = (sums["count"] > 0) & (variance > 0)
    covariance = sums["sum_ya"] / sums["count"] - observed_mean * forecast_mean
    forecast_variance = sums["sum_aa"] / sums["count"] - forecast_mean**2
    return pandas.DataFrame(
        {
            "count": sums["count"].astype(int),
            "observed_variance": variance.where(sums["count"] > 0),
            "bias": (forecast_mean - observed_mean).where(sums["count"] > 0),
            "captured": (covariance / variance.where(is_defined)).where(is_defined),
            "drawn": (forecast_variance / variance.where(is_defined)).where(is_defined),
        }
    ).reset_index()


def _json_float(value) -> float | None:
    return float(value) if numpy.isfinite(value) else None


def captured_drawn_start_dates(statistics_by_variable: dict[str, pandas.DataFrame]) -> list[str]:
    """The start dates of the per start sums of all the variables, in order, as ISO dates."""
    return sorted(
        {
            start_date
            for statistics in statistics_by_variable.values()
            for start_date in _start_dates(statistics).unique()
        }
    )


def _start_dates(statistics: pandas.DataFrame) -> pandas.Series:
    return pandas.to_datetime(statistics["first_day"]).dt.strftime("%Y-%m-%d")


def _per_start_sums(cell_statistics: pandas.DataFrame, start_dates: list[str]) -> numpy.ndarray:
    return (
        cell_statistics.assign(start_date=_start_dates(cell_statistics))
        .groupby("start_date")[STATISTICS_COLUMNS]
        .sum()
        .reindex(start_dates, fill_value=0)
        .to_numpy(dtype=float)
    )


_STORED_SIGNIFICANT_DIGITS = 6


def _stored_per_start(per_start_sums: numpy.ndarray) -> dict[str, list]:
    columns = error_sums(per_start_sums).T
    return {"count": [int(value) for value in columns[0]]} | {
        name: [float(f"{value:.{_STORED_SIGNIFICANT_DIGITS}g}") for value in column]
        for name, column in zip(ERROR_SUM_COLUMNS[1:], columns[1:])
    }


def captured_drawn_by_cell(statistics_by_variable: dict[str, pandas.DataFrame]) -> dict[tuple, dict]:
    """
    The captured and drawn field of each Class IV cell, keyed by variable, depth bin and lead day index: the count,
    observed variance, bias, captured and drawn shares, their error bars (``start_date_bootstrap``) and the per start
    error sums over the start dates of ``captured_drawn_start_dates`` (six significant digits), for comparing two
    challengers on the same start dates.
    """
    start_dates = captured_drawn_start_dates(statistics_by_variable)
    weights = resampling_weights(len(start_dates)) if start_dates else None
    cells = {}
    for variable_key, statistics in statistics_by_variable.items():
        table = captured_drawn_table(statistics)
        statistics_by_cell = dict(tuple(statistics.groupby(["depth_bin", "lead_day"], sort=True)))
        for (depth_bin, lead_day), cell in table.groupby(["depth_bin", "lead_day"], sort=True):
            row = cell.iloc[0]
            per_start_sums = _per_start_sums(statistics_by_cell[(depth_bin, lead_day)], start_dates)
            cells[(variable_key, str(depth_bin), int(lead_day))] = {
                "count": int(row["count"]),
                "observed_variance": _json_float(row["observed_variance"]),
                "bias": _json_float(row["bias"]),
                "captured": _json_float(row["captured"]),
                "drawn": _json_float(row["drawn"]),
                "error_bars": error_bars(per_start_sums, weights),
                "per_start": _stored_per_start(per_start_sums),
            }
    return cells
