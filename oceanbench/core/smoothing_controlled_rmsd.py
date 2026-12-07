# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Smoothing-controlled RMSD against Class IV observations.

The RMSD a challenger reaches after the best Gaussian smoothing and amplitude rescaling of its anomaly
against a climatology, fitted on alternate forecast initialization days and checked on the others (neighbouring
weeks are correlated). The climatology is taken to the challenger grid and the anomaly is smoothed once there, with
the common ocean mask as land; the rescaling factor is kept at zero or above. It controls spatial smoothing only, not
a forecast that stays close to its start state.
"""

import functools
import itertools
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy
import pandas
import scipy.fft
import xarray

from oceanbench.core.classIV_support import (
    _bracketing_level_indices,
    _horizontally_interpolated_profiles,
    _interpolate_vertically_bracket,
    _interpolated_model_values_for_observation_group,
    _mean_dynamic_topography_on_challenger_grid,
    _model_data_with_depth_dimension,
    class4_observations_in_shared_population,
    class4_population_layers,
    create_class4_observations_dataframe,
    format_class4_results,
    reset_class4_observations_cache,
    prepare_class4_model_variable,
)
from oceanbench.core.climate_forecast_standard_names import (
    rename_dataset_with_standard_names,
)
from oceanbench.core.dataset_utils import Dimension, Variable, is_global_longitude_grid
from oceanbench.core.references.observations import load_mean_dynamic_topography
from oceanbench.core.regions import (
    GLOBAL_REGION_NAME,
    BoundingBox,
    RegionLike,
    RegionSpec,
    resolve_region,
)
from oceanbench.core.resolution import get_dataset_resolution

SIGMAS_KILOMETERS = (15.0, 30.0, 45.0, 60.0, 90.0)
SMOOTHING_WIDTHS_KILOMETERS = (0.0,) + SIGMAS_KILOMETERS
KILOMETERS_PER_DEGREE = 111.195
# To be unified with the constant of the same name introduced by pull request #393 at rebase.
GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT = -0.0646
SMOOTHING_WIDTH_ROW_FIELD = "smoothing_width_km"
SMOOTHING_SLOPE_ROW_FIELD = "smoothing_slope"
ACTIVITY_ROW_FIELD = "activity"
ROW_DIAGNOSTICS_ATTRIBUTE = "row_diagnostics"
SUFFICIENT_STATISTICS_ATTRIBUTE = "sufficient_statistics"

STATISTICS_COLUMNS = ["count", "sum_yy", "sum_aa", "sum_ya", "sum_y", "sum_a"]
STATISTICS_KEY_COLUMNS = ["first_day", "lead_day", "depth_bin", "width_km"]

# Grid cells whose smoothed ocean fraction is below this have no Gaussian mean (all land within a few sigma).
_MINIMUM_OCEAN_FRACTION = 1e-4
# Cosine of latitude floor, so the zonal width in cells stays finite at the poles.
_MINIMUM_LATITUDE_COSINE = 1e-3
# Gaussian tails kept by the zero padding of non periodic axes, in sigmas.
_PADDING_SIGMAS = 4.0
# Climatology margin around the observations, in degrees, when it is cut before smoothing.
_CLIMATOLOGY_MARGIN_DEGREES = 6.0
_LEVEL_CHUNK_SIZE = 8
_UNIFORM_SPACING_RELATIVE_TOLERANCE = 1e-3
# Start dates whose observations are scored together: the memory grows with them, the climatology months they share
# are read once.
_STARTS_PER_STATISTICS_BATCH = 4
# Margin kept around a regional box, so the Gaussian means near its edges see the challenger outside it.
SMOOTHING_MARGIN_KILOMETERS = _PADDING_SIGMAS * max(SIGMAS_KILOMETERS)
_SMOOTHING_MARGIN_REGION_IDENTIFIER = "smoothing-margin"


def region_with_smoothing_margin(region: RegionLike) -> RegionLike:
    """
    The region grown by SMOOTHING_MARGIN_KILOMETERS on every side, the whole globe when it would wrap around.

    The challenger is cut to this region before smoothing, so the Gaussian mean at an observation near the edge of a
    regional box is the one of the challenger field as it is, the same as in a global evaluation.
    """
    bounds = resolve_region(region).bounds
    if bounds is None:
        return GLOBAL_REGION_NAME
    latitude_margin = SMOOTHING_MARGIN_KILOMETERS / KILOMETERS_PER_DEGREE
    minimum_latitude = max(bounds.minimum_latitude - latitude_margin, -90.0)
    maximum_latitude = min(bounds.maximum_latitude + latitude_margin, 90.0)
    smallest_cosine = numpy.cos(numpy.deg2rad(max(abs(minimum_latitude), abs(maximum_latitude))))
    longitude_margin = SMOOTHING_MARGIN_KILOMETERS / (KILOMETERS_PER_DEGREE * max(smallest_cosine, 1e-6))
    longitude_span = (bounds.maximum_longitude - bounds.minimum_longitude) % 360.0
    if longitude_span + 2 * longitude_margin >= 360.0:
        return GLOBAL_REGION_NAME
    return RegionSpec(
        id=_SMOOTHING_MARGIN_REGION_IDENTIFIER,
        display_name="Smoothing margin",
        bounds=BoundingBox(
            minimum_latitude=minimum_latitude,
            maximum_latitude=maximum_latitude,
            minimum_longitude=max(bounds.minimum_longitude - longitude_margin, -360.0),
            maximum_longitude=min(bounds.maximum_longitude + longitude_margin, 360.0),
        ),
    )


def grid_extent(dataset: xarray.Dataset) -> tuple[float, float, float, float]:
    """Minimum and maximum latitude and longitude of the grid of a dataset with standard dimension names."""
    latitudes = dataset[Dimension.LATITUDE.key()].values
    longitudes = dataset[Dimension.LONGITUDE.key()].values
    return (
        float(latitudes.min()),
        float(latitudes.max()),
        float(longitudes.min()),
        float(longitudes.max()),
    )


def _is_within_extent(observation_group: pandas.DataFrame, extent: tuple[float, float, float, float]) -> numpy.ndarray:
    minimum_latitude, maximum_latitude, minimum_longitude, maximum_longitude = extent
    latitudes = observation_group[Dimension.LATITUDE.key()].values
    longitudes = observation_group[Dimension.LONGITUDE.key()].values
    return (
        (latitudes >= minimum_latitude)
        & (latitudes <= maximum_latitude)
        & (longitudes >= minimum_longitude)
        & (longitudes <= maximum_longitude)
    )


def _gaussian_transfer(frequencies: numpy.ndarray, sigma_cells: numpy.ndarray) -> numpy.ndarray:
    return numpy.exp(-2 * numpy.pi**2 * frequencies**2 * sigma_cells**2)


def _check_uniform_spacing(coordinates: numpy.ndarray, name: str, period: float | None = None) -> None:
    steps = numpy.diff(numpy.asarray(coordinates, dtype=float))
    steps = numpy.abs(steps if period is None else numpy.mod(steps + period / 2, period) - period / 2)
    if len(steps) > 0 and not numpy.allclose(steps, steps[0], rtol=_UNIFORM_SPACING_RELATIVE_TOLERANCE, atol=0.0):
        raise ValueError(
            f"The smoothing-controlled RMSD needs a uniform {name} spacing, "
            f"the {name} steps range from {steps.min()} to {steps.max()}."
        )


def _cgroup_cpu_quota() -> float | None:
    cgroup_v2_file = Path("/sys/fs/cgroup/cpu.max")
    if cgroup_v2_file.exists():
        quota, period = cgroup_v2_file.read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    quota_file, period_file = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_file.exists() and period_file.exists():
        quota = int(quota_file.read_text())
        return None if quota <= 0 else quota / int(period_file.read_text())
    return None


@functools.cache
def _usable_cpu_count() -> int:
    """The CPUs this process may run on, capped by its cgroup quota: the threads of the Fourier transforms."""
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    return max(1, min(affinity, math.ceil(quota))) if quota else affinity


def _smoothing_geometry(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> dict:
    latitudes, longitudes = numpy.asarray(latitudes), numpy.asarray(longitudes)
    return _cached_smoothing_geometry(
        latitudes.tobytes(), latitudes.dtype.str, longitudes.tobytes(), longitudes.dtype.str
    )


# The geometry and Gaussian transfer functions of the last grids met, the same for every level and lead day.
@functools.lru_cache(maxsize=2)
def _cached_smoothing_geometry(
    latitude_bytes: bytes,
    latitude_type: str,
    longitude_bytes: bytes,
    longitude_type: str,
) -> dict:
    latitudes = numpy.frombuffer(latitude_bytes, dtype=latitude_type)
    longitudes = numpy.frombuffer(longitude_bytes, dtype=longitude_type)
    latitude_count, longitude_count = len(latitudes), len(longitudes)
    _check_uniform_spacing(latitudes, "latitude")
    _check_uniform_spacing(longitudes, "longitude", period=360.0)
    latitude_step_kilometers = abs(float(latitudes[1] - latitudes[0])) * KILOMETERS_PER_DEGREE
    longitude_step_degrees = abs(float(longitudes[1] - longitudes[0]))
    row_cosines = numpy.maximum(numpy.cos(numpy.deg2rad(latitudes)), _MINIMUM_LATITUDE_COSINE)
    largest_sigma = max(SIGMAS_KILOMETERS)
    latitude_padding = min(
        int(numpy.ceil(_PADDING_SIGMAS * largest_sigma / latitude_step_kilometers)),
        latitude_count,
    )
    if is_global_longitude_grid(numpy.asarray(longitudes)):
        longitude_padding = 0
    else:
        smallest_step = longitude_step_degrees * KILOMETERS_PER_DEGREE * row_cosines.min()
        longitude_padding = min(
            int(numpy.ceil(_PADDING_SIGMAS * largest_sigma / smallest_step)),
            longitude_count,
        )
    row_steps_kilometers = numpy.pad(
        longitude_step_degrees * KILOMETERS_PER_DEGREE * row_cosines,
        latitude_padding,
        mode="edge",
    )
    zonal_frequencies = numpy.fft.rfftfreq(longitude_count + 2 * longitude_padding)
    meridional_frequencies = numpy.fft.rfftfreq(latitude_count + 2 * latitude_padding)
    return {
        "latitude_padding": latitude_padding,
        "longitude_padding": longitude_padding,
        "zonal_transfers": [
            _gaussian_transfer(zonal_frequencies[None, :], sigma / row_steps_kilometers[:, None])
            for sigma in SIGMAS_KILOMETERS
        ],
        "meridional_transfers": [
            _gaussian_transfer(meridional_frequencies, sigma / latitude_step_kilometers)[:, None]
            for sigma in SIGMAS_KILOMETERS
        ],
        "crop": (
            Ellipsis,
            slice(latitude_padding, latitude_padding + latitude_count),
            slice(longitude_padding, longitude_padding + longitude_count),
        ),
    }


def _gaussian_smoothed_by_sigma(stacked: numpy.ndarray, geometry: dict):
    """The zero padded Gaussian smoothing of ``stacked`` over its last two axes, yielded sigma by sigma."""
    padding = [(0, 0)] * (stacked.ndim - 2) + [
        (geometry["latitude_padding"],) * 2,
        (geometry["longitude_padding"],) * 2,
    ]
    stacked = numpy.pad(stacked, padding)
    padded_latitudes, padded_longitudes = stacked.shape[-2:]
    workers = _usable_cpu_count()
    zonal_spectrum = scipy.fft.rfft(stacked, axis=-1, workers=workers)
    for zonal_transfer, meridional_transfer in zip(geometry["zonal_transfers"], geometry["meridional_transfers"]):
        zonal = scipy.fft.irfft(zonal_spectrum * zonal_transfer, n=padded_longitudes, axis=-1, workers=workers)
        yield scipy.fft.irfft(
            scipy.fft.rfft(zonal, axis=-2, workers=workers) * meridional_transfer,
            n=padded_latitudes,
            axis=-2,
            workers=workers,
        )[geometry["crop"]]


def _normalise_into(means: numpy.ndarray, smoothed_values: numpy.ndarray, weights: numpy.ndarray) -> None:
    numpy.divide(smoothed_values, weights, out=means, where=weights > _MINIMUM_OCEAN_FRACTION)


class OceanWeightsCache:
    """
    The smoothed ocean weights of each land pattern met, so that a pattern seen again (the same level on another lead
    day or start) is not smoothed again. The key is the exact pattern of finite values of the slice, so a cached
    weight is the one the slice would get. Past ``maximum_bytes`` the least recently used patterns are dropped; the
    fields of a request larger than ``maximum_bytes`` alone are smoothed with their weights, as without a cache.
    """

    def __init__(self, maximum_bytes: int = 2 * 1024**3) -> None:
        self.maximum_bytes = maximum_bytes
        self.weights: dict[tuple, numpy.ndarray] = {}

    def _made_room_for(self, needed_bytes: int, used_keys: set[tuple]) -> bool:
        """Drop the least recently used patterns, except ``used_keys``, until ``needed_bytes`` fit, if they can."""
        size = sum(weights.nbytes for weights in self.weights.values())
        for key in [key for key in self.weights if key not in used_keys]:
            if size + needed_bytes <= self.maximum_bytes:
                break
            size -= self.weights.pop(key).nbytes
        return size + needed_bytes <= self.maximum_bytes

    def weights_of(self, is_ocean: numpy.ndarray, geometry: dict) -> numpy.ndarray | None:
        slices = is_ocean.reshape(-1, *is_ocean.shape[-2:])
        keys = [(slice_mask.shape, numpy.packbits(slice_mask).tobytes()) for slice_mask in slices]
        missing = list(dict.fromkeys(key for key in keys if key not in self.weights))
        if missing:
            slice_bytes = len(SIGMAS_KILOMETERS) * slices[0].size * 8
            if not self._made_room_for(len(missing) * slice_bytes, set(keys)):
                return None
            positions = [keys.index(key) for key in missing]
            missing_masks = slices[positions].astype(float)
            smoothed = numpy.stack(list(_gaussian_smoothed_by_sigma(missing_masks, geometry)), axis=1)
            for key, weights in zip(missing, smoothed):
                self.weights[key] = weights
        # Moved to the end of the dictionary, whose order is then from the least to the most recently used.
        for key in dict.fromkeys(keys):
            self.weights[key] = self.weights.pop(key)
        if len(keys) == 1:
            return self.weights[keys[0]].reshape((len(SIGMAS_KILOMETERS),) + is_ocean.shape)
        return numpy.stack([self.weights[key] for key in keys], axis=1).reshape(
            (len(SIGMAS_KILOMETERS),) + is_ocean.shape
        )


def grid_gaussian_means(
    values: numpy.ndarray,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
    weights_cache: OceanWeightsCache | None = None,
) -> numpy.ndarray:
    """
    Land aware normalised Gaussian means of a field on its latitude longitude grid, one per SIGMAS_KILOMETERS.

    ``values`` has the latitude and longitude as its last two axes; non finite values are land. The Gaussian has the
    same standard deviation in km everywhere: a zonal pass with a width in cells that depends on the latitude, then a
    meridional pass, both by the exact Gaussian transfer function in Fourier space. Longitude is periodic on a global
    grid only; other axes are zero padded, and the ocean weights are smoothed the same way to renormalise, or taken
    from ``weights_cache``.
    The result has a leading axis of SIGMAS_KILOMETERS, NaN where no ocean lies within reach.
    """
    geometry = _smoothing_geometry(latitudes, longitudes)
    is_ocean = numpy.isfinite(values)
    cached_weights = None if weights_cache is None else weights_cache.weights_of(is_ocean, geometry)
    means = numpy.full((len(SIGMAS_KILOMETERS),) + values.shape, numpy.nan)
    if cached_weights is not None:
        smoothed_by_sigma = _gaussian_smoothed_by_sigma(numpy.where(is_ocean, values, 0.0), geometry)
        for index, smoothed_values in enumerate(smoothed_by_sigma):
            _normalise_into(means[index], smoothed_values, cached_weights[index])
        return means
    stacked = numpy.stack([numpy.where(is_ocean, values, 0.0), is_ocean.astype(float)])
    for index, smoothed in enumerate(_gaussian_smoothed_by_sigma(stacked, geometry)):
        _normalise_into(means[index], smoothed[0], smoothed[1])
    return means


def _bracketing_level_positions(model_depths: numpy.ndarray, observation_depths: numpy.ndarray) -> numpy.ndarray:
    """The positions of the model levels that bracket some observation depth, in model order."""
    if len(model_depths) == 1:
        return numpy.arange(1)
    sort_order = numpy.argsort(model_depths)
    lower, upper = _bracketing_level_indices(model_depths[sort_order], numpy.unique(observation_depths))
    return numpy.sort(sort_order[numpy.unique(numpy.concatenate([lower, upper]))])


def _levels_bracketing(field: xarray.DataArray, observation_depths: numpy.ndarray | None) -> xarray.DataArray:
    """Keep the model levels that bracket some observation depth, the only ones the vertical interpolation reads."""
    depth_key = Dimension.DEPTH.key()
    if observation_depths is None or depth_key not in field.dims or field.sizes[depth_key] == 1:
        return field
    return field.isel({depth_key: _bracketing_level_positions(field[depth_key].values, observation_depths)})


def grid_smoothed_fields(
    field: xarray.DataArray,
    observation_depths: numpy.ndarray | None = None,
    weights_cache: OceanWeightsCache | None = None,
) -> list[xarray.DataArray]:
    """
    The Gaussian means of ``field`` on its grid, one field per SIGMAS_KILOMETERS, with the coordinates of ``field``.

    With ``observation_depths``, only the levels bracketing those depths are smoothed and kept. ``weights_cache``
    keeps the smoothed ocean weights of the land patterns met (see OceanWeightsCache).
    """
    field = _levels_bracketing(field, observation_depths)
    latitude_key, longitude_key = Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()
    other_dimensions = [dimension for dimension in field.dims if dimension not in (latitude_key, longitude_key)]
    field = field.transpose(*other_dimensions, latitude_key, longitude_key)
    values = numpy.asarray(field.values, dtype=float)
    latitudes, longitudes = field[latitude_key].values, field[longitude_key].values
    if other_dimensions:
        flat = values.reshape(-1, *values.shape[-2:])
        means = numpy.concatenate(
            [
                grid_gaussian_means(
                    flat[start : start + _LEVEL_CHUNK_SIZE],
                    latitudes,
                    longitudes,
                    weights_cache,
                )
                for start in range(0, flat.shape[0], _LEVEL_CHUNK_SIZE)
            ],
            axis=1,
        ).reshape((len(SIGMAS_KILOMETERS),) + values.shape)
    else:
        means = grid_gaussian_means(values, latitudes, longitudes, weights_cache)
    return [field.copy(data=sigma_means) for sigma_means in means]


def _gaussian_means_at_observations(
    field: xarray.DataArray,
    observations: pandas.DataFrame,
    weights_cache: OceanWeightsCache | None,
) -> numpy.ndarray:
    depth_key, latitude_key, longitude_key = (
        Dimension.DEPTH.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
    )
    field = field.transpose(depth_key, latitude_key, longitude_key)
    latitudes, longitudes = field[latitude_key].values, field[longitude_key].values
    smoothed = xarray.DataArray(
        grid_gaussian_means(numpy.asarray(field.values, dtype=float), latitudes, longitudes, weights_cache),
        dims=("__smoothing_width__", depth_key, latitude_key, longitude_key),
        coords={depth_key: field[depth_key].values, latitude_key: latitudes, longitude_key: longitudes},
    )
    return _horizontally_interpolated_profiles(smoothed, observations)


def _gaussian_means_from_smoothed_fields(
    smoothed_fields: list[xarray.DataArray],
    observation_group: pandas.DataFrame,
) -> numpy.ndarray:
    widths_key = "__smoothing_width__"
    stacked = xarray.concat(smoothed_fields, dim=widths_key)
    return _interpolated_model_values_for_widths(stacked, observation_group, stacked[Dimension.DEPTH.key()].values)


def _interpolated_model_values_for_widths(
    stacked: xarray.DataArray,
    observation_group: pandas.DataFrame,
    model_depths: numpy.ndarray,
) -> numpy.ndarray:
    profiles = _horizontally_interpolated_profiles(stacked, observation_group)
    observation_depths = observation_group[Dimension.DEPTH.key()].values
    return numpy.stack(
        [
            _interpolate_vertically_bracket(width_profiles, model_depths, observation_depths)
            for width_profiles in profiles
        ]
    )


def gaussian_means(
    field: xarray.DataArray,
    observation_group: pandas.DataFrame,
    model_depths: numpy.ndarray,
    smoothed_fields: list[xarray.DataArray] | None = None,
) -> numpy.ndarray:
    """Gaussian means at the observations, one row per sigma, from the field smoothed on its grid (may be passed in)."""
    if smoothed_fields is None:
        smoothed_fields = grid_smoothed_fields(field, observation_group[Dimension.DEPTH.key()].values)
    return _gaussian_means_from_smoothed_fields(smoothed_fields, observation_group)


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


def _climatology_near_observations(
    climatology_variable: xarray.DataArray,
    observations_dataframe: pandas.DataFrame,
) -> xarray.DataArray:
    """Cut the climatology to the observations plus a margin, so a regional evaluation smooths a regional field."""
    latitude_key, longitude_key = Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()
    latitudes = observations_dataframe[latitude_key].values
    longitudes = observations_dataframe[longitude_key].values
    grid_latitudes = climatology_variable[latitude_key].values
    grid_longitudes = climatology_variable[longitude_key].values
    is_kept_latitude = (grid_latitudes >= latitudes.min() - _CLIMATOLOGY_MARGIN_DEGREES) & (
        grid_latitudes <= latitudes.max() + _CLIMATOLOGY_MARGIN_DEGREES
    )
    climatology_variable = climatology_variable.isel({latitude_key: numpy.flatnonzero(is_kept_latitude)})
    highest_latitude = min(float(numpy.abs(latitudes).max()) + _CLIMATOLOGY_MARGIN_DEGREES, 90.0)
    longitude_margin = max(
        _CLIMATOLOGY_MARGIN_DEGREES,
        SMOOTHING_MARGIN_KILOMETERS
        / (KILOMETERS_PER_DEGREE * max(numpy.cos(numpy.deg2rad(highest_latitude)), _MINIMUM_LATITUDE_COSINE)),
    )
    first_longitude = longitudes.min() - longitude_margin
    last_longitude = longitudes.max() + longitude_margin
    if first_longitude > grid_longitudes.min() and last_longitude < grid_longitudes.max():
        is_kept_longitude = (grid_longitudes >= first_longitude) & (grid_longitudes <= last_longitude)
        climatology_variable = climatology_variable.isel({longitude_key: numpy.flatnonzero(is_kept_longitude)})
    return climatology_variable


def climatology_at_observations(
    climatology_variable: xarray.DataArray,
    observations_dataframe: pandas.DataFrame,
    month_cache: dict | None = None,
    load_month=None,
) -> numpy.ndarray:
    """
    Monthly climatology point value at each observation, linear in time between mid months.

    The climatology has one time step per calendar month. ``month_cache`` keeps each month's field across calls on
    the same climatology variable; months these observations do not need are dropped from it, so with
    initialization days in order it holds two or three months at most. ``load_month`` (month index to field), when
    given, replaces the loading of a month from ``climatology_variable``.
    """
    time_key = Dimension.TIME.key()
    month_cache = {} if month_cache is None else month_cache
    climatology_variable = _model_data_with_depth_dimension(climatology_variable)
    month_order = numpy.argsort(pandas.DatetimeIndex(climatology_variable[time_key].values).month.values)
    climatology_variable = climatology_variable.isel({time_key: month_order})
    climatology_depths = climatology_variable[Dimension.DEPTH.key()].values
    lower_months, upper_months, upper_weights = _monthly_interpolation(observations_dataframe[time_key].values)
    lower_values = numpy.full(len(observations_dataframe), numpy.nan)
    upper_values = numpy.full_like(lower_values, numpy.nan)
    needed_months = numpy.unique(numpy.concatenate([lower_months, upper_months]))
    for cached_month in [cached_month for cached_month in month_cache if cached_month not in needed_months]:
        del month_cache[cached_month]
    for month in needed_months:
        if month not in month_cache:
            month_cache[month] = (
                climatology_variable.isel({time_key: int(month)}).compute()
                if load_month is None
                else load_month(int(month))
            )
        needed_indices = numpy.flatnonzero((lower_months == month) | (upper_months == month))
        month_values = _interpolated_model_values_for_observation_group(
            month_cache[month],
            observations_dataframe.iloc[needed_indices],
            climatology_depths,
        )
        is_lower = lower_months[needed_indices] == month
        is_upper = upper_months[needed_indices] == month
        lower_values[needed_indices[is_lower]] = month_values[is_lower]
        upper_values[needed_indices[is_upper]] = month_values[is_upper]
    return lower_values + upper_weights * (upper_values - lower_values)


def _mask_depth_indices(mask_depths: numpy.ndarray, model_depths: numpy.ndarray) -> numpy.ndarray:
    """The first mask depth at or below each model depth, the deepest one below it, as the Class IV population."""
    return numpy.clip(numpy.searchsorted(mask_depths, model_depths - 1e-6), 0, len(mask_depths) - 1)


def ocean_mask_on_model_grid(ocean_mask: xarray.DataArray, model_data: xarray.DataArray) -> xarray.DataArray:
    """
    The common ocean mask on the latitude, longitude and depth of ``model_data``.

    Each model cell takes the nearest twelfth of a degree mask cell, at the first mask depth at or below the model
    depth, so it works on any regular challenger grid, not only on subsets of the twelfth of a degree grid.
    """
    latitude_key, longitude_key, depth_key = (
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
        Dimension.DEPTH.key(),
    )
    sorted_mask = ocean_mask.sortby(depth_key)
    model_depths = model_data[depth_key].values
    depth_indices = _mask_depth_indices(sorted_mask[depth_key].values, model_depths)
    return (
        sorted_mask.isel({depth_key: depth_indices})
        .sel(
            {
                latitude_key: model_data[latitude_key].values,
                longitude_key: model_data[longitude_key].values,
            },
            method="nearest",
        )
        .assign_coords(
            {
                depth_key: model_depths,
                latitude_key: model_data[latitude_key].values,
                longitude_key: model_data[longitude_key].values,
            }
        )
        .astype(bool)
    )


def climatology_on_model_grid(climatology_variable: xarray.DataArray, model_data: xarray.DataArray) -> xarray.DataArray:
    """The monthly climatology sorted by month, at the nearest cell and level of the grid of ``model_data``, lazily."""
    latitude_key, longitude_key, depth_key = (
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
        Dimension.DEPTH.key(),
    )
    time_key = Dimension.TIME.key()
    climatology_variable = _model_data_with_depth_dimension(climatology_variable)
    month_order = numpy.argsort(pandas.DatetimeIndex(climatology_variable[time_key].values).month.values)
    coordinates = {key: model_data[key].values for key in (depth_key, latitude_key, longitude_key)}
    return (
        climatology_variable.isel({time_key: month_order})
        .sel(coordinates, method="nearest")
        .assign_coords(coordinates)
        .transpose(time_key, depth_key, latitude_key, longitude_key)
    )


def _month_weights(times: numpy.ndarray, months: list[int]) -> numpy.ndarray:
    """The weight of each of ``months`` in the monthly climatology at each time, linear in time between mid months."""
    lower_months, upper_months, upper_weights = _monthly_interpolation(times)
    month_array = numpy.asarray(months)[:, None]
    return (month_array == lower_months) * (1.0 - upper_weights) + (month_array == upper_months) * upper_weights


def _climatology_months_at_dates(
    climatology_on_grid: xarray.DataArray,
    dates: numpy.ndarray,
    month_cache: dict,
    load_month=None,
) -> dict[int, xarray.DataArray]:
    """The fields of the climatology months the monthly interpolation at ``dates`` uses, other months dropped."""
    lower_months, upper_months, _ = _monthly_interpolation(dates)
    needed_months = set(numpy.concatenate([lower_months, upper_months]).tolist())
    for cached_month in [cached_month for cached_month in month_cache if cached_month not in needed_months]:
        del month_cache[cached_month]
    for month in needed_months - set(month_cache):
        month_cache[month] = (
            climatology_on_grid.isel({Dimension.TIME.key(): month})
            .drop_vars(Dimension.TIME.key(), errors="ignore")
            .compute()
            if load_month is None
            else load_month(month)
        )
    return {month: month_cache[month] for month in sorted(needed_months)}


def prepare_climatology_variable(
    climatology_variable: xarray.DataArray,
    variable_key: str,
) -> xarray.DataArray:
    """Convert the climatology sea surface height to a sea level anomaly as the Class IV does for GLORYS."""
    if variable_key != Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key():
        return climatology_variable
    resolution = get_dataset_resolution(climatology_variable.to_dataset(name="__resolution__"))
    mean_dynamic_topography = _mean_dynamic_topography_on_challenger_grid(
        load_mean_dynamic_topography(resolution),
        climatology_variable,
    )
    return climatology_variable - mean_dynamic_topography - GLORYS_MEAN_SEA_SURFACE_HEIGHT_SHIFT


def _sufficient_statistics_of_group(
    observations: numpy.ndarray,
    point_values: numpy.ndarray,
    point_climatology: numpy.ndarray,
    smoothed_anomalies: numpy.ndarray,
) -> dict[str, numpy.ndarray]:
    """
    ``smoothed_anomalies`` has one row per SIGMAS_KILOMETERS: the Gaussian means of the forecast anomaly at the
    observations. Where a Gaussian mean is missing (no ocean sample), the point anomaly is used.
    """
    is_scored = numpy.isfinite(point_values) & numpy.isfinite(point_climatology)
    observation_anomalies = (observations - point_climatology)[is_scored]
    point_anomalies = (point_values - point_climatology)[is_scored]
    anomalies = numpy.vstack([point_anomalies[None, :], smoothed_anomalies[:, is_scored]])
    forecast_anomalies = numpy.where(numpy.isfinite(anomalies), anomalies, point_anomalies)
    return {
        "count": numpy.full(len(SMOOTHING_WIDTHS_KILOMETERS), is_scored.sum()),
        "sum_yy": numpy.full(len(SMOOTHING_WIDTHS_KILOMETERS), numpy.sum(observation_anomalies**2)),
        "sum_aa": numpy.sum(forecast_anomalies**2, axis=1),
        "sum_ya": forecast_anomalies @ observation_anomalies,
        "sum_y": numpy.full(len(SMOOTHING_WIDTHS_KILOMETERS), numpy.sum(observation_anomalies)),
        "sum_a": numpy.sum(forecast_anomalies, axis=1),
    }


class _LeadDay(NamedTuple):
    lead_day: object
    depth_bins: tuple
    observation_groups: tuple[pandas.DataFrame, ...]
    observations: pandas.DataFrame
    months: dict[int, xarray.DataArray]
    start_weights: numpy.ndarray
    weight_changes: list[numpy.ndarray]
    changed_month_indices: list[int]


def _lead_day(
    first_day: numpy.datetime64,
    lead_day: object,
    lead_day_group: pandas.DataFrame,
    climatology_on_grid: xarray.DataArray,
    climatology_month_cache: dict,
    load_climatology_month,
) -> _LeadDay:
    time_key = Dimension.TIME.key()
    lead_day_start = numpy.datetime64(first_day, "ns") + numpy.timedelta64(int(lead_day), "D")
    observation_times = lead_day_group[time_key].values.astype("datetime64[ns]")
    climatology_months = _climatology_months_at_dates(
        climatology_on_grid,
        numpy.concatenate([[lead_day_start], observation_times]),
        climatology_month_cache,
        load_climatology_month,
    )
    months = list(climatology_months)
    start_weights = _month_weights(numpy.array([lead_day_start]), months)[:, 0]
    depth_bins, observation_groups = zip(*lead_day_group.groupby("depth_bin", sort=True))
    weight_changes = [
        _month_weights(group[time_key].values.astype("datetime64[ns]"), months) - start_weights[:, None]
        for group in observation_groups
    ]
    return _LeadDay(
        lead_day=lead_day,
        depth_bins=depth_bins,
        observation_groups=observation_groups,
        observations=pandas.concat(observation_groups),
        months=climatology_months,
        start_weights=start_weights,
        weight_changes=weight_changes,
        changed_month_indices=[
            month_index
            for month_index in range(1, len(months))
            if any(numpy.any(changes[month_index] != 0.0) for changes in weight_changes)
        ],
    )


class _LevelProfiles(NamedTuple):
    smoothed_anomalies: list[numpy.ndarray]
    point_values: list[numpy.ndarray]
    smoothed_month_changes: dict[tuple[int, int], numpy.ndarray]


def _split_columns(values: numpy.ndarray, sizes: list[int]) -> list[numpy.ndarray]:
    return numpy.split(values, numpy.cumsum(sizes)[:-1], axis=-1)


def _level_profiles(
    level_data: xarray.DataArray,
    ocean_mask_level: xarray.DataArray,
    lead_days: list[_LeadDay],
    weights_cache: OceanWeightsCache | None,
) -> _LevelProfiles:
    """
    The smoothed anomaly, point value and smoothed climatology changes of one model level at the observations of
    each lead day. A change of the climatology between two months under the same land is smoothed once for all the
    lead days that need it.
    """
    depth_key, lead_key = Dimension.DEPTH.key(), Dimension.LEAD_DAY_INDEX.key()
    month_values: dict[int, numpy.ndarray] = {}
    smoothed_anomalies, point_values = [], []
    month_changes: dict[tuple, tuple[xarray.DataArray, list[tuple[int, int]]]] = {}
    for lead_position, lead_day in enumerate(lead_days):
        level_slice = level_data.isel({lead_key: lead_position})
        for month, field in lead_day.months.items():
            if month not in month_values:
                month_values[month] = (
                    field.sel({depth_key: level_slice[depth_key].values}).transpose(*level_slice.dims).values
                )
        months = list(lead_day.months)
        values_by_month = [month_values[month] for month in months]
        is_kept = ocean_mask_level.transpose(*level_slice.dims).values & numpy.isfinite(level_slice.values)
        for values in values_by_month:
            is_kept &= numpy.isfinite(values)
        climatology_field = sum(weight * values for weight, values in zip(lead_day.start_weights, values_by_month))
        anomaly = (level_slice - climatology_field).where(is_kept)
        smoothed_anomalies.append(_gaussian_means_at_observations(anomaly, lead_day.observations, weights_cache)[:, 0])
        point_values.append(_horizontally_interpolated_profiles(level_slice, lead_day.observations)[0])
        for month_index in lead_day.changed_month_indices:
            key = (months[0], months[month_index], numpy.packbits(is_kept).tobytes())
            if key not in month_changes:
                change = level_slice.copy(data=values_by_month[month_index] - values_by_month[0]).where(is_kept)
                month_changes[key] = (change, [])
            month_changes[key][1].append((lead_position, month_index))
    smoothed_month_changes = {}
    for change, members in month_changes.values():
        observation_counts = [len(lead_days[lead_position].observations) for lead_position, _ in members]
        observations = pandas.concat([lead_days[lead_position].observations for lead_position, _ in members])
        smoothed_changes = _gaussian_means_at_observations(change, observations, weights_cache)[:, 0]
        smoothed_month_changes |= dict(zip(members, _split_columns(smoothed_changes, observation_counts)))
    return _LevelProfiles(smoothed_anomalies, point_values, smoothed_month_changes)


def _vertically_interpolated_widths(
    profiles: numpy.ndarray,
    model_depths: numpy.ndarray,
    observation_depths: numpy.ndarray,
) -> numpy.ndarray:
    return numpy.stack(
        [
            _interpolate_vertically_bracket(width_profiles, model_depths, observation_depths)
            for width_profiles in profiles
        ]
    )


def _level_blocks(model_data: xarray.DataArray, level_positions: numpy.ndarray) -> list[numpy.ndarray]:
    """The level positions grouped by stored depth chunk of ``model_data``, so that no chunk is read twice."""
    depth_key = Dimension.DEPTH.key()
    depth_chunk = model_data.chunksizes.get(depth_key, (1,))[0] if model_data.chunks else 1
    block_numbers = level_positions // depth_chunk
    return [level_positions[block_numbers == number] for number in numpy.unique(block_numbers)]


def sufficient_statistics_for_first_day(
    model_data: xarray.DataArray,
    point_climatology: numpy.ndarray,
    first_day_group: pandas.DataFrame,
    first_day_index: int,
    lead_day_to_index: dict[object, int],
    climatology_on_grid: xarray.DataArray,
    model_ocean_mask: xarray.DataArray,
    point_value_extent: tuple[float, float, float, float] | None = None,
    climatology_month_cache: dict | None = None,
    load_climatology_month=None,
    weights_cache: OceanWeightsCache | None = None,
) -> pandas.DataFrame:
    """
    Per depth bin, lead day and smoothing width sufficient statistics of one forecast initialization day.

    ``point_climatology`` has one value per row of ``first_day_group``. ``climatology_on_grid`` and
    ``model_ocean_mask`` are on the grid of ``model_data`` (see climatology_on_model_grid and
    ocean_mask_on_model_grid), ``model_ocean_mask`` at least at the levels that bracket the observation depths: the
    forecast anomaly is taken on that grid, set to land outside the common ocean mask, and smoothed once. The
    climatology of the smoothed anomaly is taken at the time of each observation, as the point climatology is: the
    anomaly is smoothed with the climatology at the start of the lead day, and the smoothed change of the climatology
    from then to the observation time is taken off, with the same weights, since the smoothing is linear. Observations
    whose point value or climatology is missing are not counted, as the plain RMSD leaves out observations without a
    point value.
    With ``point_value_extent`` (minimum and maximum latitude and longitude), observations outside it have no point
    value, as on a challenger cut to that extent. Only the levels that bracket the observation depths are read, one
    stored depth chunk of all the lead days at a time.
    """
    depth_key, lead_key = Dimension.DEPTH.key(), Dimension.LEAD_DAY_INDEX.key()
    climatology_month_cache = {} if climatology_month_cache is None else climatology_month_cache
    model_depths = model_data[depth_key].values
    first_day_data = model_data.isel({Dimension.FIRST_DAY_DATETIME.key(): first_day_index})
    first_day = first_day_data[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days = [
        _lead_day(
            first_day,
            lead_day,
            lead_day_group,
            climatology_on_grid,
            climatology_month_cache,
            load_climatology_month,
        )
        for lead_day, lead_day_group in first_day_group.groupby("lead_day", sort=True)
    ]
    lead_indices = [lead_day_to_index[lead_day.lead_day] for lead_day in lead_days]
    level_positions = _bracketing_level_positions(model_depths, first_day_group[depth_key].values)
    kept_depths = model_depths[level_positions]
    levels = []
    for block in _level_blocks(model_data, level_positions):
        block_data = first_day_data.isel({depth_key: block, lead_key: lead_indices}).compute()
        levels += [
            _level_profiles(
                block_data.isel({depth_key: [block_position]}),
                model_ocean_mask.sel({depth_key: [model_depths[level_position]]}),
                lead_days,
                weights_cache,
            )
            for block_position, level_position in enumerate(block)
        ]
        del block_data
    group_positions = pandas.Series(numpy.arange(len(first_day_group)), index=first_day_group.index)
    records = []
    for lead_position, lead_day in enumerate(lead_days):
        group_sizes = [len(group) for group in lead_day.observation_groups]
        smoothed_anomalies = _split_columns(
            numpy.stack([level.smoothed_anomalies[lead_position] for level in levels], axis=1), group_sizes
        )
        point_profiles = _split_columns(
            numpy.stack([level.point_values[lead_position] for level in levels]), group_sizes
        )
        smoothed_changes = {
            month_index: _split_columns(
                numpy.stack([level.smoothed_month_changes[(lead_position, month_index)] for level in levels], axis=1),
                group_sizes,
            )
            for month_index in lead_day.changed_month_indices
        }
        for group_index, (depth_bin, observation_group) in enumerate(
            zip(lead_day.depth_bins, lead_day.observation_groups)
        ):
            observation_depths = observation_group[depth_key].values
            group_smoothed_anomalies = _vertically_interpolated_widths(
                smoothed_anomalies[group_index], kept_depths, observation_depths
            )
            for month_index in lead_day.changed_month_indices:
                month_changes = _vertically_interpolated_widths(
                    smoothed_changes[month_index][group_index], kept_depths, observation_depths
                )
                group_smoothed_anomalies = (
                    group_smoothed_anomalies - lead_day.weight_changes[group_index][month_index] * month_changes
                )
            point_values = _interpolate_vertically_bracket(point_profiles[group_index], kept_depths, observation_depths)
            if point_value_extent is not None:
                point_values = numpy.where(
                    _is_within_extent(observation_group, point_value_extent),
                    point_values,
                    numpy.nan,
                )
            statistics = _sufficient_statistics_of_group(
                observation_group["observation_value"].values,
                point_values,
                point_climatology[group_positions.loc[observation_group.index].values],
                group_smoothed_anomalies,
            )
            records.append(
                pandas.DataFrame(
                    {
                        "depth_bin": depth_bin,
                        "lead_day": lead_day.lead_day,
                        "width_km": SMOOTHING_WIDTHS_KILOMETERS,
                        "total": len(observation_group),
                    }
                    | statistics
                )
            )
    return pandas.concat(records, ignore_index=True)


def activity(statistics: pandas.DataFrame) -> float:
    """
    Centred amplitude ratio of the unsmoothed forecast anomaly to the observed anomaly, over all starts.

    One means the right amount of variability, below one too smooth or too weak, above one too strong. NaN without
    the sums of the anomalies (statistics written before they were stored) or without observed variability.
    """
    if not {"sum_y", "sum_a"}.issubset(statistics.columns):
        return numpy.nan
    sums = statistics.loc[statistics["width_km"] == 0.0, STATISTICS_COLUMNS].sum()
    if sums["count"] <= 0:
        return numpy.nan
    forecast_variance = sums["sum_aa"] - sums["sum_a"] ** 2 / sums["count"]
    observed_variance = sums["sum_yy"] - sums["sum_y"] ** 2 / sums["count"]
    return float(numpy.sqrt(max(forecast_variance, 0.0) / observed_variance)) if observed_variance > 0 else numpy.nan


def _statistics_columns(statistics: pandas.DataFrame) -> list[str]:
    return [column for column in STATISTICS_COLUMNS if column in statistics.columns]


def _fold_fit(statistics: pandas.DataFrame) -> tuple[float, float]:
    sums = statistics.groupby("width_km")[_statistics_columns(statistics)].sum()
    slopes = numpy.maximum(
        numpy.where(
            sums["sum_aa"] > 0,
            sums["sum_ya"] / sums["sum_aa"].where(sums["sum_aa"] > 0, 1.0),
            0.0,
        ),
        0.0,
    )
    errors = sums["sum_yy"] - 2 * slopes * sums["sum_ya"] + slopes**2 * sums["sum_aa"]
    best = int(numpy.argmin(errors.values))
    return float(sums.index[best]), float(slopes[best])


def sum_of_squared_errors(statistics: pandas.DataFrame, width_km: float, slope: float) -> float:
    """Sum over starts of the squared error of ``slope`` times the forecast anomaly smoothed at ``width_km``."""
    sums = statistics.loc[statistics["width_km"] == width_km, _statistics_columns(statistics)].sum()
    return float(sums["sum_yy"] - 2 * slope * sums["sum_ya"] + slope**2 * sums["sum_aa"])


def _first_day_folds(first_days: numpy.ndarray) -> dict[object, int]:
    return {first_day: index % 2 for index, first_day in enumerate(numpy.sort(numpy.unique(first_days)))}


def _score_group(statistics: pandas.DataFrame, folds: dict[object, int]) -> dict[str, float]:
    count = statistics.loc[statistics["width_km"] == 0.0, "count"].sum()
    fold_of_rows = statistics["first_day"].map(folds)
    fold_statistics = [statistics.loc[fold_of_rows == fold] for fold in (0, 1)]
    has_both_folds = all((part.loc[part["width_km"] == 0.0, "count"].sum() > 0) for part in fold_statistics)
    width_km, slope = _fold_fit(statistics)
    if has_both_folds:
        error = sum(
            sum_of_squared_errors(fold_statistics[1 - fold], *_fold_fit(fold_statistics[fold])) for fold in (0, 1)
        )
    else:
        error = sum_of_squared_errors(statistics, width_km, slope)
    return {
        "rmsd": numpy.sqrt(max(error, 0.0) / count) if count > 0 else numpy.nan,
        "width_km": width_km if count > 0 else numpy.nan,
        "slope": slope if count > 0 else numpy.nan,
        "activity": activity(statistics),
        "cross_fitted": bool(has_both_folds),
    }


def score_smoothing_controlled_rmsd(statistics: pandas.DataFrame) -> pandas.DataFrame:
    """
    Cross fitted smoothing-controlled RMSD from per start sufficient statistics.

    ``statistics`` has one row per ``first_day``, ``depth_bin``, ``lead_day`` and ``width_km`` with the columns
    ``count``, ``sum_yy``, ``sum_aa``, ``sum_ya``, ``sum_y`` and ``sum_a``. Start dates are sorted and split into odd
    and even ranks; the
    width and slope fitted on one fold score the other. The slope is kept at zero or above, so a forecast of the wrong
    sign is scored as no anomaly at all. A depth bin and lead day seen on one fold only is fitted
    and scored in sample (``cross_fitted`` is false). ``width_km`` and ``slope`` are fitted on all starts,
    and ``activity`` is the centred amplitude ratio of the unsmoothed anomalies (see activity).
    """
    folds = _first_day_folds(statistics["first_day"].values)
    records = [
        {"depth_bin": depth_bin, "lead_day": lead_day} | _score_group(group, folds)
        for (depth_bin, lead_day), group in statistics.groupby(["depth_bin", "lead_day"], sort=False)
    ]
    return pandas.DataFrame.from_records(
        records,
        columns=[
            "depth_bin",
            "lead_day",
            "rmsd",
            "width_km",
            "slope",
            "activity",
            "cross_fitted",
        ],
    )


_CLIMATOLOGY_LEVELS_PER_READ = 4


class _ClimatologyMonths:
    """
    The climatology of one variable at the observations (all starts) and on the model grid, read one month at a
    time and, within a month, a few levels at a time.

    A month is read once at the union of the cells the point climatology interpolates from and the nearest cells
    of the model grid; both are exact selections of it, so the values are those of loading them separately, while
    only a few levels of the climatology are in memory at once. Reading a month gives the point climatology of all
    the observations that need it (see climatology_at_observations) and its field on the model grid, kept in
    ``grid_months`` until dropped.
    """

    def __init__(
        self,
        climatology_variable: xarray.DataArray,
        point_climatology_variable: xarray.DataArray,
        model_data: xarray.DataArray,
        observations_dataframe: pandas.DataFrame,
    ):
        latitude_key, longitude_key, depth_key = (
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
            Dimension.DEPTH.key(),
        )
        self._time_key = Dimension.TIME.key()
        keys = (depth_key, latitude_key, longitude_key)
        source = _model_data_with_depth_dimension(climatology_variable)
        source = source.isel(
            {self._time_key: numpy.argsort(pandas.DatetimeIndex(source[self._time_key].values).month.values)}
        )
        self._point_coordinates = {key: point_climatology_variable[key].values for key in keys}
        self._model_coordinates = {key: model_data[key].values for key in keys}
        self._grid_coordinates = {
            key: source[key].values[
                pandas.Index(source[key].values).get_indexer(self._model_coordinates[key], method="nearest")
            ]
            for key in keys
        }
        self._union_source = source.sel(
            {key: numpy.union1d(self._point_coordinates[key], self._grid_coordinates[key]) for key in keys}
        )
        # The levels read together: those of one stored depth chunk (a staged copy stores 3 levels per chunk), or
        # 4 consecutive levels when the levels are stored one per chunk, so that no stored chunk is decoded twice.
        source_depth_positions = pandas.Index(source[depth_key].values).get_indexer(
            self._union_source[depth_key].values
        )
        depth_chunk = source.chunksizes.get(depth_key, (1,))[0] if source.chunks else 1
        levels_per_read = depth_chunk if depth_chunk > 1 else _CLIMATOLOGY_LEVELS_PER_READ
        read_groups = source_depth_positions // levels_per_read
        self._level_batches = [numpy.flatnonzero(read_groups == group) for group in numpy.unique(read_groups)]
        self._observations = observations_dataframe
        self._lower_months, self._upper_months, self._upper_weights = _monthly_interpolation(
            observations_dataframe[self._time_key].values
        )
        self._lower_values = numpy.full(len(observations_dataframe), numpy.nan)
        self._upper_values = numpy.full_like(self._lower_values, numpy.nan)
        self._point_months_done: set[int] = set()
        self.grid_months: dict[int, xarray.DataArray] = {}

    def _read_month(self, month: int) -> None:
        depth_key = Dimension.DEPTH.key()
        latitude_key, longitude_key = (
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
        )
        needed_indices = numpy.flatnonzero((self._lower_months == month) | (self._upper_months == month))
        observation_group = self._observations.iloc[needed_indices]
        point_depths = self._point_coordinates[depth_key]
        grid_depths = self._grid_coordinates[depth_key]
        union_depths = self._union_source[depth_key].values
        profiles = numpy.full((len(point_depths), len(needed_indices)), numpy.nan)
        grid_values = None
        month_source = self._union_source.isel({self._time_key: month})
        for batch in self._level_batches:
            batch_depths = union_depths[batch]
            block = month_source.isel({depth_key: batch}).compute()
            point_positions = numpy.flatnonzero(numpy.isin(point_depths, batch_depths))
            if len(point_positions) and len(needed_indices):
                point_block = block.sel(
                    {
                        depth_key: point_depths[point_positions],
                        latitude_key: self._point_coordinates[latitude_key],
                        longitude_key: self._point_coordinates[longitude_key],
                    }
                )
                profiles[point_positions] = _horizontally_interpolated_profiles(point_block, observation_group)
            for position in numpy.flatnonzero(numpy.isin(grid_depths, batch_depths)):
                level = (
                    block.sel(
                        {
                            depth_key: grid_depths[position],
                            latitude_key: self._grid_coordinates[latitude_key],
                            longitude_key: self._grid_coordinates[longitude_key],
                        }
                    )
                    .transpose(latitude_key, longitude_key)
                    .values
                )
                if grid_values is None:
                    grid_values = numpy.empty((len(grid_depths),) + level.shape, dtype=level.dtype)
                grid_values[position] = level
            del block
        if len(needed_indices):
            month_values = _interpolate_vertically_bracket(profiles, point_depths, observation_group[depth_key].values)
            is_lower = self._lower_months[needed_indices] == month
            is_upper = self._upper_months[needed_indices] == month
            self._lower_values[needed_indices[is_lower]] = month_values[is_lower]
            self._upper_values[needed_indices[is_upper]] = month_values[is_upper]
        self._point_months_done.add(month)
        self.grid_months[month] = xarray.DataArray(
            grid_values,
            dims=(depth_key, latitude_key, longitude_key),
            coords=self._model_coordinates,
        )

    def keep_months(self, months: set[int]) -> None:
        """Drop the model grid fields of the other months, and read those of ``months`` not read yet."""
        for cached_month in [month for month in self.grid_months if month not in months]:
            del self.grid_months[cached_month]
        for month in sorted(months):
            if month not in self.grid_months:
                self._read_month(int(month))

    def grid_month(self, month: int) -> xarray.DataArray:
        if month not in self.grid_months:
            self._read_month(month)
        return self.grid_months[month]

    def point_climatology(self, positions: numpy.ndarray) -> numpy.ndarray:
        """The point climatology of the observations at ``positions``, once their months are read."""
        missing = set(self._lower_months[positions].tolist()) | set(self._upper_months[positions].tolist())
        for month in sorted(missing - self._point_months_done):
            self._read_month(int(month))
        lower, upper = self._lower_values[positions], self._upper_values[positions]
        return lower + self._upper_weights[positions] * (upper - lower)


def _months_of_first_day(
    first_day_group: pandas.DataFrame,
    first_day: numpy.datetime64,
    lead_days: numpy.ndarray,
) -> set[int]:
    dates = numpy.concatenate(
        [
            first_day_group[Dimension.TIME.key()].values.astype("datetime64[ns]"),
            numpy.datetime64(first_day, "ns") + lead_days.astype(int).astype("timedelta64[D]"),
        ]
    )
    lower_months, upper_months, _ = _monthly_interpolation(dates)
    return set(numpy.concatenate([lower_months, upper_months]).tolist())


class _VariableInputs(NamedTuple):
    model_data: xarray.DataArray
    climatology_variable: xarray.DataArray


def _variable_inputs(
    challenger: xarray.Dataset,
    climatology: xarray.Dataset,
    variable_key: str,
) -> _VariableInputs:
    return _VariableInputs(
        model_data=_model_data_with_depth_dimension(
            prepare_class4_model_variable(challenger[variable_key], variable_key)
        ),
        climatology_variable=prepare_climatology_variable(climatology[variable_key], variable_key),
    )


def _variable_sufficient_statistics(
    variable_inputs: _VariableInputs,
    ocean_mask: xarray.DataArray,
    observations_dataframe: pandas.DataFrame,
    point_value_extent: tuple[float, float, float, float] | None,
    weights_cache: OceanWeightsCache | None,
) -> pandas.DataFrame:
    model_data, climatology_variable = variable_inputs
    observations_dataframe = observations_dataframe.reset_index(drop=True)
    observation_depths = observations_dataframe[Dimension.DEPTH.key()].values
    model_ocean_mask = ocean_mask_on_model_grid(
        ocean_mask, _levels_bracketing(model_data, observation_depths)
    ).compute()
    point_climatology_variable = _levels_bracketing(
        _model_data_with_depth_dimension(_climatology_near_observations(climatology_variable, observations_dataframe)),
        observation_depths,
    )
    climatology_on_grid = climatology_on_model_grid(climatology_variable, model_data)
    climatology_months = _ClimatologyMonths(
        climatology_variable,
        point_climatology_variable,
        _levels_bracketing(model_data, observation_depths),
        observations_dataframe,
    )
    first_days = model_data[Dimension.FIRST_DAY_DATETIME.key()].values
    first_day_to_index = {pandas.Timestamp(first_day): index for index, first_day in enumerate(first_days)}
    lead_days = model_data[Dimension.LEAD_DAY_INDEX.key()].values
    lead_day_to_index = {lead_day: index for index, lead_day in enumerate(lead_days)}
    records = []
    for first_day, first_day_group in observations_dataframe.groupby("first_day", sort=True):
        needed_months = _months_of_first_day(first_day_group, first_day, lead_days)
        climatology_months.keep_months(needed_months)
        records.append(
            sufficient_statistics_for_first_day(
                model_data,
                climatology_months.point_climatology(first_day_group.index.values),
                first_day_group,
                first_day_to_index[pandas.Timestamp(first_day)],
                lead_day_to_index,
                climatology_on_grid,
                model_ocean_mask,
                point_value_extent,
                {},
                climatology_months.grid_month,
                weights_cache,
            ).assign(first_day=pandas.Timestamp(first_day))
        )
    return pandas.concat(records, ignore_index=True)


def _class4_table_from_scores(
    scores: pandas.DataFrame,
    statistics: pandas.DataFrame,
    value_column: str,
    variable_key: str,
) -> pandas.DataFrame:
    counts = (
        statistics.loc[statistics["width_km"] == 0.0]
        .groupby(["depth_bin", "lead_day"], as_index=False)[["total", "count"]]
        .sum()
    )
    merged = scores.merge(counts, on=["depth_bin", "lead_day"])
    return pandas.DataFrame(
        {
            "variable": variable_key,
            "depth_bin": merged["depth_bin"],
            "lead_day": merged["lead_day"],
            "rmsd": merged[value_column],
            "count": merged["total"].astype(int),
            "missing": (merged["total"] - merged["count"]).astype(int),
        }
    )


def _variable_observations_in_shared_population(
    reference_dataset: xarray.Dataset,
    variable_key: str,
    lead_days_count: int,
    population_layers,
) -> pandas.DataFrame:
    observations_dataframe = create_class4_observations_dataframe(
        reference_dataset, variable_key, variable_key, lead_days_count
    )
    if observations_dataframe.empty:
        return observations_dataframe
    return class4_observations_in_shared_population(
        observations_dataframe.dropna(subset=["observation_value"]),
        population_layers,
    )


def _shared_population_observations(
    reference_datasets: Iterable[xarray.Dataset],
    variable_keys: list[str],
    lead_days_count: int,
    population_layers,
) -> dict[str, pandas.DataFrame]:
    """The observations of each variable in the shared Class IV population, the reference datasets read once."""
    parts = {variable_key: [] for variable_key in variable_keys}
    for reference_dataset in reference_datasets:
        # The cache is keyed on the id of the dataset, which Python reuses once an earlier dataset is freed.
        reset_class4_observations_cache()
        for variable_key in variable_keys:
            parts[variable_key].append(
                _variable_observations_in_shared_population(
                    reference_dataset, variable_key, lead_days_count, population_layers
                )
            )
    reset_class4_observations_cache()
    return {
        variable_key: pandas.concat(non_empty_parts, ignore_index=True)
        for variable_key, variable_parts in parts.items()
        if (non_empty_parts := [part for part in variable_parts if not part.empty])
    }


def smoothing_controlled_rmsd_class4_validation(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset | Iterable[xarray.Dataset],
    ocean_mask: xarray.DataArray,
    variables: list[Variable],
    climatology_dataset: xarray.Dataset,
    point_value_extent: tuple[float, float, float, float] | None = None,
) -> pandas.DataFrame:
    """
    Smoothing-controlled RMSD table, shaped like the Class IV RMSD table.

    ``reference_dataset`` is the observations, or the observations of each start date in turn, as the Class IV
    RMSD gets them, so that both score the same observations. The sufficient statistics are computed for a few
    reference datasets at a time, so that the memory does not grow with the number of start dates.

    ``point_value_extent`` (minimum and maximum latitude and longitude): when the challenger extends beyond the
    evaluated region so that it can be smoothed there, observations outside the extent of the challenger cut to the
    region have no point value, so the observations scored are those of the Class IV RMSD.

    The fitted width and slope and the activity of each cell are in ``table.attrs["row_diagnostics"]``, three tables
    of the same shape,
    and the per initialization day sufficient statistics of each variable in ``table.attrs["sufficient_statistics"]``.
    """
    challenger = rename_dataset_with_standard_names(challenger_dataset)
    climatology = rename_dataset_with_standard_names(climatology_dataset)
    lead_days_count = challenger.sizes[Dimension.LEAD_DAY_INDEX.key()]
    population_layers = class4_population_layers(ocean_mask)
    variable_keys = [variable.key() for variable in variables]
    variable_inputs = functools.cache(functools.partial(_variable_inputs, challenger, climatology))
    # One cache for all the variables: its keys are land patterns of the same challenger grid.
    weights_cache = OceanWeightsCache()
    statistics_by_batch = [
        {
            variable_key: _variable_sufficient_statistics(
                variable_inputs(variable_key),
                ocean_mask,
                observations_dataframe,
                point_value_extent,
                None if variable_key == Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key() else weights_cache,
            )
            for variable_key, observations_dataframe in _shared_population_observations(
                reference_datasets, variable_keys, lead_days_count, population_layers
            ).items()
        }
        for reference_datasets in itertools.batched(
            [reference_dataset] if isinstance(reference_dataset, xarray.Dataset) else reference_dataset,
            _STARTS_PER_STATISTICS_BATCH,
        )
    ]
    return class4_validation_table_from_statistics(
        merged_sufficient_statistics(statistics_by_batch, variable_keys), lead_days_count
    )


def canonical_sufficient_statistics(statistics: pandas.DataFrame) -> pandas.DataFrame:
    """The per start sufficient statistics in the order the scores sum them: start, lead day, depth bin, width."""
    if statistics.duplicated(subset=STATISTICS_KEY_COLUMNS).any():
        raise ValueError("The sufficient statistics hold a start, lead day, depth bin and width twice")
    return statistics.sort_values(STATISTICS_KEY_COLUMNS, kind="stable").reset_index(drop=True)


def class4_validation_table_from_statistics(
    statistics_by_variable: dict[str, pandas.DataFrame], lead_days_count: int
) -> pandas.DataFrame:
    """
    Smoothing-controlled RMSD table, shaped like the Class IV RMSD table, from the per start sufficient statistics of
    each variable (as written by write_sufficient_statistics): the scores of one evaluation and of a merge of shards.
    The folds are the ranks of the pooled sorted starts.
    """
    tables: dict[str, list[pandas.DataFrame]] = {
        "rmsd": [],
        "width_km": [],
        "slope": [],
        "activity": [],
    }
    all_statistics = {}
    for variable_key, statistics in statistics_by_variable.items():
        statistics = canonical_sufficient_statistics(statistics)
        all_statistics[variable_key] = statistics
        scores = score_smoothing_controlled_rmsd(statistics)
        for value_column, table in tables.items():
            table.append(_class4_table_from_scores(scores, statistics, value_column, variable_key))
    if not tables["rmsd"]:
        return pandas.DataFrame()
    formatted = {
        value_column: format_class4_results(pandas.concat(table, ignore_index=True), lead_days_count)
        for value_column, table in tables.items()
    }
    result = formatted["rmsd"]
    result.attrs[ROW_DIAGNOSTICS_ATTRIBUTE] = {
        SMOOTHING_WIDTH_ROW_FIELD: formatted["width_km"].drop(columns=result.columns[-2:]),
        SMOOTHING_SLOPE_ROW_FIELD: formatted["slope"].drop(columns=result.columns[-2:]),
        ACTIVITY_ROW_FIELD: formatted["activity"].drop(columns=result.columns[-2:]),
    }
    result.attrs[SUFFICIENT_STATISTICS_ATTRIBUTE] = all_statistics
    return result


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
    with numpy.load(path, allow_pickle=False) as arrays:
        return {
            variable_key: pandas.DataFrame(
                {name.split("/", 1)[1]: arrays[name] for name in arrays.files if name.startswith(f"{variable_key}/")}
            )
            for variable_key in arrays["variables"].tolist()
        }


def merged_sufficient_statistics(
    statistics_by_shard: list[dict[str, pandas.DataFrame]], variable_keys: list[str]
) -> dict[str, pandas.DataFrame]:
    """
    The sufficient statistics of all the shards, whatever their order: the statistics of each variable are pooled
    and put in their canonical order, the order of one evaluation of all the starts.
    """
    return {
        variable_key: canonical_sufficient_statistics(
            pandas.concat(
                [shard[variable_key] for shard in statistics_by_shard if variable_key in shard],
                ignore_index=True,
            )
        )
        for variable_key in [
            *variable_keys,
            *dict.fromkeys(key for shard in statistics_by_shard for key in shard if key not in variable_keys),
        ]
        if any(variable_key in shard for shard in statistics_by_shard)
    }
