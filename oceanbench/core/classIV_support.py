# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple, TypeVar

import dask
import numpy
import pandas
import xarray

from oceanbench.core.arrays import beside, is_on_gpu, on_cpu, on_gpu
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import (
    DEPTH_BINS_DEFAULT,
    DEPTH_BIN_DISPLAY_ORDER,
    Dimension,
    VARIABLE_DISPLAY_ORDER,
    VARIABLE_METADATA,
    SPATIAL_COORDINATE_ALIGNMENT_ATOL,
    Variable,
    is_global_longitude_grid,
)
from oceanbench.core.lead_day_utils import lead_day_labels
from oceanbench.core.references.observations import load_mean_dynamic_topography
from oceanbench.core.resolution import (
    QUARTER_DEGREE_SPACING,
    TWELFTH_DEGREE_SPACING,
    get_dataset_resolution,
)
from oceanbench.core.runtime_configuration import current_runtime_configuration

REANALYSIS_MEAN_SEA_SURFACE_HEIGHT_SHIFT = -0.1148
VELOCITY_TARGET_DEPTH_METERS = 15.0
OBSERVATION_COUNT_COLUMN = "Observations"
MISSING_COUNT_COLUMN = "Missing"
_CLASS4_CHALLENGER_TIME_SLICES_READ_AHEAD = 2
_FEWEST_MODEL_DEPTH_LEVELS_FOR_DEPTH_INTERPOLATION = 2
_CLASS4_OBSERVATIONS_CACHE: dict[tuple[int, int], tuple[pandas.DataFrame, numpy.ndarray, str]] = {}


class Class4PopulationLayers(NamedTuple):
    depths: numpy.ndarray
    latitude_origin: numpy.float64
    longitude_origin: numpy.float64
    coarse_cells_are_wet: numpy.ndarray


def _assign_depth_bins(
    depth_values: numpy.ndarray,
    depth_bins: dict[str, tuple[float, float]],
) -> numpy.ndarray:
    bin_assignments = numpy.full(len(depth_values), "", dtype=object)
    for bin_name, (depth_minimum, depth_maximum) in depth_bins.items():
        mask = (depth_values >= depth_minimum) & (depth_values < depth_maximum)
        bin_assignments[mask] = bin_name
    return bin_assignments


def _assign_temperature_depth_bins(depth_values: numpy.ndarray) -> numpy.ndarray:
    bin_assignments = _assign_depth_bins(depth_values, DEPTH_BINS_DEFAULT)
    surface_mask = (depth_values >= -1) & (depth_values < 1)
    bin_assignments[surface_mask] = "surface"
    return bin_assignments


def _interpolate_observations_to_target_depth(
    observations_dataframe: pandas.DataFrame,
    target_depth: float,
) -> pandas.DataFrame:
    if observations_dataframe.empty:
        return observations_dataframe
    filtered_observations_dataframe = observations_dataframe.dropna(subset=["observation_value", Dimension.DEPTH.key()])
    if filtered_observations_dataframe.empty:
        return filtered_observations_dataframe
    time_key = Dimension.TIME.key()
    latitude_key = Dimension.LATITUDE.key()
    longitude_key = Dimension.LONGITUDE.key()
    depth_key = Dimension.DEPTH.key()
    group_keys = [time_key, latitude_key, longitude_key, "first_day", "lead_day"]
    target_columns = [
        "observation_value",
        time_key,
        latitude_key,
        longitude_key,
        "first_day",
        depth_key,
        "lead_day",
    ]

    group_numbers = filtered_observations_dataframe.groupby(group_keys, sort=False).ngroup().to_numpy()
    in_group = group_numbers >= 0
    rows = filtered_observations_dataframe.loc[in_group]
    group_numbers = group_numbers[in_group].astype(numpy.int64)
    if rows.empty:
        return pandas.DataFrame(columns=target_columns)
    groups_count = int(group_numbers.max()) + 1
    depths = rows[depth_key].to_numpy(dtype=float)
    values = rows["observation_value"].to_numpy(dtype=float)
    below_depth = numpy.full(groups_count, -numpy.inf)
    numpy.maximum.at(below_depth, group_numbers[depths <= target_depth], depths[depths <= target_depth])
    above_depth = numpy.full(groups_count, numpy.inf)
    numpy.minimum.at(above_depth, group_numbers[depths >= target_depth], depths[depths >= target_depth])
    bracketed = numpy.isfinite(below_depth) & numpy.isfinite(above_depth)
    below_value = _group_mean_at_depth(group_numbers, depths, values, below_depth, groups_count)
    above_value = _group_mean_at_depth(group_numbers, depths, values, above_depth, groups_count)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        interpolated_value = numpy.where(
            numpy.isclose(below_depth, above_depth),
            below_value,
            below_value + ((target_depth - below_depth) / (above_depth - below_depth)) * (above_value - below_value),
        )
    first_rows = numpy.unique(group_numbers, return_index=True)[1]
    kept_groups = numpy.flatnonzero(bracketed)
    if kept_groups.size == 0:
        return pandas.DataFrame(columns=target_columns)
    result = (
        rows.iloc[first_rows[kept_groups]][group_keys]
        .reset_index(drop=True)
        .assign(observation_value=interpolated_value[kept_groups], **{depth_key: target_depth})
    )
    return result[target_columns]


def _group_mean_at_depth(
    group_numbers: numpy.ndarray,
    depths: numpy.ndarray,
    values: numpy.ndarray,
    group_depths: numpy.ndarray,
    groups_count: int,
) -> numpy.ndarray:
    at_depth = depths == group_depths[group_numbers]
    sums = numpy.zeros(groups_count)
    numpy.add.at(sums, group_numbers[at_depth], values[at_depth])
    counts = numpy.bincount(group_numbers[at_depth], minlength=groups_count)
    with numpy.errstate(divide="ignore", invalid="ignore"):
        return sums / counts


Item = TypeVar("Item")
ReadItem = TypeVar("ReadItem")


def read_ahead(read: Callable[[Item], ReadItem], items: Iterable[Item], ahead_count: int) -> Iterator[ReadItem]:
    if ahead_count == 0:
        yield from map(read, items)
        return
    reader = ThreadPoolExecutor(max_workers=ahead_count)
    try:
        pending: deque[Future[ReadItem]] = deque()
        for item in items:
            pending.append(reader.submit(read, item))
            if len(pending) > ahead_count:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        reader.shutdown(wait=True, cancel_futures=True)


def reset_class4_observations_cache() -> None:
    # Keyed on id(), which Python reuses once a dataset is freed.
    _CLASS4_OBSERVATIONS_CACHE.clear()


def _prepared_class4_observations(
    observations_dataset: xarray.Dataset,
    lead_days_count: int,
) -> tuple[pandas.DataFrame, numpy.ndarray, str]:
    cache_key = (id(observations_dataset), lead_days_count)
    cached_context = _CLASS4_OBSERVATIONS_CACHE.get(cache_key)
    if cached_context is not None:
        return cached_context
    time_key = Dimension.TIME.key()
    latitude_key = Dimension.LATITUDE.key()
    longitude_key = Dimension.LONGITUDE.key()
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    depth_key = Dimension.DEPTH.key()
    observation_dimension_key = observations_dataset[time_key].dims[0]

    base_subset = observations_dataset[[time_key, latitude_key, longitude_key, first_day_key, depth_key]].rename(
        {first_day_key: "first_day"}
    )
    lead_day = ((base_subset[time_key] - base_subset["first_day"]) / numpy.timedelta64(1, "D")).astype("int64")
    base_subset = base_subset.assign(lead_day=lead_day)
    valid_observation_mask = ((base_subset["lead_day"] >= 0) & (base_subset["lead_day"] < lead_days_count)).compute()
    selected_observation_indices = numpy.flatnonzero(valid_observation_mask.values)
    base_subset = base_subset.isel({observation_dimension_key: selected_observation_indices})
    base_dataframe = base_subset.compute().to_dataframe().reset_index()
    base_dataframe = base_dataframe.drop(columns=[observation_dimension_key], errors="ignore")
    base_dataframe = base_dataframe[[time_key, latitude_key, longitude_key, "first_day", depth_key, "lead_day"]]
    context = (base_dataframe, selected_observation_indices, observation_dimension_key)
    _CLASS4_OBSERVATIONS_CACHE[cache_key] = context
    return context


def _create_observations_dataframe(
    base_observations_dataframe: pandas.DataFrame,
    selected_observation_indices: numpy.ndarray,
    observation_dimension_key: str,
    observations_dataset: xarray.Dataset,
    observation_variable_key: str,
    standard_variable_key: str,
) -> pandas.DataFrame:
    time_key = Dimension.TIME.key()
    latitude_key = Dimension.LATITUDE.key()
    longitude_key = Dimension.LONGITUDE.key()
    depth_key = Dimension.DEPTH.key()
    observation_values = (
        observations_dataset[observation_variable_key]
        .isel({observation_dimension_key: selected_observation_indices})
        .compute()
        .values
    )
    valid_observation_mask = ~numpy.isnan(observation_values)
    observations_dataframe = base_observations_dataframe.loc[valid_observation_mask].copy()
    observations_dataframe["observation_value"] = observation_values[valid_observation_mask]
    observations_dataframe = observations_dataframe[
        ["observation_value", time_key, latitude_key, longitude_key, "first_day", depth_key, "lead_day"]
    ]

    if standard_variable_key in (
        Variable.EASTWARD_SEA_WATER_VELOCITY.key(),
        Variable.NORTHWARD_SEA_WATER_VELOCITY.key(),
    ):
        observations_dataframe = _interpolate_observations_to_target_depth(
            observations_dataframe,
            VELOCITY_TARGET_DEPTH_METERS,
        )
        if observations_dataframe.empty:
            return observations_dataframe
        observations_dataframe["depth_bin"] = "15m"
        return observations_dataframe

    if standard_variable_key == Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key():
        observations_dataframe["depth_bin"] = "surface"
        return observations_dataframe
    if standard_variable_key == Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key():
        observations_dataframe["depth_bin"] = _assign_temperature_depth_bins(observations_dataframe[depth_key].values)
    else:
        observations_dataframe["depth_bin"] = _assign_depth_bins(
            observations_dataframe[depth_key].values,
            DEPTH_BINS_DEFAULT,
        )
    return observations_dataframe.loc[observations_dataframe["depth_bin"] != ""]


def create_class4_observations_dataframe(
    observations_dataset: xarray.Dataset,
    observation_variable_key: str,
    standard_variable_key: str,
    lead_days_count: int,
) -> pandas.DataFrame:
    base_observations_dataframe, selected_observation_indices, observation_dimension_key = (
        _prepared_class4_observations(
            observations_dataset,
            lead_days_count,
        )
    )
    return _create_observations_dataframe(
        base_observations_dataframe,
        selected_observation_indices,
        observation_dimension_key,
        observations_dataset,
        observation_variable_key,
        standard_variable_key,
    )


def _convert_forecast_ssh_to_sla(
    model_variable: xarray.DataArray,
    variable_key: str,
) -> xarray.DataArray:
    if variable_key != Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key():
        return model_variable
    model_dataset = rename_dataset_with_standard_names(model_variable.to_dataset(name=variable_key))
    model_variable = model_dataset[variable_key]
    resolution = get_dataset_resolution(model_variable.to_dataset(name="__resolution__"))
    mean_dynamic_topography = _mean_dynamic_topography_on_challenger_grid(
        load_mean_dynamic_topography(resolution),
        model_variable,
    )
    return model_variable - beside(mean_dynamic_topography, model_variable) - REANALYSIS_MEAN_SEA_SURFACE_HEIGHT_SHIFT


def _mean_dynamic_topography_on_challenger_grid(
    mean_dynamic_topography: xarray.DataArray,
    model_variable: xarray.DataArray,
) -> xarray.DataArray:
    for coordinate_name in (Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()):
        challenger_values = model_variable[coordinate_name].values
        mean_dynamic_topography_values = mean_dynamic_topography[coordinate_name].values
        nearest_indexes = pandas.Index(mean_dynamic_topography_values).get_indexer(
            challenger_values, method="nearest", tolerance=SPATIAL_COORDINATE_ALIGNMENT_ATOL
        )
        is_inside = (challenger_values > mean_dynamic_topography_values.min() - SPATIAL_COORDINATE_ALIGNMENT_ATOL) & (
            challenger_values < mean_dynamic_topography_values.max() + SPATIAL_COORDINATE_ALIGNMENT_ATOL
        )
        if (nearest_indexes[is_inside] < 0).any():
            raise ValueError(
                f"Challenger {coordinate_name} coordinates do not match the mean dynamic topography grid "
                f"within tolerance {SPATIAL_COORDINATE_ALIGNMENT_ATOL}"
            )
        challenger_coordinate = {coordinate_name: model_variable[coordinate_name]}
        mean_dynamic_topography = mean_dynamic_topography.reindex(
            challenger_coordinate, method="nearest", tolerance=SPATIAL_COORDINATE_ALIGNMENT_ATOL
        ).assign_coords(challenger_coordinate)
    return mean_dynamic_topography


def prepare_class4_model_variable(
    model_variable: xarray.DataArray,
    variable_key: str,
) -> xarray.DataArray:
    return _convert_forecast_ssh_to_sla(model_variable, variable_key)


def _bracketing_level_indices(
    sorted_depths: numpy.ndarray,
    target_depths: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    insertion_indices = numpy.searchsorted(sorted_depths, target_depths)
    upper_indices = numpy.clip(insertion_indices, 0, len(sorted_depths) - 1)
    lower_indices = numpy.clip(insertion_indices - 1, 0, len(sorted_depths) - 1)

    exact_mask = sorted_depths[upper_indices] == target_depths
    return numpy.where(exact_mask, upper_indices, lower_indices), upper_indices


def _interpolate_vertically_bracket(
    profiles: numpy.ndarray,
    model_depths: numpy.ndarray,
    target_depths: numpy.ndarray,
) -> numpy.ndarray:
    if len(model_depths) == 1:
        return profiles[0, :]
    observation_count = profiles.shape[1]
    result = numpy.full(observation_count, numpy.nan)
    sort_order = numpy.argsort(model_depths)
    sorted_depths = model_depths[sort_order]
    sorted_profiles = profiles[sort_order, :]

    lower_indices, upper_indices = _bracketing_level_indices(sorted_depths, target_depths)

    observation_indices = numpy.arange(observation_count)
    lower_values = sorted_profiles[lower_indices, observation_indices]
    upper_values = sorted_profiles[upper_indices, observation_indices]
    lower_depths = sorted_depths[lower_indices]
    upper_depths = sorted_depths[upper_indices]

    same_depth = numpy.isclose(lower_depths, upper_depths)
    interpolated = numpy.empty(observation_count, dtype=float)
    interpolated[same_depth] = lower_values[same_depth]
    different = ~same_depth
    if numpy.any(different):
        weights = (target_depths[different] - lower_depths[different]) / (
            upper_depths[different] - lower_depths[different]
        )
        interpolated[different] = lower_values[different] + weights * (
            upper_values[different] - lower_values[different]
        )

    bracket_is_valid = ~numpy.isnan(lower_values) & ~numpy.isnan(upper_values)
    result[bracket_is_valid] = interpolated[bracket_is_valid]
    return result


def _model_data_with_depth_dimension(model_data: xarray.DataArray) -> xarray.DataArray:
    depth_key = Dimension.DEPTH.key()
    if depth_key in model_data.dims:
        return model_data
    return model_data.expand_dims({depth_key: [0.0]})


def _linearly_interpolated_profiles(
    data: xarray.DataArray,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
) -> numpy.ndarray:
    is_sorted = all(
        data.indexes[coordinate_name].is_monotonic_increasing
        for coordinate_name in (Dimension.LATITUDE.key(), Dimension.LONGITUDE.key())
    )
    interpolated_profiles = data.interp(
        {
            Dimension.LATITUDE.key(): xarray.DataArray(latitudes, dims="observation"),
            Dimension.LONGITUDE.key(): xarray.DataArray(longitudes, dims="observation"),
        },
        method="linear",
        assume_sorted=is_sorted,
    )
    return interpolated_profiles.compute().values


def _horizontally_interpolated_profiles(
    time_slice: xarray.DataArray,
    observation_group: pandas.DataFrame,
) -> numpy.ndarray:
    latitude_key = Dimension.LATITUDE.key()
    longitude_key = Dimension.LONGITUDE.key()
    observation_latitudes = observation_group[latitude_key].values
    observation_longitudes = observation_group[longitude_key].values
    grid_longitudes = time_slice[longitude_key].values
    first_longitude, last_longitude = grid_longitudes[0], grid_longitudes[-1]
    is_on_grid = (observation_longitudes >= first_longitude) & (observation_longitudes <= last_longitude)
    if not is_global_longitude_grid(grid_longitudes) or is_on_grid.all():
        return _linearly_interpolated_profiles(time_slice, observation_latitudes, observation_longitudes)

    wrapped_longitudes = numpy.where(
        is_on_grid,
        observation_longitudes,
        first_longitude + (observation_longitudes - first_longitude) % 360,
    )
    is_in_seam = wrapped_longitudes > last_longitude
    seam_columns = time_slice.isel({longitude_key: [-1, 0]}).assign_coords(
        {longitude_key: [last_longitude, first_longitude + 360]}
    )
    profile_shape = [
        time_slice.sizes[dimension] for dimension in time_slice.dims if dimension not in (latitude_key, longitude_key)
    ]
    interpolated_profiles = numpy.full(profile_shape + [len(observation_group)], numpy.nan)
    for data, is_selected in ((time_slice, ~is_in_seam), (seam_columns, is_in_seam)):
        if is_selected.any():
            interpolated_profiles[..., is_selected] = _linearly_interpolated_profiles(
                data,
                observation_latitudes[is_selected],
                wrapped_longitudes[is_selected],
            )
    return interpolated_profiles


def _interpolated_model_values_for_observation_group(
    time_slice: xarray.DataArray,
    observation_group: pandas.DataFrame,
    model_depths: numpy.ndarray,
) -> numpy.ndarray:
    observation_depths = observation_group[Dimension.DEPTH.key()].values
    horizontally_interpolated = _horizontally_interpolated_profiles(time_slice, observation_group)
    return _interpolate_vertically_bracket(
        horizontally_interpolated,
        model_depths,
        observation_depths,
    )


def _assign_model_values_for_first_day(
    model_values: numpy.ndarray,
    model_data: xarray.DataArray,
    first_day_group: pandas.DataFrame,
    first_day_index: int,
    lead_day_to_index: dict[object, int],
    model_depths: numpy.ndarray,
) -> None:
    first_day_block = (
        model_data.isel({Dimension.FIRST_DAY_DATETIME.key(): first_day_index}).compute()
        if current_runtime_configuration().class4_fast_interpolation
        else None
    )
    lead_day_groups = list(first_day_group.groupby("lead_day", sort=False))

    def time_slice_of(lead_day) -> xarray.DataArray:
        if first_day_block is not None:
            return first_day_block.isel({Dimension.LEAD_DAY_INDEX.key(): lead_day_to_index[lead_day]})
        return model_data.isel(
            {
                Dimension.FIRST_DAY_DATETIME.key(): first_day_index,
                Dimension.LEAD_DAY_INDEX.key(): lead_day_to_index[lead_day],
            }
        ).compute()

    time_slices_read_ahead = (
        0 if first_day_block is not None or len(lead_day_groups) <= 1 else _CLASS4_CHALLENGER_TIME_SLICES_READ_AHEAD
    )
    time_slices = read_ahead(time_slice_of, [lead_day for lead_day, _ in lead_day_groups], time_slices_read_ahead)
    for time_slice, (_, observation_group) in zip(time_slices, lead_day_groups):
        model_values[observation_group.index.values] = _interpolated_model_values_for_observation_group(
            time_slice,
            observation_group,
            model_depths,
        )
        del time_slice


def _cells_and_weights(grid: numpy.ndarray, positions: numpy.ndarray, last_cells: int | numpy.ndarray) -> tuple:
    cells = numpy.clip(numpy.searchsorted(grid, positions, side="right") - 1, 0, last_cells)
    weights = (positions - grid[cells]) / (grid[cells + 1] - grid[cells])
    return on_gpu(cells), on_gpu(numpy.where((weights >= 0) & (weights <= 1), weights, numpy.nan))


def _lazy_profiles_on_gpu(data: xarray.DataArray, observation_group: pandas.DataFrame) -> xarray.DataArray:
    """Each field is interpolated when it is read, because all the depths of a few lead days can fill the GPU."""
    latitude_key, longitude_key = Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()
    grid_latitudes, latitudes = data[latitude_key].values, observation_group[latitude_key].values
    grid_longitudes, longitudes = data[longitude_key].values, observation_group[longitude_key].values
    last_cells = grid_longitudes.size - 2
    if is_global_longitude_grid(grid_longitudes):
        first_longitude, last_longitude = grid_longitudes[0], grid_longitudes[-1]
        is_on_grid = (longitudes >= first_longitude) & (longitudes <= last_longitude)
        longitudes = numpy.where(is_on_grid, longitudes, first_longitude + (longitudes - first_longitude) % 360)
        last_cells = numpy.where(longitudes > last_longitude, last_cells + 1, last_cells)
        grid_longitudes = numpy.append(grid_longitudes, first_longitude + 360)
    rows, row_weights = _cells_and_weights(grid_latitudes, latitudes, grid_latitudes.size - 2)
    columns, column_weights = _cells_and_weights(grid_longitudes, longitudes, last_cells)
    next_columns = (columns + 1) % data.sizes[longitude_key]

    def interpolated(fields):
        def along_row(row):
            return fields[..., row, columns] * (1 - column_weights) + fields[..., row, next_columns] * column_weights

        return on_cpu(along_row(rows) * (1 - row_weights) + along_row(rows + 1) * row_weights)

    return xarray.apply_ufunc(
        interpolated,
        data,
        input_core_dims=[[latitude_key, longitude_key]],
        output_core_dims=[["observation"]],
        dask="parallelized",
        output_dtypes=["f8"],
        dask_gufunc_kwargs={"output_sizes": {"observation": len(observation_group)}, "allow_rechunk": True},
    )


def _assign_model_values_for_first_day_on_gpu(
    model_values: numpy.ndarray,
    model_data: xarray.DataArray,
    first_day_group: pandas.DataFrame,
    first_day_index: int,
    lead_day_to_index: dict[object, int],
    model_depths: numpy.ndarray,
) -> None:
    lead_day_groups = list(first_day_group.groupby("lead_day", sort=False))
    unsorted_coordinates = [
        key
        for key in (Dimension.LATITUDE.key(), Dimension.LONGITUDE.key())
        if not model_data.indexes[key].is_monotonic_increasing
    ]
    first_day_data = model_data.isel({Dimension.FIRST_DAY_DATETIME.key(): first_day_index}).sortby(unsorted_coordinates)
    lazy_profiles = [
        _lazy_profiles_on_gpu(
            first_day_data.isel({Dimension.LEAD_DAY_INDEX.key(): lead_day_to_index[lead_day]}), observation_group
        )
        for lead_day, observation_group in lead_day_groups
    ]
    for profiles, (_, observation_group) in zip(dask.compute(*lazy_profiles), lead_day_groups):
        model_values[observation_group.index.values] = _interpolate_vertically_bracket(
            profiles.values, model_depths, observation_group[Dimension.DEPTH.key()].values
        )


def _model_data_down_to_observed_depths(
    model_data: xarray.DataArray,
    observation_depths: numpy.ndarray,
) -> xarray.DataArray:
    model_depths = model_data[Dimension.DEPTH.key()].values
    if len(model_depths) <= 2 or len(observation_depths) == 0:
        return model_data
    deepest_observation = numpy.max(observation_depths)
    sort_order = numpy.argsort(model_depths)
    sorted_depths = model_depths[sort_order]
    if not deepest_observation <= sorted_depths[-1]:
        return model_data
    deepest_needed_index = max(
        int(numpy.searchsorted(sorted_depths, deepest_observation)),
        _FEWEST_MODEL_DEPTH_LEVELS_FOR_DEPTH_INTERPOLATION - 1,
    )
    if deepest_needed_index >= len(sorted_depths) - 1:
        return model_data
    kept_levels = numpy.sort(sort_order[: deepest_needed_index + 1])
    return model_data.isel({Dimension.DEPTH.key(): kept_levels})


def _interpolate_model_to_observations(
    model_data: xarray.DataArray,
    observations_dataframe: pandas.DataFrame,
) -> numpy.ndarray:
    observations_dataframe = observations_dataframe.reset_index(drop=True)
    model_data = _model_data_down_to_observed_depths(
        _model_data_with_depth_dimension(model_data), observations_dataframe[Dimension.DEPTH.key()].values
    )
    model_depths = model_data[Dimension.DEPTH.key()].values
    first_days = model_data[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days = model_data[Dimension.LEAD_DAY_INDEX.key()].values
    first_day_to_index = {pandas.Timestamp(first_day): index for index, first_day in enumerate(first_days)}
    lead_day_to_index = {lead_day: index for index, lead_day in enumerate(lead_days)}
    model_values = numpy.full(len(observations_dataframe), numpy.nan)
    assign_model_values_for_first_day = (
        _assign_model_values_for_first_day_on_gpu if is_on_gpu(model_data) else _assign_model_values_for_first_day
    )
    for first_day, first_day_group in observations_dataframe.groupby("first_day", sort=False):
        assign_model_values_for_first_day(
            model_values,
            model_data,
            first_day_group,
            first_day_to_index[pandas.Timestamp(first_day)],
            lead_day_to_index,
            model_depths,
        )
    return model_values


def interpolate_class4_model_to_observations(
    model_data: xarray.DataArray,
    observations_dataframe: pandas.DataFrame,
) -> numpy.ndarray:
    return _interpolate_model_to_observations(model_data, observations_dataframe)


def _coarse_cells_are_wet(is_wet: numpy.ndarray) -> numpy.ndarray:
    _, latitude_count, longitude_count = is_wet.shape
    coarse_grid_factor = round(QUARTER_DEGREE_SPACING / TWELFTH_DEGREE_SPACING)
    coarse_rows = numpy.arange(0, latitude_count, coarse_grid_factor)
    coarse_columns = numpy.arange(0, longitude_count, coarse_grid_factor)
    return numpy.logical_and.reduce(
        [
            is_wet[:, numpy.clip(coarse_rows + row_offset, 0, latitude_count - 1)][
                :, :, numpy.mod(coarse_columns + column_offset, longitude_count)
            ]
            for row_offset in (-1, 0, 1)
            for column_offset in (-1, 0, 1)
        ]
    )


def class4_population_layers(ocean_mask: xarray.DataArray) -> Class4PopulationLayers:
    sorted_mask = ocean_mask.sortby(Dimension.DEPTH.key())
    return Class4PopulationLayers(
        depths=sorted_mask[Dimension.DEPTH.key()].values,
        latitude_origin=numpy.float64(sorted_mask[Dimension.LATITUDE.key()].values[0]),
        longitude_origin=numpy.float64(sorted_mask[Dimension.LONGITUDE.key()].values[0]),
        coarse_cells_are_wet=_coarse_cells_are_wet(sorted_mask.values.astype(bool)),
    )


def _surrounding_cells(
    row_below: numpy.ndarray,
    column_left: numpy.ndarray,
    row_count: int,
    column_count: int,
) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
    first_row = numpy.clip(row_below, 0, row_count - 1)
    rows = [first_row, numpy.clip(first_row + 1, 0, row_count - 1)]
    columns = [numpy.mod(column_left, column_count), numpy.mod(column_left + 1, column_count)]
    return [(row, column) for row in rows for column in columns]


def class4_observations_in_shared_population(
    observations_dataframe: pandas.DataFrame,
    layers: Class4PopulationLayers,
) -> pandas.DataFrame:
    """
    Keep the observations of the shared Class IV population, selected with the ocean mask alone.

    An observation is kept when the four quarter degree cells around it are ocean at the first mask
    depth at or below it. A quarter degree cell is ocean when all nine twelfth of a degree cells
    inside it are. The population is the same for every challenger, whatever its grid.
    """
    indexed_observations = observations_dataframe.reset_index(drop=True)
    latitudes = indexed_observations[Dimension.LATITUDE.key()].values
    longitudes = indexed_observations[Dimension.LONGITUDE.key()].values

    _, coarse_row_count, coarse_column_count = layers.coarse_cells_are_wet.shape
    coarse_cells = _surrounding_cells(
        numpy.floor((latitudes - layers.latitude_origin) / QUARTER_DEGREE_SPACING).astype(numpy.int64),
        numpy.floor((longitudes - layers.longitude_origin) / QUARTER_DEGREE_SPACING).astype(numpy.int64),
        coarse_row_count,
        coarse_column_count,
    )
    _, deeper_level = _bracketing_level_indices(
        layers.depths,
        indexed_observations[Dimension.DEPTH.key()].values,
    )
    has_wet_coarse_cells = numpy.logical_and.reduce(
        [layers.coarse_cells_are_wet[deeper_level, row, column] for row, column in coarse_cells]
    )
    return indexed_observations.loc[has_wet_coarse_cells]


def _compute_rmsd_table(
    dataframe: pandas.DataFrame,
    variable_key: str,
) -> pandas.DataFrame:
    eligible_dataframe = dataframe.dropna(subset=["observation_value"])
    grouped = (
        eligible_dataframe.assign(
            squared_difference=(eligible_dataframe["model_value"] - eligible_dataframe["observation_value"]) ** 2,
            missing=eligible_dataframe["model_value"].isna(),
        )
        .groupby(["depth_bin", "lead_day"], as_index=False)
        .agg(
            rmsd=("squared_difference", lambda values: numpy.sqrt(values.mean())),
            count=("squared_difference", "size"),
            missing=("missing", "sum"),
        )
    )
    grouped["count"] = grouped["count"].astype(int)
    grouped["missing"] = grouped["missing"].astype(int)
    grouped["variable"] = variable_key
    return grouped[["variable", "depth_bin", "lead_day", "rmsd", "count", "missing"]]


def compute_class4_rmsd_table(
    dataframe: pandas.DataFrame,
    variable_key: str,
) -> pandas.DataFrame:
    return _compute_rmsd_table(dataframe, variable_key)


def _observation_variable_depth_label(standard_name: str, depth_bin: str) -> str:
    display_name, unit = VARIABLE_METADATA[standard_name]
    if standard_name == Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key():
        # TODO: replace the reused SSH standard name with an agreed SLA-specific one for Class IV observations.
        display_name = "sea level anomaly"
    return f"{display_name.capitalize()} ({unit}) [{standard_name}]{{{depth_bin}}}"


def format_class4_results(results_dataframe: pandas.DataFrame, lead_days_count: int) -> pandas.DataFrame:
    scored_pairs = pandas.MultiIndex.from_frame(results_dataframe[["variable", "depth_bin"]].drop_duplicates())
    pivot_table = (
        results_dataframe.pivot_table(
            values="rmsd",
            index=["variable", "depth_bin"],
            columns="lead_day",
            aggfunc="first",
        )
        .reindex(index=scored_pairs, columns=range(lead_days_count))
        .reset_index()
    )
    first_available_day = results_dataframe["lead_day"].min()
    observation_counts = results_dataframe[results_dataframe["lead_day"] == first_available_day][
        ["variable", "depth_bin", "count", "missing"]
    ]
    pivot_table = pivot_table.merge(observation_counts, on=["variable", "depth_bin"], how="left")
    pivot_table["variable_sort"] = pivot_table["variable"].map(VARIABLE_DISPLAY_ORDER).astype(float)
    pivot_table["depth_sort"] = pivot_table["depth_bin"].map(DEPTH_BIN_DISPLAY_ORDER)
    pivot_table = pivot_table.sort_values(["variable_sort", "depth_sort"]).drop(columns=["variable_sort", "depth_sort"])
    pivot_table["label"] = pivot_table.apply(
        lambda row: _observation_variable_depth_label(row["variable"], row["depth_bin"]),
        axis=1,
    )

    lead_columns = [column for column in pivot_table.columns if isinstance(column, (int, numpy.integer))]
    lead_labels = lead_day_labels(1, lead_days_count)
    column_rename = {column: lead_labels[column] for column in lead_columns}
    result = pivot_table.set_index("label")[lead_columns + ["count", "missing"]].rename(
        columns=column_rename | {"count": OBSERVATION_COUNT_COLUMN, "missing": MISSING_COUNT_COLUMN}
    )
    result.index.name = None
    result.columns.name = None
    return result
