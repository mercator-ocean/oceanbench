# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from dataclasses import dataclass
from collections.abc import Callable

import dask
import numpy
import xarray
import pandas

from oceanbench.core import runtime_configuration
from oceanbench.core.climate_forecast_standard_names import (
    rename_dataset_with_standard_names,
)
from oceanbench.core.dataset_utils import (
    Variable,
    Dimension,
    DepthLevel,
    SPATIAL_COORDINATE_ALIGNMENT_ATOL,
    VARIABLE_METADATA,
)
from oceanbench.core.lead_day_utils import lead_day_labels

DEPTH_LABELS: dict[DepthLevel, str] = {
    DepthLevel.SURFACE: "surface",
    DepthLevel.MINUS_50_METERS: "50m",
    DepthLevel.MINUS_100_METERS: "100m",
    DepthLevel.MINUS_200_METERS: "200m",
    DepthLevel.MINUS_300_METERS: "300m",
    DepthLevel.MINUS_500_METERS: "500m",
}

MISSING_FRACTION_COLUMN = "Missing fraction"

SPATIAL_GRID_MINIMUM_MATCH_RATIO = 0.999
SPATIAL_COORDINATE_NAMES = (Dimension.LATITUDE.key(), Dimension.LONGITUDE.key())


def _assign_depth_dimension(dataset: xarray.Dataset) -> xarray.Dataset:
    return dataset.assign(
        {
            Dimension.DEPTH.key(): [
                DEPTH_LABELS[depth_level] for depth_level in DepthLevel
            ]
        }
    )


def _spatial_area_weights(dataset: xarray.Dataset) -> xarray.DataArray:
    return numpy.cos(numpy.deg2rad(dataset[Dimension.LATITUDE.key()]))


def _nearest_reference_coordinate_indexes(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    coordinate_name: str,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    challenger_coordinate = challenger_dataset[coordinate_name]
    reference_coordinate = reference_dataset[coordinate_name]

    challenger_coordinate_values = challenger_coordinate.values
    reference_coordinate_values = reference_coordinate.values

    reference_index = pandas.Index(reference_coordinate_values)
    try:
        reference_indexes = reference_index.get_indexer(
            challenger_coordinate_values,
            method="nearest",
            tolerance=SPATIAL_COORDINATE_ALIGNMENT_ATOL,
        )
    except (ValueError, pandas.errors.InvalidIndexError) as error:
        raise ValueError(
            f"Could not align {coordinate_name} coordinates: nearest-neighbor lookup failed: {error}"
        ) from error

    challenger_indexes = numpy.flatnonzero(reference_indexes >= 0)
    reference_indexes = reference_indexes[challenger_indexes]

    if numpy.unique(reference_indexes).size != reference_indexes.size:
        raise ValueError(
            f"Could not align {coordinate_name} coordinates: multiple challenger coordinates match the same "
            f"reference coordinate within tolerance {SPATIAL_COORDINATE_ALIGNMENT_ATOL}"
        )

    return challenger_indexes, reference_indexes


def _snap_reference_spatial_coordinates_to_challenger(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
) -> xarray.Dataset:
    reference_indexes_by_coordinate = {}
    challenger_coordinates = {}
    coordinate_match_ratios_by_name = {}
    matched_grid_ratio = 1.0

    for coordinate_name in SPATIAL_COORDINATE_NAMES:
        coordinate_indexes = _nearest_reference_coordinate_indexes(
            challenger_dataset,
            reference_dataset,
            coordinate_name,
        )

        challenger_indexes, reference_indexes = coordinate_indexes
        reference_indexes_by_coordinate[coordinate_name] = reference_indexes
        coordinate_match_ratio = (
            challenger_indexes.size / challenger_dataset.sizes[coordinate_name]
        )
        coordinate_match_ratios_by_name[coordinate_name] = coordinate_match_ratio
        matched_grid_ratio *= coordinate_match_ratio
        challenger_coordinates[coordinate_name] = challenger_dataset[
            coordinate_name
        ].isel({coordinate_name: challenger_indexes})

    if matched_grid_ratio < SPATIAL_GRID_MINIMUM_MATCH_RATIO:
        coordinate_match_ratios = ", ".join(
            f"{coordinate_name}={coordinate_match_ratios_by_name[coordinate_name]:.4%}"
            for coordinate_name in SPATIAL_COORDINATE_NAMES
        )
        raise ValueError(
            "Could not align reference spatial grid to challenger spatial grid: "
            f"matched {matched_grid_ratio:.4%} of challenger grid points, "
            f"required at least {SPATIAL_GRID_MINIMUM_MATCH_RATIO:.4%}; "
            f"coordinate match ratios: {coordinate_match_ratios}; "
            f"tolerance={SPATIAL_COORDINATE_ALIGNMENT_ATOL}"
        )

    return reference_dataset.isel(reference_indexes_by_coordinate).assign_coords(
        challenger_coordinates
    )


def _ocean_mask_on_challenger_grid(
    ocean_mask: xarray.DataArray,
    challenger_dataset: xarray.Dataset,
) -> xarray.DataArray:
    latitude_key = Dimension.LATITUDE.key()
    longitude_key = Dimension.LONGITUDE.key()
    regridded_mask = ocean_mask.sel(
        {Dimension.DEPTH.key(): [depth_level.value for depth_level in DepthLevel]},
        method="nearest",
    ).sel(
        {
            latitude_key: challenger_dataset[latitude_key],
            longitude_key: challenger_dataset[longitude_key],
        },
        method="nearest",
    )
    return regridded_mask.assign_coords(
        {
            Dimension.DEPTH.key(): [DEPTH_LABELS[level] for level in DepthLevel],
            latitude_key: challenger_dataset[latitude_key],
            longitude_key: challenger_dataset[longitude_key],
        }
    )


def _variable_ocean_mask(
    ocean_mask: xarray.DataArray,
    dataset: xarray.Dataset,
    variable_name: str,
) -> xarray.DataArray:
    if Dimension.DEPTH.key() in dataset[variable_name].dims:
        return ocean_mask
    surface_mask = ocean_mask.sel(
        {Dimension.DEPTH.key(): DEPTH_LABELS[DepthLevel.SURFACE]}
    )
    return surface_mask.drop_vars(Dimension.DEPTH.key())


def _masked_to_ocean(
    dataset: xarray.Dataset, ocean_mask: xarray.DataArray
) -> xarray.Dataset:
    return dataset.assign(
        {
            variable_name: dataset[variable_name].where(
                _variable_ocean_mask(ocean_mask, dataset, variable_name)
            )
            for variable_name in dataset.data_vars
        }
    )


FORECAST_DIMENSIONS = [
    Dimension.FIRST_DAY_DATETIME.key(),
    Dimension.LEAD_DAY_INDEX.key(),
]


@dataclass(frozen=True)
class GriddedStartScores:
    """
    The score tables of each start date, in start date order, and what a merge of several evaluations, each on some of
    the start dates, needs to compute the scores of all the start dates exactly as one evaluation would: the missing
    fraction of each start date and lead day, its dask chunks, the dask chunks of the start dates of the means and the
    (variable, depth) cells of the missing fraction column.
    """

    tables: tuple[pandas.DataFrame, ...]
    missing_fraction_by_forecast: xarray.Dataset
    missing_fraction_chunks: dict[str, dict[str, tuple[int, ...]]]
    start_date_chunks: dict[str, tuple[int, ...]]
    missing_fraction_cells: tuple[tuple[str, str], ...]


def _missing_ocean_fraction_by_forecast(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
    variable_name: str,
) -> xarray.DataArray:
    spatial_dimensions = [Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
    is_scorable = (
        _variable_ocean_mask(ocean_mask, challenger_dataset, variable_name)
        & reference_dataset[variable_name].notnull()
    )
    is_missing = is_scorable & challenger_dataset[variable_name].isnull()
    return (
        is_missing.where(is_scorable)
        .weighted(_spatial_area_weights(challenger_dataset))
        .mean(dim=spatial_dimensions)
    )


def _missing_ocean_fraction(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
    variable_name: str,
) -> xarray.DataArray:
    return _missing_ocean_fraction_by_forecast(
        challenger_dataset, reference_dataset, ocean_mask, variable_name
    ).mean(dim=FORECAST_DIMENSIONS)


def _missing_fractions_by_forecast(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
) -> xarray.Dataset:
    return xarray.Dataset(
        {
            variable_name: _missing_ocean_fraction_by_forecast(
                challenger_dataset, reference_dataset, ocean_mask, variable_name
            )
            for variable_name in challenger_dataset.data_vars
        }
    )


def missing_fractions_over_forecasts(
    missing_fraction_by_forecast_dataset: xarray.Dataset,
) -> xarray.Dataset:
    """The missing fraction of each variable over all start dates and lead days, from the one of each of them."""
    return xarray.Dataset(
        {
            variable_name: missing_fraction_by_forecast_dataset[variable_name].mean(
                dim=FORECAST_DIMENSIONS
            )
            for variable_name in missing_fraction_by_forecast_dataset.data_vars
        }
    )


def _missing_fractions(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
) -> xarray.Dataset:
    return xarray.Dataset(
        {
            variable_name: _missing_ocean_fraction(
                challenger_dataset, reference_dataset, ocean_mask, variable_name
            )
            for variable_name in challenger_dataset.data_vars
        }
    )


def _missing_fractions_computed_first_when_depth_resolved(
    missing_fraction_dataset: xarray.Dataset,
) -> xarray.Dataset:
    has_depth_resolved_variable = any(
        Dimension.DEPTH.key() in missing_fraction_dataset[variable_name].dims
        for variable_name in missing_fraction_dataset.data_vars
    )
    return (
        missing_fraction_dataset.compute()
        if has_depth_resolved_variable
        else missing_fraction_dataset
    )


def _rmsd_by_start(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
) -> xarray.Dataset:
    challenger_dataset = _masked_to_ocean(challenger_dataset, ocean_mask)
    reference_dataset = _masked_to_ocean(reference_dataset, ocean_mask)
    squared_error = (challenger_dataset - reference_dataset) ** 2
    area_weighted_mean_squared_error = squared_error.weighted(
        _spatial_area_weights(squared_error)
    ).mean(dim=[Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()])
    return numpy.sqrt(area_weighted_mean_squared_error)


def _mean_over_starts(rmsd_by_start_dataset: xarray.Dataset) -> xarray.Dataset:
    return rmsd_by_start_dataset.mean(dim=Dimension.FIRST_DAY_DATETIME.key())


def _rmsd(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    ocean_mask: xarray.DataArray,
) -> xarray.Dataset:
    return _mean_over_starts(
        _rmsd_by_start(challenger_dataset, reference_dataset, ocean_mask)
    )


def _has_depths(dataset: xarray.Dataset, variable_name: str) -> bool:
    return Dimension.DEPTH.key() in dataset[variable_name].coords


def _variable_depth_label(
    dataset: xarray.Dataset, variable: str, depth_label: str
) -> str:
    display_name, unit = VARIABLE_METADATA[variable]
    return f"{display_name.capitalize()} ({unit}) [{variable}]{{{depth_label}}}"


def _select_dataset_variable_and_depth(
    dataset: xarray.Dataset, variable_name: str, depth_level: str
) -> numpy.ndarray:
    return (
        dataset[variable_name].sel({Dimension.DEPTH.key(): depth_level}).values
        if _has_depths(dataset, variable_name)
        else dataset[variable_name].values
    )


def _scored_variable_depth_pairs(
    dataset: xarray.Dataset, variables: list[Variable]
) -> list[tuple[str, str]]:
    return [
        (variable.key(), depth_level)
        for depth_level in DEPTH_LABELS.values()
        for variable in variables
        if depth_level == DEPTH_LABELS[DepthLevel.SURFACE]
        or _has_depths(dataset, variable.key())
    ]


def _missing_fraction_at_depth(
    missing_fraction_dataset: xarray.Dataset, variable_name: str, depth_level: str
) -> float:
    missing_fraction = missing_fraction_dataset[variable_name]
    if Dimension.DEPTH.key() in missing_fraction.dims:
        return float(missing_fraction.sel({Dimension.DEPTH.key(): depth_level}))
    return float(missing_fraction)


def _to_pretty_dataframe(
    dataset: xarray.Dataset,
    variables: list[Variable],
    missing_fraction_dataset: xarray.Dataset,
) -> pandas.DataFrame:
    dataset_with_depth = (
        _assign_depth_dimension(dataset)
        if dataset.get(Dimension.DEPTH.key()) is None
        else dataset
    )
    scored_pairs = _scored_variable_depth_pairs(dataset_with_depth, variables)
    values_2d: dict[str, numpy.ndarray] = {
        _variable_depth_label(
            dataset_with_depth, variable_key, depth_level
        ): _select_dataset_variable_and_depth(
            dataset_with_depth, variable_key, depth_level
        )
        for variable_key, depth_level in scored_pairs
    }
    lead_days_count = dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    pretty_dataframe = (
        pandas.DataFrame(values_2d).set_index([lead_day_labels(1, lead_days_count)]).T
    )
    pretty_dataframe[MISSING_FRACTION_COLUMN] = [
        _missing_fraction_at_depth(missing_fraction_dataset, variable_key, depth_level)
        for variable_key, depth_level in scored_pairs
    ]
    return pretty_dataframe


def _harmonise_dataset(dataset: xarray.Dataset) -> xarray.Dataset:
    standard_dataset = rename_dataset_with_standard_names(dataset)
    lead_days_count = standard_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    dataset_with_lead_day_labels = standard_dataset.assign(
        {Dimension.LEAD_DAY_INDEX.key(): list(range(lead_days_count))}
    )

    dataset_with_depth_selected = dataset_with_lead_day_labels.sel(
        {Dimension.DEPTH.key(): [depth_level.value for depth_level in DepthLevel]},
        method="nearest",
    )
    dataset_with_depth_labels = _assign_depth_dimension(dataset_with_depth_selected)
    return dataset_with_depth_labels


def _select_variables(
    dataset: xarray.Dataset, variables: list[Variable]
) -> xarray.Dataset:
    return dataset[[variable.key() for variable in variables]]


def _chunks_by_dimension(array: xarray.DataArray) -> dict[str, tuple[int, ...]]:
    chunks = array.chunks or tuple((size,) for size in array.shape)
    return dict(zip(array.dims, chunks))


def _lazy_rmsd(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    variables: list[Variable],
    ocean_mask: xarray.DataArray,
    keep_start_tables: bool = False,
) -> tuple[
    tuple,
    Callable[
        [tuple], pandas.DataFrame | tuple[pandas.DataFrame, list[pandas.DataFrame]]
    ],
]:
    """The lazy datasets of ``rmsd`` and the function that makes its result from them once computed."""
    prepared_challenger_dataset = _select_variables(
        _harmonise_dataset(challenger_dataset), variables
    )
    prepared_reference_dataset = _snap_reference_spatial_coordinates_to_challenger(
        prepared_challenger_dataset,
        _select_variables(_harmonise_dataset(reference_dataset), variables),
    )
    challenger_ocean_mask = _ocean_mask_on_challenger_grid(
        ocean_mask, prepared_challenger_dataset
    )
    lazy_missing_fraction_dataset = _missing_fractions(
        prepared_challenger_dataset, prepared_reference_dataset, challenger_ocean_mask
    )
    if not keep_start_tables:
        missing_fraction_dataset = (
            _missing_fractions_computed_first_when_depth_resolved(
                lazy_missing_fraction_dataset
            )
        )

        def table(computed: tuple) -> pandas.DataFrame:
            computed_missing_fraction_dataset, computed_rmsd_dataset = computed
            return _to_pretty_dataframe(
                computed_rmsd_dataset, variables, computed_missing_fraction_dataset
            )

        lazy_rmsd_dataset = _rmsd(
            prepared_challenger_dataset,
            prepared_reference_dataset,
            challenger_ocean_mask,
        )
        return (missing_fraction_dataset, lazy_rmsd_dataset), table

    rmsd_by_start_dataset = _rmsd_by_start(
        prepared_challenger_dataset, prepared_reference_dataset, challenger_ocean_mask
    )
    # The same missing fractions, kept by start date and lead day too, for merges of evaluations on some start dates.
    missing_fraction_by_forecast_dataset = _missing_fractions_by_forecast(
        prepared_challenger_dataset, prepared_reference_dataset, challenger_ocean_mask
    )
    missing_fraction_chunks = {
        name: _chunks_by_dimension(array)
        for name, array in missing_fraction_by_forecast_dataset.items()
    }
    start_date_chunks = {
        name: _chunks_by_dimension(array)[Dimension.FIRST_DAY_DATETIME.key()]
        for name, array in rmsd_by_start_dataset.items()
    }
    missing_fraction_dataset = lazy_missing_fraction_dataset
    if any(
        Dimension.DEPTH.key() in array.dims
        for array in lazy_missing_fraction_dataset.values()
    ):
        # Computed first, as without start tables, in one pass with the ones by start date and lead day.
        missing_fraction_dataset, missing_fraction_by_forecast_dataset = dask.compute(
            lazy_missing_fraction_dataset, missing_fraction_by_forecast_dataset
        )

    def tables(computed: tuple) -> tuple[pandas.DataFrame, GriddedStartScores]:
        (
            computed_missing_fraction_dataset,
            computed_rmsd_dataset,
            computed_rmsd_by_start_dataset,
            computed_missing_fraction_by_forecast_dataset,
        ) = computed
        dataset_with_depth = (
            _assign_depth_dimension(computed_rmsd_by_start_dataset)
            if computed_rmsd_by_start_dataset.get(Dimension.DEPTH.key()) is None
            else computed_rmsd_by_start_dataset
        )
        start_tables = tuple(
            _to_pretty_dataframe(
                computed_rmsd_by_start_dataset.isel(
                    {Dimension.FIRST_DAY_DATETIME.key(): start_index}
                ),
                variables,
                computed_missing_fraction_dataset,
            )
            for start_index in range(
                computed_rmsd_by_start_dataset.sizes[Dimension.FIRST_DAY_DATETIME.key()]
            )
        )
        return (
            _to_pretty_dataframe(
                computed_rmsd_dataset, variables, computed_missing_fraction_dataset
            ),
            GriddedStartScores(
                tables=start_tables,
                missing_fraction_by_forecast=computed_missing_fraction_by_forecast_dataset,
                missing_fraction_chunks=missing_fraction_chunks,
                start_date_chunks=start_date_chunks,
                missing_fraction_cells=tuple(
                    _scored_variable_depth_pairs(dataset_with_depth, variables)
                ),
            ),
        )

    # The same graph for the mean as without start tables.
    return (
        missing_fraction_dataset,
        _mean_over_starts(rmsd_by_start_dataset),
        rmsd_by_start_dataset,
        missing_fraction_by_forecast_dataset,
    ), tables


def rmsd(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    variables: list[Variable],
    ocean_mask: xarray.DataArray,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    """
    Area-weighted gridded RMSD over the ocean cells of the OceanBench ocean mask.

    The reference is first snapped to the challenger grid by nearest index. A cell is scored when it
    is ocean and both the challenger and the reference have a value. Ocean cells where the reference
    has a value and the challenger has none are not scored: the Missing fraction column reports their
    area-weighted share.

    The score is the mean over start dates of the RMSD of each start date. With ``keep_start_tables``,
    the ``GriddedStartScores`` of the same computation are also returned: the table of each start date, in start
    date order, whose Missing fraction column is the one of all start dates, and what a merge needs.
    """
    return rmsd_together(
        [
            dict(
                challenger_dataset=challenger_dataset,
                reference_dataset=reference_dataset,
                variables=variables,
                ocean_mask=ocean_mask,
                keep_start_tables=keep_start_tables,
            )
        ]
    )[0]


def rmsd_together(rmsd_arguments: list[dict]) -> list:
    """
    ``rmsd(**arguments)`` of each item, computed in one pass: the RMSD of all items, and the missing fractions
    of surface quantities, are computed together, so that what they share (the challenger, or a quantity derived
    from it such as the mixed layer depth) is read and computed once instead of once per item and per table.
    The missing fractions of depth-resolved variables are cheap and computed before, on their own: computed
    together with the RMSD at 1/12 degree, they keep every challenger chunk in memory until the end of the pass.
    """
    with dask.config.set(gridded_dask_configuration()):
        lazy_results = [_lazy_rmsd(**arguments) for arguments in rmsd_arguments]
        computed = dask.compute(*[lazy_datasets for lazy_datasets, _ in lazy_results])
    return [
        make_result(computed_datasets)
        for (_, make_result), computed_datasets in zip(lazy_results, computed)
    ]


def gridded_dask_configuration() -> dict:
    """
    More dask threads for the gridded RMSD pass, which waits on many small reads of the references
    (OCEANBENCH_GRIDDED_DASK_WORKERS; unset keeps the global setting).
    """
    workers = runtime_configuration.gridded_dask_workers()
    return {} if workers is None else {"num_workers": workers}
