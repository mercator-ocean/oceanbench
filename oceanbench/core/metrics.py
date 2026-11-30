# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Callable, Iterator
from datetime import date


import pandas
import xarray

from oceanbench.core.classIV import class4_rmsd_and_sums, class4_rmsd_and_sums_by_start
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Variable
from oceanbench.core.derived_quantities import compute_geostrophic_currents, compute_mixed_layer_depth
from oceanbench.core.lagrangian_trajectory import (
    LagrangianStartDeviations,
    deviation_of_lagrangian_trajectories,
    lagrangian_particle_count_for_region,
)
from oceanbench.core import mixed_layer_depth_cache
from oceanbench.core.ocean_mask import ocean_mask
from oceanbench.core.references.glo12 import glo12_analysis_dataset
from oceanbench.core.references.climatology import glorys_monthly_climatology_dataset
from oceanbench.core.references.glorys import glorys_reanalysis_dataset
from oceanbench.core.references.observations import (
    ObservationDataUnavailableError,
    has_increasing_start_dates,
    observations,
    observations_by_start,
)
from oceanbench.core.regions import (
    GLOBAL_REGION_NAME,
    RegionDoesNotOverlapError,
    RegionLike,
    resolve_region,
    subset_dataset_to_region,
)
from oceanbench.core.rmsd import GriddedStartScores, rmsd
from oceanbench.core.smoothing_controlled_gridded_rmsd import smoothing_controlled_rmsd_gridded
from oceanbench.core.smoothing_controlled_rmsd import (
    grid_extent,
    region_with_smoothing_margin,
    smoothing_controlled_rmsd_class4_validation,
)

GLOBAL_LAGRANGIAN_PARTICLE_COUNT = 10000
MINIMUM_LAGRANGIAN_PARTICLE_COUNT = 2000
MESSAGE_COLUMN = "Message"


def _lagrangian_particle_count(
    global_challenger_dataset: xarray.Dataset,
    regional_challenger_dataset: xarray.Dataset,
    surface_ocean_mask: xarray.DataArray | None,
) -> int:
    return lagrangian_particle_count_for_region(
        global_challenger_dataset,
        regional_challenger_dataset,
        global_particle_count=GLOBAL_LAGRANGIAN_PARTICLE_COUNT,
        minimum_particle_count=MINIMUM_LAGRANGIAN_PARTICLE_COUNT,
        surface_ocean_mask=surface_ocean_mask,
    )


def _lagrangian_deviation(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    reference_dataset_of: Callable[[xarray.Dataset], xarray.Dataset],
    keep_start_deviations: bool,
    surface_ocean_mask: xarray.DataArray | None,
) -> pandas.DataFrame | tuple[pandas.DataFrame, LagrangianStartDeviations]:
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    return deviation_of_lagrangian_trajectories(
        challenger_dataset=regional_challenger_dataset,
        reference_dataset=subset_dataset_to_region(reference_dataset_of(regional_challenger_dataset), region),
        particle_count=_lagrangian_particle_count(challenger_dataset, regional_challenger_dataset, surface_ocean_mask),
        surface_ocean_mask=surface_ocean_mask,
        keep_start_deviations=keep_start_deviations,
    )


SCORED_OCEAN_VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
    Variable.SEA_WATER_SALINITY,
    Variable.NORTHWARD_SEA_WATER_VELOCITY,
    Variable.EASTWARD_SEA_WATER_VELOCITY,
]
CLASS4_VARIABLES = SCORED_OCEAN_VARIABLES


def _start_observations_in_region(
    start_observations_datasets: Iterator[xarray.Dataset],
    region: RegionLike,
    raise_if_none_overlaps: bool = True,
) -> Iterator[xarray.Dataset]:
    overlap_error = None
    overlaps = False
    for start_observations in start_observations_datasets:
        try:
            start_observations_in_region = subset_dataset_to_region(start_observations, region)
        except RegionDoesNotOverlapError as error:
            overlap_error = error
            continue
        overlaps = True
        yield start_observations_in_region
    if raise_if_none_overlaps and not overlaps and overlap_error is not None:
        raise overlap_error


def _class4_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    keep_sums: bool,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
    challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    by_start = has_increasing_start_dates(challenger_dataset)
    try:
        if by_start:
            start_observations_datasets = _start_observations_in_region(
                observations_by_start(challenger_dataset, last_start_date),
                region,
                # A shard whose start dates have no observations in the region adds no sums.
                raise_if_none_overlaps=last_start_date is None,
            )
        else:
            observation_dataset = subset_dataset_to_region(observations(challenger_dataset), region)
    except ObservationDataUnavailableError as error:
        return pandas.DataFrame({MESSAGE_COLUMN: [str(error)]}), None
    if by_start:
        return class4_rmsd_and_sums_by_start(
            challenger_dataset=challenger_dataset,
            start_reference_datasets=start_observations_datasets,
            ocean_mask=ocean_mask(),
            variables=CLASS4_VARIABLES,
            keep_sums=keep_sums,
        )
    return class4_rmsd_and_sums(
        challenger_dataset=challenger_dataset,
        reference_dataset=observation_dataset,
        ocean_mask=ocean_mask(),
        variables=CLASS4_VARIABLES,
        keep_sums=keep_sums,
    )


def class4_rmsd_and_sums_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
    """
    The Class IV scores and the sums by start date they are computed from. ``last_start_date``, the last start
    date of the whole evaluation when the challenger holds a part of its start dates, keeps the observations of
    each start date the ones of the whole evaluation.
    """
    return _class4_compared_to_observations(challenger_dataset, region, keep_sums=True, last_start_date=last_start_date)


def rmsd_of_variables_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return _class4_compared_to_observations(challenger_dataset, region, keep_sums=False)[0]


def smoothing_controlled_rmsd_of_variables_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    climatology_dataset: xarray.Dataset | None = None,
    last_start_date: date | None = None,
) -> pandas.DataFrame:
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    try:
        # The observations of the Class IV RMSD, start date by start date when the start dates increase.
        if has_increasing_start_dates(regional_challenger_dataset):
            observation_dataset = _start_observations_in_region(
                observations_by_start(regional_challenger_dataset, last_start_date), region
            )
        else:
            observation_dataset = subset_dataset_to_region(observations(regional_challenger_dataset), region)
    except ObservationDataUnavailableError as error:
        return pandas.DataFrame({MESSAGE_COLUMN: [str(error)]})
    # The challenger is smoothed with a margin around the region; point values stay those of the region cut.
    smoothing_challenger_dataset = subset_dataset_to_region(challenger_dataset, region_with_smoothing_margin(region))
    is_cut = dict(smoothing_challenger_dataset.sizes) != dict(regional_challenger_dataset.sizes)
    return smoothing_controlled_rmsd_class4_validation(
        challenger_dataset=smoothing_challenger_dataset,
        reference_dataset=observation_dataset,
        ocean_mask=ocean_mask(),
        variables=[
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
            Variable.SEA_WATER_SALINITY,
            Variable.NORTHWARD_SEA_WATER_VELOCITY,
            Variable.EASTWARD_SEA_WATER_VELOCITY,
        ],
        climatology_dataset=(
            climatology_dataset if climatology_dataset is not None else glorys_monthly_climatology_dataset()
        ),
        point_value_extent=(
            grid_extent(rename_dataset_with_standard_names(regional_challenger_dataset)) if is_cut else None
        ),
    )


def _smoothing_controlled_rmsd_compared_to_gridded_reference(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    reference_dataset_of_challenger,
    climatology_dataset: xarray.Dataset | None,
) -> pandas.DataFrame:
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    # The challenger is smoothed with a margin around the region; only the cells of the region cut are scored.
    smoothing_region = region_with_smoothing_margin(region)
    smoothing_challenger_dataset = subset_dataset_to_region(challenger_dataset, smoothing_region)
    is_cut = dict(smoothing_challenger_dataset.sizes) != dict(regional_challenger_dataset.sizes)
    return smoothing_controlled_rmsd_gridded(
        challenger_dataset=smoothing_challenger_dataset,
        reference_dataset=subset_dataset_to_region(
            reference_dataset_of_challenger(smoothing_challenger_dataset), smoothing_region
        ),
        variables=[
            Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
            Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
            Variable.SEA_WATER_SALINITY,
            Variable.NORTHWARD_SEA_WATER_VELOCITY,
            Variable.EASTWARD_SEA_WATER_VELOCITY,
        ],
        ocean_mask=ocean_mask(),
        climatology_dataset=(
            climatology_dataset if climatology_dataset is not None else glorys_monthly_climatology_dataset()
        ),
        scored_extent=(
            grid_extent(rename_dataset_with_standard_names(regional_challenger_dataset)) if is_cut else None
        ),
    )


def smoothing_controlled_rmsd_of_variables_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    climatology_dataset: xarray.Dataset | None = None,
) -> pandas.DataFrame:
    return _smoothing_controlled_rmsd_compared_to_gridded_reference(
        challenger_dataset, region, glorys_reanalysis_dataset, climatology_dataset
    )


def smoothing_controlled_rmsd_of_variables_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    climatology_dataset: xarray.Dataset | None = None,
) -> pandas.DataFrame:
    return _smoothing_controlled_rmsd_compared_to_gridded_reference(
        challenger_dataset, region, glo12_analysis_dataset, climatology_dataset
    )


def rmsd_of_variables_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd(
        **_variables_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset),
        keep_start_tables=keep_start_tables,
    )


def rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd(
        **_mld_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset),
        keep_start_tables=keep_start_tables,
    )


def rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd(
        **_geo_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset),
        keep_start_tables=keep_start_tables,
    )


def deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_deviations: bool = False,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> pandas.DataFrame | tuple[pandas.DataFrame, LagrangianStartDeviations]:
    return _lagrangian_deviation(
        challenger_dataset, region, glorys_reanalysis_dataset, keep_start_deviations, surface_ocean_mask
    )


def rmsd_of_variables_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd(
        **_variables_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset),
        keep_start_tables=keep_start_tables,
    )


def rmsd_of_mixed_layer_depth_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd(
        **_mld_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset), keep_start_tables=keep_start_tables
    )


def rmsd_of_geostrophic_currents_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_tables: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd(
        **_geo_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset), keep_start_tables=keep_start_tables
    )


def deviation_of_lagrangian_trajectories_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    keep_start_deviations: bool = False,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> pandas.DataFrame | tuple[pandas.DataFrame, LagrangianStartDeviations]:
    return _lagrangian_deviation(
        challenger_dataset, region, glo12_analysis_dataset, keep_start_deviations, surface_ocean_mask
    )


def _variables_rmsd_arguments(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    reference_dataset_of: Callable[[xarray.Dataset], xarray.Dataset],
) -> dict:
    challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    return dict(
        challenger_dataset=challenger_dataset,
        reference_dataset=subset_dataset_to_region(reference_dataset_of(challenger_dataset), region),
        variables=SCORED_OCEAN_VARIABLES,
        ocean_mask=ocean_mask(),
    )


def _mld_rmsd_arguments(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    reference_dataset_of: Callable[[xarray.Dataset], xarray.Dataset],
) -> dict:
    region_key = (resolve_region(region).id,)
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    return dict(
        challenger_dataset=mixed_layer_depth_cache.challenger_mixed_layer_depth(
            region_key, regional_challenger_dataset, compute_mixed_layer_depth
        ),
        reference_dataset=mixed_layer_depth_cache.reference_mixed_layer_depth(
            region_key + (reference_dataset_of.__name__,),
            subset_dataset_to_region(reference_dataset_of(regional_challenger_dataset), region),
            compute_mixed_layer_depth,
        ),
        variables=[Variable.MIXED_LAYER_DEPTH],
        ocean_mask=ocean_mask(),
    )


def _geo_rmsd_arguments(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    reference_dataset_of: Callable[[xarray.Dataset], xarray.Dataset],
) -> dict:
    challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    return dict(
        challenger_dataset=compute_geostrophic_currents(challenger_dataset),
        reference_dataset=compute_geostrophic_currents(
            subset_dataset_to_region(reference_dataset_of(challenger_dataset), region)
        ),
        variables=[
            Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY,
            Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY,
        ],
        ocean_mask=ocean_mask(),
    )
