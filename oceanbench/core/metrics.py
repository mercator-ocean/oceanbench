# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date

import pandas
import xarray

from oceanbench.core.anomaly_statistics import class4_anomaly_statistics, grid_extent, region_with_smoothing_margin
from oceanbench.core.classIV import class4_rmsd_and_sums, class4_rmsd_and_sums_by_start
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Variable
from oceanbench.core.derived_quantities import compute_geostrophic_currents, compute_mixed_layer_depth
from oceanbench.core.lagrangian_trajectory import (
    LagrangianStartDeviations,
    deviation_of_lagrangian_trajectories,
    deviation_of_lagrangian_trajectories_with_start_deviations,
    lagrangian_particle_count_for_region,
)
from oceanbench.core import mixed_layer_depth_cache
from oceanbench.core.ocean_mask import ocean_mask
from oceanbench.core.references.climatology import glorys_monthly_climatology_dataset
from oceanbench.core.references.glo12 import glo12_analysis_dataset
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
from oceanbench.core.rmsd import GriddedStartScores, rmsd, rmsd_with_start_scores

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


def _lagrangian_deviation_arguments(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    reference_dataset_of: Callable[[xarray.Dataset], xarray.Dataset],
    surface_ocean_mask: xarray.DataArray | None,
) -> dict:
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    return dict(
        challenger_dataset=regional_challenger_dataset,
        reference_dataset=subset_dataset_to_region(reference_dataset_of(regional_challenger_dataset), region),
        particle_count=_lagrangian_particle_count(challenger_dataset, regional_challenger_dataset, surface_ocean_mask),
        surface_ocean_mask=surface_ocean_mask,
    )


SCORED_OCEAN_VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
    Variable.SEA_WATER_SALINITY,
    Variable.NORTHWARD_SEA_WATER_VELOCITY,
    Variable.EASTWARD_SEA_WATER_VELOCITY,
]
CLASS4_VARIABLES = SCORED_OCEAN_VARIABLES


@dataclass(frozen=True)
class Class4StartSums:
    """
    The Class IV sums by start date, whether the observations of a start date overlapped the region, and the message
    of the last start date whose observations did not: what a merge of several evaluations needs to fail as one
    evaluation fails when no observation is in the region.
    """

    sums: pandas.DataFrame
    overlaps_region: bool
    region_overlap_error: str | None


class _StartObservationsInRegion:
    def __init__(self, start_observations_datasets: Iterator[xarray.Dataset], region: RegionLike) -> None:
        self.start_observations_datasets = start_observations_datasets
        self.region = region
        self.overlaps = False
        self.overlap_error: RegionDoesNotOverlapError | None = None

    def __iter__(self) -> Iterator[xarray.Dataset]:
        for start_observations in self.start_observations_datasets:
            try:
                start_observations_in_region = subset_dataset_to_region(start_observations, self.region)
            except RegionDoesNotOverlapError as error:
                self.overlap_error = error
                continue
            self.overlaps = True
            yield start_observations_in_region

    def raise_if_none_overlaps(self) -> None:
        if not self.overlaps and self.overlap_error is not None:
            raise self.overlap_error


def _class4_by_start_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    keep_sums: bool,
    last_start_date: date | None,
) -> tuple[pandas.DataFrame, Class4StartSums | None]:
    try:
        start_observations = _StartObservationsInRegion(
            observations_by_start(challenger_dataset, last_start_date), region
        )
    except ObservationDataUnavailableError as error:
        return pandas.DataFrame({MESSAGE_COLUMN: [str(error)]}), None
    table, sums = class4_rmsd_and_sums_by_start(
        challenger_dataset=challenger_dataset,
        start_reference_datasets=start_observations,
        ocean_mask=ocean_mask(),
        variables=CLASS4_VARIABLES,
        keep_sums=keep_sums,
    )
    if not keep_sums:
        start_observations.raise_if_none_overlaps()
        return table, None
    return table, Class4StartSums(
        sums=sums,
        overlaps_region=start_observations.overlaps,
        region_overlap_error=(
            None if start_observations.overlap_error is None else str(start_observations.overlap_error)
        ),
    )


def _class4_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    keep_sums: bool,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, Class4StartSums | None]:
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    if has_increasing_start_dates(regional_challenger_dataset):
        return _class4_by_start_compared_to_observations(
            regional_challenger_dataset, region, keep_sums, last_start_date
        )
    try:
        observation_dataset = subset_dataset_to_region(observations(regional_challenger_dataset), region)
    except ObservationDataUnavailableError as error:
        return pandas.DataFrame({MESSAGE_COLUMN: [str(error)]}), None
    table, sums = class4_rmsd_and_sums(
        challenger_dataset=regional_challenger_dataset,
        reference_dataset=observation_dataset,
        ocean_mask=ocean_mask(),
        variables=CLASS4_VARIABLES,
        keep_sums=keep_sums,
    )
    return table, (Class4StartSums(sums=sums, overlaps_region=True, region_overlap_error=None) if keep_sums else None)


def class4_rmsd_and_sums_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, Class4StartSums | None]:
    """
    The Class IV scores and the sums by start date they are computed from. ``last_start_date``, the last start
    date of the whole evaluation when the challenger holds a part of its start dates, keeps the observations of
    each start date the ones of the whole evaluation. When no observation is in the region, the scores are empty
    and the sums say so, for the merge to fail as one evaluation does.
    """
    return _class4_compared_to_observations(challenger_dataset, region, keep_sums=True, last_start_date=last_start_date)


def rmsd_of_variables_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return _class4_compared_to_observations(challenger_dataset, region, keep_sums=False)[0]


def class4_anomaly_statistics_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    last_start_date: date | None = None,
    climatology_dataset: xarray.Dataset | None = None,
) -> dict[str, pandas.DataFrame] | None:
    """
    Per start sums of the forecast and observed anomalies of each Class IV variable (see class4_anomaly_statistics),
    on the observations of the Class IV RMSD. None when the observations are unavailable.
    """
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    try:
        if has_increasing_start_dates(regional_challenger_dataset):
            observation_dataset = _StartObservationsInRegion(
                observations_by_start(regional_challenger_dataset, last_start_date), region
            )
        else:
            observation_dataset = subset_dataset_to_region(observations(regional_challenger_dataset), region)
    except ObservationDataUnavailableError:
        return None
    # The forecast is smoothed with a margin around the region; point values stay those of the region cut.
    smoothing_challenger_dataset = subset_dataset_to_region(challenger_dataset, region_with_smoothing_margin(region))
    is_cut = dict(smoothing_challenger_dataset.sizes) != dict(regional_challenger_dataset.sizes)
    return class4_anomaly_statistics(
        challenger_dataset=smoothing_challenger_dataset,
        reference_dataset=observation_dataset,
        ocean_mask=ocean_mask(),
        variables=CLASS4_VARIABLES,
        climatology_dataset=(
            climatology_dataset if climatology_dataset is not None else glorys_monthly_climatology_dataset()
        ),
        point_value_extent=(
            grid_extent(rename_dataset_with_standard_names(regional_challenger_dataset)) if is_cut else None
        ),
    )


def rmsd_of_variables_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_variables_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def rmsd_of_variables_compared_to_glorys_reanalysis_with_start_scores(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd_with_start_scores(**_variables_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_mixed_layer_depth_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis_with_start_scores(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd_with_start_scores(
        **_mixed_layer_depth_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset)
    )


def rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_geostrophic_currents_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis_with_start_scores(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd_with_start_scores(
        **_geostrophic_currents_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset)
    )


def deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> pandas.DataFrame:
    return deviation_of_lagrangian_trajectories(
        **_lagrangian_deviation_arguments(challenger_dataset, region, glorys_reanalysis_dataset, surface_ocean_mask)
    )


def deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis_with_start_deviations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> tuple[pandas.DataFrame, LagrangianStartDeviations]:
    return deviation_of_lagrangian_trajectories_with_start_deviations(
        **_lagrangian_deviation_arguments(challenger_dataset, region, glorys_reanalysis_dataset, surface_ocean_mask)
    )


def rmsd_of_variables_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_variables_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def rmsd_of_variables_compared_to_glo12_analysis_with_start_scores(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd_with_start_scores(**_variables_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def rmsd_of_mixed_layer_depth_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_mixed_layer_depth_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def rmsd_of_mixed_layer_depth_compared_to_glo12_analysis_with_start_scores(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd_with_start_scores(
        **_mixed_layer_depth_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset)
    )


def rmsd_of_geostrophic_currents_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_geostrophic_currents_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def rmsd_of_geostrophic_currents_compared_to_glo12_analysis_with_start_scores(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    return rmsd_with_start_scores(
        **_geostrophic_currents_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset)
    )


def deviation_of_lagrangian_trajectories_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> pandas.DataFrame:
    return deviation_of_lagrangian_trajectories(
        **_lagrangian_deviation_arguments(challenger_dataset, region, glo12_analysis_dataset, surface_ocean_mask)
    )


def deviation_of_lagrangian_trajectories_compared_to_glo12_analysis_with_start_deviations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> tuple[pandas.DataFrame, LagrangianStartDeviations]:
    return deviation_of_lagrangian_trajectories_with_start_deviations(
        **_lagrangian_deviation_arguments(challenger_dataset, region, glo12_analysis_dataset, surface_ocean_mask)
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


def _mixed_layer_depth_rmsd_arguments(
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


def _geostrophic_currents_rmsd_arguments(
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
