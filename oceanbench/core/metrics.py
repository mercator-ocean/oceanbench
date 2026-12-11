# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date
from typing import NamedTuple

import pandas
import xarray

from oceanbench.core.anomaly_statistics import point_climatology_reader
from oceanbench.core.classIV import class4_rmsd_and_sums, class4_rmsd_and_sums_by_start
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


_SCORED_OCEAN_VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
    Variable.SEA_WATER_SALINITY,
    Variable.NORTHWARD_SEA_WATER_VELOCITY,
    Variable.EASTWARD_SEA_WATER_VELOCITY,
]
_CLASS4_VARIABLES = _SCORED_OCEAN_VARIABLES


@dataclass(frozen=True)
class Class4StartSums:
    # What a merge of several evaluations needs to fail as one evaluation fails when no observation is in the region.
    sums: pandas.DataFrame
    overlaps_region: bool
    region_overlap_error: str | None
    anomaly_statistics: dict[str, pandas.DataFrame] | None = None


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


class _Class4Results(NamedTuple):
    table: pandas.DataFrame
    start_sums: Class4StartSums | None
    anomaly_statistics: dict[str, pandas.DataFrame] | None


def _class4_by_start_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    keep_sums: bool,
    last_start_date: date | None,
    point_climatology: Callable | None,
) -> _Class4Results:
    try:
        start_observations = _StartObservationsInRegion(
            observations_by_start(challenger_dataset, last_start_date), region
        )
    except ObservationDataUnavailableError as error:
        return _Class4Results(pandas.DataFrame({MESSAGE_COLUMN: [str(error)]}), None, None)
    results = class4_rmsd_and_sums_by_start(
        challenger_dataset=challenger_dataset,
        start_reference_datasets=start_observations,
        ocean_mask=ocean_mask(),
        variables=_CLASS4_VARIABLES,
        keep_sums=keep_sums,
        point_climatology=point_climatology,
    )
    if not keep_sums:
        start_observations.raise_if_none_overlaps()
        return _Class4Results(results.table, None, results.anomaly_statistics)
    return _Class4Results(
        results.table,
        Class4StartSums(
            sums=results.sums,
            overlaps_region=start_observations.overlaps,
            region_overlap_error=(
                None if start_observations.overlap_error is None else str(start_observations.overlap_error)
            ),
            anomaly_statistics=results.anomaly_statistics,
        ),
        results.anomaly_statistics,
    )


def _class4_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    keep_sums: bool,
    last_start_date: date | None = None,
    point_climatology: Callable | None = None,
) -> _Class4Results:
    regional_challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    if has_increasing_start_dates(regional_challenger_dataset):
        return _class4_by_start_compared_to_observations(
            regional_challenger_dataset, region, keep_sums, last_start_date, point_climatology
        )
    try:
        observation_dataset = subset_dataset_to_region(observations(regional_challenger_dataset), region)
    except ObservationDataUnavailableError as error:
        return _Class4Results(pandas.DataFrame({MESSAGE_COLUMN: [str(error)]}), None, None)
    results = class4_rmsd_and_sums(
        challenger_dataset=regional_challenger_dataset,
        reference_dataset=observation_dataset,
        ocean_mask=ocean_mask(),
        variables=_CLASS4_VARIABLES,
        keep_sums=keep_sums,
        point_climatology=point_climatology,
    )
    return _Class4Results(
        results.table,
        (
            Class4StartSums(
                sums=results.sums,
                overlaps_region=True,
                region_overlap_error=None,
                anomaly_statistics=results.anomaly_statistics,
            )
            if keep_sums
            else None
        ),
        results.anomaly_statistics,
    )


def _point_climatology() -> Callable:
    return point_climatology_reader(glorys_monthly_climatology_dataset())


def class4_rmsd_and_sums_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, Class4StartSums | None]:
    # When the challenger holds a part of the start dates, last_start_date is the last start date of the whole
    # evaluation, so each start date keeps the observations it has in the whole evaluation.
    results = _class4_compared_to_observations(
        challenger_dataset,
        region,
        keep_sums=True,
        last_start_date=last_start_date,
        point_climatology=_point_climatology(),
    )
    return results.table, results.start_sums


def class4_rmsd_and_anomaly_statistics_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> tuple[pandas.DataFrame, dict[str, pandas.DataFrame] | None]:
    results = _class4_compared_to_observations(
        challenger_dataset, region, keep_sums=False, point_climatology=_point_climatology()
    )
    return results.table, results.anomaly_statistics


def rmsd_of_variables_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return _class4_compared_to_observations(challenger_dataset, region, keep_sums=False).table


def rmsd_of_variables_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_variables_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_mixed_layer_depth_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_geostrophic_currents_rmsd_arguments(challenger_dataset, region, glorys_reanalysis_dataset))


def deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> pandas.DataFrame:
    return deviation_of_lagrangian_trajectories(
        **_lagrangian_deviation_arguments(challenger_dataset, region, glorys_reanalysis_dataset, surface_ocean_mask)
    )


def rmsd_of_variables_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_variables_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def rmsd_of_mixed_layer_depth_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_mixed_layer_depth_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def rmsd_of_geostrophic_currents_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    return rmsd(**_geostrophic_currents_rmsd_arguments(challenger_dataset, region, glo12_analysis_dataset))


def deviation_of_lagrangian_trajectories_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> pandas.DataFrame:
    return deviation_of_lagrangian_trajectories(
        **_lagrangian_deviation_arguments(challenger_dataset, region, glo12_analysis_dataset, surface_ocean_mask)
    )


def gridded_metric_with_start_scores(
    metric_function_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
) -> tuple[pandas.DataFrame, GriddedStartScores]:
    arguments_of, reference_dataset_of = _GRIDDED_METRIC_ARGUMENTS_AND_REFERENCES[metric_function_name]
    return rmsd_with_start_scores(**arguments_of(challenger_dataset, region, reference_dataset_of))


def lagrangian_metric_with_start_deviations(
    metric_function_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    surface_ocean_mask: xarray.DataArray | None,
) -> tuple[pandas.DataFrame, LagrangianStartDeviations]:
    return deviation_of_lagrangian_trajectories_with_start_deviations(
        **_lagrangian_deviation_arguments(
            challenger_dataset, region, _LAGRANGIAN_METRIC_REFERENCES[metric_function_name], surface_ocean_mask
        )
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
        variables=_SCORED_OCEAN_VARIABLES,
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


def _glorys_reanalysis_reference(challenger_dataset: xarray.Dataset) -> xarray.Dataset:
    return glorys_reanalysis_dataset(challenger_dataset)


def _glo12_analysis_reference(challenger_dataset: xarray.Dataset) -> xarray.Dataset:
    return glo12_analysis_dataset(challenger_dataset)


_GRIDDED_METRIC_ARGUMENTS_AND_REFERENCES = {
    "rmsd_of_variables_compared_to_glorys_reanalysis": (_variables_rmsd_arguments, _glorys_reanalysis_reference),
    "rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis": (
        _mixed_layer_depth_rmsd_arguments,
        _glorys_reanalysis_reference,
    ),
    "rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis": (
        _geostrophic_currents_rmsd_arguments,
        _glorys_reanalysis_reference,
    ),
    "rmsd_of_variables_compared_to_glo12_analysis": (_variables_rmsd_arguments, _glo12_analysis_reference),
    "rmsd_of_mixed_layer_depth_compared_to_glo12_analysis": (
        _mixed_layer_depth_rmsd_arguments,
        _glo12_analysis_reference,
    ),
    "rmsd_of_geostrophic_currents_compared_to_glo12_analysis": (
        _geostrophic_currents_rmsd_arguments,
        _glo12_analysis_reference,
    ),
}

_LAGRANGIAN_METRIC_REFERENCES = {
    "deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis": _glorys_reanalysis_reference,
    "deviation_of_lagrangian_trajectories_compared_to_glo12_analysis": _glo12_analysis_reference,
}
