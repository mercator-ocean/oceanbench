# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date

import pandas
import xarray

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
from oceanbench.core.references.glo12 import glo12_analysis_dataset
from oceanbench.core.references.glorys import glorys_reanalysis_dataset
from oceanbench.core.references.swot_observations import swot_observations, swot_observations_by_start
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
CLASS4_SEA_LEVEL_ANOMALY_DISPLAY_NAME = "Sea level anomaly"
SWOT_SEA_LEVEL_ANOMALY_DISPLAY_NAME = "High resolution sea level anomaly (SWOT)"


def _swot_score_label(class4_score_label: str) -> str:
    return class4_score_label.replace(CLASS4_SEA_LEVEL_ANOMALY_DISPLAY_NAME, SWOT_SEA_LEVEL_ANOMALY_DISPLAY_NAME, 1)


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
        variables=_CLASS4_VARIABLES,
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
        variables=_CLASS4_VARIABLES,
        keep_sums=keep_sums,
    )
    return table, (Class4StartSums(sums=sums, overlaps_region=True, region_overlap_error=None) if keep_sums else None)


def class4_rmsd_and_sums_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, Class4StartSums | None]:
    return _class4_compared_to_observations(challenger_dataset, region, keep_sums=True, last_start_date=last_start_date)


def _class4_compared_to_swot_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
    keep_sums: bool,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None]:
    """The SWOT Class IV score table, and its sums by start date when ``keep_sums`` is set."""
    challenger_dataset = subset_dataset_to_region(challenger_dataset, region)

    def _swot_start_observations_in_region() -> Iterator[xarray.Dataset]:
        for swot_observations_of_start in swot_observations_by_start(challenger_dataset):
            try:
                yield subset_dataset_to_region(swot_observations_of_start, region)
            except RegionDoesNotOverlapError:
                continue

    try:
        if has_increasing_start_dates(challenger_dataset):
            score_table, sums = class4_rmsd_and_sums_by_start(
                challenger_dataset=challenger_dataset,
                start_reference_datasets=_swot_start_observations_in_region(),
                ocean_mask=ocean_mask(),
                variables=[Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID],
                keep_sums=keep_sums,
            )
        else:
            score_table = _rmsd_of_sea_level_anomaly_compared_to_swot_observations(challenger_dataset, region)
            sums = None
    except ObservationDataUnavailableError as error:
        logging.getLogger(__name__).warning("SWOT sea level anomaly score skipped: %s", error)
        return pandas.DataFrame({MESSAGE_COLUMN: [str(error)]}), None
    if score_table.empty:
        logging.getLogger(__name__).warning(
            "SWOT sea level anomaly score table is empty for this challenger: "
            "no SWOT observation matched its forecasts."
        )
    return score_table.rename(index=_swot_score_label), sums


def _class4_rmsd_and_sums_compared_to_observations_with_swot(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
    last_start_date: date | None = None,
) -> tuple[pandas.DataFrame, pandas.DataFrame | None, pandas.DataFrame | None]:
    """
    The Class IV score table with the SWOT sea level anomaly row, and the sums by start date they are computed
    from: the nadir and in situ sums and the SWOT sums. This is the shard entry point: the merged scores of all
    the shards give the same table as one evaluation.
    """
    observation_scores, observation_sums = _class4_compared_to_observations(
        challenger_dataset, region, keep_sums=True, last_start_date=last_start_date
    )
    swot_scores, swot_sums = _class4_compared_to_swot_observations(challenger_dataset, region, keep_sums=True)
    scores = [
        score_table
        for score_table in (observation_scores, swot_scores)
        if not score_table.empty and MESSAGE_COLUMN not in score_table.columns
    ]
    return (pandas.concat(scores) if scores else pandas.DataFrame()), observation_sums, swot_sums


def _rmsd_of_sea_level_anomaly_compared_to_swot_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike,
) -> pandas.DataFrame:
    challenger_dataset = subset_dataset_to_region(challenger_dataset, region)
    try:
        swot_observation_dataset = subset_dataset_to_region(swot_observations(challenger_dataset), region)
    except ObservationDataUnavailableError as error:
        logging.getLogger(__name__).warning("SWOT sea level anomaly score skipped: %s", error)
        return pandas.DataFrame()
    return class4_rmsd_and_sums(
        challenger_dataset=challenger_dataset,
        reference_dataset=swot_observation_dataset,
        ocean_mask=ocean_mask(),
        variables=[Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID],
        keep_sums=False,
    )[0].rename(index=_swot_score_label)


def rmsd_of_variables_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = GLOBAL_REGION_NAME,
) -> pandas.DataFrame:
    observation_scores = _class4_compared_to_observations(challenger_dataset, region, keep_sums=False)[0]
    scores = [
        score_table
        for score_table in (
            observation_scores,
            _rmsd_of_sea_level_anomaly_compared_to_swot_observations(challenger_dataset, region),
        )
        if not score_table.empty
    ]
    return pandas.concat(scores) if scores else pandas.DataFrame()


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
