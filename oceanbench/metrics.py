# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
This module exposes the functions to compute metrics.
"""

import xarray

from pandas import DataFrame

from oceanbench.core import metrics
from oceanbench.regions import RegionLike


def rmsd_of_variables_compared_to_observations(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of variables compared to observations.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """

    return metrics.rmsd_of_variables_compared_to_observations(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def ensemble_scores_compared_to_observations(
    challenger_datasets: dict[str, xarray.Dataset],
    region: RegionLike = "global",
) -> dict[str, dict[str, DataFrame]]:
    """
    Score ensemble forecasts and single forecasts together against the same observations.

    An ensemble has a dimension named ``ensemble_member``. A dataset without it is a single forecast.
    An observation is scored only when every member of every forecast has a value there.

    Parameters
    ----------
    challenger_datasets : dict[str, xarray.Dataset]
        The challenger datasets by name. They must have the same start dates and the same number of lead days.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    dict[str, dict[str, DataFrame]]
        For each challenger name, the score tables by metric name. Every forecast has the continuous ranked
        probability score, which is the mean absolute error of a single forecast, and the RMSD of its ensemble mean.
        Ensembles also have the RMSD of their single members and the spread over error ratio.
    """

    return metrics.ensemble_scores_compared_to_observations(
        challenger_datasets=challenger_datasets,
        region=region,
    )


def rmsd_of_variables_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of variables compared to GLORYS reanalysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """

    return metrics.rmsd_of_variables_compared_to_glorys_reanalysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of Mixed Layer Depth (MLD) compared to GLORYS reanalysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """

    return metrics.rmsd_of_mixed_layer_depth_compared_to_glorys_reanalysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of geostrophic currents compared to GLORYS reanalysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """
    return metrics.rmsd_of_geostrophic_currents_compared_to_glorys_reanalysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the deviation of Lagrangian trajectories compared to GLORYS reanalysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """
    return metrics.deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def rmsd_of_variables_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of variables compared to GLO12 analysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """

    return metrics.rmsd_of_variables_compared_to_glo12_analysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def rmsd_of_mixed_layer_depth_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of Mixed Layer Depth (MLD) compared to GLO12 analysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """

    return metrics.rmsd_of_mixed_layer_depth_compared_to_glo12_analysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def rmsd_of_geostrophic_currents_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the Root Mean Square Deviation (RMSD) of geostrophic currents compared to GLO12 analysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """
    return metrics.rmsd_of_geostrophic_currents_compared_to_glo12_analysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )


def deviation_of_lagrangian_trajectories_compared_to_glo12_analysis(
    challenger_dataset: xarray.Dataset,
    region: RegionLike = "global",
) -> DataFrame:
    """
    Compute the deviation of Lagrangian trajectories compared to GLO12 analysis.

    Parameters
    ----------
    challenger_dataset : xarray.Dataset
        The challenger dataset.
    region : str, optional
        The OceanBench region to evaluate on.

    Returns
    -------
    DataFrame
        The DataFrame containing the scores.
    """
    return metrics.deviation_of_lagrangian_trajectories_compared_to_glo12_analysis(
        challenger_dataset=challenger_dataset,
        region=region,
    )
