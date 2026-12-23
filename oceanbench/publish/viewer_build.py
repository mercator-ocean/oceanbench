# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The files of the ocean viewer for one challenger: its maps and its Class IV match-ups."""

from pathlib import Path

import xarray

from oceanbench.core.dataset_source import has_constant_lead_days
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.regions import GLOBAL_REGION_NAME, RegionSpec
from oceanbench.publish import viewer_matchups
from oceanbench.pyramids.builder import LEAD_DAY_DIMENSION, build_pyramid
from oceanbench.pyramids.challenger_layers import viewer_layers
from oceanbench.pyramids.joining import join_pyramids


def write_maps(directory: Path, challenger_name: str, challenger_dataset: xarray.Dataset) -> None:
    """Write the global maps of every start date into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    layers = viewer_layers(challenger_dataset)
    is_constant = has_constant_lead_days(challenger_dataset)
    build_pyramid(
        layers.isel({LEAD_DAY_DIMENSION: [0]}) if is_constant else layers,
        directory / f"{challenger_name}.zarr",
        constant_lead_days=layers[LEAD_DAY_DIMENSION].values.tolist() if is_constant else None,
    )


def build_viewer_data(
    directory: Path,
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    matchups_directory: Path,
) -> None:
    """Write the maps, for the global region only, and the match-ups the scores were computed from."""
    if region.id == GLOBAL_REGION_NAME:
        write_maps(directory, challenger_name, challenger_dataset)
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    viewer_matchups.write_matchups(matchups_directory, directory, region.id, lead_days_count, challenger_name)


def merge_viewer_data(
    directory: Path,
    shard_directories: list[Path],
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
) -> None:
    """Join the viewer data of shards, in start date order, into the files ``build_viewer_data`` gives for all."""
    directory.mkdir(parents=True, exist_ok=True)
    if region.id == GLOBAL_REGION_NAME:
        store_name = f"{challenger_name}.zarr"
        join_pyramids([shard_directory / store_name for shard_directory in shard_directories], directory / store_name)
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    viewer_matchups.merge_shards(shard_directories, directory, region.id, lead_days_count, challenger_name)
