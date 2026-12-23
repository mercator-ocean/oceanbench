# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Build the viewer data of one evaluated challenger and region, in one evaluation or in shards of start dates.

The kinds of files are the ones of ``oceanbench.core.viewer_parts``: the maps, the observations and the errors.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas
import xarray

from oceanbench.core.classIV_matchups import Class4Matchups
from oceanbench.core.dataset_source import has_constant_lead_days
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.regions import GLOBAL_REGION_NAME, RegionSpec
from oceanbench.core.viewer_parts import VIEWER_PARTS
from oceanbench.publish import viewer_matchups
from oceanbench.pyramids import build_pyramid, viewer_layers
from oceanbench.pyramids.builder import LEAD_DAY_DIMENSION
from oceanbench.pyramids.joining import join_pyramids


def _lead_days_count(challenger_dataset: xarray.Dataset) -> int:
    return challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]


def _write_maps(directory: Path, challenger_name: str, challenger_dataset: xarray.Dataset) -> None:
    layers, specs = viewer_layers(challenger_dataset)
    is_constant = has_constant_lead_days(challenger_dataset)
    build_pyramid(
        layers.isel({LEAD_DAY_DIMENSION: [0]}) if is_constant else layers,
        specs,
        output_path=str(directory / f"{challenger_name}.zarr"),
        dataset_slug=challenger_name,
        year=pandas.Timestamp(challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values[0]).year,
        constant_lead_days=layers[LEAD_DAY_DIMENSION].values.tolist() if is_constant else None,
    )


def build_viewer_data(
    directory: Path,
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    matchups: Class4Matchups | None,
    viewer_parts: Sequence[str] = VIEWER_PARTS,
) -> None:
    """
    Write the ``viewer_parts`` of one evaluated challenger and region into ``directory``.

    ``matchups`` are the Class IV match-ups the scores were computed from, ``None`` when there are none.
    The maps cover the globe, so they are only written for the global region.
    """
    directory.mkdir(parents=True, exist_ok=True)
    if "maps" in viewer_parts and region.id == GLOBAL_REGION_NAME:
        _write_maps(directory, challenger_name, challenger_dataset)
    if matchups is None or len(matchups) == 0:
        return
    lead_days_count = _lead_days_count(challenger_dataset)
    if "observations" in viewer_parts:
        observations_directory = viewer_matchups.observations_directory(directory, region.id)
        viewer_matchups.write_observations(matchups, observations_directory, region.id, lead_days_count)
    if "errors" in viewer_parts:
        errors_directory = viewer_matchups.errors_directory(directory, region.id, challenger_name)
        viewer_matchups.write_errors(matchups, errors_directory, region.id, lead_days_count, dataset=challenger_name)


def merge_viewer_data(
    directory: Path,
    shard_directories: list[Path],
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    viewer_parts: Sequence[str],
) -> None:
    """Join the viewer data of shards, in start date order, into the files ``build_viewer_data`` gives for all."""
    directory.mkdir(parents=True, exist_ok=True)
    if "maps" in viewer_parts and region.id == GLOBAL_REGION_NAME:
        store_name = f"{challenger_name}.zarr"
        join_pyramids([shard_directory / store_name for shard_directory in shard_directories], directory / store_name)
    lead_days_count = _lead_days_count(challenger_dataset)
    if "observations" in viewer_parts:
        viewer_matchups.merge_shards(
            [viewer_matchups.observations_directory(shard, region.id) for shard in shard_directories],
            viewer_matchups.observations_directory(directory, region.id),
            region.id,
            lead_days_count,
        )
    if "errors" in viewer_parts:
        viewer_matchups.merge_shards(
            [viewer_matchups.errors_directory(shard, region.id, challenger_name) for shard in shard_directories],
            viewer_matchups.errors_directory(directory, region.id, challenger_name),
            region.id,
            lead_days_count,
            dataset=challenger_name,
        )
