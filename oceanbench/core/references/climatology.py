# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import itertools
import json
import shutil
from pathlib import Path

import copernicusmarine
import xarray
from xarray import Dataset

from oceanbench.core.climate_forecast_standard_names import StandardVariable
from oceanbench.core.local_stage import (
    ensure_local_stage,
    local_stage_directory,
    run_in_local_stage_workers,
    should_stage_locally,
)
from oceanbench.core.remote_http import remote_zarr_store

GLORYS_MONTHLY_CLIMATOLOGY_DATASET_IDENTIFIER = "cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m"
CLIMATOLOGY_MAXIMUM_DEPTH_METERS = 700.0

# Copy of the Copernicus Marine climatology above (the variables read, depths down to 700 m, the source int16
# packing kept), with the same decoded values, read when the references are staged.
GLORYS_MONTHLY_CLIMATOLOGY_URL = (
    "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/glorys12_monthly_climatology/climatology.zarr"
)
GLORYS_MONTHLY_CLIMATOLOGY_STAGE_NAME = "glorys12-climatology-p1m.zarr"
LOCAL_STAGE_REFERENCES_KEY = "references"

_GLORYS_MONTHLY_CLIMATOLOGY_DATASET_CACHE: dict[str, Dataset] = {}


def glorys_monthly_climatology_dataset() -> Dataset:
    """
    The GLORYS12 monthly climatology, from the local stage when the references are staged (copied there once
    from the OceanBench bucket), from Copernicus Marine otherwise.
    """
    staged = should_stage_locally(LOCAL_STAGE_REFERENCES_KEY)
    cache_key = f"{GLORYS_MONTHLY_CLIMATOLOGY_DATASET_IDENTIFIER}:{local_stage_directory() if staged else ''}"
    cached_dataset = _GLORYS_MONTHLY_CLIMATOLOGY_DATASET_CACHE.get(cache_key)
    if cached_dataset is not None:
        return cached_dataset
    dataset = _staged_climatology_dataset() if staged else _copernicus_marine_climatology_dataset()
    _GLORYS_MONTHLY_CLIMATOLOGY_DATASET_CACHE[cache_key] = dataset
    return dataset


def _copernicus_marine_climatology_dataset() -> Dataset:
    return copernicusmarine.open_dataset(
        dataset_id=GLORYS_MONTHLY_CLIMATOLOGY_DATASET_IDENTIFIER,
        variables=[
            StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value,
            StandardVariable.SEA_WATER_SALINITY.value,
            StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value,
        ],
        maximum_depth=CLIMATOLOGY_MAXIMUM_DEPTH_METERS,
        # One dask chunk per stored chunk: the default chunks span four months, so reading one month fetched four.
        chunk_size_limit=1,
    )


def _build_staged_climatology(stage_path: Path) -> None:
    # The stored objects copied byte for byte (metadata, then each chunk), so the staged copy decodes to the same
    # values without ever decoding the climatology here; missing chunks stay missing (fill value).
    remote_store = remote_zarr_store(GLORYS_MONTHLY_CLIMATOLOGY_URL)
    metadata_bytes = remote_store[".zmetadata"]
    metadata = json.loads(metadata_bytes)["metadata"]
    keys = [".zmetadata", *metadata]
    for array_key, array_metadata in metadata.items():
        if array_key.endswith("/.zarray"):
            array_name = array_key[: -len("/.zarray")]
            separator = array_metadata.get("dimension_separator", ".")
            chunk_counts = [-(-size // chunk) for size, chunk in zip(array_metadata["shape"], array_metadata["chunks"])]
            keys += [
                f"{array_name}/{separator.join(map(str, index))}"
                for index in itertools.product(*map(range, chunk_counts))
            ]
    temporary_stage_path = stage_path.with_name(f"{stage_path.name}.tmp")
    shutil.rmtree(temporary_stage_path, ignore_errors=True)

    def copy_object(key: str) -> None:
        try:
            content = metadata_bytes if key == ".zmetadata" else remote_store[key]
        except KeyError:
            return
        target = temporary_stage_path / key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    run_in_local_stage_workers(keys, copy_object)
    shutil.rmtree(stage_path, ignore_errors=True)
    temporary_stage_path.rename(stage_path)


def _staged_climatology_dataset() -> Dataset:
    stage_path = ensure_local_stage(
        local_stage_directory() / GLORYS_MONTHLY_CLIMATOLOGY_STAGE_NAME,
        _build_staged_climatology,
    )
    return xarray.open_dataset(stage_path, engine="zarr", chunks={})
