# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from datetime import datetime
import numpy
import pandas
from xarray import Dataset, open_dataset, open_mfdataset, concat
import logging
import copernicusmarine
from oceanbench.core.cloudferro import cloudferro_public_url, zarr_open_kwargs
from oceanbench.core.resolution import get_dataset_resolution
from oceanbench.core.dataset_utils import Dimension, chunked_by_field
from oceanbench.core.climate_forecast_standard_names import StandardVariable
from oceanbench.core.reference_depths import (
    nearest_reference_levels,
    reference_depth_grid_stage_variant,
    with_reference_depth_grid_metadata,
)
from oceanbench.core.remote_http import with_remote_http_retries
from oceanbench.core.weekly_stage import (
    maybe_stage_weekly_dataset,
    prepare_reference_week_dataset,
)

logger = logging.getLogger("copernicusmarine")
logger.setLevel(level=logging.WARNING)

GLORYS_TWELFTH_DEGREE_DATASET_IDENTIFIER = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
BENCHMARK_FIRST_DAY = "2024-01-01"
BENCHMARK_LAST_DAY = "2024-12-31"

_GLORYS_REANALYSIS_DATASET_CACHE: dict[int, Dataset] = {}
_CLOUDFERRO_REFERENCE_YEARS = (2023, 2025)


def _use_cloudferro_reference(first_day_datetime: numpy.datetime64) -> bool:
    return pandas.Timestamp(first_day_datetime).year in _CLOUDFERRO_REFERENCE_YEARS


def _cloudferro_reference_path(reference_name: str, first_day_datetime: numpy.datetime64) -> str:
    first_day = pandas.Timestamp(first_day_datetime)
    return cloudferro_public_url(
        "references",
        f"{reference_name}_{first_day.year}",
        f"{first_day.strftime('%Y%m%d')}.zarr",
    )


def _glorys_1_4_path(first_day_datetime: numpy.datetime64) -> str:
    if _use_cloudferro_reference(first_day_datetime):
        return _cloudferro_reference_path("glorys14", first_day_datetime)
    first_day_datetime = datetime.fromisoformat(str(first_day_datetime))
    first_day = first_day_datetime.strftime("%Y%m%d")
    return (
        "https://minio.dive.edito.eu/project-glonet/public/"
        f"glorys14_refull_{first_day_datetime.year}/{first_day}.zarr"
    )


def _glorys_1_degree_path(first_day_datetime: numpy.datetime64) -> str:
    if _use_cloudferro_reference(first_day_datetime):
        return _cloudferro_reference_path("glorys_one_degree", first_day_datetime)
    first_day_datetime = datetime.fromisoformat(str(first_day_datetime))
    first_day = first_day_datetime.strftime("%Y%m%d")
    return (
        "https://minio.dive.edito.eu/project-oceanbench/public/"
        f"glorys_1degree_{first_day_datetime.year}_V2/{first_day}.zarr"
    )


def _glorys_reanalysis_dataset_1_4(challenger_dataset: Dataset) -> Dataset:
    # Quarter and 1 degree references are small per-week zarr stores read with their own chunks: chunk_size_limit=0
    # and chunked_by_field exist for the Copernicus Marine toolbox opening of the 1/12 degree archive (see below).
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    return maybe_stage_weekly_dataset(
        stage_key="references",
        dataset_kind="reference",
        dataset_name="glorys",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: prepare_reference_week_dataset(
            open_dataset(_glorys_1_4_path(first_day_datetime), engine="zarr"),
            lead_days_count=lead_days_count,
            operation_name="GLORYS quarter-degree dataset open",
        ),
        open_remote_dataset=lambda: open_mfdataset(
            list(map(_glorys_1_4_path, first_day_datetimes)),
            engine="zarr",
            preprocess=lambda dataset: prepare_reference_week_dataset(
                dataset,
                lead_days_count=lead_days_count,
                operation_name="GLORYS quarter-degree dataset open",
            ),
            combine="nested",
            concat_dim=Dimension.FIRST_DAY_DATETIME.key(),
            parallel=False,
        ).assign({Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes}),
        resolution="quarter_degree",
    )


def _glorys_1_12_path(first_day_datetime, days_count: int, target_depths: numpy.ndarray) -> Dataset:
    first_day = pandas.Timestamp(first_day_datetime).to_pydatetime()
    dataset = copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
        variables=[
            StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value,
            StandardVariable.SEA_WATER_SALINITY.value,
            StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value,
        ],
        start_datetime=first_day.strftime("%Y-%m-%dT00:00:00"),
        end_datetime=(first_day + pandas.Timedelta(days=days_count - 1)).strftime("%Y-%m-%dT00:00:00"),
        # Opened without dask: with dask chunks, the toolbox builds the graph of the whole archive (3.7 million
        # tasks per variable) for every week opened. The week selected below is chunked alone.
        chunk_size_limit=0,
    )

    return chunked_by_field(nearest_reference_levels(dataset, target_depths))


def _prepare_glorys_1_12_week_dataset(
    first_day_datetime: numpy.datetime64,
    lead_days_count: int,
    target_depths: numpy.ndarray,
) -> Dataset:
    return with_reference_depth_grid_metadata(
        prepare_reference_week_dataset(
            _glorys_1_12_path(first_day_datetime, days_count=lead_days_count, target_depths=target_depths),
            lead_days_count=lead_days_count,
            operation_name="GLORYS twelfth-degree dataset open",
        ),
        target_depths,
    )


def _glorys_reanalysis_dataset_1_12(challenger_dataset: Dataset) -> Dataset:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]

    target_depths = challenger_dataset[Dimension.DEPTH.key()].values
    stage_variant = reference_depth_grid_stage_variant(target_depths)

    def open_remote_dataset() -> Dataset:
        datasets = []
        for first_day_datetime in first_day_datetimes:
            dataset = _prepare_glorys_1_12_week_dataset(first_day_datetime, lead_days_count, target_depths)
            datasets.append(dataset)

        return concat(datasets, dim=Dimension.FIRST_DAY_DATETIME.key()).assign_coords(
            {Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes}
        )

    return maybe_stage_weekly_dataset(
        stage_key="references",
        dataset_kind="reference",
        dataset_name="glorys",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: _prepare_glorys_1_12_week_dataset(
            first_day_datetime, lead_days_count, target_depths
        ),
        open_remote_dataset=open_remote_dataset,
        resolution="twelfth_degree",
        stage_variant=stage_variant,
    )


def _glorys_reanalysis_dataset_1_degree(challenger_dataset: Dataset) -> Dataset:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    return maybe_stage_weekly_dataset(
        stage_key="references",
        dataset_kind="reference",
        dataset_name="glorys",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: prepare_reference_week_dataset(
            _open_zarr_dataset(_glorys_1_degree_path(first_day_datetime)),
            lead_days_count=lead_days_count,
            operation_name="GLORYS one-degree dataset open",
        ),
        open_remote_dataset=lambda: _open_weekly_reference_dataset(
            list(map(_glorys_1_degree_path, first_day_datetimes)),
            first_day_datetimes,
            lead_days_count,
            "GLORYS one-degree dataset open",
        ),
        resolution="one_degree",
    )


def _open_zarr_dataset(dataset_path: str) -> Dataset:
    return open_dataset(dataset_path, engine="zarr", **zarr_open_kwargs(dataset_path))


def _open_weekly_reference_dataset(
    dataset_paths: list[str],
    first_day_datetimes: numpy.ndarray,
    lead_days_count: int,
    operation_name: str,
) -> Dataset:
    return open_mfdataset(
        dataset_paths,
        engine="zarr",
        preprocess=lambda dataset: prepare_reference_week_dataset(
            dataset,
            lead_days_count=lead_days_count,
            operation_name=operation_name,
        ),
        combine="nested",
        concat_dim=Dimension.FIRST_DAY_DATETIME.key(),
        parallel=False,
        **zarr_open_kwargs(dataset_paths[0]),
    ).assign({Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes})


def glorys_reanalysis_dataset(challenger_dataset: Dataset) -> Dataset:
    cache_key = id(challenger_dataset)
    cached_dataset = _GLORYS_REANALYSIS_DATASET_CACHE.get(cache_key)
    if cached_dataset is not None:
        return cached_dataset

    def open_dataset() -> Dataset:
        resolution = get_dataset_resolution(challenger_dataset)

        if resolution == "quarter_degree":
            return _glorys_reanalysis_dataset_1_4(challenger_dataset)
        elif resolution == "twelfth_degree":
            return _glorys_reanalysis_dataset_1_12(challenger_dataset)
        elif resolution == "one_degree":
            return _glorys_reanalysis_dataset_1_degree(challenger_dataset)
        else:
            raise ValueError(f"Unsupported resolution: {resolution}")

    reference_dataset = with_remote_http_retries("GLORYS reference dataset open", open_dataset)
    _GLORYS_REANALYSIS_DATASET_CACHE[cache_key] = reference_dataset
    return reference_dataset


def open_glorys_twelfth_degree_reanalysis(first_day: str, last_day: str) -> Dataset:
    return copernicusmarine.open_dataset(
        dataset_id=GLORYS_TWELFTH_DEGREE_DATASET_IDENTIFIER,
        variables=[
            StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value,
            StandardVariable.SEA_WATER_SALINITY.value,
            StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value,
        ],
        start_datetime=f"{first_day}T00:00:00",
        end_datetime=f"{last_day}T00:00:00",
    )


def glorys_reanalysis() -> Dataset:
    return open_glorys_twelfth_degree_reanalysis(BENCHMARK_FIRST_DAY, BENCHMARK_LAST_DAY)
