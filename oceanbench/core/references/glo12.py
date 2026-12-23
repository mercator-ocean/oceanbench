# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from datetime import datetime
import numpy
import pandas
from xarray import Dataset, merge, concat
import logging
from oceanbench.core.cloudferro import cloudferro_public_url
from oceanbench.core.dataset_utils import Dimension, chunked_by_field
from oceanbench.core.resolution import get_dataset_resolution
import copernicusmarine
from oceanbench.core.climate_forecast_standard_names import StandardVariable
from oceanbench.core.reference_depths import (
    reference_depth_grid_stage_variant,
    with_reference_depth_grid_metadata,
)
from oceanbench.core.remote_http import open_remote_multizarr, open_remote_zarr
from oceanbench.core.weekly_stage import maybe_stage_weekly_dataset, prepare_reference_week_dataset

logger = logging.getLogger("copernicusmarine")
logger.setLevel(level=logging.WARNING)

_GLO12_ANALYSIS_DATASET_CACHE: dict[int, Dataset] = {}
_CLOUDFERRO_REFERENCE_YEARS = (2025,)


def _use_cloudferro_reference(first_day_datetime: numpy.datetime64) -> bool:
    return pandas.Timestamp(first_day_datetime).year in _CLOUDFERRO_REFERENCE_YEARS


def _cloudferro_reference_path(
    reference_name: str, first_day_datetime: numpy.datetime64, version: str | None = None
) -> str:
    first_day = pandas.Timestamp(first_day_datetime)
    version_suffix = "" if version is None else f"_{version}"
    return cloudferro_public_url(
        "references",
        f"{reference_name}_{first_day.year}{version_suffix}",
        f"{first_day.strftime('%Y%m%d')}.zarr",
    )


def _glo12_1_4_path(first_day_datetime: numpy.datetime64) -> str:
    if _use_cloudferro_reference(first_day_datetime):
        return _cloudferro_reference_path("glo14", first_day_datetime, version="v2")
    first_day = datetime.fromisoformat(str(first_day_datetime)).strftime("%Y%m%d")
    return f"https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/glo14/{first_day}.zarr"


def _glo12_1_degree_path(first_day_datetime: numpy.datetime64) -> str:
    if _use_cloudferro_reference(first_day_datetime):
        return _cloudferro_reference_path("glo12_one_degree", first_day_datetime)
    first_day = datetime.fromisoformat(str(first_day_datetime)).strftime("%Y%m%d")
    return f"https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/glo12_1degree_2024_V2/{first_day}.zarr"


def _glo12_analysis_dataset_1_4(challenger_dataset: Dataset) -> Dataset:
    # Quarter and 1 degree references are small per-week zarr stores read with their own chunks: chunk_size_limit=0
    # and chunked_by_field exist for the Copernicus Marine toolbox opening of the 1/12 degree archive (see below).

    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    return maybe_stage_weekly_dataset(
        stage_key="references",
        dataset_kind="reference",
        dataset_name="glo12",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: prepare_reference_week_dataset(
            open_remote_zarr(_glo12_1_4_path(first_day_datetime)),
            lead_days_count=lead_days_count,
            operation_name="GLO12 quarter-degree dataset open",
        ),
        open_remote_dataset=lambda: open_remote_multizarr(
            list(map(_glo12_1_4_path, first_day_datetimes)),
            preprocess=lambda dataset: prepare_reference_week_dataset(
                dataset,
                lead_days_count=lead_days_count,
                operation_name="GLO12 quarter-degree dataset open",
            ),
            combine="nested",
            concat_dim=Dimension.FIRST_DAY_DATETIME.key(),
            parallel=False,
        ).assign({Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes}),
        resolution="quarter_degree",
    )


def _glo12_1_12_path(first_day_datetime, days_count: int, target_depths: numpy.ndarray) -> Dataset:
    first_day = pandas.Timestamp(first_day_datetime).to_pydatetime()

    start_datetime = first_day.strftime("%Y-%m-%dT00:00:00")
    end_datetime = (first_day + pandas.Timedelta(days=days_count - 1)).strftime("%Y-%m-%dT00:00:00")

    # Load each variable separately as the dataset_ids are different. Opened without dask (chunk_size_limit=0):
    # with dask chunks, the toolbox builds the graph of the whole archive for every week opened. The week selected
    # below is chunked alone.

    dataset_temperature = copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m",
        variables=[StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value],
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        chunk_size_limit=0,
    )

    dataset_salinity = copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m",
        variables=[StandardVariable.SEA_WATER_SALINITY.value],
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        chunk_size_limit=0,
    )

    dataset_current = copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m",
        variables=[
            StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value,
            StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value,
        ],
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        chunk_size_limit=0,
    )

    dataset_sea_surface_height = copernicusmarine.open_dataset(
        dataset_id="cmems_mod_glo_phy_anfc_0.083deg_P1D-m",
        variables=[StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value],
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        chunk_size_limit=0,
    )

    dataset_temperature = dataset_temperature.sel(depth=target_depths, method="nearest")
    dataset_salinity = dataset_salinity.sel(depth=target_depths, method="nearest")
    dataset_current = dataset_current.sel(depth=target_depths, method="nearest")

    dataset = merge([dataset_temperature, dataset_salinity, dataset_current, dataset_sea_surface_height])

    return chunked_by_field(dataset)


def _prepare_glo12_1_12_week_dataset(
    first_day_datetime: numpy.datetime64,
    lead_days_count: int,
    target_depths: numpy.ndarray,
) -> Dataset:
    return with_reference_depth_grid_metadata(
        prepare_reference_week_dataset(
            _glo12_1_12_path(first_day_datetime, days_count=lead_days_count, target_depths=target_depths),
            lead_days_count=lead_days_count,
            operation_name="GLO12 twelfth-degree dataset open",
        ),
        target_depths,
    )


def _glo12_analysis_dataset_1_12(challenger_dataset: Dataset) -> Dataset:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]

    target_depths = challenger_dataset[Dimension.DEPTH.key()].values
    stage_variant = reference_depth_grid_stage_variant(target_depths)

    def open_remote_dataset() -> Dataset:
        datasets = []
        for first_day_datetime in first_day_datetimes:
            dataset = _prepare_glo12_1_12_week_dataset(first_day_datetime, lead_days_count, target_depths)
            datasets.append(dataset)

        return concat(datasets, dim=Dimension.FIRST_DAY_DATETIME.key()).assign_coords(
            {Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes}
        )

    return maybe_stage_weekly_dataset(
        stage_key="references",
        dataset_kind="reference",
        dataset_name="glo12",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: _prepare_glo12_1_12_week_dataset(
            first_day_datetime, lead_days_count, target_depths
        ),
        open_remote_dataset=open_remote_dataset,
        resolution="twelfth_degree",
        stage_variant=stage_variant,
    )


def _glo12_analysis_dataset_1_degree(challenger_dataset: Dataset) -> Dataset:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    return maybe_stage_weekly_dataset(
        stage_key="references",
        dataset_kind="reference",
        dataset_name="glo12",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: prepare_reference_week_dataset(
            open_remote_zarr(_glo12_1_degree_path(first_day_datetime)),
            lead_days_count=lead_days_count,
            operation_name="GLO12 one-degree dataset open",
        ),
        open_remote_dataset=lambda: open_remote_multizarr(
            list(map(_glo12_1_degree_path, first_day_datetimes)),
            preprocess=lambda dataset: prepare_reference_week_dataset(
                dataset,
                lead_days_count=lead_days_count,
                operation_name="GLO12 one-degree dataset open",
            ),
            combine="nested",
            concat_dim=Dimension.FIRST_DAY_DATETIME.key(),
            parallel=False,
        ).assign({Dimension.FIRST_DAY_DATETIME.key(): first_day_datetimes}),
        resolution="one_degree",
    )


def glo12_analysis_dataset(challenger_dataset: Dataset) -> Dataset:
    cache_key = id(challenger_dataset)
    cached_dataset = _GLO12_ANALYSIS_DATASET_CACHE.get(cache_key)
    if cached_dataset is not None:
        return cached_dataset

    def open_dataset() -> Dataset:
        resolution = get_dataset_resolution(challenger_dataset)

        if resolution == "quarter_degree":
            return _glo12_analysis_dataset_1_4(challenger_dataset)
        elif resolution == "twelfth_degree":
            return _glo12_analysis_dataset_1_12(challenger_dataset)
        elif resolution == "one_degree":
            return _glo12_analysis_dataset_1_degree(challenger_dataset)
        else:
            raise ValueError(f"Unsupported resolution: {resolution}")

    reference_dataset = open_dataset()
    _GLO12_ANALYSIS_DATASET_CACHE[cache_key] = reference_dataset
    return reference_dataset


_GLO12_ANALYSIS_VARIABLES_BY_DATASET_IDENTIFIER = {
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": [StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value],
    "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m": [StandardVariable.SEA_WATER_SALINITY.value],
    "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m": [
        StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value,
        StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value,
    ],
    "cmems_mod_glo_phy_anfc_0.083deg_P1D-m": [StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value],
}
_BENCHMARK_FIRST_DAY = "2024-01-01"
_BENCHMARK_LAST_DAY = "2024-12-31"


def glo12_analysis() -> Dataset:
    return merge(
        [
            copernicusmarine.open_dataset(
                dataset_id=dataset_identifier,
                variables=variables,
                start_datetime=f"{_BENCHMARK_FIRST_DAY}T00:00:00",
                end_datetime=f"{_BENCHMARK_LAST_DAY}T00:00:00",
            )
            for dataset_identifier, variables in _GLO12_ANALYSIS_VARIABLES_BY_DATASET_IDENTIFIER.items()
        ]
    )
