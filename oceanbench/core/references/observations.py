# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import datetime
import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy
import pandas
from xarray import Dataset, open_dataset

from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.datetime_utils import generate_dates
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.local_stage import (
    local_stage_directory,
    open_or_create_local_stage_dataset,
    should_stage_locally,
    write_dataset_to_local_stage,
)
from oceanbench.core.remote_http import (
    IncompleteRemoteDatasetError,
    open_remote_multizarr,
    open_remote_zarr,
    require_remote_dataset_dimensions,
)

OBSERVATIONS_FIRST_AVAILABLE_DATE = numpy.datetime64("2024-01-01")
LOCAL_STAGE_OBSERVATIONS_KEY = "observations"
_OBSERVATION_FILE_DAYS_AFTER_OBSERVATION_DAY = 1
OBSERVATIONS_STAGE_VERSION = "v8"
OBSERVATIONS_BASIS_VERSION_ATTRIBUTE = "obs_basis_version"
EXPECTED_OBSERVATIONS_BASIS_VERSION = "2024-v5.0.0"
OBSERVATIONS_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/observations2024-v5"
_CLIMATOLOGY_AT_OBSERVATIONS_URL = (
    "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/climatology-at-observations2024-v5"
)
OBSERVED_VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
    Variable.SEA_WATER_SALINITY,
    Variable.EASTWARD_SEA_WATER_VELOCITY,
    Variable.NORTHWARD_SEA_WATER_VELOCITY,
]
_SOURCE_OBSERVATION_DIMENSION = "obs"
OBSERVED_PLACE_KEYS = [Dimension.TIME.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()]
_ARGO_PROFILE_TYPE = 1
_OBSERVATION_TYPE_NAMES = {_ARGO_PROFILE_TYPE: "argo_profile", 2: "drifter_sst", 3: "drifter_current", 4: "sla"}

logger = logging.getLogger(__name__)


class ObservationDataUnavailableError(ValueError):
    pass


class ObservationBasisVersionError(ValueError):
    pass


def _mean_dynamic_topography_zarr_url(resolution: str) -> str:
    if resolution == "twelfth_degree":
        return "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/GLO12_MDT/GLO-MFC_001_024_mdt.zarr"
    if resolution == "quarter_degree":
        return "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/GLO12_MDT/GLO-MFC_001_024_mdt_025deg.zarr"
    if resolution == "one_degree":
        return "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/GLO12_MDT/GLO-MFC_001_024_mdt_1_deg.zarr"
    raise ValueError(f"Unsupported resolution : {resolution}.")


def _mean_dynamic_topography_stage_path(resolution: str) -> Path:
    return local_stage_directory() / f"class4-mean-dynamic-topography-2024-glo12-{resolution}.zarr"


def _open_staged_mean_dynamic_topography_dataset(stage_path: Path) -> Dataset:
    return open_dataset(stage_path, engine="zarr")


def _build_staged_mean_dynamic_topography_dataset(
    mean_dynamic_topography_url: str,
    stage_path: Path,
) -> None:
    mean_dynamic_topography_dataset = open_remote_zarr(
        mean_dynamic_topography_url,
        chunks="auto",
        consolidated=True,
    )
    try:
        write_dataset_to_local_stage(mean_dynamic_topography_dataset, stage_path)
    finally:
        mean_dynamic_topography_dataset.close()


def load_mean_dynamic_topography(resolution: str) -> Dataset:
    def open_mean_dynamic_topography_dataset() -> Dataset:
        mean_dynamic_topography_url = _mean_dynamic_topography_zarr_url(resolution)
        if not should_stage_locally(LOCAL_STAGE_OBSERVATIONS_KEY):
            return open_remote_zarr(
                mean_dynamic_topography_url,
                chunks="auto",
                consolidated=True,
            )
        local_stage_path = _mean_dynamic_topography_stage_path(resolution)
        return open_or_create_local_stage_dataset(
            local_stage_path,
            open_staged_dataset=_open_staged_mean_dynamic_topography_dataset,
            build_stage=lambda stage_path: _build_staged_mean_dynamic_topography_dataset(
                mean_dynamic_topography_url,
                stage_path,
            ),
        )

    dataset = open_mean_dynamic_topography_dataset()
    dataset = rename_dataset_with_standard_names(dataset)
    return dataset[Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()]


def observation_path(day_datetime: numpy.datetime64) -> str:
    day_string = pandas.Timestamp(day_datetime).strftime("%Y%m%d")
    return f"{OBSERVATIONS_URL}/{day_string}.zarr"


def climatology_path(day_datetime: numpy.datetime64) -> str:
    day_string = pandas.Timestamp(day_datetime).strftime("%Y%m%d")
    return f"{_CLIMATOLOGY_AT_OBSERVATIONS_URL}/{day_string}.zarr"


def climatology_variable_key(variable_key: str) -> str:
    return f"{variable_key}_climatology"


def _with_climatology(observations_dataset: Dataset, observation_days: numpy.ndarray) -> Dataset:
    try:
        climatology_dataset = open_remote_multizarr(
            list(map(climatology_path, observation_days)),
            parallel=False,
            concat_dim=_SOURCE_OBSERVATION_DIMENSION,
            combine="nested",
            preprocess=_require_observation_basis_version,
        )
    except FileNotFoundError:
        logger.warning("No Taylor diagram statistics, a file is missing in %s", _CLIMATOLOGY_AT_OBSERVATIONS_URL)
        return observations_dataset
    return observations_dataset.assign(climatology_dataset.data_vars)


def observation_platforms(day_datetime: numpy.datetime64) -> pandas.DataFrame:
    """
    The platform and the instrument behind each time and place of one daily observation file, for each variable.

    The scores do not need them, so they are read apart from the observations.
    """
    source_keys = ["obs_type", "platform_code", "platform_source", "sla_mission"]
    with open_remote_zarr(observation_path(day_datetime), decode_cf=False) as day_dataset:
        consumed_dataset = _require_observation_basis_version(day_dataset)[
            [*_consumed_observation_variable_keys(), *source_keys]
        ].load()
    observed = pandas.DataFrame({key: consumed_dataset[key].values for key in OBSERVED_PLACE_KEYS})
    observed[Dimension.TIME.key()] = pandas.to_datetime(observed[Dimension.TIME.key()])
    sources = pandas.DataFrame({key: consumed_dataset[key].values for key in source_keys})
    details = sources["platform_source"].where(sources["obs_type"] == _ARGO_PROFILE_TYPE, sources["sla_mission"])
    instruments = (sources["obs_type"].map(_OBSERVATION_TYPE_NAMES) + " " + details).str.strip()
    described = observed.assign(platform=sources["platform_code"], instrument=instruments)
    return pandas.concat(
        [
            described[numpy.isfinite(consumed_dataset[variable_key].values)]
            .drop_duplicates(OBSERVED_PLACE_KEYS)
            .assign(variable=variable_key)
            for variable_key in map(Variable.key, OBSERVED_VARIABLES)
        ],
        ignore_index=True,
    ).astype({"platform": "category", "instrument": "category", "variable": "category"})


def _require_observation_basis_version(day_observations_dataset: Dataset) -> Dataset:
    found_basis_version = day_observations_dataset.attrs.get(OBSERVATIONS_BASIS_VERSION_ATTRIBUTE)
    if found_basis_version != EXPECTED_OBSERVATIONS_BASIS_VERSION:
        raise ObservationBasisVersionError(
            "Observation day store was built on an unexpected basis version. "
            f"Expected {OBSERVATIONS_BASIS_VERSION_ATTRIBUTE}={EXPECTED_OBSERVATIONS_BASIS_VERSION!r}, "
            f"found {found_basis_version!r}."
        )
    return day_observations_dataset


def _consumed_observation_variable_keys() -> list[str]:
    return [
        Dimension.TIME.key(),
        Dimension.DEPTH.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
        *(variable.key() for variable in OBSERVED_VARIABLES),
    ]


def _select_consumed_observation_variables(day_observations_dataset: Dataset) -> Dataset:
    consumed_variable_keys = _consumed_observation_variable_keys()
    missing_variable_keys = [
        variable_key
        for variable_key in consumed_variable_keys
        if variable_key not in day_observations_dataset.variables
    ]
    if missing_variable_keys:
        raise IncompleteRemoteDatasetError(
            f"Remote dataset opened without expected variables {missing_variable_keys} "
            "during observation dataset open. "
            f"Available variables: {sorted(day_observations_dataset.variables)}"
        )
    return day_observations_dataset[consumed_variable_keys]


def _prepare_day_observations_dataset(day_observations_dataset: Dataset) -> Dataset:
    return _select_consumed_observation_variables(
        _require_observation_basis_version(day_observations_dataset),
    )


def _assign_standard_names(observations_dataset: Dataset) -> Dataset:
    standard_name_keys = [
        *(variable.key() for variable in OBSERVED_VARIABLES),
        Dimension.TIME.key(),
        Dimension.DEPTH.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
    ]
    for standard_name_key in standard_name_keys:
        observations_dataset[standard_name_key].attrs["standard_name"] = standard_name_key
    return observations_dataset


def _should_stage_observations_locally() -> bool:
    return should_stage_locally(LOCAL_STAGE_OBSERVATIONS_KEY)


def _observations_stage_path(
    first_day_timestamps: pandas.DatetimeIndex,
    first_day_start: str,
    last_day_end: str,
    lead_days_count: int,
) -> Path:
    first_day_payload = ",".join(first_day_timestamps.sort_values().strftime("%Y-%m-%dT%H:%M:%S"))
    first_day_hash = hashlib.sha256(first_day_payload.encode("ascii")).hexdigest()[:12]
    return local_stage_directory() / (
        f"observations-{OBSERVATIONS_STAGE_VERSION}-"
        f"{first_day_start.replace('-', '')}-{last_day_end.replace('-', '')}-{lead_days_count}d-"
        f"{len(first_day_timestamps)}starts-{first_day_hash}.zarr"
    )


def _open_staged_observations_dataset(stage_path: Path) -> Dataset:
    return open_dataset(stage_path, engine="zarr")


def _build_staged_observations_dataset(
    stage_path: Path,
    observation_days: numpy.ndarray,
    first_day_timestamps: pandas.DatetimeIndex,
    first_day_datetimes: numpy.ndarray,
    lead_days_count: int,
) -> None:
    observations_dataset = _selected_observations_dataset(
        observation_days=observation_days,
        first_day_timestamps=first_day_timestamps,
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
    )
    try:
        write_dataset_to_local_stage(
            observations_dataset,
            stage_path,
            load_before_write=True,
            clear_chunk_encoding=True,
        )
    finally:
        observations_dataset.close()


def _forecast_observation_matches(
    observation_datetimes: pandas.DatetimeIndex,
    first_day_timestamps: pandas.DatetimeIndex,
    lead_days_count: int,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    observation_values = observation_datetimes.values
    selected_observation_chunks = []
    selected_run_chunks = []
    for run_index, first_day_timestamp in enumerate(first_day_timestamps):
        first_valid_datetime = first_day_timestamp.to_datetime64()
        end_datetime_exclusive = (first_day_timestamp + pandas.Timedelta(days=lead_days_count)).to_datetime64()
        selected_observation_indices = numpy.flatnonzero(
            (observation_values >= first_valid_datetime) & (observation_values < end_datetime_exclusive)
        )
        if selected_observation_indices.size == 0:
            continue
        selected_observation_chunks.append(selected_observation_indices)
        selected_run_chunks.append(numpy.full(selected_observation_indices.size, run_index, dtype=numpy.intp))

    if not selected_observation_chunks:
        return numpy.array([], dtype=numpy.intp), numpy.array([], dtype=numpy.intp)
    return numpy.concatenate(selected_observation_chunks), numpy.concatenate(selected_run_chunks)


def _selected_observations_dataset(
    observation_days: numpy.ndarray,
    first_day_timestamps: pandas.DatetimeIndex,
    first_day_datetimes: numpy.ndarray,
    lead_days_count: int,
) -> Dataset:
    time_key = Dimension.TIME.key()
    observation_dimension_key = "observations"
    first_day_datetime_key = Dimension.FIRST_DAY_DATETIME.key()

    observations_dataset = open_remote_multizarr(
        list(map(observation_path, observation_days)),
        decode_cf=False,
        parallel=False,
        concat_dim=_SOURCE_OBSERVATION_DIMENSION,
        combine="nested",
        preprocess=_prepare_day_observations_dataset,
    )
    observations_dataset = require_remote_dataset_dimensions(
        observations_dataset,
        [_SOURCE_OBSERVATION_DIMENSION],
        "observation dataset open",
    )
    if time_key not in observations_dataset.variables:
        raise IncompleteRemoteDatasetError(
            f"Remote dataset opened without expected variable {time_key!r} during observation dataset open. "
            f"Available variables: {sorted(observations_dataset.variables)}"
        )
    observations_dataset = _with_climatology(observations_dataset, observation_days)
    # Each variable would download them again. The observations of one start date fit in memory.
    if len(first_day_datetimes) == 1:
        observations_dataset = observations_dataset.load()
    observations_dataset = observations_dataset.rename({_SOURCE_OBSERVATION_DIMENSION: observation_dimension_key})
    observations_dataset = _assign_standard_names(observations_dataset)

    observation_datetimes = pandas.DatetimeIndex(observations_dataset[time_key].values)
    observations_dataset = observations_dataset.assign_coords(
        {time_key: (observation_dimension_key, observation_datetimes)}
    )

    selected_observation_indices, selected_run_indices = _forecast_observation_matches(
        observation_datetimes,
        first_day_timestamps,
        lead_days_count,
    )
    selected_first_day_coord = first_day_datetimes[selected_run_indices]

    return observations_dataset.isel({observation_dimension_key: selected_observation_indices}).assign_coords(
        {
            first_day_datetime_key: (
                (observation_dimension_key,),
                selected_first_day_coord,
            )
        }
    )


def _require_available_observations(first_day_datetimes: numpy.ndarray) -> None:
    first_challenger_day = first_day_datetimes.astype("datetime64[D]").min()
    if first_challenger_day < OBSERVATIONS_FIRST_AVAILABLE_DATE:
        first_challenger_day_string = pandas.Timestamp(first_challenger_day).strftime("%Y-%m-%d")
        first_available_day_string = pandas.Timestamp(OBSERVATIONS_FIRST_AVAILABLE_DATE).strftime("%Y-%m-%d")
        raise ObservationDataUnavailableError(
            "Observation-based Class IV scores were not computed for this challenger. "
            f"Observation data is available from {first_available_day_string}, "
            f"while challenger first_day_datetime starts on {first_challenger_day_string}."
        )


def has_increasing_start_dates(challenger_dataset: Dataset) -> bool:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    return first_day_datetimes.ndim == 1 and bool((first_day_datetimes[1:] > first_day_datetimes[:-1]).all())


def observations_by_start(
    challenger_dataset: Dataset, last_start_date: datetime.date | None = None
) -> Iterator[Dataset]:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()]
    _require_available_observations(first_day_datetimes.values)
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    last_observation_day = _last_forecast_day(first_day_datetimes.values.max(), lead_days_count)
    if last_start_date is not None:
        whole_last_observation_day = _last_forecast_day(numpy.datetime64(last_start_date), lead_days_count)
        if whole_last_observation_day.normalize() < last_observation_day.normalize():
            raise ValueError(f"The last start date {last_start_date} is before start dates of the challenger")
        last_observation_day = whole_last_observation_day
    return (
        _observations(
            first_day_datetimes.values[[start_index]],
            lead_days_count,
            min(
                _last_forecast_day(first_day_datetimes.values[start_index], lead_days_count)
                + pandas.Timedelta(days=_OBSERVATION_FILE_DAYS_AFTER_OBSERVATION_DAY),
                last_observation_day,
            ),
        )
        for start_index in range(first_day_datetimes.size)
    )


def observations(challenger_dataset: Dataset) -> Dataset:
    first_day_datetimes = challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    _require_available_observations(first_day_datetimes)
    return _observations(
        first_day_datetimes, lead_days_count, _last_forecast_day(first_day_datetimes.max(), lead_days_count)
    )


def _last_forecast_day(first_day_datetime: numpy.datetime64, lead_days_count: int) -> pandas.Timestamp:
    return pandas.Timestamp(first_day_datetime) + pandas.Timedelta(days=lead_days_count - 1)


def _observations(
    first_day_datetimes: numpy.ndarray,
    lead_days_count: int,
    last_observation_day: pandas.Timestamp,
) -> Dataset:
    first_day_timestamps = pandas.to_datetime(first_day_datetimes)
    first_day_start = first_day_timestamps.min().strftime("%Y-%m-%d")
    last_day_end = last_observation_day.strftime("%Y-%m-%d")
    observation_days = numpy.array(generate_dates(first_day_start, last_day_end, 1), dtype="datetime64[D]")
    local_stage_path = _observations_stage_path(first_day_timestamps, first_day_start, last_day_end, lead_days_count)

    def open_selected_observations() -> Dataset:
        if not _should_stage_observations_locally():
            return _selected_observations_dataset(
                observation_days=observation_days,
                first_day_timestamps=first_day_timestamps,
                first_day_datetimes=first_day_datetimes,
                lead_days_count=lead_days_count,
            )
        return open_or_create_local_stage_dataset(
            local_stage_path,
            open_staged_dataset=_open_staged_observations_dataset,
            build_stage=lambda stage_path: _build_staged_observations_dataset(
                stage_path,
                observation_days=observation_days,
                first_day_timestamps=first_day_timestamps,
                first_day_datetimes=first_day_datetimes,
                lead_days_count=lead_days_count,
            ),
        )

    return open_selected_observations()
