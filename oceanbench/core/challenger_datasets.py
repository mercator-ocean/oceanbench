# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
This module exposes the challenger datasets evaluated in the benchmark.
"""

import xarray
from datetime import datetime, timedelta
from collections.abc import Callable

from oceanbench.core.datetime_utils import generate_dates
from oceanbench.core.start_date_selection import selected_first_day_datetimes
from oceanbench.core.dataset_utils import FIELD_CHUNKS, LEAD_DAYS_COUNT
from oceanbench.core.remote_http import (
    open_remote_multizarr,
    open_remote_zarr,
    remote_zarr_store,
    require_remote_dataset_dimensions,
)
from oceanbench.core.runtime_configuration import current_runtime_configuration
from oceanbench.core.weekly_stage import maybe_stage_weekly_dataset
from oceanbench.core.interpolate import interpolate_1_degree

_CLOUDFERRO_ML_FORECASTS_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/ml-forecast-outputs"
_CLOUDFERRO_BASELINE_FORECASTS_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/baseline-forecasts"
_GLO12_FORECASTS_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/additionnal-data/GLO12"
_GLO12_FORECAST_VARIABLE_NAMES = ["so", "thetao", "uo", "vo", "zos"]
_GLO36V1_LEAD_DAYS_COUNT = 7
_LANGYA_LEAD_DAYS_COUNT = 7


def _default_first_day_datetimes() -> list[datetime]:
    return generate_dates("2024-01-03", "2024-12-25", 7)


def glo12(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    first_day_datetimes = _resolved_first_day_datetimes(first_day_datetimes)

    return maybe_stage_weekly_dataset(
        stage_key="challenger",
        dataset_kind="challenger",
        dataset_name="glo12",
        first_day_datetimes=first_day_datetimes,
        lead_days_count=LEAD_DAYS_COUNT,
        open_week_dataset=_open_glo12_forecast_week,
        open_remote_dataset=lambda: _remote_glo12_dataset(first_day_datetimes),
        attach_source_metadata_when_not_staged=current_runtime_configuration().has_local_stage(),
    )


def glo12_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(glo12(first_day_datetimes))


def _glo12_dataset_path(start_datetime: datetime) -> str:
    run_date_string = (start_datetime + timedelta(days=1)).strftime("%Y%m%d")
    return f"{_GLO12_FORECASTS_URL}/glo12_rg_1d-m_fcst_R{run_date_string}.zarr"


def _open_glo12_forecast_week(first_day_datetime: datetime) -> xarray.Dataset:
    forecast_url = _glo12_dataset_path(first_day_datetime)
    forecast_week_dataset = xarray.merge(
        [
            xarray.open_zarr(
                remote_zarr_store(forecast_url), group=variable_name, consolidated=True, chunks=FIELD_CHUNKS
            )[[variable_name]]
            for variable_name in _GLO12_FORECAST_VARIABLE_NAMES
        ]
    ).isel(time=slice(0, LEAD_DAYS_COUNT))
    return _prepared_challenger_week_dataset(forecast_week_dataset, "glo12 challenger dataset open")


def _remote_glo12_dataset(first_day_datetimes: list[datetime]) -> xarray.Dataset:
    return xarray.concat(
        [_open_glo12_forecast_week(first_day_datetime) for first_day_datetime in first_day_datetimes],
        dim="first_day_datetime",
    ).assign({"first_day_datetime": first_day_datetimes})


def glo36v1(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    resolved_first_day_datetimes = selected_first_day_datetimes(
        first_day_datetimes if first_day_datetimes is not None else generate_dates("2023-01-04", "2023-12-27", 7)
    )

    return maybe_stage_weekly_dataset(
        stage_key="challenger",
        dataset_kind="challenger",
        dataset_name="glo36v1",
        first_day_datetimes=resolved_first_day_datetimes,
        lead_days_count=_GLO36V1_LEAD_DAYS_COUNT,
        open_week_dataset=_open_glo36v1_forecast_week,
        open_remote_dataset=lambda: _remote_glo36v1_dataset(resolved_first_day_datetimes),
        attach_source_metadata_when_not_staged=current_runtime_configuration().has_local_stage(),
    )


def _glo36v1_dataset_path(start_datetime: datetime) -> str:
    return f"https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/glo36v1/{start_datetime.strftime('%Y%m%d')}.zarr"


def _open_glo36v1_forecast_week(first_day_datetime: datetime) -> xarray.Dataset:
    return open_remote_zarr(
        _glo36v1_dataset_path(first_day_datetime),
        chunks="auto",
    ).rename({"lat": "latitude", "lon": "longitude"})


def _remote_glo36v1_dataset(first_day_datetimes: list[datetime]) -> xarray.Dataset:
    return (
        open_remote_multizarr(
            list(map(_glo36v1_dataset_path, first_day_datetimes)),
            combine="nested",
            concat_dim="first_day_datetime",
            parallel=True,
        )
        .rename({"lat": "latitude", "lon": "longitude"})
        .assign({"first_day_datetime": first_day_datetimes})
    )


def glonet(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(
        _glonet_dataset_path, first_day_datetimes=first_day_datetimes
    )


def glonet_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(glonet(first_day_datetimes))


def _glonet_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_CLOUDFERRO_ML_FORECASTS_URL}/glonet/{start_datetime_string}.zarr"


def xihe(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(_xihe_dataset_path, first_day_datetimes=first_day_datetimes)


def xihe_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(xihe(first_day_datetimes))


def _xihe_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_CLOUDFERRO_ML_FORECASTS_URL}/xihe/{start_datetime_string}.zarr"


def wenhai(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(
        _wenhai_dataset_path, first_day_datetimes=first_day_datetimes
    )


def wenhai_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(wenhai(first_day_datetimes))


def _wenhai_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_CLOUDFERRO_ML_FORECASTS_URL}/wenhai/v2/{start_datetime_string}.zarr"


def langya(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(
        _langya_dataset_path,
        first_day_datetimes=first_day_datetimes,
        lead_days_count=_LANGYA_LEAD_DAYS_COUNT,
    )


def langya_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(langya(first_day_datetimes))


def _langya_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_CLOUDFERRO_ML_FORECASTS_URL}/langya/v2/{start_datetime_string}.zarr"


def glo12_persistence(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(
        _glo12_persistence_dataset_path, first_day_datetimes=first_day_datetimes
    )


def glo12_persistence_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(glo12_persistence(first_day_datetimes))


def _glo12_persistence_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_CLOUDFERRO_BASELINE_FORECASTS_URL}/persistence/{start_datetime_string}.zarr"


def hclimrep(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(
        _hclimrep_dataset_path, first_day_datetimes=first_day_datetimes
    )


def hclimrep_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return interpolate_1_degree(hclimrep(first_day_datetimes))


def _hclimrep_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_CLOUDFERRO_ML_FORECASTS_URL}/hclimrep/v2/{start_datetime_string}.zarr"


# Test branch only: dev challengers read from dev prefixes of the bucket, 9 lead days per start. The same model with
# five input sets: the Argo grey list of 2025-06-29 (glow_nextgen_sstl), no grey list, the strictly real-time floor
# (glow_nextgen_sstl_floor), the floor with sea level lag files picked by age minus the 1-day margin
# (glow_nextgen_sstl_best), the same plus as-issued CryoSat-2 and Jason-3 tracks from GLO12 production archives
# (glow_nextgen_sstl_best_g), and sea level tracks read as in training, not a real-time result
# (glow_nextgen_sstl_ceiling). glow_nextgen_base2 is another network, trained twice as long, with unsmoothed satellite
# SST as input, run with the inputs of glow_nextgen_sstl_best. nextgen_base2_nolate is glow_nextgen_base2 less the Argo
# profiles not yet on the Argo data centre at the start date. nextgen_base2_pack52v2 is the network of
# glow_nextgen_base2 fed from the as-issued 2024 observation pack. nextgen_n1 is another network of the same
# architecture, trained 2013-2022 with cleaned float targets and real float arrival dates, fed from the same pack, with
# 10 lead days per start.
_GLOW_NEXTGEN_SSTL_DEV_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev"
_GLOW_NEXTGEN_SSTL_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-sstl-ob2024"
_GLOW_NEXTGEN_SSTL_FLOOR_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-sstl-ob2024-f"
_GLOW_NEXTGEN_SSTL_BEST_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-sstl-ob2024-e"
_GLOW_NEXTGEN_SSTL_BEST_G_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-sstl-ob2024-g"
_GLOW_NEXTGEN_SSTL_CEILING_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-sstl-ob2024-u"
_GLOW_NEXTGEN_BASE2_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-base2-ob2024"
_NEXTGEN_BASE2_NOLATE_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-base2-nolate-ob2024"
_NEXTGEN_BASE2_PACK52V2_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-base2-pack52v2-ob2024"
_NEXTGEN_N1_URL = f"{_GLOW_NEXTGEN_SSTL_DEV_URL}/julien-n1-ob2024-d10"
_GLOW_NEXTGEN_SSTL_LEAD_DAYS_COUNT = 9


def _glow_nextgen_sstl_variant(
    forecast_zarr_path_from_start_datetime: Callable[[datetime], str],
    first_day_datetimes: list[datetime] | None,
    lead_days_count: int = _GLOW_NEXTGEN_SSTL_LEAD_DAYS_COUNT,
) -> xarray.Dataset:
    return _open_multizarr_forecasts_as_challenger_dataset(
        forecast_zarr_path_from_start_datetime,
        first_day_datetimes=first_day_datetimes,
        lead_days_count=lead_days_count,
    ).rename({"lat": "latitude", "lon": "longitude"})


def glow_nextgen_sstl(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_glow_nextgen_sstl_dataset_path, first_day_datetimes)


def _glow_nextgen_sstl_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_GLOW_NEXTGEN_SSTL_URL}/{start_datetime_string}.zarr"


def glow_nextgen_sstl_floor(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_glow_nextgen_sstl_floor_dataset_path, first_day_datetimes)


def _glow_nextgen_sstl_floor_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_GLOW_NEXTGEN_SSTL_FLOOR_URL}/{start_datetime_string}.zarr"


def glow_nextgen_sstl_best(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_glow_nextgen_sstl_best_dataset_path, first_day_datetimes)


def _glow_nextgen_sstl_best_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_GLOW_NEXTGEN_SSTL_BEST_URL}/{start_datetime_string}.zarr"


def glow_nextgen_sstl_best_g(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_glow_nextgen_sstl_best_g_dataset_path, first_day_datetimes)


def _glow_nextgen_sstl_best_g_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_GLOW_NEXTGEN_SSTL_BEST_G_URL}/{start_datetime_string}.zarr"


def glow_nextgen_sstl_ceiling(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_glow_nextgen_sstl_ceiling_dataset_path, first_day_datetimes)


def _glow_nextgen_sstl_ceiling_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_GLOW_NEXTGEN_SSTL_CEILING_URL}/{start_datetime_string}.zarr"


def glow_nextgen_base2(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_glow_nextgen_base2_dataset_path, first_day_datetimes)


def _glow_nextgen_base2_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_GLOW_NEXTGEN_BASE2_URL}/{start_datetime_string}.zarr"


def nextgen_base2_nolate(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_nextgen_base2_nolate_dataset_path, first_day_datetimes)


def _nextgen_base2_nolate_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_NEXTGEN_BASE2_NOLATE_URL}/{start_datetime_string}.zarr"


def nextgen_base2_pack52v2(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_nextgen_base2_pack52v2_dataset_path, first_day_datetimes)


def _nextgen_base2_pack52v2_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_NEXTGEN_BASE2_PACK52V2_URL}/{start_datetime_string}.zarr"


def nextgen_n1(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    return _glow_nextgen_sstl_variant(_nextgen_n1_dataset_path, first_day_datetimes, LEAD_DAYS_COUNT)


def _nextgen_n1_dataset_path(start_datetime: datetime) -> str:
    start_datetime_string = start_datetime.strftime("%Y%m%d")
    return f"{_NEXTGEN_N1_URL}/{start_datetime_string}.zarr"


def _challenger_dataset_name(forecast_zarr_path_from_start_datetime: Callable[[datetime], str]) -> str:
    return forecast_zarr_path_from_start_datetime.__name__.removeprefix("_").replace("_dataset_path", "")


def _resolved_first_day_datetimes(first_day_datetimes: list[datetime] | None) -> list[datetime]:
    return selected_first_day_datetimes(
        first_day_datetimes if first_day_datetimes is not None else _default_first_day_datetimes()
    )


def _prepared_challenger_week_dataset(
    dataset: xarray.Dataset,
    operation_name: str,
) -> xarray.Dataset:
    challenger_week_dataset = require_remote_dataset_dimensions(dataset, ["time"], operation_name)
    week_lead_days_count = challenger_week_dataset.sizes["time"]
    return challenger_week_dataset.rename({"time": "lead_day_index"}).assign_coords(
        {"lead_day_index": range(week_lead_days_count)}
    )


# The 1/12 degree challengers stored in small tiles (256 x 512 for LangYa, WenHai and XiHe) are opened like the GLO12
# forecasts and the references, one dask chunk per horizontal field, so their chunks align with the references.
_FIELD_CHUNKED_CHALLENGERS = frozenset(
    {_langya_dataset_path, _wenhai_dataset_path, _xihe_dataset_path, _glo12_persistence_dataset_path}
)


def _field_chunks(forecast_zarr_path_from_start_datetime: Callable[[datetime], str]) -> dict | None:
    return FIELD_CHUNKS if forecast_zarr_path_from_start_datetime in _FIELD_CHUNKED_CHALLENGERS else None


def _opened_challenger_week_dataset(
    forecast_zarr_path_from_start_datetime: Callable[[datetime], str],
    first_day_datetime: datetime,
) -> xarray.Dataset:
    return open_remote_zarr(
        forecast_zarr_path_from_start_datetime(first_day_datetime),
        chunks=_field_chunks(forecast_zarr_path_from_start_datetime) or "auto",
    )


def _remote_multizarr_forecasts_as_challenger_dataset(
    dataset_name: str,
    forecast_zarr_path_from_start_datetime: Callable[[datetime], str],
    first_day_datetimes: list[datetime],
) -> xarray.Dataset:
    challenger_dataset: xarray.Dataset = open_remote_multizarr(
        list(map(forecast_zarr_path_from_start_datetime, first_day_datetimes)),
        chunks=_field_chunks(forecast_zarr_path_from_start_datetime),
        preprocess=lambda dataset: _prepared_challenger_week_dataset(
            dataset,
            f"{dataset_name} challenger dataset open",
        ),
        combine="nested",
        concat_dim="first_day_datetime",
        parallel=False,
    ).assign({"first_day_datetime": first_day_datetimes})
    return challenger_dataset


def _open_multizarr_forecasts_as_challenger_dataset(
    forecast_zarr_path_from_start_datetime: Callable[[datetime], str],
    *,
    first_day_datetimes: list[datetime] | None = None,
    lead_days_count: int = LEAD_DAYS_COUNT,
) -> xarray.Dataset:
    resolved_first_day_datetimes = _resolved_first_day_datetimes(first_day_datetimes)
    dataset_name = _challenger_dataset_name(forecast_zarr_path_from_start_datetime)

    return maybe_stage_weekly_dataset(
        stage_key="challenger",
        dataset_kind="challenger",
        dataset_name=dataset_name,
        first_day_datetimes=resolved_first_day_datetimes,
        lead_days_count=lead_days_count,
        open_week_dataset=lambda first_day_datetime: _prepared_challenger_week_dataset(
            _opened_challenger_week_dataset(
                forecast_zarr_path_from_start_datetime,
                first_day_datetime,
            ),
            f"{dataset_name} challenger dataset open",
        ),
        open_remote_dataset=lambda: _remote_multizarr_forecasts_as_challenger_dataset(
            dataset_name,
            forecast_zarr_path_from_start_datetime,
            resolved_first_day_datetimes,
        ),
        attach_source_metadata_when_not_staged=current_runtime_configuration().has_local_stage(),
    )
