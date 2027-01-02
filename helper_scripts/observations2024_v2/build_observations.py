#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the OceanBench class-4 observation store, one zarr per UTC day.

The store is a flagged archive: every row that the source files contain is
kept, and rows that fail the default policy are marked qc_keep=0 with their
flags and raw values preserved. The nine scored variables keep the names and
dtypes read by oceanbench/core/references/observations.py; for a
policy-failing row the scored columns are NaN.

The default basis version is 2024-v4.0.0.

Environment variables:
  CF_KEY, CF_SECRET (or AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import functools
import gc
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gsw
import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger("build_observations")

# ============================================================
# POLICY
# ============================================================

POLICY: dict[str, Any] = {
    "policy_version": "v4.0.0",
    # QC flags accepted for a measurement to reach the scored columns.
    # OceanSITES reference table 2: 1 = good_data, 2 = probably_good_data.
    # Every row keeps its raw flag.
    "accepted_qc_flags": [1],
    # Position and time QC flags accepted for any row.
    "accepted_position_qc_flags": [1],
    "accepted_time_qc_flags": [1, 2],
    # Depth QC accepts 7 = nominal_value in addition to good and probably good.
    # Surface drifters (CO_TS_DB) carry DEPH_QC 7 on every level because their
    # depth is a nominal platform depth rather than a measured one, so [1, 2]
    # alone rejects that entire stream.
    "accepted_depth_qc_flags": [1, 2, 7],
    # Current basis: "filtr" uses EWCT_FILTR / NSCT_FILTR (3-day Lanczos,
    # inertial band removed), "raw" uses EWCT / NSCT.
    "current_basis": "filtr",
    # CURRENT_TEST is a 3-digit SAW drogue-loss code. 011 (int 11) and 211
    # mean the drogue is considered missing, so the velocity is surface
    # circulation contaminated by direct wind drag. Those rows are flagged out.
    "drop_undrogued_current_test": [11, 211],
    # The Copernicus files carry a wind slippage estimate (EWCT_WS_FILTR and
    # NSCT_WS_FILTR) at the drogue depth. When True it is subtracted from the
    # scored velocity wherever it is finite.
    "current_wind_slippage_removed": True,
    "current_wind_slippage_source": "uo_ws/vo_ws, subtracted where finite",
    # Rows with unknown drogue status (CURRENT_TEST absent or fill) are kept
    # when this is True.
    "keep_unknown_drogue": True,
    # Absolute bound on sea level anomaly in metres.
    "sla_abs_max_m": 2.0,
    # Rows whose time falls outside the target UTC day are flagged.
    "enforce_day_alignment": True,
    # Duplicate obs_id within a day: keep the first row that passes policy,
    # else the first row seen.
    "dedup_strategy": "first_kept",
    "drifter_temperature_under_sea_ice_max_degc": 2.0,
    "sea_ice_concentration_min_percent": 80.0,
    "sea_ice_datasets": [
        "osisaf_obs-si_glo_phy_sic-north_my_amsr_icdr_P1D-m",
        "osisaf_obs-si_glo_phy_sic-south_my_amsr_icdr_P1D-m",
    ],
    "reject_list": "reject_list.csv",
    "drifter_temperature_woa23_max_standard_deviations": 5.0,
    "woa23_standard_deviation_min_degc": 0.3,
    "woa23_latitude_max_degrees_north": 66.0,
}

# ============================================================
# CONSTANTS
# ============================================================

CLOUDFERRO_ENDPOINT = "https://s3.waw3-1.cloudferro.com"
CLOUDFERRO_REGION = "waw3-1"

SOURCE_BUCKET = "mdl-native-08"
SOURCE_ENDPOINT = CLOUDFERRO_ENDPOINT

CURRENTS_PRODUCT = "INSITU_GLO_PHY_UVASSIM_DISCRETE_NRT_013_054"
CURRENTS_DATASET = "cmems_obs-ins_glo_phy-cur_nrt_drifter-filt-assim_irr_202311"

TS_PRODUCT = "INSITU_GLO_PHY_TSASSIM_DISCRETE_NRT_013_047"
TS_DATASET = "cmems_obs-ins_glo_phy-temp-sal_nrt_assim_irr_202211"

# DUACS L3 my missions. Days of 2024 available per mission, as listed in the
# catalogue on 2026-08-05 by SEALEVEL_GLO_PHY_L3_MY_008_062 with the pattern
# *_1hz_2024*:
#   alg    366  SARAL/AltiKa drifting phase
#   c2n    365  CryoSat-2 new orbit
#   h2b    281  HY-2B, real gaps inside 2024, absent on 2024-06-15
#   s3a    366
#   s3b    366
#   s6a_lr 366  Sentinel-6A low resolution
#   swon   366  SWOT nadir
#
# "al" (SARAL nominal orbit) has zero 2024 files; the drifting phase is served
# under "alg". j3n (Jason-3 interleaved, 366 days) is not included; adding it
# changes the sample by about 18 percent. Missions with zero 2024 coverage:
# al, c2, en, enn, g2, h2a, h2ag, j3, j3g, swonc.
SLA_SATELLITES = {
    "alg": "cmems_obs-sl_glo_phy-ssh_my_alg-l3-duacs_PT1S",
    "c2n": "cmems_obs-sl_glo_phy-ssh_my_c2n-l3-duacs_PT1S",
    "h2b": "cmems_obs-sl_glo_phy-ssh_my_h2b-l3-duacs_PT1S",
    "s3a": "cmems_obs-sl_glo_phy-ssh_my_s3a-l3-duacs_PT1S",
    "s3b": "cmems_obs-sl_glo_phy-ssh_my_s3b-l3-duacs_PT1S",
    "s6a_lr": "cmems_obs-sl_glo_phy-ssh_my_s6a-lr-l3-duacs_PT1S",
    "swon": "cmems_obs-sl_glo_phy-ssh_my_swon-l3-duacs_PT1S",
}

# The same seven satellites in SEALEVEL_GLO_PHY_L3_NRT_008_044, for days that
# the reprocessed product does not reach yet. Two of them differ: SARAL is
# served under "al", and Sentinel-6A only exists in high resolution mode.
# j3g (Jason-3) stays out, as j3n does above.
NEAR_REAL_TIME_SLA_SATELLITES = {
    "al": "cmems_obs-sl_glo_phy-ssh_nrt_al-l3-duacs_PT1S",
    "c2n": "cmems_obs-sl_glo_phy-ssh_nrt_c2n-l3-duacs_PT1S",
    "h2b": "cmems_obs-sl_glo_phy-ssh_nrt_h2b-l3-duacs_PT1S",
    "s3a": "cmems_obs-sl_glo_phy-ssh_nrt_s3a-l3-duacs_PT1S",
    "s3b": "cmems_obs-sl_glo_phy-ssh_nrt_s3b-l3-duacs_PT1S",
    "s6a_hr": "cmems_obs-sl_glo_phy-ssh_nrt_s6a-hr-l3-duacs_PT1S",
    "swon": "cmems_obs-sl_glo_phy-ssh_nrt_swon-l3-duacs_PT1S",
}

WOA23_URL = "https://www.ncei.noaa.gov/data/oceans/woa/WOA23/DATA/temperature/netcdf"
WOA23_MEAN = "t_an"
WOA23_STANDARD_DEVIATION = "t_sd"
WOA23_STANDARD_DEVIATION_WHERE_MISSING = "t_sdo"
WOA23_FILES = {
    WOA23_MEAN: "decav91C0/0.25/woa23_decav91C0_t{month:02d}_04.nc",
    WOA23_STANDARD_DEVIATION: "decav/5.00/woa23_decav_t{month:02d}_5d.nc",
    WOA23_STANDARD_DEVIATION_WHERE_MISSING: "decav91C0/1.00/woa23_decav91C0_t{month:02d}_01.nc",
}
DEFAULT_WOA23_DIR = str(Path(tempfile.gettempdir()) / "woa23")

DEFAULT_TARGET = "s3://oceanbench-bucket/dev/observations2024-v4"
DEFAULT_OBS_BASIS_VERSION = "2024-v4.0.0"
DEFAULT_MIN_SATELLITES = 5
RECENT_DAYS = 183  # about 6 months

# Variable names read by oceanbench/core/references/observations.py.
VAR_DEPTH = "depth"
VAR_LAT = "latitude"
VAR_LON = "longitude"
VAR_TIME = "time"
VAR_ZOS = "sea_surface_height_above_geoid"
VAR_TEMP = "sea_water_potential_temperature"
VAR_SAL = "sea_water_salinity"
VAR_UO = "eastward_sea_water_velocity"
VAR_VO = "northward_sea_water_velocity"

SCORED_MEASUREMENTS = [VAR_ZOS, VAR_TEMP, VAR_SAL, VAR_UO, VAR_VO]

OBS_TYPE_ARGO = 1
OBS_TYPE_DRIFTER_SST = 2
OBS_TYPE_DRIFTER_CURRENT = 3
OBS_TYPE_SLA = 4

DRIFTING_ICE_BUOY_SOURCE = "drifting ice buoy"

SAMPLING_SCHEME = "VERTICAL_SAMPLING_SCHEME"
PRIMARY_SAMPLING = "Primary sampling"

OBS_TYPE_GROUP = {
    OBS_TYPE_ARGO: "ts",
    OBS_TYPE_DRIFTER_SST: "sst",
    OBS_TYPE_DRIFTER_CURRENT: "cur",
    OBS_TYPE_SLA: "sla",
}

QC_MISSING = np.int8(9)
FILL_INT32 = np.int32(-1)

STR_WIDTHS = {
    "obs_id": 96,
    "platform_code": 32,
    # SOURCE carries free text such as "drifting subsurface profiling float".
    "platform_source": 64,
    "sla_mission": 8,
    "qc_reason": 48,
    "data_mode": 1,
}

# Full ordered column set of the intermediate pandas frame.
FLOAT_COLUMNS = [
    VAR_DEPTH,
    VAR_LAT,
    VAR_LON,
    VAR_ZOS,
    VAR_TEMP,
    VAR_SAL,
    VAR_UO,
    VAR_VO,
    "temp_raw",
    "psal_raw",
    "temp_adjusted",
    "psal_adjusted",
    "uo_raw",
    "vo_raw",
    "uo_ws",
    "vo_ws",
    "sla_unfiltered",
]

INT8_COLUMNS = [
    "obs_type",
    "temp_qc",
    "psal_qc",
    "deph_qc",
    "position_qc",
    "time_qc",
    "temp_adjusted_qc",
    "psal_adjusted_qc",
    "uo_qc",
    "vo_qc",
    "ws_type",
    "drogued",
    "sla_flag_keep",
    "qc_keep",
]

INT32_COLUMNS = ["argo_cycle", "current_test"]

STRING_COLUMNS = [
    "obs_id",
    "platform_code",
    "platform_source",
    "data_mode",
    "sla_mission",
    "qc_reason",
]


# ============================================================
# SMALL HELPERS
# ============================================================


def qc_to_int8(values: Any, size: int) -> np.ndarray:
    """Normalise an OceanSITES QC array to int8, 9 for missing.

    Source files use byte flags in the drifter current product and single
    character flags in the temperature and salinity product.
    """
    if values is None:
        return np.full(size, QC_MISSING, dtype=np.int8)
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "U", "O"}:
        flat = arr.astype(str).ravel()
        out = np.full(flat.size, QC_MISSING, dtype=np.int8)
        for i, token in enumerate(flat):
            token = token.strip()
            if token.isdigit():
                out[i] = np.int8(int(token))
        return out.reshape(arr.shape)
    out = np.where(np.isin(arr, list(range(0, 10))), arr, QC_MISSING)
    return out.astype(np.int8)


def _decode_token(value: Any) -> str:
    """One element of a char or string array as text, no stripping yet.

    xarray returns either numpy bytes or an object array of python bytes;
    str() on bytes would give "b'...'".
    """
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", "ignore")
    return str(value)


def char_to_str(values: Any, size: int) -> np.ndarray:
    """Collapse a (N, STRINGxx) char array or a 1-D array to clean strings."""
    if values is None:
        return np.full(size, "", dtype=object)
    arr = np.asarray(values)
    if arr.dtype.kind == "S":
        arr = np.char.decode(arr, "utf-8", "ignore")
    if arr.ndim == 2:
        joined = np.array(
            ["".join(_decode_token(token) for token in row).strip() for row in arr],
            dtype=object,
        )
        return joined
    return np.array([_decode_token(v).strip() for v in arr.ravel()], dtype=object)


def optional(ds: xr.Dataset, name: str):
    return ds[name].values if name in ds.variables else None


def to_datetime_ns(values: Any) -> np.ndarray:
    """Convert a decoded time array to naive UTC datetime64[ns]."""
    series = pd.to_datetime(pd.Series(np.asarray(values).ravel()), utc=True, errors="coerce")
    return series.dt.tz_localize(None).values.astype("datetime64[ns]")


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def package_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for module_name in ["numpy", "pandas", "xarray", "zarr", "s3fs", "copernicusmarine", "gsw"]:
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[module_name] = "not_installed"
    return versions


def empty_frame() -> pd.DataFrame:
    columns = FLOAT_COLUMNS + INT8_COLUMNS + INT32_COLUMNS + STRING_COLUMNS + ["time_ns"]
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in columns})


# ============================================================
# FILESYSTEMS
# ============================================================


def target_storage_options() -> dict[str, Any]:
    key = os.environ.get("CF_KEY") or os.environ.get("AWS_ACCESS_KEY_ID")
    secret = os.environ.get("CF_SECRET") or os.environ.get("AWS_SECRET_ACCESS_KEY")
    if not key or not secret:
        raise SystemExit(
            "missing credentials: set CF_KEY and CF_SECRET (or AWS_ACCESS_KEY_ID "
            "and AWS_SECRET_ACCESS_KEY) in the environment"
        )
    return {
        "key": key,
        "secret": secret,
        "client_kwargs": {
            "endpoint_url": os.environ.get("CF_ENDPOINT", CLOUDFERRO_ENDPOINT),
            "region_name": CLOUDFERRO_REGION,
        },
        "config_kwargs": {
            "s3": {"addressing_style": "path"},
            "max_pool_connections": 64,
            "retries": {"max_attempts": 10},
        },
    }


def is_s3(target: str) -> bool:
    return target.startswith("s3://")


def get_target_fs(target: str):
    if not is_s3(target):
        import fsspec

        return fsspec.filesystem("file"), {}
    import s3fs

    options = target_storage_options()
    return s3fs.S3FileSystem(**options), options


def get_source_fs():
    import s3fs

    return s3fs.S3FileSystem(
        anon=True,
        client_kwargs={"endpoint_url": SOURCE_ENDPOINT, "region_name": CLOUDFERRO_REGION},
        config_kwargs={"s3": {"addressing_style": "path"}, "max_pool_connections": 32},
    )


@functools.cache
def _copernicus_address(dataset_id: str, service_name: str) -> str:
    """Address of a dataset in the Copernicus Marine catalogue. Its files are read there without a login."""
    import copernicusmarine

    catalogue = copernicusmarine.describe(dataset_id=dataset_id, disable_progress_bar=True)
    part = catalogue.products[0].datasets[0].get_version(None).get_part(None)
    return next(service.uri for service in part.services if service.service_name == service_name)


def strip_scheme(path: str) -> str:
    return path[len("s3://") :] if path.startswith("s3://") else path


def source_key(product: str, dataset: str, date: dt.date, filename: str) -> str:
    return f"native/{product}/{dataset}/{date:%Y}/{date:%m}/{filename}"


def download_source_file(source_fs, key: str, local_path: Path) -> dict[str, Any] | None:
    """Download one source object and return its provenance record."""
    remote = f"{SOURCE_BUCKET}/{key}"
    started = dt.datetime.now(dt.timezone.utc)
    try:
        info = source_fs.info(remote)
        source_fs.get(remote, str(local_path))
    except Exception as exc:
        logger.warning("download failed for %s: %s", key, exc)
        return None
    return {
        "key": key,
        "size": int(info.get("size", local_path.stat().st_size)),
        "etag": str(info.get("ETag", "")).strip('"'),
        "download_time_utc": started.isoformat(),
        "local_name": local_path.name,
    }


def archive_file(local_path: Path, archive_dir: Path | None, date: dt.date) -> None:
    if archive_dir is None:
        return
    destination = Path(archive_dir) / f"{date:%Y%m%d}"
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_path, destination / local_path.name)


# ============================================================
# EXTRACTORS, one per stream
# ============================================================


def _base_frame(n: int, obs_type: int) -> dict[str, Any]:
    """Column skeleton with the fill values every stream starts from."""
    nan = np.full(n, np.nan, dtype=np.float64)
    missing_qc = np.full(n, QC_MISSING, dtype=np.int8)
    return {
        VAR_DEPTH: nan.copy(),
        VAR_LAT: nan.copy(),
        VAR_LON: nan.copy(),
        VAR_ZOS: nan.copy(),
        VAR_TEMP: nan.copy(),
        VAR_SAL: nan.copy(),
        VAR_UO: nan.copy(),
        VAR_VO: nan.copy(),
        "temp_raw": nan.copy(),
        "psal_raw": nan.copy(),
        "temp_adjusted": nan.copy(),
        "psal_adjusted": nan.copy(),
        "uo_raw": nan.copy(),
        "vo_raw": nan.copy(),
        "uo_ws": nan.copy(),
        "vo_ws": nan.copy(),
        "sla_unfiltered": nan.copy(),
        "obs_type": np.full(n, obs_type, dtype=np.int8),
        "temp_qc": missing_qc.copy(),
        "psal_qc": missing_qc.copy(),
        "deph_qc": missing_qc.copy(),
        "position_qc": missing_qc.copy(),
        "time_qc": missing_qc.copy(),
        "temp_adjusted_qc": missing_qc.copy(),
        "psal_adjusted_qc": missing_qc.copy(),
        "uo_qc": missing_qc.copy(),
        "vo_qc": missing_qc.copy(),
        "ws_type": np.full(n, -1, dtype=np.int8),
        "drogued": np.full(n, -1, dtype=np.int8),
        "sla_flag_keep": np.full(n, -1, dtype=np.int8),
        "qc_keep": np.zeros(n, dtype=np.int8),
        "argo_cycle": np.full(n, FILL_INT32, dtype=np.int32),
        "current_test": np.full(n, FILL_INT32, dtype=np.int32),
        "platform_code": np.full(n, "", dtype=object),
        "platform_source": np.full(n, "", dtype=object),
        "data_mode": np.full(n, "", dtype=object),
        "sla_mission": np.full(n, "", dtype=object),
        "qc_reason": np.full(n, "", dtype=object),
        "obs_id": np.full(n, "", dtype=object),
        "repeated_sampling": np.zeros(n, dtype=bool),
    }


def extract_currents(nc_path: Path) -> pd.DataFrame:
    """Drifter velocities from GL_TS_DC_{YYYYMMDD}_FILTR.nc.

    The DEPTH dimension has length 1 in this product, so column 0 is taken.
    Both the filtered and the unfiltered components are kept.
    """
    ds = xr.open_dataset(nc_path)
    try:
        n = ds.sizes["TIME"]
        columns = _base_frame(n, OBS_TYPE_DRIFTER_CURRENT)

        depth = np.asarray(ds["DEPH"].values)[:, 0].astype(np.float64)
        ewct = np.asarray(ds["EWCT"].values)[:, 0].astype(np.float64)
        nsct = np.asarray(ds["NSCT"].values)[:, 0].astype(np.float64)

        if POLICY["current_basis"] == "filtr" and "EWCT_FILTR" in ds.variables:
            uo = np.asarray(ds["EWCT_FILTR"].values)[:, 0].astype(np.float64)
            vo = np.asarray(ds["NSCT_FILTR"].values)[:, 0].astype(np.float64)
            uo_qc = qc_to_int8(optional(ds, "EWCT_FILTR_QC"), n * 1).reshape(n, -1)[:, 0]
            vo_qc = qc_to_int8(optional(ds, "NSCT_FILTR_QC"), n * 1).reshape(n, -1)[:, 0]
        else:
            uo, vo = ewct, nsct
            uo_qc = qc_to_int8(optional(ds, "EWCT_QC"), n).reshape(n, -1)[:, 0]
            vo_qc = qc_to_int8(optional(ds, "NSCT_QC"), n).reshape(n, -1)[:, 0]

        columns[VAR_DEPTH] = depth
        columns[VAR_LAT] = np.asarray(ds["LATITUDE"].values).astype(np.float64)
        columns[VAR_LON] = np.asarray(ds["LONGITUDE"].values).astype(np.float64)
        columns[VAR_UO] = uo
        columns[VAR_VO] = vo
        columns["uo_raw"] = ewct
        columns["vo_raw"] = nsct
        columns["uo_qc"] = uo_qc
        columns["vo_qc"] = vo_qc
        columns["deph_qc"] = qc_to_int8(optional(ds, "DEPH_QC"), n).reshape(n, -1)[:, 0]
        columns["position_qc"] = qc_to_int8(optional(ds, "POSITION_QC"), n).ravel()
        columns["time_qc"] = qc_to_int8(optional(ds, "TIME_QC"), n).ravel()

        ws_east = optional(ds, "EWCT_WS_FILTR")
        if ws_east is None:
            ws_east = optional(ds, "EWCT_WS")
        ws_north = optional(ds, "NSCT_WS_FILTR")
        if ws_north is None:
            ws_north = optional(ds, "NSCT_WS")
        if ws_east is not None:
            columns["uo_ws"] = np.asarray(ws_east)[:, 0].astype(np.float64)
        if ws_north is not None:
            columns["vo_ws"] = np.asarray(ws_north)[:, 0].astype(np.float64)

        if POLICY["current_wind_slippage_removed"]:
            # Subtracted where finite.
            uo_ws = columns["uo_ws"]
            vo_ws = columns["vo_ws"]
            columns[VAR_UO] = columns[VAR_UO] - np.where(np.isfinite(uo_ws), uo_ws, 0.0)
            columns[VAR_VO] = columns[VAR_VO] - np.where(np.isfinite(vo_ws), vo_ws, 0.0)

        ws_type = optional(ds, "WS_TYPE_OF_PROCESSING")
        if ws_type is not None:
            columns["ws_type"] = np.asarray(ws_type).reshape(n, -1)[:, 0].astype(np.int8)

        current_test = optional(ds, "CURRENT_TEST")
        if current_test is not None:
            raw = np.asarray(current_test).ravel().astype(np.float64)
            filled = np.where(np.isfinite(raw), raw, -1).astype(np.int32)
            columns["current_test"] = filled
            drogued = np.full(n, -1, dtype=np.int8)
            known = filled >= 0
            drogued[known] = 1
            drogued[np.isin(filled, POLICY["drop_undrogued_current_test"])] = 0
            columns["drogued"] = drogued

        columns["platform_code"] = char_to_str(optional(ds, "PLATFORM_CODE"), n)
        columns["platform_source"] = char_to_str(optional(ds, "SOURCE"), n)

        frame = pd.DataFrame(columns)
        frame["time_ns"] = to_datetime_ns(ds["TIME"].values)
        return frame
    finally:
        ds.close()


def _repeated_samplings(ds: xr.Dataset, platform_codes: np.ndarray, measured_profiles: np.ndarray) -> np.ndarray:
    """Profiles other than the primary sampling of their dive, or than its first measured one without a primary."""
    n_prof = len(platform_codes)
    sampling_schemes = optional(ds, SAMPLING_SCHEME)
    if sampling_schemes is None:
        return np.zeros(n_prof, dtype=bool)
    is_primary = [scheme.startswith(PRIMARY_SAMPLING) for scheme in char_to_str(sampling_schemes, n_prof)]
    profiles = pd.DataFrame(
        {
            "platform_code": platform_codes,
            "time_ns": to_datetime_ns(ds["JULD"].values),
            "measured": measured_profiles,
            "primary": is_primary,
        }
    )
    preferred_first = profiles.sort_values(["measured", "primary"], ascending=False, kind="stable")
    rank_in_dive = preferred_first.groupby(["platform_code", "time_ns"], dropna=False).cumcount()
    return rank_in_dive.sort_index().to_numpy() > 0


def _extract_profile_like(nc_path: Path, obs_type: int, with_salinity: bool) -> pd.DataFrame:
    """Shared reader for the (N_PROF, N_LEVELS) temperature and salinity files.

    CO_PR_PF (Argo profiles) and CO_TS_DB (drifter surface temperature) share
    this layout. Every level with a finite depth and at least one finite
    measurement becomes one row, whatever its QC flag.
    """
    ds = xr.open_dataset(nc_path)
    try:
        n_prof = ds.sizes["N_PROF"]
        n_lev = ds.sizes["N_LEVELS"]

        depth = np.asarray(ds["DEPH"].values, dtype=np.float64)
        temp = np.asarray(ds["TEMP"].values, dtype=np.float64)
        temp_qc = qc_to_int8(optional(ds, "TEMP_QC"), n_prof * n_lev).reshape(n_prof, n_lev)
        deph_qc = qc_to_int8(optional(ds, "DEPH_QC"), n_prof * n_lev).reshape(n_prof, n_lev)

        if with_salinity and "PSAL" in ds.variables:
            psal = np.asarray(ds["PSAL"].values, dtype=np.float64)
            psal_qc = qc_to_int8(optional(ds, "PSAL_QC"), n_prof * n_lev).reshape(n_prof, n_lev)
        else:
            psal = np.full_like(temp, np.nan)
            psal_qc = np.full((n_prof, n_lev), QC_MISSING, dtype=np.int8)

        temp_adj = optional(ds, "TEMP_ADJUSTED")
        psal_adj = optional(ds, "PSAL_ADJUSTED")
        temp_adj_qc = qc_to_int8(optional(ds, "TEMP_ADJUSTED_QC"), n_prof * n_lev)
        psal_adj_qc = qc_to_int8(optional(ds, "PSAL_ADJUSTED_QC"), n_prof * n_lev)

        # A row exists if the depth is finite and at least one value is finite.
        selectable = np.isfinite(depth) & (np.isfinite(temp) | np.isfinite(psal))
        pi, li = np.where(selectable)
        n = pi.size
        if n == 0:
            return empty_frame()

        columns = _base_frame(n, obs_type)
        columns[VAR_DEPTH] = depth[pi, li]
        columns[VAR_LAT] = np.asarray(ds["LATITUDE"].values, dtype=np.float64)[pi]
        columns[VAR_LON] = np.asarray(ds["LONGITUDE"].values, dtype=np.float64)[pi]
        columns["temp_raw"] = temp[pi, li]
        columns["psal_raw"] = psal[pi, li]
        columns[VAR_TEMP] = temp[pi, li]
        columns[VAR_SAL] = psal[pi, li]
        columns["temp_qc"] = temp_qc[pi, li]
        columns["psal_qc"] = psal_qc[pi, li]
        columns["deph_qc"] = deph_qc[pi, li]
        columns["position_qc"] = qc_to_int8(optional(ds, "POSITION_QC"), n_prof).ravel()[pi]
        columns["time_qc"] = qc_to_int8(optional(ds, "JULD_QC"), n_prof).ravel()[pi]

        if temp_adj is not None:
            columns["temp_adjusted"] = np.asarray(temp_adj, dtype=np.float64)[pi, li]
            columns["temp_adjusted_qc"] = temp_adj_qc.reshape(n_prof, n_lev)[pi, li]
        if psal_adj is not None:
            columns["psal_adjusted"] = np.asarray(psal_adj, dtype=np.float64)[pi, li]
            columns["psal_adjusted_qc"] = psal_adj_qc.reshape(n_prof, n_lev)[pi, li]

        platform = optional(ds, "PLATFORM_CODE")
        if platform is None:
            platform = optional(ds, "PLATFORM_NUMBER")
        platform_codes = char_to_str(platform, n_prof)
        columns["platform_code"] = platform_codes[pi]
        columns["repeated_sampling"] = _repeated_samplings(ds, platform_codes, selectable.any(axis=1))[pi]

        # WMO_INST_TYPE is present but blank in the Coriolis MERC files.
        source_text = char_to_str(optional(ds, "WMO_INST_TYPE"), n_prof)
        if not any(str(v).strip() for v in source_text):
            source_text = char_to_str(optional(ds, "SOURCE"), n_prof)
        columns["platform_source"] = source_text[pi]

        data_mode = optional(ds, "DATA_MODE")
        if data_mode is not None:
            columns["data_mode"] = char_to_str(data_mode, n_prof)[pi]

        cycle = optional(ds, "CYCLE_NUMBER")
        if cycle is not None:
            raw_cycle = np.asarray(cycle).ravel().astype(np.float64)
            columns["argo_cycle"] = np.where(np.isfinite(raw_cycle), raw_cycle, -1).astype(np.int32)[pi]

        frame = pd.DataFrame(columns)
        frame["time_ns"] = to_datetime_ns(ds["JULD"].values)[pi]
        return frame
    finally:
        ds.close()


def extract_profiles(nc_path: Path) -> pd.DataFrame:
    """Argo temperature and salinity profiles from CO_PR_PF_{YYYYMMDD}_MERC.nc."""
    return _extract_profile_like(nc_path, OBS_TYPE_ARGO, with_salinity=True)


def extract_drifter_sst(nc_path: Path) -> pd.DataFrame:
    """Drifter surface temperature from CO_TS_DB_{YYYYMMDD}_MERC.nc."""
    return _extract_profile_like(nc_path, OBS_TYPE_DRIFTER_SST, with_salinity=False)


def sla_satellites(near_real_time: bool) -> dict[str, str]:
    return NEAR_REAL_TIME_SLA_SATELLITES if near_real_time else SLA_SATELLITES


def extract_sla_nc(nc_path: Path, mission: str, source: str = "duacs_l3_my") -> pd.DataFrame:
    """One DUACS L3 along-track file. Filtered and unfiltered SLA are both kept."""
    ds = xr.open_dataset(nc_path)
    try:
        if "sla_filtered" in ds.variables:
            filtered_name = "sla_filtered"
        elif "sla" in ds.variables:
            filtered_name = "sla"
        else:
            logger.warning("no SLA variable in %s", nc_path.name)
            return empty_frame()

        sla = np.asarray(ds[filtered_name].values, dtype=np.float64).ravel()
        keep = np.isfinite(sla)
        n = int(keep.sum())
        if n == 0:
            return empty_frame()

        columns = _base_frame(n, OBS_TYPE_SLA)
        columns[VAR_LAT] = np.asarray(ds["latitude"].values, dtype=np.float64).ravel()[keep]
        columns[VAR_LON] = np.asarray(ds["longitude"].values, dtype=np.float64).ravel()[keep]
        columns[VAR_DEPTH] = np.zeros(n, dtype=np.float64)
        columns[VAR_ZOS] = sla[keep]

        unfiltered = optional(ds, "sla_unfiltered")
        if unfiltered is not None:
            columns["sla_unfiltered"] = np.asarray(unfiltered, dtype=np.float64).ravel()[keep]

        columns["sla_mission"] = np.full(n, mission, dtype=object)

        track = optional(ds, "track")
        cycle = optional(ds, "cycle")
        if track is not None and cycle is not None:
            tracks = np.asarray(track).ravel()[keep].astype(np.int64)
            cycles = np.asarray(cycle).ravel()[keep].astype(np.int64)
            columns["platform_code"] = np.array([f"{mission}_c{c}_t{t}" for c, t in zip(cycles, tracks)], dtype=object)
        else:
            columns["platform_code"] = np.full(n, mission, dtype=object)
        columns["platform_source"] = np.full(n, source, dtype=object)

        frame = pd.DataFrame(columns)
        frame["time_ns"] = to_datetime_ns(ds["time"].values)[keep]
        return frame
    finally:
        ds.close()


def extract_sla(
    source_fs,
    date: dt.date,
    tmp_dir: Path,
    archive_dir: Path | None,
    near_real_time: bool = False,
    retries: int = 3,
) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """Download and parse every DUACS L3 satellite for one day."""
    frames: list[pd.DataFrame] = []
    files: list[dict] = []
    satellites_found: list[str] = []

    for mission, dataset_id in sla_satellites(near_real_time).items():
        for attempt in range(1, retries + 1):
            try:
                # File names are dt_global_{mission}_phy_l3_1hz_{measurement
                # date}_{production date}.nc. The underscores match the
                # measurement date only, not the production date.
                dataset_folder = _copernicus_address(dataset_id, "original-files").removeprefix(f"{SOURCE_ENDPOINT}/")
                remote_files = source_fs.glob(f"{dataset_folder}/{date:%Y}/{date:%m}/*_{date:%Y%m%d}_*.nc")
                new_files = sorted(tmp_dir / Path(remote_file).name for remote_file in remote_files)
                for remote_file in remote_files:
                    source_fs.get(remote_file, str(tmp_dir / Path(remote_file).name))
                if not new_files:
                    logger.warning("SLA %s: no file for %s", mission, date)
                    break

                satellites_found.append(mission)
                for path in new_files:
                    files.append(
                        {
                            "key": f"{dataset_id}/{path.name}",
                            "size": path.stat().st_size,
                            "etag": sha256_of_file(path)[:32],
                            "etag_kind": "sha256_prefix",
                            "download_time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "stream": "sla",
                            "mission": mission,
                        }
                    )
                    frame = extract_sla_nc(path, mission, "duacs_l3_nrt" if near_real_time else "duacs_l3_my")
                    files[-1]["n_rows"] = int(len(frame))
                    archive_file(path, archive_dir, date)
                    path.unlink(missing_ok=True)
                    if len(frame) > 0:
                        frames.append(frame)
                break
            except Exception as exc:
                logger.warning("SLA %s attempt %d/%d failed: %s", mission, attempt, retries, exc)

    if not frames:
        return empty_frame(), files, satellites_found
    return pd.concat(frames, ignore_index=True), files, satellites_found


# ============================================================
# LONGITUDE CONVENTION
# ============================================================


def normalize_longitude(frame: pd.DataFrame) -> pd.DataFrame:
    """Put longitude on [-180, 180) for every stream.

    The in-situ sources publish longitude on -180..180 and the DUACS L3
    along-track files on 0..360. Values already in range are left untouched;
    a value outside [-540, 540) is an error.
    """
    if len(frame) == 0:
        return frame
    lon = frame[VAR_LON].to_numpy(dtype=np.float64, copy=True)
    finite = np.isfinite(lon)
    lon[finite & (lon >= 180.0)] -= 360.0
    lon[finite & (lon < -180.0)] += 360.0
    still_out = finite & ((lon >= 180.0) | (lon < -180.0))
    if still_out.any():
        raise GateFailure(
            f"longitude outside [-540, 540) on {int(still_out.sum())} rows, "
            f"worst {float(np.nanmax(np.abs(lon[still_out])))}"
        )
    frame[VAR_LON] = lon
    return frame


# ============================================================
# POLICY, a pure function over the combined frame
# ============================================================


def apply_policy(frame: pd.DataFrame, date: dt.date, policy: dict[str, Any]) -> pd.DataFrame:
    """Set qc_keep, qc_reason and blank the scored columns of failing rows."""
    frame = frame.copy()
    n = len(frame)
    if n == 0:
        return frame

    accepted = np.asarray(policy["accepted_qc_flags"], dtype=np.int8)
    accepted_pos = np.asarray(policy["accepted_position_qc_flags"], dtype=np.int8)
    accepted_time = np.asarray(policy["accepted_time_qc_flags"], dtype=np.int8)
    accepted_depth = np.asarray(policy["accepted_depth_qc_flags"], dtype=np.int8)

    obs_type = frame["obs_type"].to_numpy()
    reason = np.full(n, "", dtype=object)
    keep = np.ones(n, dtype=bool)

    def fail(mask: np.ndarray, label: str) -> None:
        nonlocal keep
        newly = mask & keep
        reason[newly] = label
        keep = keep & ~mask

    # Position and time QC apply to every in-situ row. Satellite rows carry
    # QC 9 for these because the L3 product has no such flags.
    insitu = obs_type != OBS_TYPE_SLA
    fail(insitu & ~np.isin(frame["position_qc"].to_numpy(), accepted_pos), "position_qc")
    fail(insitu & ~np.isin(frame["time_qc"].to_numpy(), accepted_time), "time_qc")

    # Day alignment.
    if policy["enforce_day_alignment"]:
        day_start = np.datetime64(f"{date:%Y-%m-%d}T00:00:00", "ns")
        day_end = day_start + np.timedelta64(1, "D")
        times = frame["time_ns"].to_numpy().astype("datetime64[ns]")
        outside = ~((times >= day_start) & (times < day_end))
        fail(outside | pd.isna(frame["time_ns"]).to_numpy(), "day_misaligned")

    # Argo profiles and drifter SST.
    ts_rows = np.isin(obs_type, [OBS_TYPE_ARGO, OBS_TYPE_DRIFTER_SST])
    fail(ts_rows & ~np.isin(frame["deph_qc"].to_numpy(), accepted_depth), "deph_qc")
    temp_ok = np.isin(frame["temp_qc"].to_numpy(), accepted) & np.isfinite(frame["temp_raw"].to_numpy())
    psal_ok = np.isin(frame["psal_qc"].to_numpy(), accepted) & np.isfinite(frame["psal_raw"].to_numpy())
    fail(ts_rows & ~(temp_ok | psal_ok), "temp_psal_qc")

    # Drifter currents.
    cur_rows = obs_type == OBS_TYPE_DRIFTER_CURRENT
    uo_ok = np.isin(frame["uo_qc"].to_numpy(), accepted)
    vo_ok = np.isin(frame["vo_qc"].to_numpy(), accepted)
    finite_uv = np.isfinite(frame[VAR_UO].to_numpy()) & np.isfinite(frame[VAR_VO].to_numpy())
    fail(cur_rows & ~(uo_ok & vo_ok & finite_uv), "current_qc")
    undrogued = np.isin(frame["current_test"].to_numpy(), policy["drop_undrogued_current_test"])
    fail(cur_rows & undrogued, "undrogued")
    if not policy["keep_unknown_drogue"]:
        fail(cur_rows & (frame["drogued"].to_numpy() < 0), "drogue_unknown")

    # SLA bound.
    sla_rows = obs_type == OBS_TYPE_SLA
    sla_values = frame[VAR_ZOS].to_numpy()
    within = np.abs(sla_values) <= float(policy["sla_abs_max_m"])
    frame.loc[sla_rows, "sla_flag_keep"] = within[sla_rows].astype(np.int8)
    fail(sla_rows & ~(within & np.isfinite(sla_values)), "sla_out_of_bounds")

    frame["qc_keep"] = keep.astype(np.int8)
    frame["qc_reason"] = reason

    # Scored measurement columns hold policy-passing values only. Per-variable
    # QC additionally blanks the individual variable inside a kept row.
    nan = np.nan
    frame.loc[~keep, SCORED_MEASUREMENTS] = nan
    frame.loc[keep & ts_rows & ~temp_ok, VAR_TEMP] = nan
    frame.loc[keep & ts_rows & ~psal_ok, VAR_SAL] = nan
    return frame


# ============================================================
# POTENTIAL TEMPERATURE
# ============================================================


PRACTICAL_SALINITY_WHERE_MISSING = 35.0


def _convert_to_potential_temperature(frame: pd.DataFrame) -> pd.DataFrame:
    in_situ_temperature = frame[VAR_TEMP].to_numpy(dtype=np.float64)
    practical_salinity = frame[VAR_SAL].to_numpy(dtype=np.float64)
    latitude = frame[VAR_LAT].to_numpy(dtype=np.float64)
    depth_below_surface = np.maximum(frame[VAR_DEPTH].to_numpy(dtype=np.float64), 0.0)
    sea_pressure = gsw.p_from_z(-depth_below_surface, latitude)
    absolute_salinity = gsw.SA_from_SP(
        np.where(np.isfinite(practical_salinity), practical_salinity, PRACTICAL_SALINITY_WHERE_MISSING),
        sea_pressure,
        frame[VAR_LON].to_numpy(dtype=np.float64),
        latitude,
    )
    potential_temperature = gsw.pt0_from_t(absolute_salinity, in_situ_temperature, sea_pressure)
    unconverted_rows = np.isfinite(in_situ_temperature) & ~np.isfinite(potential_temperature)
    if unconverted_rows.any():
        raise GateFailure(f"potential temperature conversion failed on {int(unconverted_rows.sum())} rows")
    return frame.assign(**{VAR_TEMP: potential_temperature})


# ============================================================
# OBS ID AND DEDUP
# ============================================================


def build_obs_ids(frame: pd.DataFrame) -> pd.Series:
    """obs_id = obs_type:platform_code:isotime:depth:group.

    Collisions inside a day get -N appended to the second and later
    occurrences.
    """
    times = pd.to_datetime(frame["time_ns"]).dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    depth = frame[VAR_DEPTH].fillna(-999.0).map(lambda v: f"{v:.2f}")
    group = frame["obs_type"].map(OBS_TYPE_GROUP).fillna("unk")
    base = (
        frame["obs_type"].astype(str)
        + ":"
        + frame["platform_code"].astype(str)
        + ":"
        + times
        + ":"
        + depth
        + ":"
        + group
    )
    occurrence = base.groupby(base).cumcount()
    return base.where(occurrence == 0, base + "-" + occurrence.astype(str))


def dedup(frame: pd.DataFrame, strategy: str) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate obs_id rows, preferring a policy-passing row."""
    if strategy != "first_kept":
        raise ValueError(f"unsupported dedup strategy: {strategy}")
    before = len(frame)
    ordered = frame.sort_values(["obs_id", "qc_keep"], ascending=[True, False], kind="stable")
    deduped = ordered.drop_duplicates(subset="obs_id", keep="first")
    deduped = deduped.sort_index().reset_index(drop=True)
    return deduped, before - len(deduped)


# ============================================================
# QUALITY CHECKS AFTER DEDUP
# ============================================================

QUALITY_CHECK_REASONS = ["reject_list", "warm_under_sea_ice", "woa23_anomaly", "repeated_sampling"]


def _checked_rows(frame: pd.DataFrame, obs_type: int, variable: str) -> np.ndarray:
    return (
        (frame["obs_type"].to_numpy() == obs_type)
        & (frame["qc_keep"].to_numpy() == 1)
        & np.isfinite(frame[variable].to_numpy(dtype=np.float64))
    )


def _climatology_months(time_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = pd.DatetimeIndex(time_ns.astype("datetime64[ns]"))
    month_starts = pd.date_range(f"{times.year.min() - 1}-12-01", f"{times.year.max() + 1}-02-01", freq="MS")
    month_middles = month_starts[:-1] + (month_starts[1:] - month_starts[:-1]) / 2
    middle_ns = month_middles.asi8
    upper = np.searchsorted(middle_ns, times.asi8, side="right")
    lower = upper - 1
    upper_weight = (times.asi8 - middle_ns[lower]) / (middle_ns[upper] - middle_ns[lower])
    return month_middles.month.to_numpy()[lower], month_middles.month.to_numpy()[upper], upper_weight


def _interpolate_between_months(values_of_month: Callable[[int], np.ndarray], time_ns: np.ndarray) -> np.ndarray:
    lower_months, upper_months, upper_weight = _climatology_months(time_ns)
    months = np.unique(np.concatenate([lower_months, upper_months]))
    month_values = np.stack([values_of_month(int(month)) for month in months])
    positions = np.arange(len(time_ns))
    lower_values = month_values[np.searchsorted(months, lower_months), positions]
    upper_values = month_values[np.searchsorted(months, upper_months), positions]
    return lower_values + upper_weight * (upper_values - lower_values)


def _nearest_cell_values(field: xr.DataArray, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    grid_latitude = field["latitude"].to_numpy()
    grid_longitude = field["longitude"].to_numpy()
    latitude_step = float(grid_latitude[1] - grid_latitude[0])
    longitude_step = float(grid_longitude[1] - grid_longitude[0])
    inside = (latitude >= grid_latitude.min() - abs(latitude_step) / 2) & (
        latitude <= grid_latitude.max() + abs(latitude_step) / 2
    )
    rows = np.clip(np.round((latitude - grid_latitude[0]) / latitude_step), 0, len(grid_latitude) - 1)
    columns = np.round((longitude - grid_longitude[0]) / longitude_step) % len(grid_longitude)
    values = field.isel(
        latitude=xr.DataArray(np.nan_to_num(rows).astype(int)),
        longitude=xr.DataArray(np.nan_to_num(columns).astype(int)),
    ).to_numpy()
    return np.where(inside, values, np.nan)


def _dataset_sea_ice_concentration(
    dataset_id: str, date: dt.date, latitude: np.ndarray, longitude: np.ndarray
) -> np.ndarray | None:
    with xr.open_zarr(_copernicus_address(dataset_id, "arco-geo-series")) as dataset:
        same_day = pd.DatetimeIndex(dataset["time"].values).normalize() == pd.Timestamp(date)
        if not same_day.any():
            return None
        return _nearest_cell_values(dataset["ice_conc"].isel(time=int(np.argmax(same_day))), latitude, longitude)


def _sea_ice_concentration(
    date: dt.date, latitude: np.ndarray, longitude: np.ndarray, dataset_ids: tuple[str, ...] | None = None
) -> np.ndarray | None:
    selected_dataset_ids = dataset_ids or tuple(POLICY["sea_ice_datasets"])
    concentrations = [
        _dataset_sea_ice_concentration(dataset_id, date, latitude, longitude) for dataset_id in selected_dataset_ids
    ]
    missing_dataset_ids = [
        dataset_id for dataset_id, values in zip(selected_dataset_ids, concentrations) if values is None
    ]
    if missing_dataset_ids:
        logger.warning("%s: no %s field, sea ice check skipped", date, " or ".join(missing_dataset_ids))
        return None
    return np.fmax.reduce(np.stack(concentrations))


def _sea_ice_at_rows(frame: pd.DataFrame, rows: np.ndarray, date: dt.date, sea_ice: Any) -> np.ndarray | None:
    concentration = np.full(len(frame), np.nan)
    if not rows.any():
        return concentration
    values = sea_ice(
        date,
        frame[VAR_LAT].to_numpy(dtype=np.float64)[rows],
        frame[VAR_LON].to_numpy(dtype=np.float64)[rows],
    )
    if values is None:
        return None
    concentration[rows] = values
    return concentration


def _download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(f"{path.name}.{os.getpid()}.part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, partial_path.open("wb") as partial_file:
        shutil.copyfileobj(response, partial_file)
    partial_path.replace(path)


@functools.lru_cache(maxsize=9)
def _woa23_surface_field(directory: Path, field_name: str, month: int) -> xr.DataArray:
    file_name = WOA23_FILES[field_name].format(month=month)
    path = directory / file_name
    if not path.exists():
        _download_file(f"{WOA23_URL}/{file_name}", path)
    with xr.open_dataset(path, decode_times=False) as dataset:
        surface = dataset.isel(time=0, depth=0).rename(lat="latitude", lon="longitude")
        field = surface[field_name].load()
        return field.where(surface["t_dd"].load() >= 2) if field_name == WOA23_STANDARD_DEVIATION else field


def _woa23_surface_temperature(
    directory: Path, time_ns: np.ndarray, latitude: np.ndarray, longitude: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean, standard_deviation, standard_deviation_where_missing = [
        _interpolate_between_months(
            lambda month: _nearest_cell_values(_woa23_surface_field(directory, field_name, month), latitude, longitude),
            time_ns,
        )
        for field_name in WOA23_FILES
    ]
    return mean, np.where(np.isfinite(standard_deviation), standard_deviation, standard_deviation_where_missing)


def _woa23_checked_rows(frame: pd.DataFrame, policy: dict[str, Any]) -> np.ndarray:
    return (
        _checked_rows(frame, OBS_TYPE_DRIFTER_SST, VAR_TEMP)
        & (frame["platform_source"].to_numpy() != DRIFTING_ICE_BUOY_SOURCE)
        & (frame[VAR_LAT].to_numpy(dtype=np.float64) <= float(policy["woa23_latitude_max_degrees_north"]))
    )


def _woa23_anomaly_at_rows(frame: pd.DataFrame, rows: np.ndarray, policy: dict[str, Any], woa23: Any) -> np.ndarray:
    """Distance to the WOA23 surface mean in standard deviations, NaN where WOA23 has no value."""
    anomaly = np.full(len(frame), np.nan)
    if rows.any():
        mean, standard_deviation = woa23(
            frame["time_ns"].to_numpy()[rows],
            frame[VAR_LAT].to_numpy(dtype=np.float64)[rows],
            frame[VAR_LON].to_numpy(dtype=np.float64)[rows],
        )
        anomaly[rows] = np.abs(frame[VAR_TEMP].to_numpy(dtype=np.float64)[rows] - mean) / np.maximum(
            standard_deviation, float(policy["woa23_standard_deviation_min_degc"])
        )
    return anomaly


def _read_reject_list(path: Path | None = None) -> pd.DataFrame:
    reject_list = pd.read_csv(
        path or Path(__file__).with_name(POLICY["reject_list"]), dtype={"platform_code": str, "variable": str}
    )
    return reject_list.assign(
        platform_code=reject_list["platform_code"].str.strip(),
        first_day=pd.to_datetime(reject_list["first_day"]).dt.date,
        last_day=pd.to_datetime(reject_list["last_day"]).dt.date,
    )


def _listed_rows(frame: pd.DataFrame, date: dt.date, reject_list: pd.DataFrame, variable: str) -> np.ndarray:
    platforms = frame["platform_code"].astype(str).str.strip().to_numpy()
    entries = reject_list[
        (reject_list["variable"] == variable) & (reject_list["first_day"] <= date) & (reject_list["last_day"] >= date)
    ]
    return np.any(
        [np.zeros(len(frame), dtype=bool)]
        + [
            _checked_rows(frame, int(entry.obs_type), variable) & (platforms == entry.platform_code)
            for entry in entries.itertuples(index=False)
        ],
        axis=0,
    )


def apply_quality_checks(
    frame: pd.DataFrame,
    date: dt.date,
    policy: dict[str, Any],
    woa23: Any,
    sea_ice: Any,
    reject_list: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Blank the drifter temperatures, listed values and repeated samplings that the source flags let through.

    Only the caught variable is blanked: a row keeps qc_keep=1 while another
    scored variable remains. A row without a qc_reason gets the first reason of
    QUALITY_CHECK_REASONS that caught it.
    """
    temperature = frame[VAR_TEMP].to_numpy(dtype=np.float64)
    drifters = _checked_rows(frame, OBS_TYPE_DRIFTER_SST, VAR_TEMP)
    warm = drifters & (temperature > float(policy["drifter_temperature_under_sea_ice_max_degc"]))
    concentration = _sea_ice_at_rows(frame, warm, date, sea_ice)
    known_concentration = np.full(len(frame), np.nan) if concentration is None else concentration
    woa23_checked = _woa23_checked_rows(frame, policy)
    woa23_anomaly = _woa23_anomaly_at_rows(frame, woa23_checked, policy, woa23)

    listed_temperature = _listed_rows(frame, date, reject_list, VAR_TEMP)
    listed_salinity = _listed_rows(frame, date, reject_list, VAR_SAL)
    under_sea_ice = warm & (known_concentration >= float(policy["sea_ice_concentration_min_percent"]))
    far_from_woa23 = woa23_anomaly > float(policy["drifter_temperature_woa23_max_standard_deviations"])

    repeated = frame["repeated_sampling"].to_numpy(dtype=bool)
    repeated_temperature = repeated & _checked_rows(frame, OBS_TYPE_ARGO, VAR_TEMP)
    repeated_salinity = repeated & _checked_rows(frame, OBS_TYPE_ARGO, VAR_SAL)

    listed = listed_temperature | listed_salinity
    blank_temperature = listed_temperature | under_sea_ice | far_from_woa23 | repeated_temperature
    blank_salinity = listed_salinity | repeated_salinity
    caught = blank_temperature | blank_salinity
    first_reason = np.select([listed, under_sea_ice, far_from_woa23, caught], QUALITY_CHECK_REASONS, default="")
    previous_reason = frame["qc_reason"].to_numpy(dtype=object)
    checked = frame.assign(
        **{
            VAR_TEMP: frame[VAR_TEMP].mask(blank_temperature),
            VAR_SAL: frame[VAR_SAL].mask(blank_salinity),
            "qc_reason": np.where(caught & (previous_reason == ""), first_reason, previous_reason),
        }
    )
    no_scored_value = ~np.isfinite(checked[SCORED_MEASUREMENTS].to_numpy(dtype=np.float64)).any(axis=1)
    counts = {
        "drifter_temperatures_checked": int(drifters.sum()),
        "drifter_temperatures_above_sea_ice_limit": int(warm.sum()),
        "drifter_temperatures_above_sea_ice_limit_on_sea_ice_grid": int(
            (warm & np.isfinite(known_concentration)).sum()
        ),
        "sea_ice_unavailable": int(concentration is None),
        "reject_list": int(listed_temperature.sum() + listed_salinity.sum()),
        "warm_under_sea_ice": int((under_sea_ice & ~listed_temperature).sum()),
        "woa23_temperatures_checked": int(woa23_checked.sum()),
        "woa23_temperatures_without_climatology": int((woa23_checked & ~np.isfinite(woa23_anomaly)).sum()),
        "woa23_anomaly": int((far_from_woa23 & ~listed_temperature & ~under_sea_ice).sum()),
        "repeated_sampling": int(
            (repeated_temperature & ~listed_temperature).sum() + (repeated_salinity & ~listed_salinity).sum()
        ),
    }
    return (
        checked.assign(qc_keep=np.where(caught & no_scored_value, 0, frame["qc_keep"].to_numpy()).astype(np.int8)),
        counts,
    )


# ============================================================
# DATASET ASSEMBLY AND WRITE
# ============================================================


def to_fixed_string(series: pd.Series, width: int, name: str) -> np.ndarray:
    """Cast to a fixed-width unicode column; raise if a value would be truncated."""
    text = series.fillna("").astype(str)
    longest = int(text.str.len().max()) if len(text) else 0
    if longest > width:
        worst = text[text.str.len() == longest].iloc[0]
        raise ValueError(
            f"column '{name}' needs width {longest} but STR_WIDTHS gives {width}; " f"longest value: {worst!r}"
        )
    return text.to_numpy(dtype=f"<U{width}")


def combine_to_dataset(frame: pd.DataFrame, date: dt.date, attrs: dict[str, Any]) -> xr.Dataset:
    n = len(frame)
    time_strings = pd.to_datetime(frame["time_ns"]).dt.strftime("%Y-%m-%dT%H:%M:%S").fillna("").to_numpy(dtype="U19")

    data: dict[str, Any] = {}
    for name in FLOAT_COLUMNS:
        data[name] = ("obs", frame[name].to_numpy(dtype=np.float64))
    data[VAR_TIME] = ("obs", time_strings)
    data["time_ns"] = ("obs", frame["time_ns"].to_numpy().astype("datetime64[ns]"))
    for name in INT8_COLUMNS:
        data[name] = ("obs", frame[name].to_numpy(dtype=np.int8))
    for name in INT32_COLUMNS:
        data[name] = ("obs", frame[name].to_numpy(dtype=np.int32))
    for name in STRING_COLUMNS:
        data[name] = ("obs", to_fixed_string(frame[name], STR_WIDTHS.get(name, 32), name))

    ds = xr.Dataset(data, attrs=attrs)
    return ds.chunk({"obs": min(max(n, 1), 250_000)})


def publish_prefix(fs, tmp_path: str, final_path: str) -> None:
    """Move every key of the tmp prefix onto the final prefix.

    fsspec's recursive mv raises FileNotFoundError on this S3 endpoint, so keys
    are copied one by one.
    """
    keys = fs.find(tmp_path)
    if not keys:
        raise RuntimeError(f"nothing written under {tmp_path}")
    protocols = fs.protocol if isinstance(fs.protocol, tuple) else (fs.protocol,)
    needs_mkdir = "file" in protocols  # object stores create the prefix implicitly
    for key in keys:
        destination = f"{final_path}/{key[len(tmp_path):].lstrip('/')}"
        if needs_mkdir:
            fs.makedirs(destination.rsplit("/", 1)[0], exist_ok=True)
        fs.cp_file(key, destination)
    fs.rm(tmp_path, recursive=True)


def write_dataset(ds: xr.Dataset, target_root: str, date: dt.date, overwrite: bool) -> str:
    """Write to a .tmp suffix, then rename."""
    fs, storage_options = get_target_fs(target_root)
    final_url = f"{target_root.rstrip('/')}/{date:%Y%m%d}.zarr"
    tmp_url = f"{final_url}.tmp"

    if fs.exists(strip_scheme(final_url)):
        if not overwrite:
            raise RuntimeError(f"target exists and --overwrite not given: {final_url}")
        logger.info("overwrite requested, existing target will be replaced: %s", final_url)

    if fs.exists(strip_scheme(tmp_url)):
        fs.rm(strip_scheme(tmp_url), recursive=True)

    encoding: dict[str, Any] = {VAR_TIME: {"dtype": "U19", "_FillValue": None}}
    for name in STRING_COLUMNS:
        encoding[name] = {"dtype": f"U{STR_WIDTHS.get(name, 32)}", "_FillValue": None}

    kwargs: dict[str, Any] = {
        "mode": "w",
        "consolidated": True,
        "encoding": encoding,
    }
    if storage_options:
        kwargs["storage_options"] = storage_options
    try:
        ds.to_zarr(tmp_url, zarr_format=2, **kwargs)
    except TypeError:
        ds.to_zarr(tmp_url, zarr_version=2, **kwargs)

    if fs.exists(strip_scheme(final_url)):
        fs.rm(strip_scheme(final_url), recursive=True)
    publish_prefix(fs, strip_scheme(tmp_url), strip_scheme(final_url))
    return final_url


def write_manifest(manifest: dict[str, Any], target_root: str, date: dt.date) -> str:
    fs, _ = get_target_fs(target_root)
    url = f"{target_root.rstrip('/')}/{date:%Y%m%d}.manifest.json"
    payload = json.dumps(manifest, indent=2, sort_keys=True).encode()
    path = strip_scheme(url)
    parent = os.path.dirname(path)
    if not is_s3(target_root):
        Path(parent).mkdir(parents=True, exist_ok=True)
    with fs.open(path, "wb") as handle:
        handle.write(payload)
    return url


def manifest_exists_and_valid(target_root: str, date: dt.date) -> bool:
    fs, _ = get_target_fs(target_root)
    manifest_path = strip_scheme(f"{target_root.rstrip('/')}/{date:%Y%m%d}.manifest.json")
    zarr_path = strip_scheme(f"{target_root.rstrip('/')}/{date:%Y%m%d}.zarr")
    if not fs.exists(manifest_path):
        return False
    try:
        with fs.open(manifest_path, "rb") as handle:
            manifest = json.loads(handle.read().decode())
    except Exception:
        return False
    if manifest.get("status") != "written":
        return False
    return any(fs.exists(f"{zarr_path}/{marker}") for marker in [".zmetadata", ".zgroup"])


# ============================================================
# GATES
# ============================================================


class GateFailure(RuntimeError):
    pass


def check_gates(
    date: dt.date,
    stream_files: dict[str, list[dict]],
    satellites_found: list[str],
    min_satellites: int,
    allow_missing_sla: bool,
    allow_missing_in_situ: bool = False,
) -> None:
    for stream in ["currents", "profiles", "drifter_sst"]:
        if not stream_files.get(stream) and not allow_missing_in_situ:
            raise GateFailure(f"{date:%Y%m%d}: in-situ stream '{stream}' has zero files")

    age_days = (dt.date.today() - date).days
    if len(satellites_found) < min_satellites:
        if age_days > RECENT_DAYS:
            raise GateFailure(
                f"{date:%Y%m%d}: only {len(satellites_found)} SLA satellites found "
                f"({min_satellites} required for a date older than {RECENT_DAYS} days)"
            )
        if not allow_missing_sla:
            raise GateFailure(
                f"{date:%Y%m%d}: only {len(satellites_found)} SLA satellites found for a "
                "recent date; pass --allow-missing-sla to accept this"
            )
        logger.warning(
            "%s: accepting %d SLA satellites because --allow-missing-sla is set",
            f"{date:%Y%m%d}",
            len(satellites_found),
        )


# ============================================================
# PER-DAY DRIVER
# ============================================================


def process_day(date: dt.date, args: argparse.Namespace, script_sha: str) -> dict[str, Any]:
    date_str = f"{date:%Y%m%d}"

    if not args.overwrite and manifest_exists_and_valid(args.target, date):
        logger.info("%s: manifest present and valid, skipping", date_str)
        return {"date": date_str, "status": "skipped_exists"}

    source_fs = get_source_fs()
    archive_dir = Path(args.archive_dir) if args.archive_dir else None
    stream_files: dict[str, list[dict]] = {}
    counts_before: dict[str, int] = {}

    with tempfile.TemporaryDirectory(dir=args.tmp_root) as tmp:
        tmp_dir = Path(tmp)
        frames: list[pd.DataFrame] = []

        specs = [
            ("currents", f"GL_TS_DC_{date_str}_FILTR.nc", CURRENTS_PRODUCT, CURRENTS_DATASET, extract_currents),
            ("profiles", f"CO_PR_PF_{date_str}_MERC.nc", TS_PRODUCT, TS_DATASET, extract_profiles),
            ("drifter_sst", f"CO_TS_DB_{date_str}_MERC.nc", TS_PRODUCT, TS_DATASET, extract_drifter_sst),
        ]

        for stream, filename, product, dataset, extractor in specs:
            local = tmp_dir / filename
            record = download_source_file(source_fs, source_key(product, dataset, date, filename), local)
            if record is None:
                stream_files[stream] = []
                counts_before[stream] = 0
                continue
            frame = extractor(local)
            record["stream"] = stream
            record["n_rows"] = int(len(frame))
            stream_files[stream] = [record]
            counts_before[stream] = int(len(frame))
            archive_file(local, archive_dir, date)
            local.unlink(missing_ok=True)
            logger.info("%s: %s -> %d rows", date_str, stream, len(frame))
            if len(frame) > 0:
                frames.append(frame)

        sla_frame, sla_files, satellites_found = extract_sla(
            source_fs, date, tmp_dir, archive_dir, args.near_real_time_sla
        )
        stream_files["sla"] = sla_files
        counts_before["sla"] = int(len(sla_frame))
        if len(sla_frame) > 0:
            frames.append(sla_frame)
        logger.info("%s: sla -> %d rows from %s", date_str, len(sla_frame), satellites_found)

        check_gates(
            date,
            stream_files,
            satellites_found,
            args.min_satellites,
            args.allow_missing_sla,
            args.allow_missing_in_situ,
        )

        if not frames:
            raise GateFailure(f"{date_str}: no rows extracted from any stream")

        combined = pd.concat(frames, ignore_index=True)
        combined = normalize_longitude(combined)
        combined = apply_policy(combined, date, POLICY)
        combined = _convert_to_potential_temperature(combined)
        combined["obs_id"] = build_obs_ids(combined)
        combined, n_duplicates = dedup(combined, POLICY["dedup_strategy"])
        reject_list = _read_reject_list()
        combined, quality_check_counts = apply_quality_checks(
            combined,
            date,
            POLICY,
            functools.partial(_woa23_surface_temperature, Path(args.woa23_dir)),
            _sea_ice_concentration,
            reject_list,
        )

        counts_after = {
            name: int(((combined["obs_type"] == code) & (combined["qc_keep"] == 1)).sum())
            for name, code in [
                ("currents", OBS_TYPE_DRIFTER_CURRENT),
                ("profiles", OBS_TYPE_ARGO),
                ("drifter_sst", OBS_TYPE_DRIFTER_SST),
                ("sla", OBS_TYPE_SLA),
            ]
        }

        attrs = {
            "title": f"OceanBench class-4 observations {date:%Y-%m-%d}",
            "date": f"{date:%Y-%m-%d}",
            "obs_basis_version": args.obs_basis_version,
            "build_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "builder_script": Path(__file__).name,
            "builder_script_sha256": script_sha,
            "source_datasets": json.dumps(
                {
                    "currents": {"product": CURRENTS_PRODUCT, "dataset": CURRENTS_DATASET},
                    "temperature_salinity": {"product": TS_PRODUCT, "dataset": TS_DATASET},
                    "sla": sla_satellites(args.near_real_time_sla),
                }
            ),
            "sla_satellites_found": json.dumps(satellites_found),
            "source_files": json.dumps(stream_files),
            "package_versions": json.dumps(package_versions()),
            "policy": json.dumps(POLICY),
            "row_counts_before_policy": json.dumps(counts_before),
            "row_counts_after_policy": json.dumps(counts_after),
            "n_duplicates_removed": int(n_duplicates),
            "quality_check_counts": json.dumps(quality_check_counts),
            "reject_list": json.dumps(reject_list.astype(str).to_dict(orient="records")),
            "obs_type_enum": json.dumps({"argo_profile": 1, "drifter_sst": 2, "drifter_current": 3, "sla": 4}),
        }

        ds = combine_to_dataset(combined, date, attrs)
        try:
            url = write_dataset(ds, args.target, date, args.overwrite)
            n_obs = int(ds.sizes["obs"])
        finally:
            ds.close()
            del ds
            gc.collect()

        manifest = {
            "date": f"{date:%Y-%m-%d}",
            "status": "written",
            "target": url,
            "obs_basis_version": args.obs_basis_version,
            "build_timestamp_utc": attrs["build_timestamp_utc"],
            "builder_script_sha256": script_sha,
            "policy": POLICY,
            "source_files": stream_files,
            "sla_satellites_found": satellites_found,
            "row_counts_before_policy": counts_before,
            "row_counts_after_policy": counts_after,
            "n_duplicates_removed": int(n_duplicates),
            "quality_check_counts": quality_check_counts,
            "reject_list": reject_list.astype(str).to_dict(orient="records"),
            "n_obs_total": n_obs,
            "n_obs_kept": int((combined["qc_keep"] == 1).sum()),
            "package_versions": package_versions(),
        }
        manifest_url = write_manifest(manifest, args.target, date)

        logger.info("%s: written %d rows to %s", date_str, n_obs, url)
        return {
            "date": date_str,
            "status": "written",
            "n_obs": n_obs,
            "n_kept": manifest["n_obs_kept"],
            "target": url,
            "manifest": manifest_url,
        }


def _worker(payload: tuple[str, dict, str]) -> dict[str, Any]:
    date_iso, args_dict, script_sha = payload
    args = argparse.Namespace(**args_dict)
    date = dt.date.fromisoformat(date_iso)
    try:
        return process_day(date, args, script_sha)
    except Exception as exc:
        logger.error("%s: failed: %s: %s", date_iso, type(exc).__name__, exc)
        return {"date": date_iso, "status": f"failed: {type(exc).__name__}: {exc}"}


# ============================================================
# CLI
# ============================================================


def parse_dates(args: argparse.Namespace) -> list[dt.date]:
    if args.dates:
        return [pd.Timestamp(d).date() for d in args.dates]
    if not (args.start and args.end):
        raise SystemExit("give either --dates or both --start and --end")
    return [ts.date() for ts in pd.date_range(args.start, args.end, freq="D")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", help="first date, YYYY-MM-DD")
    parser.add_argument("--end", help="last date inclusive, YYYY-MM-DD")
    parser.add_argument("--dates", nargs="+", help="explicit list of dates instead of a range")
    parser.add_argument("--target", default=DEFAULT_TARGET, help=f"output prefix, default {DEFAULT_TARGET}")
    parser.add_argument("--obs-basis-version", default=DEFAULT_OBS_BASIS_VERSION, dest="obs_basis_version")
    parser.add_argument("--archive-dir", default=None, dest="archive_dir", help="keep downloaded source .nc files here")
    parser.add_argument(
        "--woa23-dir", default=DEFAULT_WOA23_DIR, dest="woa23_dir", help="WOA23 files, downloaded when missing"
    )
    parser.add_argument("--tmp-root", default=None, dest="tmp_root", help="parent directory for scratch space")
    parser.add_argument("--overwrite", action="store_true", help="rebuild days that already have a valid manifest")
    parser.add_argument("--allow-missing-sla", action="store_true", dest="allow_missing_sla")
    parser.add_argument(
        "--allow-missing-in-situ",
        action="store_true",
        dest="allow_missing_in_situ",
        help="accept a recent day whose drifter or profile file is not published yet",
    )
    parser.add_argument(
        "--near-real-time-sla",
        action="store_true",
        dest="near_real_time_sla",
        help="read sea level from the near real time product, for days after the reprocessed one",
    )
    parser.add_argument("--min-satellites", type=int, default=DEFAULT_MIN_SATELLITES, dest="min_satellites")
    parser.add_argument("--workers", type=int, default=1, help="number of day-level worker processes")
    parser.add_argument("--results-csv", default=None, dest="results_csv")
    parser.add_argument("--log-level", default="INFO", dest="log_level")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")

    dates = parse_dates(args)
    script_sha = sha256_of_file(Path(__file__))

    logger.info("dates: %d, first %s, last %s", len(dates), dates[0], dates[-1])
    logger.info("target: %s", args.target)
    logger.info("script sha256: %s", script_sha)

    if args.workers > 1:
        payloads = [(d.isoformat(), vars(args), script_sha) for d in dates]
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_worker, payloads))
    else:
        results = [_worker((d.isoformat(), vars(args), script_sha)) for d in dates]

    if args.results_csv:
        pd.DataFrame(results).to_csv(args.results_csv, index=False)

    failed = [r for r in results if str(r.get("status", "")).startswith("failed")]
    for record in failed:
        logger.error("FAILED %s: %s", record["date"], record["status"])
    logger.info(
        "done: %d written, %d skipped, %d failed",
        sum(1 for r in results if r.get("status") == "written"),
        sum(1 for r in results if r.get("status") == "skipped_exists"),
        len(failed),
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
