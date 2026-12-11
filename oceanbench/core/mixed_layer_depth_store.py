# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Persistent store of reference mixed layer depths, one small zarr per valid date.

A reference mixed layer depth only depends on the reference, its grid, the depth levels it is computed on (after
the selection at the challenger depths and the depth cap) and the valid date, so it can be computed once and read
by every later run. The store path is::

    <OCEANBENCH_MIXED_LAYER_DEPTH_STORE>/<reference>/grid-<hash>/levels-<count>-<hash>/v<version>/<YYYY-MM-DD>.zarr

Each zarr holds the mixed layer depth field with its coordinates and the depth levels, and attributes that guard its
use: the store version, the code hash of the mixed layer depth algorithm, the gsw and dask versions, and a sha256 of
the field bytes. A date whose entry is missing, whose guard differs from this run or whose checksum fails is computed
as before. The code hash is the sha256 of mixed_layer_depth.py and its depth cap when the store was built. It is kept
per ``ALGORITHM_VERSION``, so increment that version (and add its hash) when the values change.

``OCEANBENCH_MIXED_LAYER_DEPTH_STORE`` is ``s3://bucket/prefix`` (unset: no store).
``evaluation_cache(store_write=True)`` uploads the dates a run computed. ``OCEANBENCH_MIXED_LAYER_DEPTH_STORE_VERIFY=N``
recomputes the first N dates read from the store. If one differs, a warning is logged, the store is turned off for the
rest of the run and every date is computed.
"""

import hashlib
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

import numpy
import xarray
import zarr

from oceanbench.core import runtime_configuration
from oceanbench.core import mixed_layer_depth
from oceanbench.core.s3_client import s3_client

_STORE_VERSION = 1
# Code hash of the mixed layer depth algorithm per ALGORITHM_VERSION, as written in the stored entries.
_ALGORITHM_CODE_HASHES = {1: "913fae0b209e"}
# Written for the record but not compared: dask does not change the values, the sha256 and the recompute check cover it.
_UNGUARDED = ("dask_version",)
VARIABLE = "mixed_layer_depth"

logger = logging.getLogger(__name__)


def store_url() -> str:
    return runtime_configuration.mixed_layer_depth_store_url()


def verify_count() -> int:
    return runtime_configuration.mixed_layer_depth_store_verify_count()


def _short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def _guard() -> dict:
    return {
        "mld_store_version": _STORE_VERSION,
        "mld_code_hash": _ALGORITHM_CODE_HASHES[mixed_layer_depth.ALGORITHM_VERSION],
        "gsw_version": metadata.version("gsw"),
        "dask_version": metadata.version("dask"),
    }


# The depth levels the mixed layer depth is computed on, as compute_mixed_layer_depth selects them.
def levels(reference_dataset: xarray.Dataset) -> numpy.ndarray:
    capped = mixed_layer_depth._cap_depth(mixed_layer_depth._harmonise_dataset(reference_dataset))
    return numpy.asarray(capped[mixed_layer_depth.Dimension.DEPTH.key()].values, dtype="float64")


def _coordinate_hash(field: xarray.DataArray) -> str:
    parts = []
    for dimension in field.dims:
        values = (
            numpy.asarray(field[dimension].values)
            if dimension in field.coords
            else numpy.arange(field.sizes[dimension])
        )
        parts.append(
            f"{dimension}:{values.size}:".encode() + numpy.ascontiguousarray(values.astype("float64")).tobytes()
        )
    return _short_hash(b"|".join(parts))


def entry_prefix(reference_name: str, field: xarray.DataArray, depth_levels: numpy.ndarray) -> str:
    level_hash = _short_hash(numpy.round(depth_levels, 4).tobytes())
    return f"{reference_name}/grid-{_coordinate_hash(field)}/levels-{depth_levels.size}-{level_hash}/v{_STORE_VERSION}"


def _data_checksum(values: numpy.ndarray) -> str:
    return hashlib.sha256(numpy.ascontiguousarray(values).tobytes()).hexdigest()


def _split(url: str) -> tuple[str, str]:
    if not url.startswith("s3://"):
        raise ValueError(f"OCEANBENCH_MIXED_LAYER_DEPTH_STORE must be s3://bucket/prefix, not {url}")
    bucket, _, prefix = url[len("s3://") :].partition("/")
    return bucket, prefix


# The store key of one date: the store prefix, the entry prefix and the date, without empty parts.
def entry_key(prefix: str, date: str) -> str:
    _, store_prefix = _split(store_url())
    return "/".join(part.strip("/") for part in (store_prefix, prefix, f"{date}.zarr") if part.strip("/"))


def _client():
    return s3_client()


def _download(client, bucket: str, key_prefix: str, local: str) -> bool:
    keys = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=key_prefix + "/"):
        keys += [item["Key"] for item in page.get("Contents", [])]
    if not keys:
        return False
    for key in keys:
        target = os.path.join(local, key[len(key_prefix) + 1 :])
        os.makedirs(os.path.dirname(target), exist_ok=True)
        client.download_file(bucket, key, target)
    return True


# Download the store entries (date -> store key prefix) to ``local_directory`` and keep those whose guard matches
# this run and whose data checksum is right. Returns date -> local zarr path.
def fetch(entries: dict[str, str], local_directory: str, field_template: xarray.DataArray) -> dict[str, str]:
    bucket, _ = _split(store_url())
    client = _client()
    expected = _guard()

    def fetch_entry(item):
        date, key_prefix = item
        local = os.path.join(local_directory, f"{date}.zarr")
        shutil.rmtree(local, ignore_errors=True)
        try:
            if not _download(client, bucket, key_prefix, local):
                return date, None, "missing"
            group = zarr.open_group(local, mode="r")
            attributes = dict(group[VARIABLE].attrs)
            mismatched = [
                name for name, value in expected.items() if name not in _UNGUARDED and attributes.get(name) != value
            ]
            if mismatched:
                return date, None, "guard " + ",".join(mismatched)
            values = group[VARIABLE][...]
            if (
                values.shape != field_template.shape
                or values.dtype != field_template.dtype
                or _data_checksum(values) != attributes.get("sha256")
            ):
                return date, None, "checksum"
            return date, local, "hit"
        except Exception as error:  # a broken entry is recomputed, never used
            logger.warning("store entry %s unreadable (%s: %s), computed instead", date, type(error).__name__, error)
            return date, None, f"error {type(error).__name__}"

    found, reasons = {}, {}
    with ThreadPoolExecutor(8) as pool:
        for date, local, reason in pool.map(fetch_entry, entries.items()):
            reasons[reason] = reasons.get(reason, 0) + 1
            if local is None:
                shutil.rmtree(os.path.join(local_directory, f"{date}.zarr"), ignore_errors=True)
            else:
                found[date] = local
    misses = {reason: count for reason, count in reasons.items() if reason != "hit"}
    rejected = {reason: count for reason, count in misses.items() if reason != "missing"}
    if rejected:
        logger.warning(
            "MLD STORE MISMATCH: %d of %d dates rejected (%s), computed instead. Expected guard %s",
            sum(rejected.values()),
            len(entries),
            rejected,
            expected,
        )
    logger.info("store read %d dates: %d hits, misses %s", len(entries), len(found), misses)
    return found


# Write each date (date -> (store key prefix, field)) as a zarr with its guard and upload it.
def upload(fields: dict[str, tuple[str, xarray.DataArray]], depth_levels: numpy.ndarray, local_directory: str) -> None:
    bucket, _ = _split(store_url())
    client = _client()
    attributes = _guard()

    def upload_entry(item):
        date, (key_prefix, field) = item
        values = numpy.asarray(field.values)
        local = os.path.join(local_directory, f"upload-{date}.zarr")
        shutil.rmtree(local, ignore_errors=True)
        dataset = xarray.Dataset(
            {VARIABLE: field.copy(data=values).assign_attrs(**attributes, sha256=_data_checksum(values), date=date)},
            coords={"depth": ("depth", depth_levels)},
        )
        dataset.to_zarr(local, mode="w", consolidated=False)
        for path in sorted(Path(local).rglob("*")):
            if path.is_file():
                client.upload_file(str(path), bucket, f"{key_prefix}/{path.relative_to(local).as_posix()}")
        shutil.rmtree(local, ignore_errors=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(upload_entry, fields.items()))
    logger.info("uploaded %d dates", len(fields))
