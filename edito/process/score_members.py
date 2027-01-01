# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Class IV sums of the 20 Njord members, one start date at a time, each written to a development folder."""

import json
import logging
import os
import resource
import sys
import time
from datetime import date, datetime, timezone
from http import HTTPStatus
from pathlib import Path

import aiohttp
import botocore.exceptions
import dask
import numpy
from edito_client import without_secrets

from oceanbench.core import metrics, remote_http, sharding
from oceanbench.core.s3_client import s3_client

BUCKET = "oceanbench-bucket"
PREFIX = "dev/benchmark/julien-test-taylor-members/njord-2024"
LAST_START_DATE = date(2024, 12, 25)
_STOP_KEY = f"{PREFIX}/_STOPPED_TOO_MANY_REQUESTS"
_MEMBERS_COUNT = 20
_PARALLEL_READS = 4
_SECONDS_KEPT_BEFORE_THE_STOP = 1.3
_MEMBERS_URL = (
    "https://huggingface.co/datasets/deinal/njord-forecasts/resolve/"
    "73e67b2ce0153add148e2991a2c404d5445d6a0f/njord_ifs_ens_mean_ensemble_forecasts.zarr"
)
_STANDARD_NAMES = {
    "zos": "sea_surface_height_above_geoid",
    "thetao": "sea_water_potential_temperature",
    "so": "sea_water_salinity",
    "uo": "eastward_sea_water_velocity",
    "vo": "northward_sea_water_velocity",
}


class _Refusals:
    """Without this, the reads of OceanBench wait and ask again after "too many requests"."""

    def __init__(self) -> None:
        self.seen = False
        self._is_retriable = remote_http._is_retriable_request_error

    def is_retriable(self, error: BaseException) -> bool:
        if isinstance(error, aiohttp.ClientResponseError) and error.status == HTTPStatus.TOO_MANY_REQUESTS:
            self.seen = True
            return False
        return self._is_retriable(error)


def _log(text: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {text}", flush=True)


def _members(start_date: str):
    dataset = remote_http.open_remote_zarr(_MEMBERS_URL, chunks={})[list(_STANDARD_NAMES)]
    dataset = dataset.sel(first_day_datetime=[numpy.datetime64(start_date, "ns")], latitude=slice(-78.0, None))
    if dataset.sizes["ensemble_member"] != _MEMBERS_COUNT:
        raise ValueError(f"{dataset.sizes['ensemble_member']} members instead of {_MEMBERS_COUNT}")
    for key, standard_name in _STANDARD_NAMES.items():
        dataset[key].attrs["standard_name"] = standard_name
    return dataset


def _exists(client, key: str) -> bool:
    try:
        client.head_object(Bucket=BUCKET, Key=key)
        return True
    except botocore.exceptions.ClientError as error:
        if error.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return False
        raise


def _score(start_date: str, path: Path) -> None:
    with dask.config.set(num_workers=_PARALLEL_READS):
        _table, sums = metrics.class4_rmsd_and_sums_compared_to_observations(
            _members(start_date), "global", last_start_date=LAST_START_DATE
        )
    if sums is None or sums.sums.empty:
        raise ValueError("no Class IV sums")
    sharding._write_class4_sums(sums, path)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    start_dates = os.environ["START_DATES"].split(",")
    stop_at = datetime.fromisoformat(os.environ["STOP_AT"]).timestamp()
    work_directory = Path(os.environ["WORK_DIRECTORY"])
    client = None if os.environ.get("LOCAL_ONLY") else s3_client()
    refusals = _Refusals()
    remote_http._is_retriable_request_error = refusals.is_retriable
    longest, failed = 0.0, []
    _log(f"{len(start_dates)} start dates, stop at {os.environ['STOP_AT']}")
    for start_date in start_dates:
        key = f"{PREFIX}/starts/{start_date}.json"
        if client and _exists(client, _STOP_KEY):
            _log("another job was refused for too many requests: stopping")
            break
        if client and _exists(client, key):
            _log(f"{start_date}: already there")
            continue
        if time.time() + _SECONDS_KEPT_BEFORE_THE_STOP * longest > stop_at:
            _log(f"{start_date}: not started, too near the stop time")
            break
        begin = time.time()
        path = work_directory / f"{start_date}.json"
        try:
            _score(start_date, path)
        except Exception as error:
            if refusals.seen:
                _log(f"{start_date}: HTTP 429, too many requests: stopping every job")
                if client:
                    client.put_object(Bucket=BUCKET, Key=_STOP_KEY, Body=start_date.encode())
                break
            failed.append(start_date)
            _log("\n".join(without_secrets(f"{start_date}: FAILED {type(error).__name__}: {error}".splitlines())))
            continue
        longest = max(longest, time.time() - begin)
        if client:
            client.upload_file(str(path), BUCKET, key)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        _log(f"{start_date}: done in {time.time() - begin:.0f} s, peak memory so far {peak:.2f} GB")
    _log(f"finished, failed: {json.dumps(failed)}")
    sys.exit(0)


if __name__ == "__main__":
    main()
