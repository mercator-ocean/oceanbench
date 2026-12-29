# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Awaitable, Callable, Iterable, Sequence
from functools import partial
from http import HTTPStatus
from itertools import takewhile
from typing import Any, TypeVar
import asyncio
import json
import logging
import re
import zlib

import aiohttp
import numcodecs
import numcodecs.abc
import xarray
import zarr
from fsspec.implementations.http import HTTPFileSystem

from oceanbench.core.cloudferro import zarr_storage_options

from oceanbench.core.runtime_configuration import current_runtime_configuration

FIRST_RETRY_BACKOFF_SECONDS = 4
MAXIMUM_RETRY_BACKOFF_SECONDS = 32
RETRIABLE_REQUEST_ERRORS = (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, TimeoutError, ConnectionError)

# FSStore reads these as an absent chunk (fill value); fsspec raises KeyError for absent keys,
# so download failures (OSError subclasses) propagate instead of being staged as fill values.
REMOTE_ZARR_STORE_MISSING_KEY_EXCEPTIONS: tuple[type[BaseException], ...] = (KeyError,)

REMOTE_ZARR_LOGGER = logging.getLogger(__name__)

_DAMAGED_CHUNK_READS_COUNT = 3
_CHUNK_COORDINATES_PATTERN = re.compile(r"[0-9]+(\.[0-9]+)*")
_CHUNK_DECODING_ERRORS = (RuntimeError, ValueError, EOFError, OSError, zlib.error)

CALLBACK_RESULT = TypeVar("CALLBACK_RESULT")
DATASET = TypeVar("DATASET")


class IncompleteRemoteDatasetError(RuntimeError):
    pass


def _is_retriable_request_error(error: BaseException) -> bool:
    if isinstance(error, aiohttp.ClientResponseError):
        return error.status == HTTPStatus.TOO_MANY_REQUESTS or error.status >= HTTPStatus.INTERNAL_SERVER_ERROR
    return isinstance(error, RETRIABLE_REQUEST_ERRORS)


def _error_text(error: BaseException) -> str:
    try:
        return str(error)
    except AttributeError:
        return ""


def _request_error_description_without_headers(error: BaseException) -> str:
    if isinstance(error, aiohttp.ClientResponseError):
        return f"HTTP {error.status} {error.message}".rstrip()
    error_text = _error_text(error)
    return f"{type(error).__name__}: {error_text}" if error_text else type(error).__name__


def _retry_backoff_seconds(attempt: int) -> int:
    return min(MAXIMUM_RETRY_BACKOFF_SECONDS, FIRST_RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))


async def _request_with_retries(url: str, request: Callable[[], Awaitable[CALLBACK_RESULT]]) -> CALLBACK_RESULT:
    attempts_count = current_runtime_configuration().remote_retries
    for attempt in range(1, attempts_count):
        try:
            return await request()
        except Exception as error:
            if not _is_retriable_request_error(error):
                raise
            backoff_seconds = _retry_backoff_seconds(attempt)
            REMOTE_ZARR_LOGGER.warning(
                "Remote request for %s failed (%s/%s): %s. Retrying in %ss.",
                url,
                attempt,
                attempts_count,
                _request_error_description_without_headers(error),
                backoff_seconds,
            )
        await asyncio.sleep(backoff_seconds)
    return await request()


class RetryingHTTPFileSystem(HTTPFileSystem):
    async def _cat_file(self, url, start=None, end=None, **kwargs):
        return await _request_with_retries(url, partial(super()._cat_file, url, start=start, end=end, **kwargs))

    async def _info(self, url, **kwargs):
        return await _request_with_retries(url, partial(super()._info, url, **kwargs))


def require_remote_dataset_dimensions(
    dataset: DATASET,
    expected_dimensions: Iterable[str],
    operation_name: str,
) -> DATASET:
    missing_dimensions = sorted(set(expected_dimensions) - set(dataset.dims))
    if missing_dimensions:
        raise IncompleteRemoteDatasetError(
            f"Remote dataset opened without expected dimensions {missing_dimensions} during {operation_name}. "
            f"Available dimensions: {sorted(dataset.dims)}"
        )
    return dataset


def _file_system_arguments(url: str, storage_options: dict[str, Any] | None) -> dict[str, Any]:
    if url.startswith(("http://", "https://")):
        return {"fs": RetryingHTTPFileSystem(**(storage_options or {}))}
    return storage_options or {}


def _array_path(chunk_key: str) -> str | None:
    key_parts = chunk_key.split("/")
    chunk_coordinates_count = len(list(takewhile(_CHUNK_COORDINATES_PATTERN.fullmatch, reversed(key_parts))))
    return "/".join(key_parts[:-chunk_coordinates_count]) if chunk_coordinates_count else None


def _decodes(compressor: numcodecs.abc.Codec, chunk: Any) -> bool:
    try:
        compressor.decode(chunk)
        return True
    except _CHUNK_DECODING_ERRORS:
        return False


class _FSStoreRereadingUndecodableChunks(zarr.storage.FSStore):
    def __init__(self, *arguments, **keyword_arguments) -> None:
        super().__init__(*arguments, **keyword_arguments)
        self._compressors: dict[str, numcodecs.abc.Codec | None] = {}

    def getitems(self, keys, *, contexts):
        chunks = super().getitems(keys, contexts=contexts)
        return {key: self._checked_chunk(key, chunk) for key, chunk in chunks.items()}

    def _compressor(self, array_path: str) -> numcodecs.abc.Codec | None:
        if array_path not in self._compressors:
            metadata_key = f"{array_path}/.zarray" if array_path else ".zarray"
            try:
                compressor = json.loads(self[metadata_key]).get("compressor")
            except KeyError:
                compressor = None
            self._compressors[array_path] = numcodecs.get_codec(compressor) if compressor else None
        return self._compressors[array_path]

    def _checked_chunk(self, key: str, chunk: Any) -> Any:
        array_path = _array_path(key)
        compressor = self._compressor(array_path) if array_path is not None else None
        for read in range(1, _DAMAGED_CHUNK_READS_COUNT):
            if compressor is None or _decodes(compressor, chunk):
                return chunk
            REMOTE_ZARR_LOGGER.warning(
                "Chunk %s of %s did not decode (read %s/%s). Reading it again.",
                key,
                self.path,
                read,
                _DAMAGED_CHUNK_READS_COUNT,
            )
            chunk = self[key]
        return chunk


def remote_zarr_store(
    url: str,
    storage_options: dict[str, Any] | None = None,
) -> zarr.storage.FSStore:
    if storage_options is None:
        storage_options = zarr_storage_options(url)
    return _FSStoreRereadingUndecodableChunks(
        url,
        mode="r",
        exceptions=REMOTE_ZARR_STORE_MISSING_KEY_EXCEPTIONS,
        **_file_system_arguments(url, storage_options),
    )


def open_remote_zarr(
    url: str,
    storage_options: dict[str, Any] | None = None,
    **open_dataset_keyword_arguments: Any,
) -> xarray.Dataset:
    if "s3.waw3-1.cloudferro.com" in url:
        if storage_options is not None:
            open_dataset_keyword_arguments["storage_options"] = storage_options
        return xarray.open_zarr(url, **open_dataset_keyword_arguments)
    return xarray.open_zarr(remote_zarr_store(url, storage_options), **open_dataset_keyword_arguments)


def open_remote_multizarr(
    urls: Sequence[str],
    storage_options: dict[str, Any] | None = None,
    **open_mfdataset_keyword_arguments: Any,
) -> xarray.Dataset:
    preprocess = open_mfdataset_keyword_arguments.pop("preprocess", None)
    combine = open_mfdataset_keyword_arguments.pop("combine", "by_coords")
    concat_dim = open_mfdataset_keyword_arguments.pop("concat_dim", None)
    open_mfdataset_keyword_arguments.pop("parallel", None)
    datasets = [open_remote_zarr(url, storage_options, **open_mfdataset_keyword_arguments) for url in urls]
    if preprocess is not None:
        datasets = [preprocess(dataset) for dataset in datasets]
    if combine == "nested":
        return xarray.combine_nested(datasets, concat_dim=concat_dim)
    return xarray.combine_by_coords(datasets)
