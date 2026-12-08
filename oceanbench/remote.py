# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
This module exposes the remote store that OceanBench reads its own datasets with, for challenger code that opens
its stores itself.
"""

from typing import Any

import zarr

from oceanbench.core.remote_http import remote_zarr_store


def zarr_store(url: str, storage_options: dict[str, Any] | None = None) -> zarr.storage.FSStore:
    """
    A read-only zarr store at ``url``. Over http(s), transient errors (disconnects, timeouts, 429 and 5xx) are
    retried with backoff, as for the datasets OceanBench opens, and a chunk that fails to download raises instead of
    being read as missing. A chunk whose bytes arrive but do not decode is read again a few times before zarr raises
    its decode error.

    Parameters
    ----------
    url : str
        The zarr store URL.
    storage_options : dict, optional
        Options of the fsspec file system.

    Returns
    -------
    FSStore
        The store, to pass to ``xarray.open_dataset`` or ``xarray.open_mfdataset`` with ``engine="zarr"``.
    """
    return remote_zarr_store(url, storage_options)
