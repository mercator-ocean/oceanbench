# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The compressed chunks of a Copernicus Marine dataset, read through the login of the toolbox."""

import copernicusmarine
from copernicusmarine.core_functions import custom_open_zarr
from fast.reader import ToolboxStore

STORES = 8
THREADS_PER_STORE = 8


def open_copernicus_store(dataset_id: str, variables: list[str], first_day: str, last_day: str) -> ToolboxStore:
    """The toolbox chooses the store and logs in, then its store class gives the chunks as they are stored."""
    toolbox_class = custom_open_zarr.CustomS3Store
    used = []

    class RecordedStore(toolbox_class):
        def __init__(self, *arguments, **options):
            super().__init__(*arguments, **options)
            used.append((arguments, options))

    custom_open_zarr.CustomS3Store = RecordedStore
    try:
        copernicusmarine.open_dataset(
            dataset_id=dataset_id,
            variables=variables,
            start_datetime=f"{first_day}T00:00:00",
            end_datetime=f"{last_day}T00:00:00",
            chunk_size_limit=0,
        ).close()
    finally:
        custom_open_zarr.CustomS3Store = toolbox_class
    arguments, options = used[-1]
    # One store of the toolbox keeps at most 10 connections, so several are used in turn.
    return ToolboxStore([toolbox_class(*arguments, **options) for _ in range(STORES)], STORES * THREADS_PER_STORE)
