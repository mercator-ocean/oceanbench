# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Work done with the Copernicus Marine toolbox in processes of their own.

The requests of the toolbox are Python code. In threads of the evaluation they slow everything else down.
"""

import itertools
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import copernicusmarine
from copernicusmarine.core_functions import custom_open_zarr

THREADS = 24
# One store of the toolbox keeps at most 10 connections, so several are used in turn.
STORES = 3

_stores = {}
_threads = ThreadPoolExecutor(THREADS)


def end_with(parent: int) -> None:
    """End this process when the evaluation is gone. Otherwise it waits for ever after a crash."""

    def watch():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def find_store(dataset_id: str, variables: list[str], first_day: str, last_day: str) -> tuple:
    """The toolbox chooses the store and logs in. The answer is what its store class needs to read the chunks."""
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
    return used[-1]


def read_chunks(store: tuple, keys: list[str], shared_memory: str) -> list[tuple[int, int] | None]:
    """Write the chunks in the shared memory as they come. Return where each one is, or None if it does not exist."""
    arguments, options = store
    name = repr(store)
    if name not in _stores:
        _stores[name] = itertools.cycle(
            [custom_open_zarr.CustomS3Store(*arguments, **options) for _ in range(STORES)]
        )
    stores = [next(_stores[name]) for _ in keys]
    lock, end = threading.Lock(), 0
    file = os.open(shared_memory, os.O_RDWR)

    def read(place: int):
        nonlocal end
        try:
            content = stores[place][keys[place]]
        except KeyError:
            return None
        with lock:
            start, end = end, end + len(content)
        os.pwrite(file, content, start)
        return start, len(content)

    try:
        return list(_threads.map(read, range(len(keys))))
    finally:
        os.close(file)
