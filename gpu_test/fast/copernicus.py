# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The compressed chunks of a Copernicus Marine dataset, read through the login of the toolbox."""

import asyncio
import ctypes
import mmap
import multiprocessing
import os
from concurrent.futures import Future, ProcessPoolExecutor

from fast import toolbox_process

PROCESSES = 4
_processes = None


def _pool() -> ProcessPoolExecutor:
    global _processes
    if _processes is None:
        _processes = ProcessPoolExecutor(
            PROCESSES,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=toolbox_process.end_with,
            initargs=(os.getpid(),),
        )
    return _processes


class ToolboxStore:
    """A store of the toolbox. Other processes read the chunks and hand them over in shared memory."""

    keys_at_once = 2 * toolbox_process.THREADS

    def __init__(self, found: Future):
        self.found = found

    async def get(self, key: str):
        (content,) = await self.get_many([key])
        if content is None:
            raise KeyError(key)
        return content

    async def get_many(self, keys: list[str]) -> list:
        """The content of each chunk, or None if it does not exist."""
        store = await asyncio.wrap_future(self.found)
        # A file in memory only. Some builds of Python do not have this call of the system.
        file = ctypes.CDLL(None).memfd_create(b"chunks", 1)
        try:
            path = f"/proc/{os.getpid()}/fd/{file}"
            places = await asyncio.wrap_future(_pool().submit(toolbox_process.read_chunks, store, keys, path))
            total = os.fstat(file).st_size
            shared = memoryview(mmap.mmap(file, total)) if total else None
        finally:
            os.close(file)
        return [None if place is None else shared[place[0] : place[0] + place[1]] for place in places]


def open_copernicus_store(dataset_id: str, variables: list[str], first_day: str, last_day: str) -> ToolboxStore:
    """Comes back at once, the toolbox looks for the store in the background."""
    return ToolboxStore(_pool().submit(toolbox_process.find_store, dataset_id, variables, first_day, last_day))
