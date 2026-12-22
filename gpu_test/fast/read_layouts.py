# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Speed of reading stores with different chunk sizes from our bucket, then the same content from the disk of the node.

python fast/read_layouts.py FOLDER_ON_DISK

Nothing is decoded. The file is taken out of the memory of the system before it is read, so that the disk is measured.
"""

import asyncio
import itertools
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fast.reader import WebStore, open_arrays

BUCKET = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket"
STORES = (
    ("dev/additionnal-data/GLO12/glo12_rg_1d-m_fcst_R20240222.zarr", "thetao/thetao"),
    ("public/ml-forecast-outputs/xihe/20240110.zarr", "thetao"),
    ("public/ml-forecast-outputs/glonet/20240110.zarr", "thetao"),
    ("public/glo14/20240110.zarr", "thetao"),
)
BYTES_WANTED = 2_000_000_000
REQUESTS = (96, 256)


async def read(array, keys: list[str], requests: int) -> list[bytes]:
    free = asyncio.Semaphore(requests)

    async def content(key: str) -> bytes:
        async with free:
            try:
                return await array.store.get(key)
            except FileNotFoundError:
                return b""

    return await asyncio.gather(*(content(key) for key in keys))


def report(name: str, sizes: list[int], seconds: float) -> None:
    total = sum(sizes) / 1e6
    present = [size for size in sizes if size]
    print(
        f"LAYOUT {name}: {total:.0f} MB in {len(present)} chunks of {total / len(present):.2f} MB, "
        f"{seconds:.2f} s, {total / seconds:.0f} MB/s",
        flush=True,
    )


def measure_disk(folder: Path, buffers: list[bytes]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / str(place) for place in range(len(buffers))]
    sizes = [len(buffer) for buffer in buffers]

    def write(path: Path, buffer: bytes) -> None:
        with open(path, "wb") as file:
            file.write(memoryview(buffer))
            file.flush()
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    with ThreadPoolExecutor(32) as pool:
        for name, action in (
            ("disk write", lambda: list(pool.map(write, paths, buffers))),
            ("disk read", lambda: list(pool.map(Path.read_bytes, paths))),
            ("disk read again, from memory", lambda: list(pool.map(Path.read_bytes, paths))),
        ):
            began = time.perf_counter()
            action()
            report(name, sizes, time.perf_counter() - began)
    for path in paths:
        path.unlink()


def main() -> None:
    buffers = []
    for path, variable in STORES:
        array = open_arrays(WebStore(f"{BUCKET}/{path}"))[variable]
        counts = [-(-size // chunk) for size, chunk in zip(array.shape, array.chunks)]
        keys = [array.key(chunk) for chunk in itertools.product(*map(range, counts))]
        chunk_bytes = math.prod(array.chunks) * array.stored_dtype.itemsize
        # Compressed chunks have about half of their size.
        wanted = min(len(keys) // len(REQUESTS), 2 * BYTES_WANTED // chunk_bytes)
        for case, requests in enumerate(REQUESTS):
            began = time.perf_counter()
            buffers = asyncio.run(read(array, keys[case * wanted : (case + 1) * wanted], requests))
            seconds = time.perf_counter() - began
            report(f"{path.split('/')[-2]} {array.chunks}, {requests} requests", list(map(len, buffers)), seconds)
        if path == STORES[0][0]:
            measure_disk(Path(sys.argv[1]), buffers)


if __name__ == "__main__":
    main()
