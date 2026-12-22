# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Speed of reading chunks from our bucket and from Copernicus Marine with one or several processes.

Each case reads other chunks, so that no case gains from the one before. Nothing is decoded.
"""

import asyncio
import itertools
import multiprocessing
import resource
import sys
import time

GLO12 = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/dev/additionnal-data/GLO12"
DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
CHUNKS_IN_ALL = 1920


def open_bucket(case: int):
    from fast.reader import WebStore, open_arrays

    run = ("R20240111", "R20240118", "R20240125", "R20240201", "R20240208", "R20240215")[case]
    return open_arrays(WebStore(f"{GLO12}/glo12_rg_1d-m_fcst_{run}.zarr"))["thetao/thetao"], range(10)


def open_copernicus(case: int):
    from fast.copernicus import open_copernicus_store
    from fast.reader import open_arrays

    store = open_copernicus_store(DATASET, ["sea_water_potential_temperature"], "2024-01-03", "2024-01-12")
    array = open_arrays(store)["thetao"]
    first = array.shape[0] - 600 + 40 * case
    return array, range(first, first + 40)


async def read(array, keys: list[str], requests_at_once: int) -> int:
    free = asyncio.Semaphore(requests_at_once)

    async def size(key: str) -> int:
        async with free:
            try:
                return len(await array.store.get(key))
            except (FileNotFoundError, KeyError):
                return 0

    return sum(await asyncio.gather(*(size(key) for key in keys)))


def work(source: str, case: int, place: int, processes: int, requests: int, barrier, results) -> None:
    array, leads = (open_bucket if source == "bucket" else open_copernicus)(case)
    counts = [-(-size // chunk) for size, chunk in zip(array.shape, array.chunks)]
    levels = range(min(20, counts[1]))
    chunks = itertools.product(leads, levels, range(counts[2]), range(counts[3]))
    keys = [array.key(chunk) for chunk in itertools.islice(chunks, CHUNKS_IN_ALL)][place::processes]
    barrier.wait()
    began, cpu = time.time(), time.process_time()
    received = asyncio.run(read(array, keys, requests // processes))
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    results.put((began, time.time(), received, time.process_time() - cpu, memory))


def measure(source: str, case: int, processes: int, requests: int) -> None:
    context = multiprocessing.get_context("spawn")
    barrier, results = context.Barrier(processes), context.Queue()
    workers = [
        context.Process(target=work, args=(source, case, place, processes, requests, barrier, results))
        for place in range(processes)
    ]
    for worker in workers:
        worker.start()
    began, ended, received, cpu, memory = zip(*(results.get() for _ in workers))
    for worker in workers:
        worker.join()
    seconds, megabytes = max(ended) - min(began), sum(received) / 1e6
    print(
        f"SPEED {source} {processes} processes {requests} requests: {megabytes:.0f} MB in {seconds:.1f} s, "
        f"{megabytes / seconds:.0f} MB/s, CPU {sum(cpu):.1f} s, memory {sum(memory):.1f} GB",
        flush=True,
    )


def main() -> None:
    sources = sys.argv[1:] or ["bucket", "copernicus"]
    for source in sources:
        for case, (processes, requests) in enumerate(((1, 96), (2, 96), (4, 96), (4, 192), (8, 192), (8, 384))):
            measure(source, case, processes, requests)


if __name__ == "__main__":
    main()
