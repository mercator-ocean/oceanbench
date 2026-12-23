# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Seconds and processor seconds to read the same chunks in several ways, without decoding them.

python read_cost.py bucket|copernicus WAY PROCESSES THREADS [GIGABYTES]
Ways of the bucket: loops (one event loop for each field), one-loop, sockets (http.client into kept buffers).
Way of Copernicus: toolbox. TOKIO_WORKER_THREADS is read by obstore.
"""

import asyncio
import http.client
import multiprocessing
import queue
import resource
import ssl
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from unittest.mock import patch

HOST = "s3.waw3-1.cloudferro.com"
KEYS_TOGETHER = 16


def bucket_chunks(gigabytes):
    import re
    import urllib.request

    from datetime import datetime

    from oceanbench.core.challenger_datasets import _glo12_dataset_path

    prefix = _glo12_dataset_path(datetime(2024, 1, 3)).split("/oceanbench-bucket/")[1]
    chunks, marker = [], ""
    while sum(size for _, size in chunks) < gigabytes * 1e9:
        address = f"https://{HOST}/oceanbench-bucket?prefix={prefix}/thetao/&max-keys=1000&marker={marker}"
        page = urllib.request.urlopen(address).read().decode()
        found = re.findall("<Key>(.*?)</Key>.*?<Size>(\\d+)</Size>", page)
        chunks += [(key, int(size)) for key, size in found if int(size) > 100_000]
        marker = found[-1][0]
    kept, total = [], 0
    for key, size in chunks:
        if total < gigabytes * 1e9:
            kept.append(key.split(f"{prefix}/")[1])
            total += size
    return f"https://{HOST}/oceanbench-bucket/{prefix}", kept


def copernicus_chunks(gigabytes):
    import copernicusmarine
    from copernicusmarine.core_functions import custom_open_zarr

    made = []
    original = custom_open_zarr.CustomS3Store

    def remembered(**options):
        made.append(options)
        return original(**options)

    with patch.object(custom_open_zarr, "CustomS3Store", remembered):
        dataset = copernicusmarine.open_dataset(
            dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
            dataset_part="default",
            variables=["thetao"],
            start_datetime="2024-01-03T00:00:00",
            end_datetime="2024-01-12T00:00:00",
        )
    day = int((dataset.time.values[0].astype("datetime64[D]") - dataset_origin(made[-1])).astype(int))
    keys = [
        f"thetao/{day + lead}.{level}.{row}.{column}"
        for lead, level, row, column in product(range(10), range(20, 50), range(4), range(3))
    ]
    return made[-1], keys[: int(gigabytes * 1e9 / 1.2e6)]


def dataset_origin(options):
    import json

    import numpy
    from copernicusmarine.core_functions import custom_open_zarr

    store = custom_open_zarr.CustomS3Store(**options)
    units = json.loads(bytes(store["time/.zattrs"]))["units"]
    print(units)
    import zarr

    first = zarr.open(store, mode="r")["time"][0]
    unit = {"hours": "h", "days": "D", "minutes": "m", "seconds": "s"}[units.split()[0]]
    return (numpy.datetime64(units.split()[2]) + numpy.timedelta64(int(first), unit)).astype("datetime64[D]")


def parts(keys):
    return [keys[first : first + KEYS_TOGETHER] for first in range(0, len(keys), KEYS_TOGETHER)]


def obstore_reader(url):
    from obstore.store import HTTPStore

    store = HTTPStore.from_url(url, client_options={"timeout": "120s", "pool_max_idle_per_host": "256"})

    async def read(key):
        return len(await (await store.get_async(key)).bytes_async())

    return read


def loops(url, keys, threads):
    read = obstore_reader(url)

    async def read_all(some):
        return sum(await asyncio.gather(*map(read, some)))

    with ThreadPoolExecutor(threads) as pool:
        return sum(pool.map(lambda some: asyncio.run(read_all(some)), parts(keys)))


def one_loop(url, keys, threads):
    read = obstore_reader(url)

    async def read_all():
        free = asyncio.Semaphore(threads * KEYS_TOGETHER)

        async def read_one(key):
            async with free:
                return await read(key)

        return sum(await asyncio.gather(*map(read_one, keys)))

    return asyncio.run(read_all())


def sockets(url, keys, threads):
    folder = url.split(HOST)[1]
    context = ssl.create_default_context()
    left, sizes = queue.SimpleQueue(), []
    for key in keys:
        left.put(key)

    def read_some():
        connection = http.client.HTTPSConnection(HOST, context=context, timeout=120)
        kept = bytearray(8 * 2**20)
        while True:
            try:
                key = left.get_nowait()
            except queue.Empty:
                return
            connection.request("GET", f"{folder}/{key}")
            response = connection.getresponse()
            size, view = response.length, memoryview(kept)
            read = 0
            while read < size:
                read += response.readinto(view[read:size])
            response.read()
            sizes.append(size)

    readers = [threading.Thread(target=read_some) for _ in range(threads * KEYS_TOGETHER // 2)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join()
    return sum(sizes)


def toolbox(options, keys, threads):
    from copernicusmarine.core_functions import custom_open_zarr

    store = custom_open_zarr.CustomS3Store(**options)
    with ThreadPoolExecutor(threads) as pool:
        return sum(len(chunk or b"") for chunk in pool.map(store.get, keys))


def warm(_):
    import copernicusmarine.core_functions.custom_open_zarr  # noqa: F401
    import obstore.store  # noqa: F401

    time.sleep(1)


def measured(way, source, keys, threads):
    before = resource.getrusage(resource.RUSAGE_SELF)
    size = {"loops": loops, "one-loop": one_loop, "sockets": sockets, "toolbox": toolbox}[way](source, keys, threads)
    after = resource.getrusage(resource.RUSAGE_SELF)
    return size, after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime


def main():
    place, way, processes, threads = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    gigabytes = float(sys.argv[5]) if len(sys.argv) > 5 else 3
    source, keys = {"bucket": bucket_chunks, "copernicus": copernicus_chunks}[place](gigabytes)
    with ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(warm, range(processes)))
        began = time.perf_counter()
        shares = [pool.submit(measured, way, source, keys[number::processes], threads) for number in range(processes)]
        results = [share.result() for share in shares]
        seconds = time.perf_counter() - began
    size, user, system = (sum(values) for values in zip(*results))
    print(
        f"READ {place} {way} {processes} x {threads}: {len(keys)} chunks, {size / 1e9:.2f} GB, {seconds:.1f} s,"
        f" {size / 1e6 / seconds:.0f} MB/s, processor s for one GB: user {user / size * 1e9:.2f}"
        f" system {system / size * 1e9:.2f}"
    )


if __name__ == "__main__":
    main()
