# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Read chunks of one GLO12 forecast from the public bucket with several numbers of requests at once."""

import asyncio
import json
import sys
import time

import aiohttp


async def fetch(session, limit, url):
    async with limit, session.get(url) as response:
        if response.status != 200:
            return 0
        return len(await response.read())


async def measure(urls, at_once):
    limit = asyncio.Semaphore(at_once)
    connector = aiohttp.TCPConnector(limit=at_once)
    async with aiohttp.ClientSession(connector=connector) as session:
        begin = time.perf_counter()
        sizes = await asyncio.gather(*(fetch(session, limit, url) for url in urls))
        seconds = time.perf_counter() - begin
    return {
        "at_once": at_once,
        "read": sum(size > 0 for size in sizes),
        "megabytes": round(sum(sizes) / 1e6, 1),
        "megabytes_per_second": round(sum(sizes) / 1e6 / seconds, 1),
    }


def chunk_url(base, index):
    field, tile = divmod(index, 16)
    day, depth = divmod(field, 50)
    return f"{base}/thetao/thetao/{day}.{depth}.{tile // 4}.{tile % 4}"


def main():
    base, output = sys.argv[1:3]
    results = []
    first = 0
    for at_once in (1, 8, 32, 96):
        count = {1: 30, 8: 200, 32: 800, 96: 1600}[at_once]
        urls = [chunk_url(base, first + i) for i in range(count)]
        first += count
        results.append(asyncio.run(measure(urls, at_once)))
        print("READ", results[-1], flush=True)
    with open(output, "w") as file:
        json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
