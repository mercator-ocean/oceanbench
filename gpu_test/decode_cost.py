# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Time of decoding fields alone or in groups, with a new nvCOMP codec for each call or one for each thread."""

import functools
import time
from concurrent.futures import ThreadPoolExecutor

import cupy
import numpy
from numcodecs.blosc import Blosc

from oceanbench.core import gpu_decoding

FIELDS = 384
codec_of_thread = gpu_decoding._codec_of_thread


def field_chunks(rows: int, columns: int, chunk_count: int) -> list[bytes]:
    waves = numpy.sin(numpy.arange(rows)[:, None] / 50) * numpy.cos(numpy.arange(columns) / 70) * 10
    noise = numpy.random.default_rng(0).normal(0, 0.01, (rows, columns))
    values = numpy.round(waves + noise, 3).astype("f4")
    return [Blosc("lz4", 5, Blosc.SHUFFLE).encode(values)] * chunk_count


def measured(name: str, chunks: list[bytes], chunk_bytes: int, fields_together: int, threads: int) -> None:
    calls = FIELDS // fields_together
    decode = functools.partial(gpu_decoding.decode_chunks, chunks * fields_together, chunk_bytes)

    def run(_) -> None:
        decode()

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(run, range(4 * threads)))
        begin, begin_cpu = time.time(), time.process_time()
        list(pool.map(run, range(calls)))
        cupy.cuda.get_current_stream().synchronize()
        seconds, cpu_seconds = time.time() - begin, time.process_time() - begin_cpu
    print(
        f"{name:20} {fields_together:3} fields together, {threads:2} threads: "
        f"{1000 * seconds / FIELDS:6.2f} ms a field, CPU {1000 * cpu_seconds / FIELDS:6.2f} ms",
        flush=True,
    )


for grid, rows, columns, chunk_count in (("1/4 degree", 721, 1440, 1), ("1/12 degree", 512, 2048, 12)):
    chunks = field_chunks(rows, columns, chunk_count)
    print(grid, len(chunks[0]), "of", 4 * rows * columns, "bytes")
    for name, codec in (("new codec", codec_of_thread.__wrapped__), ("codec of the thread", codec_of_thread)):
        gpu_decoding._codec_of_thread = codec
        for fields_together, threads in ((1, 1), (1, 8), (1, 32), (8, 1), (8, 4), (32, 2)):
            measured(name, chunks, 4 * rows * columns, fields_together, threads)
