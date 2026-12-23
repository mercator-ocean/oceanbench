# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2


"""Time to decode chunks when the streams that are not compressed are copied by an own kernel, and by CuPy."""

import time
from functools import lru_cache

import cupy
import numpy
from numcodecs.blosc import Blosc

from oceanbench.core import gpu_decoding
from oceanbench.core.gpu_decoding import Streams

_KERNEL_THREADS = 256
_COPY_KERNEL = """
extern "C" __global__ void copy_streams(
    const unsigned char* source, unsigned char* target,
    const long long* source_starts, const long long* target_starts, const long long* first_bytes, int stream_count)
{
    long long step = gridDim.x * (long long)blockDim.x;
    long long first = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    for (long long byte = first; byte < first_bytes[stream_count]; byte += step)
    {
        int low = 0, high = stream_count;
        while (high - low > 1) {
            int middle = (low + high) / 2;
            if (first_bytes[middle] <= byte) low = middle; else high = middle;
        }
        long long within = byte - first_bytes[low];
        target[target_starts[low] + within] = source[source_starts[low] + within];
    }
}
"""


@lru_cache(maxsize=1)
def _copy_kernel():
    return cupy.RawKernel(_COPY_KERNEL, "copy_streams")


def copy_with_kernel(source, target, streams: Streams) -> None:
    first_bytes = numpy.concatenate([[0], numpy.cumsum(streams.source_bytes)])
    if first_bytes[-1] == 0:
        return
    block_count = min(65535, -(-int(first_bytes[-1]) // _KERNEL_THREADS))
    positions = (cupy.asarray(values) for values in (streams.source_starts, streams.target_starts, first_bytes))
    _copy_kernel()(
        (block_count * _KERNEL_THREADS,),
        (_KERNEL_THREADS,),
        (source, target, *positions, numpy.int32(len(streams.source_bytes))),
    )


def chunks_of_fields(items: int) -> list[bytes]:
    random = numpy.random.default_rng(0)
    values = numpy.sin(numpy.linspace(0, 20, items)) + 1e-3 * random.standard_normal(items)
    compressor = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE)
    return [compressor.encode((values + number).astype("f4")) for number in range(4)]


def measure(name: str, chunks: list[bytes], chunk_bytes: int) -> None:
    seconds = []
    for _ in range(6):
        began = time.perf_counter()
        gpu_decoding.decode_chunks(chunks, chunk_bytes)
        cupy.cuda.get_current_stream().synchronize()
        seconds.append(time.perf_counter() - began)
    memory = cupy.get_default_memory_pool().total_bytes() / 1e9
    print(name, *(f"{1000 * second:.1f}" for second in seconds), f"ms, card {memory:.1f} GB")
    cupy.get_default_memory_pool().free_all_blocks()


copies = {"cupy": gpu_decoding._copy_stored_streams, "kernel": copy_with_kernel}
for items, count in [(65_536, 72), (65_536, 2304), (819_200, 12), (819_200, 384)]:
    chunks = (chunks_of_fields(items) * count)[:count]
    for name, copy in [*copies.items(), *copies.items()]:
        gpu_decoding._copy_stored_streams = copy
        measure(f"{count} chunks of {items * 4 / 1e6:.2f} MB, {name}:", chunks, items * 4)
