# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Decompress Blosc LZ4 chunks on the GPU.

A Blosc chunk is a header, the start of each block, and the blocks. Each block holds one LZ4 stream for each byte of
the item, because the bytes were shuffled before. All the streams of all the chunks are decoded in one batch, then the
shuffle is undone. No library reads Blosc on the GPU, nvCOMP decodes the LZ4 streams inside.
"""

from collections import deque
from concurrent.futures import Future
from functools import lru_cache
from threading import Lock
from typing import NamedTuple

import numpy

from oceanbench.core.arrays import gpu_memory

_HEADER_BYTES = 16
_SHUFFLED = 0x1
_STORED = 0x2
_BIT_SHUFFLED = 0x4
_NOT_SPLIT = 0x10
_LZ4_FORMAT = 1
_PINNED_STEP = 64 * 2**20
_LARGEST_BATCH = 2 * 2**30
_BATCH_SHARE_OF_MEMORY = 1 / 24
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


class Streams(NamedTuple):
    source_starts: numpy.ndarray
    source_bytes: numpy.ndarray
    target_starts: numpy.ndarray
    target_bytes: numpy.ndarray

    def selected(self, selection: numpy.ndarray) -> "Streams":
        return Streams(*(column[selection] for column in self))


class ChunkKind(NamedTuple):
    flags: int
    item_bytes: int
    block_bytes: int


def _integers_at(data: numpy.ndarray, positions: numpy.ndarray) -> numpy.ndarray:
    return data[positions[:, None] + numpy.arange(4)].copy().view("<i4")[:, 0].astype(numpy.int64)


def _streams_of_blocks(
    data: numpy.ndarray, block_starts: numpy.ndarray, target_starts: numpy.ndarray, block_bytes: int, stream_count: int
) -> list[Streams]:
    if len(block_starts) == 0:
        return []
    stream_bytes = block_bytes // stream_count
    streams = []
    size_positions = block_starts
    for stream in range(stream_count):
        source_bytes = _integers_at(data, size_positions)
        target_bytes = numpy.full(len(block_starts), stream_bytes)
        streams.append(Streams(size_positions + 4, source_bytes, target_starts + stream * stream_bytes, target_bytes))
        size_positions = size_positions + 4 + source_bytes
    return streams


def _streams_of_kind(
    data: numpy.ndarray, starts: numpy.ndarray, chunks: numpy.ndarray, kind: ChunkKind, chunk_bytes: int
) -> list[Streams]:
    if kind.flags & _STORED:
        whole_chunk = numpy.full(len(chunks), chunk_bytes)
        return [Streams(starts[chunks] + _HEADER_BYTES, whole_chunk, chunks * chunk_bytes, whole_chunk)]
    block_count = -(-chunk_bytes // kind.block_bytes)
    blocks = numpy.tile(numpy.arange(block_count), len(chunks))
    chunk_starts = numpy.repeat(starts[chunks], block_count)
    block_starts = chunk_starts + _integers_at(data, chunk_starts + _HEADER_BYTES + 4 * blocks)
    target_starts = numpy.repeat(chunks * chunk_bytes, block_count) + blocks * kind.block_bytes
    is_full = (blocks + 1) * kind.block_bytes <= chunk_bytes
    stream_count = 1 if kind.flags & _NOT_SPLIT else kind.item_bytes
    return [
        *_streams_of_blocks(data, block_starts[is_full], target_starts[is_full], kind.block_bytes, stream_count),
        *_streams_of_blocks(data, block_starts[~is_full], target_starts[~is_full], chunk_bytes % kind.block_bytes, 1),
    ]


def blosc_streams(
    data: numpy.ndarray, starts: numpy.ndarray, chunk_bytes: int
) -> tuple[Streams, list[tuple[ChunkKind, numpy.ndarray]]]:
    """Find the compressed streams of the chunks that begin at `starts`, and which chunks are of which kind."""
    flags, item_bytes = (data[starts + position].astype(numpy.int64) for position in (2, 3))
    received_bytes = numpy.diff(starts, append=len(data))
    if (_integers_at(data, starts + 4) != chunk_bytes).any() or (
        _integers_at(data, starts + 12) != received_bytes
    ).any():
        raise ValueError("A chunk does not have the expected size")
    if ((flags & _BIT_SHUFFLED) > 0).any() or ((flags >> 5) != _LZ4_FORMAT).any():
        raise ValueError("Only Blosc LZ4 chunks with the byte shuffle can be decoded on the GPU")
    kinds = numpy.stack([flags, item_bytes, _integers_at(data, starts + 8)], axis=1)
    chunks_by_kind = [
        (ChunkKind(*kind.tolist()), numpy.flatnonzero((kinds == kind).all(axis=1)))
        for kind in numpy.unique(kinds, axis=0)
    ]
    streams = [
        part for kind, chunks in chunks_by_kind for part in _streams_of_kind(data, starts, chunks, kind, chunk_bytes)
    ]
    return Streams(*map(numpy.concatenate, zip(*streams))), chunks_by_kind


def _unshuffled(data, item_bytes: int):
    return data.reshape(len(data), item_bytes, -1).swapaxes(1, 2).reshape(len(data), -1)


def unshuffled_chunks(chunks, kind: ChunkKind):
    """Put the bytes of each item back together. One row for each chunk."""
    if kind.flags & _STORED or not kind.flags & _SHUFFLED or kind.item_bytes == 1:
        return chunks
    chunk_count, chunk_bytes = chunks.shape
    full_bytes = chunk_bytes // kind.block_bytes * kind.block_bytes
    result = chunks.copy()
    full_blocks = chunks[:, :full_bytes].reshape(-1, kind.block_bytes)
    result[:, :full_bytes] = _unshuffled(full_blocks, kind.item_bytes).reshape(chunk_count, full_bytes)
    if full_bytes < chunk_bytes:
        result[:, full_bytes:] = _unshuffled(chunks[:, full_bytes:], kind.item_bytes)
    return result


@lru_cache(maxsize=1)
def _copy_kernel():
    import cupy

    return cupy.RawKernel(_COPY_KERNEL, "copy_streams")


def _copy_stored_streams(source, target, streams: Streams) -> None:
    import cupy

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


@lru_cache(maxsize=1)
def _codec(command_queue: int):
    from nvidia import nvcomp

    return nvcomp.Codec(algorithm="LZ4", bitstream_kind=nvcomp.BitstreamKind.RAW, cuda_stream=command_queue)


def _decompress_streams(source, target, streams: Streams) -> None:
    import cupy
    from nvidia import nvcomp

    if len(streams.source_bytes) == 0:
        return
    command_queue = cupy.cuda.get_current_stream().ptr
    compressed = nvcomp.as_arrays(source, streams.source_starts.tolist(), streams.source_bytes.tolist(), command_queue)
    outputs = nvcomp.as_arrays(target, streams.target_starts.tolist(), streams.target_bytes.tolist(), command_queue)
    _codec(command_queue).decode(compressed, out=outputs)


def _joined_in_pinned_memory(chunks: list[bytes], starts: numpy.ndarray, total_bytes: int):
    import cupy

    # Few different sizes, so that the memory pool gives the same memory again. New pinned memory is slow to get.
    step = max(_PINNED_STEP, 2 ** (total_bytes.bit_length() - 3))
    memory = cupy.cuda.alloc_pinned_memory(-(-total_bytes // step) * step)
    joined = numpy.frombuffer(memory, dtype=numpy.uint8, count=total_bytes)
    view = memoryview(joined)
    for chunk, start in zip(chunks, starts.tolist()):
        view[start : start + len(chunk)] = memoryview(chunk)
    return joined


def _decoded_chunks(chunks: list[bytes], chunk_bytes: int):
    import cupy

    sizes = numpy.array([len(chunk) for chunk in chunks], dtype=numpy.int64)
    starts = numpy.cumsum(sizes) - sizes
    joined = _joined_in_pinned_memory(chunks, starts, int(sizes.sum()))
    streams, chunks_by_kind = blosc_streams(joined, starts, chunk_bytes)
    source = cupy.empty(len(joined), dtype=cupy.uint8)
    source.set(joined)
    decoded = cupy.empty((len(chunks), chunk_bytes), dtype=cupy.uint8)
    is_stored = streams.source_bytes == streams.target_bytes
    _copy_stored_streams(source, decoded.reshape(-1), streams.selected(is_stored))
    _decompress_streams(source, decoded.reshape(-1), streams.selected(~is_stored))
    # The pinned memory can be used again after this function, so the copy to the GPU must be over.
    cupy.cuda.get_current_stream().synchronize()
    if len(chunks_by_kind) == 1:
        return unshuffled_chunks(decoded, chunks_by_kind[0][0])
    for kind, positions in chunks_by_kind:
        decoded[cupy.asarray(positions)] = unshuffled_chunks(decoded[cupy.asarray(positions)], kind)
    return decoded


class _Request(NamedTuple):
    chunks: list[bytes]
    chunk_bytes: int
    decoded: Future


_WAITING_REQUESTS: deque[_Request] = deque()
_ONE_DECODING_AT_A_TIME = Lock()


@lru_cache(maxsize=1)
def _bytes_decoded_together() -> int:
    return min(_LARGEST_BATCH, int(gpu_memory() * _BATCH_SHARE_OF_MEMORY))


def _next_requests_of_one_size() -> list[_Request]:
    requests = [_WAITING_REQUESTS.popleft()]
    chunk_bytes = requests[0].chunk_bytes
    chunks_left = _bytes_decoded_together() // chunk_bytes - len(requests[0].chunks)
    while _WAITING_REQUESTS and _WAITING_REQUESTS[0].chunk_bytes == chunk_bytes and chunks_left > 0:
        requests.append(_WAITING_REQUESTS.popleft())
        chunks_left -= len(requests[-1].chunks)
    return requests


def _decode_requests(requests: list[_Request]) -> None:
    try:
        decoded = _decoded_chunks([chunk for request in requests for chunk in request.chunks], requests[0].chunk_bytes)
        ends = numpy.cumsum([len(request.chunks) for request in requests]).tolist()
        for request, end in zip(requests, ends):
            request.decoded.set_result(decoded[end - len(request.chunks) : end])
    except Exception as error:
        for request in requests:
            request.decoded.set_exception(error)


def decode_chunks(chunks: list[bytes], chunk_bytes: int):
    """
    Decompress the chunks into one array of bytes on the GPU, one row for each chunk.

    One thread decodes the chunks of all the threads that wait, because a large batch is several times faster.
    """
    request = _Request(chunks, chunk_bytes, Future())
    _WAITING_REQUESTS.append(request)
    with _ONE_DECODING_AT_A_TIME:
        while not request.decoded.done():
            _decode_requests(_next_requests_of_one_size())
    return request.decoded.result()
