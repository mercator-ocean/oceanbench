# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Decompress many Blosc LZ4 chunks at once, on the CPU with numcodecs or on the GPU with nvCOMP.

A Blosc chunk is a header, the start of each block, and the blocks. Each block holds one LZ4 stream per byte of the
item, because the bytes were shuffled before. The streams of all the chunks are decoded as one batch on the GPU, then
the shuffle is undone with one transpose.
"""

import ctypes
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numcodecs.blosc
import numpy

HEADER_BYTES = 16
SHUFFLED = 0x1
COPIED = 0x2
BIT_SHUFFLED = 0x4
NOT_SPLIT = 0x10
LZ4_FORMAT = 1
STREAM_ALIGNMENT = 4
PINNED_STEP = 64 * 2**20


@dataclass
class Streams:
    source: numpy.ndarray
    source_bytes: numpy.ndarray
    target: numpy.ndarray
    target_bytes: numpy.ndarray


@dataclass
class ShuffledGroup:
    chunks: numpy.ndarray
    item_bytes: int
    block_bytes: int


def _integers_at(data: numpy.ndarray, positions: numpy.ndarray) -> numpy.ndarray:
    return data[positions[:, None] + numpy.arange(4)].copy().view("<i4")[:, 0].astype(numpy.int64)


def blosc_streams(
    data: numpy.ndarray, starts: numpy.ndarray, chunk_bytes: int
) -> tuple[Streams, list[ShuffledGroup]]:
    """Find every compressed stream of the chunks that begin at `starts` in `data`.

    Chunk number i goes to the bytes from i * chunk_bytes on. Raises ValueError when a chunk is not Blosc LZ4.
    """
    starts = numpy.asarray(starts, dtype=numpy.int64)
    flags = data[starts + 2].astype(numpy.int64)
    item_bytes = data[starts + 3].astype(numpy.int64)
    sizes = _integers_at(data, starts + 4)
    block_bytes = _integers_at(data, starts + 8)
    if (sizes != chunk_bytes).any():
        raise ValueError("A chunk does not have the expected size")
    copied = (flags & COPIED) > 0
    if ((flags & BIT_SHUFFLED) > 0).any() or ((flags[~copied] >> 5) != LZ4_FORMAT).any():
        raise ValueError("Only Blosc LZ4 chunks with the byte shuffle are supported on the GPU")

    parts = []
    if copied.any():
        chunks = numpy.flatnonzero(copied)
        whole = numpy.full(len(chunks), chunk_bytes)
        parts.append((starts[chunks] + HEADER_BYTES, whole, chunks * chunk_bytes, whole))

    groups = []
    kinds = numpy.stack([flags, item_bytes, block_bytes], axis=1)
    for kind in numpy.unique(kinds[~copied], axis=0):
        kind_flags, kind_item_bytes, kind_block_bytes = (int(value) for value in kind)
        chunks = numpy.flatnonzero(~copied & (kinds == kind).all(axis=1))
        if kind_flags & SHUFFLED and kind_item_bytes > 1:
            groups.append(ShuffledGroup(chunks, kind_item_bytes, kind_block_bytes))
        block_count = -(-chunk_bytes // kind_block_bytes)
        chunk_starts = numpy.repeat(starts[chunks], block_count)
        blocks = numpy.tile(numpy.arange(block_count), len(chunks))
        positions = chunk_starts + _integers_at(data, chunk_starts + HEADER_BYTES + 4 * blocks)
        targets = numpy.repeat(chunks * chunk_bytes, block_count) + blocks * kind_block_bytes
        is_full = (blocks + 1) * kind_block_bytes <= chunk_bytes
        split = 1 if kind_flags & NOT_SPLIT else kind_item_bytes
        for selected, stream_count, bytes_in_block in (
            (is_full, split, kind_block_bytes),
            (~is_full, 1, chunk_bytes % kind_block_bytes),
        ):
            position, target = positions[selected], targets[selected]
            if len(position) == 0:
                continue
            stream_bytes = bytes_in_block // stream_count
            for stream in range(stream_count):
                compressed = _integers_at(data, position)
                parts.append(
                    (position + 4, compressed, target + stream * stream_bytes, numpy.full(len(position), stream_bytes))
                )
                position = position + 4 + compressed
    return Streams(*(numpy.concatenate(columns) for columns in zip(*parts))), groups


def undo_shuffle(xp, decoded, groups: list[ShuffledGroup], chunk_bytes: int) -> None:
    """Put the bytes of each item back together, in place. `decoded` has one row per chunk."""
    for group in groups:
        everything = len(group.chunks) == len(decoded)
        chunks = decoded if everything else decoded[xp.asarray(group.chunks)]
        full_bytes = chunk_bytes // group.block_bytes * group.block_bytes
        for begin, end, block_bytes in (
            (0, full_bytes, group.block_bytes),
            (full_bytes, chunk_bytes, chunk_bytes - full_bytes),
        ):
            if begin == end:
                continue
            blocks = chunks[:, begin:end].reshape(len(chunks), -1, group.item_bytes, block_bytes // group.item_bytes)
            chunks[:, begin:end] = xp.ascontiguousarray(blocks.swapaxes(2, 3)).reshape(len(chunks), -1)
        if not everything:
            decoded[xp.asarray(group.chunks)] = chunks


def decode_on_cpu(buffers: list, chunk_bytes: int, dtype, pool: ThreadPoolExecutor) -> numpy.ndarray:
    decoded = numpy.empty((len(buffers), chunk_bytes), dtype=numpy.uint8)

    def decode(index: int) -> None:
        numcodecs.blosc.decompress(buffers[index], decoded[index])

    list(pool.map(decode, range(len(buffers))))
    return decoded.view(dtype)


class DecompressOptions(ctypes.Structure):
    """nvcompBatchedLZ4DecompressOpts_t of nvCOMP 6. All zeros are the default options."""

    _fields_ = [(name, ctypes.c_int) for name in ("backend", "sort_before", "data_type", "bitshuffle")] + [
        ("reserved", ctypes.c_char * 48)
    ]


@dataclass
class PackedChunks:
    """Compressed chunks side by side in memory that the card can read fast, and where their streams are."""

    memory: object
    host: numpy.ndarray
    count: int
    streams: Streams
    groups: list[ShuffledGroup]


class GpuDecoder:
    """Decode batches of chunks into card memory.

    `pack` works on the host only and can run in any thread. `decode_packed` uses the card. The C functions of nvCOMP
    are called because the Python ones need one Python object for each stream, and there are millions of them.
    Streams stored as they are go through one small copy kernel.
    """

    _COPY_KERNEL = """
    extern "C" __global__ void copy_streams(
        const unsigned char* source, unsigned char* target,
        const long long* source_starts, const long long* target_starts, const long long* first_bytes, int stream_count)
    {
        long long byte = blockIdx.x * (long long)blockDim.x + threadIdx.x;
        long long total = first_bytes[stream_count];
        long long step = gridDim.x * (long long)blockDim.x;
        for (; byte < total; byte += step) {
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

    def __init__(self):
        import cupy
        from nvidia import libnvcomp

        self.xp = cupy
        self.library = libnvcomp.load_library()
        size, pointer = ctypes.c_size_t, ctypes.c_void_p
        self.library.nvcompBatchedLZ4DecompressGetTempSize.argtypes = [
            *(size, size, DecompressOptions, ctypes.POINTER(size), size, pointer)
        ]
        self.library.nvcompBatchedLZ4DecompressAsync.argtypes = [
            *(pointer, pointer, pointer, pointer, size, pointer, size, pointer, DecompressOptions, pointer, pointer)
        ]
        self.copy_streams = cupy.RawKernel(self._COPY_KERNEL, "copy_streams")
        self.packing_seconds = 0.0
        self.lock = threading.Lock()

    def decode(self, buffers: list, chunk_bytes: int, dtype):
        return self.decode_packed(self.pack(buffers, chunk_bytes), chunk_bytes, dtype)

    def pack(self, buffers: list, chunk_bytes: int) -> PackedChunks:
        began = time.perf_counter()
        sizes = numpy.array([len(buffer) for buffer in buffers], dtype=numpy.int64)
        starts = numpy.concatenate([[0], numpy.cumsum(sizes)[:-1]])
        total = int(sizes.sum())
        # Few different sizes, so that the memory pool can use the same memory again. Asking for new memory is slow.
        step = max(PINNED_STEP, 2 ** (total.bit_length() - 3))
        memory = self.xp.cuda.alloc_pinned_memory(-(-total // step) * step)
        host = numpy.frombuffer(memory, dtype=numpy.uint8, count=total)
        # A copy between memory views keeps the Python lock. NumPy gives it back and has to wait for it at each chunk.
        view = memoryview(host)
        for buffer, start, size in zip(buffers, starts.tolist(), sizes.tolist()):
            view[start : start + size] = memoryview(buffer)
        packed = PackedChunks(memory, host, len(buffers), *blosc_streams(host, starts, chunk_bytes))
        with self.lock:
            self.packing_seconds += time.perf_counter() - began
        return packed

    def decode_packed(self, packed: PackedChunks, chunk_bytes: int, dtype):
        cupy, streams = self.xp, packed.streams
        source = cupy.empty(len(packed.host), dtype=cupy.uint8)
        source.set(packed.host)
        decoded = cupy.empty((packed.count, chunk_bytes), dtype=cupy.uint8)
        flat = decoded.reshape(-1)
        is_copy = streams.source_bytes == streams.target_bytes
        self._copy(source, flat, streams, is_copy)
        self._decompress(source, flat, streams, ~is_copy)
        undo_shuffle(cupy, decoded, packed.groups, chunk_bytes)
        # The host memory goes back to the pool after this line, so the copy to the card must be over.
        cupy.cuda.get_current_stream().synchronize()
        return decoded.view(dtype)

    def _copy(self, source, target, streams: Streams, selected: numpy.ndarray) -> None:
        cupy = self.xp
        count = int(selected.sum())
        if count == 0:
            return
        first_bytes = numpy.concatenate([[0], numpy.cumsum(streams.source_bytes[selected])])
        threads, blocks = 256, min(65535, -(-int(first_bytes[-1]) // 256))
        self.copy_streams(
            (blocks * threads,),
            (threads,),
            (
                source,
                target,
                cupy.asarray(streams.source[selected]),
                cupy.asarray(streams.target[selected]),
                cupy.asarray(first_bytes),
                numpy.int32(count),
            ),
        )

    def _decompress(self, source, target, streams: Streams, selected: numpy.ndarray) -> None:
        if not selected.any():
            return
        cupy = self.xp
        source_bytes, source_starts = streams.source_bytes[selected], streams.source[selected]
        target_bytes = streams.target_bytes[selected]
        if (source_starts % STREAM_ALIGNMENT).any():
            aligned_bytes = -(-source_bytes // STREAM_ALIGNMENT) * STREAM_ALIGNMENT
            aligned_starts = numpy.concatenate([[0], numpy.cumsum(aligned_bytes)[:-1]])
            aligned = cupy.empty(int(aligned_bytes.sum()), dtype=cupy.uint8)
            everything = numpy.ones(len(source_bytes), dtype=bool)
            self._copy(source, aligned, Streams(source_starts, source_bytes, aligned_starts, source_bytes), everything)
            source, source_starts = aligned, aligned_starts
        count, stream, options = len(source_bytes), cupy.cuda.get_current_stream().ptr, DecompressOptions()
        work_bytes = ctypes.c_size_t()
        self._check(
            self.library.nvcompBatchedLZ4DecompressGetTempSize(
                count, int(target_bytes.max()), options, ctypes.byref(work_bytes), int(target_bytes.sum()), stream
            )
        )
        work = cupy.empty(max(work_bytes.value, 8), dtype=cupy.uint8)
        table = cupy.asarray(
            numpy.stack(
                [
                    source_starts + source.data.ptr,
                    source_bytes,
                    target_bytes,
                    numpy.zeros(count, dtype=numpy.int64),
                    streams.target[selected] + target.data.ptr,
                ]
            )
        )
        statuses = cupy.zeros(count, dtype=cupy.int32)
        sources, sizes, capacities, written, targets = (row.data.ptr for row in table)
        self._check(
            self.library.nvcompBatchedLZ4DecompressAsync(
                *(sources, sizes, capacities, written, count, work.data.ptr, work.size, targets, options),
                *(statuses.data.ptr, stream),
            )
        )
        if int((statuses != 0).sum()) or int((table[3] != table[2]).sum()):
            raise ValueError("nvCOMP could not decompress every stream")

    @staticmethod
    def _check(status: int) -> None:
        if status != 0:
            raise RuntimeError(f"nvCOMP answered with status {status}")
