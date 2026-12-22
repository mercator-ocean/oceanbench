# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Time each part of the chunk decoding on the GPU, against the other ways to do the same.

python fast/decode_speed.py
"""

import time

import cupy
import numpy
from fast.decode import STREAM_ALIGNMENT, GpuDecoder, Streams, blosc_streams, decode_on_cpu, undo_shuffle
from fast.reader import ChunkReader, WebStore, open_arrays

ROOT = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket"
CASES = (
    ("dev/additionnal-data/GLO12/glo12_rg_1d-m_fcst_R20240104.zarr", "thetao/thetao", (0,), range(20)),
    ("public/ml-forecast-outputs/glonet/20240103.zarr", "thetao", None, None),
    ("public/glo14/20240103.zarr", "thetao", None, None),
)
REPEATS = 3


def timed(name: str, action, repeats: int = REPEATS):
    seconds = []
    for _ in range(repeats):
        cupy.cuda.get_current_stream().synchronize()
        began = time.perf_counter()
        result = action()
        cupy.cuda.get_current_stream().synchronize()
        seconds.append(time.perf_counter() - began)
    print(f"  {name:48s} {' '.join(f'{value:8.4f}' for value in seconds)} s", flush=True)
    return result


def copy_with_indexes(source, target, streams: Streams) -> None:
    """The copy of the kernel, with library calls only."""
    sizes = cupy.asarray(streams.source_bytes)
    first_bytes = cupy.cumsum(sizes) - sizes
    within = cupy.arange(int(streams.source_bytes.sum()))
    stream = cupy.searchsorted(first_bytes, within, side="right") - 1
    within -= first_bytes[stream]
    target[cupy.asarray(streams.target)[stream] + within] = source[cupy.asarray(streams.source)[stream] + within]


def decompress_with_python_objects(source, target, streams: Streams) -> None:
    """The same nvCOMP decoder, called with its Python interface."""
    from nvidia import nvcomp

    codec = nvcomp.Codec(algorithm="LZ4", bitstream_kind=nvcomp.BitstreamKind.RAW)
    stream = cupy.cuda.get_current_stream().ptr
    compressed = nvcomp.as_arrays(source, streams.source.tolist(), streams.source_bytes.tolist(), stream)
    outputs = nvcomp.as_arrays(target, streams.target.tolist(), streams.target_bytes.tolist(), stream)
    codec.decode(compressed, out=outputs)


def aligned_streams(streams: Streams) -> Streams:
    sizes = -(-streams.source_bytes // STREAM_ALIGNMENT) * STREAM_ALIGNMENT
    starts = numpy.concatenate([[0], numpy.cumsum(sizes)[:-1]])
    return Streams(starts, streams.source_bytes, streams.target, streams.target_bytes)


def main() -> None:
    reader = ChunkReader(numpy)
    decoder = GpuDecoder()
    for path, name, leads, levels in CASES:
        array = open_arrays(WebStore(f"{ROOT}/{path}"))[name]
        pending = reader.request(array, leads, levels, None, None)
        buffers = pending.batches[0].result().content
        chunk_bytes = reader._chunk_bytes(array)
        starts = numpy.concatenate([[0], numpy.cumsum([len(buffer) for buffer in buffers])[:-1]])
        packed = decoder.pack(buffers, chunk_bytes)
        streams = packed.streams
        print(
            f"{path}: {len(buffers)} chunks, {len(packed.host) / 1e9:.3f} GB, decoded "
            f"{len(buffers) * chunk_bytes / 1e9:.3f} GB, {len(streams.source)} streams",
            flush=True,
        )
        timed("new pinned memory", lambda: cupy.cuda.PinnedMemory(len(packed.host)))
        timed("pack, header parsing included", lambda: decoder.pack(buffers, chunk_bytes))
        timed("header parsing", lambda: blosc_streams(packed.host, starts, chunk_bytes))
        source = cupy.empty(len(packed.host), dtype=cupy.uint8)
        timed("copy to the card", lambda: source.set(packed.host))
        decoded = cupy.empty((len(buffers), chunk_bytes), dtype=cupy.uint8)
        flat = decoded.reshape(-1)
        is_copy = streams.source_bytes == streams.target_bytes
        compressed = Streams(*(column[~is_copy] for column in vars(streams).values()))
        moved = aligned_streams(compressed)
        aligned = cupy.empty(int(moved.source[-1] + moved.source_bytes[-1]) + STREAM_ALIGNMENT, dtype=cupy.uint8)
        to_aligned = Streams(compressed.source, compressed.source_bytes, moved.source, compressed.source_bytes)
        everything = numpy.ones(len(moved.source), dtype=bool)
        timed("alignment with the kernel", lambda: decoder._copy(source, aligned, to_aligned, everything))
        with_kernel = aligned.copy()
        aligned[:] = 0
        timed("alignment with library indexes", lambda: copy_with_indexes(source, aligned, to_aligned))
        with_indexes = aligned
        used = int(moved.source[-1])
        print("  same bytes after both copies", bool((with_kernel[:used] == with_indexes[:used]).mean() > 0.99))
        timed("nvCOMP, Python objects", lambda: decompress_with_python_objects(aligned, flat, moved), 2)
        timed("nvCOMP, C functions, alignment included", lambda: decoder._decompress(source, flat, streams, ~is_copy))
        timed("undo the shuffle", lambda: undo_shuffle(cupy, decoded.copy(), packed.groups, chunk_bytes))
        on_card = timed("decode_packed, everything", lambda: decoder.decode_packed(packed, chunk_bytes, cupy.uint8))
        on_host = timed("CPU, all threads", lambda: decode_on_cpu(buffers, chunk_bytes, numpy.uint8, reader.pool))
        print("  same values as the CPU", bool(numpy.array_equal(on_card.get(), on_host)), flush=True)


if __name__ == "__main__":
    main()
