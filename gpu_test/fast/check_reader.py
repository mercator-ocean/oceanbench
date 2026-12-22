# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Check the chunk decoding against numcodecs, and the reader against zarr on real chunks of the bucket."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy

from fast.decode import blosc_streams, decode_on_cpu, undo_shuffle
from fast.reader import ChunkReader, WebStore, open_arrays

ROOT = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket"


def made_up_chunks(dtype, shape):
    generator = numpy.random.default_rng(1)
    smooth = numpy.cumsum(generator.normal(size=shape), axis=-1).astype(dtype)
    land = smooth.copy()
    land[..., : shape[-1] // 2] = numpy.nan if land.dtype.kind == "f" else -32767
    noise = generator.integers(0, 255, size=numpy.prod(shape) * smooth.itemsize, dtype=numpy.uint8)
    return [smooth, land, numpy.zeros(shape, dtype), noise.view(dtype).reshape(shape)]


def streams_decoded_one_by_one(data, starts, chunk_bytes):
    streams, groups = blosc_streams(data, starts, chunk_bytes)
    flat = numpy.empty(len(starts) * chunk_bytes, dtype=numpy.uint8)
    for start, size, target, target_size in zip(*vars(streams).values()):
        stream = data[start : start + size]
        if size != target_size:
            header = numpy.array([target_size], dtype="<i4").tobytes()
            stream = numpy.frombuffer(numcodecs.lz4.decompress(header + stream.tobytes()), dtype=numpy.uint8)
        flat[target : target + target_size] = stream
    decoded = flat.reshape(len(starts), chunk_bytes)
    undo_shuffle(numpy, decoded, groups, chunk_bytes)
    return decoded


def check_streams(xp) -> None:
    for dtype, shape in (("f4", (1, 1, 640, 1280)), ("f8", (2, 3, 168, 360)), ("f4", (3, 7, 11)), ("i2", (40, 501))):
        for level in (1, 5):
            codec = numcodecs.Blosc("lz4", level, numcodecs.Blosc.SHUFFLE)
            chunks = made_up_chunks(dtype, shape)
            buffers = [codec.encode(chunk) for chunk in chunks]
            chunk_bytes = chunks[0].nbytes
            starts = numpy.concatenate([[0], numpy.cumsum([len(buffer) for buffer in buffers])[:-1]])
            data = numpy.frombuffer(b"".join(buffers), dtype=numpy.uint8)
            expected = numpy.stack(chunks).reshape(len(chunks), -1).view(numpy.uint8)
            assert numpy.array_equal(streams_decoded_one_by_one(data, starts, chunk_bytes), expected), (dtype, shape)
            with ThreadPoolExecutor(2) as pool:
                on_cpu = decode_on_cpu(buffers, chunk_bytes, numpy.dtype("u1"), pool)
            assert numpy.array_equal(on_cpu, expected)
            if xp is not numpy:
                from fast.decode import GpuDecoder

                on_gpu = GpuDecoder().decode(buffers, chunk_bytes, numpy.dtype("u1"))
                assert numpy.array_equal(on_gpu.get(), expected), ("gpu", dtype, shape)
    print("CHECK streams equal", xp.__name__)


def check_remote(xp) -> None:
    import zarr

    reader = ChunkReader(xp, requests_at_once=32)
    cases = (
        ("public/ml-forecast-outputs/glonet/20240103.zarr", "thetao", (None, [0, 9, 14], None, None)),
        ("dev/additionnal-data/GLO12/glo12_rg_1d-m_fcst_R20240104.zarr", "thetao/thetao", ([3], [0, 21], None, None)),
        ("public/glo14/20240103.zarr", "uo", ([0, 1], [0], None, None)),
    )
    for path, name, selection in cases:
        array = open_arrays(WebStore(f"{ROOT}/{path}"))[name]
        began = time.perf_counter()
        values = reader.read(array, *selection)
        seconds = time.perf_counter() - began
        values = values if xp is numpy else values.get()
        stored = zarr.open(f"{ROOT}/{path}", mode="r")[array.path]
        expected = stored.oindex[tuple(slice(None) if chosen is None else chosen for chosen in selection)]
        assert not {"scale_factor", "add_offset"} & set(stored.attrs)
        if stored.fill_value is not None:
            expected = numpy.where(expected == stored.fill_value, expected.dtype.type(numpy.nan), expected)
        assert values.dtype == expected.dtype and numpy.array_equal(values, expected, equal_nan=True), path
        print("CHECK read equal", path, name, array.fill_value, values.dtype, values.shape, f"{seconds:.2f} s")


if __name__ == "__main__":
    array_module = numpy
    if "gpu" in sys.argv:
        import cupy as array_module
    check_streams(array_module)
    check_remote(array_module)
