# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pytest
from numcodecs import lz4
from numcodecs.blosc import Blosc

from oceanbench.core.gpu_decoding import blosc_streams, decode_chunks, unshuffled_chunks


def _chunks() -> numpy.ndarray:
    random = numpy.random.default_rng(0)
    smooth = numpy.sin(numpy.linspace(0, 20, 300_000)).astype("f4")
    noise = random.integers(0, 2**32, 300_000, dtype="u4").view("f4")
    constant = numpy.full(300_000, numpy.nan, dtype="f4")
    return numpy.stack([smooth, noise, constant, smooth[::-1]])


@pytest.fixture(params=[(0, Blosc.SHUFFLE), (0, Blosc.NOSHUFFLE), (100_000, Blosc.SHUFFLE), (70_000, Blosc.NOSHUFFLE)])
def compressor(request) -> Blosc:
    block_bytes, shuffle = request.param
    return Blosc(cname="lz4", clevel=5, shuffle=shuffle, blocksize=block_bytes)


def _decoded_stream(data: numpy.ndarray, start: int, source_bytes: int, target_bytes: int) -> numpy.ndarray:
    stream = data[start : start + source_bytes]
    if source_bytes == target_bytes:
        return stream
    size = numpy.array([target_bytes], dtype="<u4").tobytes()
    return numpy.frombuffer(lz4.decompress(size + stream.tobytes()), dtype=numpy.uint8)


def test_every_stream_of_the_chunks_is_found(compressor):
    chunks = _chunks()
    compressed = [compressor.encode(chunk) for chunk in chunks]
    sizes = numpy.array([len(chunk) for chunk in compressed])
    data = numpy.frombuffer(b"".join(compressed), dtype=numpy.uint8)
    streams, chunks_by_kind = blosc_streams(data, numpy.cumsum(sizes) - sizes, chunks[0].nbytes)

    decoded = numpy.zeros((len(chunks), chunks[0].nbytes), dtype=numpy.uint8)
    for source_start, source_bytes, target_start, target_bytes in zip(*(column.tolist() for column in streams)):
        stream = _decoded_stream(data, source_start, source_bytes, target_bytes)
        decoded.reshape(-1)[target_start : target_start + target_bytes] = stream
    for kind, positions in chunks_by_kind:
        decoded[positions] = unshuffled_chunks(decoded[positions], kind)

    numpy.testing.assert_array_equal(decoded.view("u4"), chunks.view("u4"))


def test_other_compressors_are_refused():
    chunk = Blosc(cname="zstd").encode(_chunks()[0])
    with pytest.raises(ValueError, match="Only Blosc LZ4"):
        blosc_streams(numpy.frombuffer(chunk, dtype=numpy.uint8), numpy.array([0]), 1_200_000)


def test_chunks_are_decoded_on_the_gpu(compressor):
    cupy = pytest.importorskip("cupy")
    if not cupy.is_available():
        pytest.skip("No GPU")
    chunks = _chunks()
    decoded = decode_chunks([compressor.encode(chunk) for chunk in chunks], chunks[0].nbytes)
    numpy.testing.assert_array_equal(cupy.asnumpy(decoded).view("u4"), chunks.view("u4"))


def test_a_damaged_chunk_is_refused_on_the_gpu(compressor):
    cupy = pytest.importorskip("cupy")
    if not cupy.is_available():
        pytest.skip("No GPU")
    chunk = _chunks()[0]
    encoded = compressor.encode(chunk)
    damaged = encoded[: len(encoded) // 2] + b"\xff" * (len(encoded) - len(encoded) // 2)
    with pytest.raises((ValueError, RuntimeError)):
        decode_chunks([damaged], chunk.nbytes)
