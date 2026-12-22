# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Read Zarr chunks with many requests at once, in the background, and decode them on the CPU or the GPU."""

import asyncio
import itertools
import json
import math
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta

import numcodecs
import numpy
import obstore
from obstore.store import HTTPStore

from fast.decode import GpuDecoder, decode_on_cpu

DECODED_BYTES_AT_ONCE = 2_000_000_000
TRIES = 6


class WebStore:
    """Any Zarr store that can be read with plain HTTP requests."""

    def __init__(self, url: str):
        self.store = HTTPStore.from_url(
            url, client_options={"timeout": timedelta(seconds=120), "pool_max_idle_per_host": "256"}
        )

    async def get(self, key: str):
        return await (await self.store.get_async(key)).bytes_async()


@dataclass
class RemoteArray:
    store: object
    path: str
    metadata: dict
    attributes: dict
    dtype: numpy.dtype = field(init=False)

    def __post_init__(self):
        self.shape = tuple(self.metadata["shape"])
        self.chunks = tuple(self.metadata["chunks"])
        self.stored_dtype = numpy.dtype(self.metadata["dtype"])
        self.dtype = self.stored_dtype
        self.separator = self.metadata.get("dimension_separator", ".")
        fill_value = self.metadata["fill_value"]
        self.fill_value = numpy.nan if fill_value == "NaN" else fill_value
        self.dimensions = self.attributes.get("_ARRAY_DIMENSIONS")

    @property
    def is_blosc_lz4(self) -> bool:
        compressor = self.metadata["compressor"] or {}
        return (
            compressor.get("id") == "blosc"
            and compressor.get("cname") == "lz4"
            and compressor.get("shuffle") in (0, 1)
            and not self.metadata.get("filters")
        )

    def key(self, chunk: tuple[int, ...]) -> str:
        return f"{self.path}/{self.separator.join(map(str, chunk))}"


def open_arrays(store) -> dict[str, RemoteArray]:
    metadata = json.loads(bytes(asyncio.run(store.get(".zmetadata"))))["metadata"]
    return {
        key.removesuffix("/.zarray"): RemoteArray(
            store, key.removesuffix("/.zarray"), value, metadata.get(key.replace(".zarray", ".zattrs"), {})
        )
        for key, value in metadata.items()
        if key.endswith("/.zarray")
    }


# The chunk numbers of a batch along each dimension. The batch has all their combinations.
Block = tuple[list[int], ...]


@dataclass
class PendingRead:
    array: RemoteArray
    shape: tuple[int, ...]
    # For each dimension and chunk number, the positions in the result and the positions in the chunk.
    positions: list[dict[int, tuple[numpy.ndarray, numpy.ndarray]]]
    blocks: list[Block]
    batches: list[Future]


@dataclass
class ReadBatch:
    """Chunks of the store, which ones are there, and the content of these."""

    chunks: list[tuple[int, ...]]
    is_present: numpy.ndarray
    content: object


def _positions_by_chunk(chosen: numpy.ndarray, size: int) -> dict[int, tuple[numpy.ndarray, numpy.ndarray]]:
    numbers = chosen // size
    positions = {}
    for number in numpy.unique(numbers).tolist():
        target = numpy.flatnonzero(numbers == number)
        positions[number] = target, chosen[target] - number * size
    return positions


def _split(numbers: list[list[int]], chunks_at_once: int) -> list[Block]:
    """Blocks of at most `chunks_at_once` chunks, cut along the first dimensions."""
    blocks = [()]
    for place, along in enumerate(numbers):
        others = math.prod(len(following) for following in numbers[place + 1 :])
        step = max(1, chunks_at_once // others)
        parts = [along[begin : begin + step] for begin in range(0, len(along), step)]
        blocks = [(*block, part) for block in blocks for part in parts]
    return blocks


def _as_slice(positions: numpy.ndarray):
    if len(positions) and (numpy.diff(positions) == 1).all():
        return slice(int(positions[0]), int(positions[-1]) + 1)
    return positions


class ChunkReader:
    """`request` starts reading in the background, `result` waits, decodes and puts the chunks together."""

    def __init__(self, xp, requests_at_once: int = 96, threads: int | None = None):
        self.xp = xp
        self.is_gpu = xp.__name__ == "cupy"
        self.whole_batches = self.is_gpu
        self.gpu_decoder = GpuDecoder() if self.is_gpu else None
        self.pool = ThreadPoolExecutor(threads or len(os.sched_getaffinity(0)))
        self.packing_pool = ThreadPoolExecutor(4)
        self.loop = asyncio.new_event_loop()
        self.requests_at_once = requests_at_once
        self.free_requests = asyncio.Semaphore(requests_at_once)
        self.received_bytes = 0
        self.decoded_bytes = 0
        self.requests = 0
        self.waiting_seconds = 0.0
        self.decoding_seconds = 0.0
        numcodecs.blosc.use_threads = False
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def request(self, array: RemoteArray, *selection) -> PendingRead:
        """Each selection is a list of indexes along one dimension, or None for all of it."""
        selection = tuple(
            numpy.arange(size) if chosen is None else numpy.atleast_1d(numpy.asarray(chosen, dtype=numpy.int64))
            for chosen, size in zip(selection, array.shape, strict=True)
        )
        positions = [_positions_by_chunk(chosen, size) for chosen, size in zip(selection, array.chunks)]
        chunks_at_once = max(1, DECODED_BYTES_AT_ONCE // self._chunk_bytes(array))
        blocks = _split([list(places) for places in positions], chunks_at_once)
        batches = [
            asyncio.run_coroutine_threadsafe(self._get_batch(array, list(itertools.product(*block))), self.loop)
            for block in blocks
        ]
        return PendingRead(array, tuple(map(len, selection)), positions, blocks, batches)

    @staticmethod
    def _chunk_bytes(array: RemoteArray) -> int:
        return int(numpy.prod(array.chunks)) * array.stored_dtype.itemsize

    async def _get_batch(self, array: RemoteArray, chunks) -> ReadBatch:
        buffers = await self._get_all(array.store, [array.key(chunk) for chunk in chunks])
        is_present = numpy.array([buffer is not None for buffer in buffers])
        content = [buffer for buffer in buffers if buffer is not None]
        if self.is_gpu and array.is_blosc_lz4 and content:
            content = await self.loop.run_in_executor(
                self.packing_pool, self.gpu_decoder.pack, content, self._chunk_bytes(array)
            )
        return ReadBatch(chunks, is_present, content)

    async def _get_all(self, store, keys: list[str]) -> list:
        """The compressed content of each chunk, or None if it is not in the store."""
        if not hasattr(store, "get_many"):
            return await asyncio.gather(*(self._get(store, key) for key in keys))
        size = store.keys_at_once
        groups = await asyncio.gather(
            *(store.get_many(keys[begin : begin + size]) for begin in range(0, len(keys), size))
        )
        buffers = [buffer for group in groups for buffer in group]
        self.requests += len(buffers)
        self.received_bytes += sum(len(buffer) for buffer in buffers if buffer is not None)
        return buffers

    async def _get(self, store, key: str):
        async with self.free_requests:
            for attempt in range(TRIES):
                try:
                    buffer = await store.get(key)
                    self.requests += 1
                    self.received_bytes += len(buffer)
                    return buffer
                except (FileNotFoundError, KeyError):
                    return None
                except Exception:
                    if attempt == TRIES - 1:
                        raise
                    await asyncio.sleep(2**attempt)

    def result(self, pending: PendingRead):
        xp, array = self.xp, pending.array
        began, waited = time.perf_counter(), self.waiting_seconds
        fill = numpy.nan if array.fill_value is None and array.stored_dtype.kind == "f" else array.fill_value or 0
        output = xp.empty(pending.shape, dtype=array.stored_dtype)
        chunk_bytes = self._chunk_bytes(array)
        for place, future in enumerate(pending.batches):
            began_waiting = time.perf_counter()
            batch = future.result()
            self.waiting_seconds += time.perf_counter() - began_waiting
            pending.batches[place] = future = None
            decoded = None
            if batch.is_present.any():
                decoded = self._decode(array, batch.content, chunk_bytes).reshape(-1, *array.chunks)
                self.decoded_bytes += decoded.nbytes
            if not batch.is_present.all():
                everything = xp.full((len(batch.chunks), *array.chunks), fill, dtype=array.stored_dtype)
                if decoded is not None:
                    everything[xp.asarray(batch.is_present)] = decoded
                decoded = everything
            if self.whole_batches:
                self._put_batch(output, decoded, pending, pending.blocks[place])
            else:
                self._put_chunks(output, decoded, pending, batch.chunks)
        output = self._to_physical_values(output, array)
        if self.is_gpu:
            xp.cuda.get_current_stream().synchronize()
        self.decoding_seconds += time.perf_counter() - began - (self.waiting_seconds - waited)
        return output

    def read(self, array: RemoteArray, *selection):
        return self.result(self.request(array, *selection))

    def _put_chunks(self, output, decoded, pending: PendingRead, chunks) -> None:
        def put(index: int) -> None:
            places = [positions[place] for positions, place in zip(pending.positions, chunks[index])]
            output[self._index([target for target, _ in places])] = decoded[index][
                self._index([source for _, source in places])
            ]

        list(self.pool.map(put, range(len(chunks))))

    def _put_batch(self, output, decoded, pending: PendingRead, block: Block) -> None:
        """Put all chunks of a batch in place with one copy. Much faster on the GPU than one copy for each chunk."""
        counts, sizes = [len(places) for places in block], pending.array.chunks
        order = [axis for pair in zip(range(len(counts)), range(len(counts), 2 * len(counts))) for axis in pair]
        together = decoded.reshape(*counts, *sizes).transpose(order)
        together = together.reshape([count * size for count, size in zip(counts, sizes)])
        targets, sources = [], []
        for positions, places, size in zip(pending.positions, block, sizes):
            targets.append(numpy.concatenate([positions[place][0] for place in places]))
            sources.append(
                numpy.concatenate([positions[place][1] + number * size for number, place in enumerate(places)])
            )
        output[self._index(targets)] = together[self._index(sources)]

    def _index(self, positions: list[numpy.ndarray]):
        slices = [_as_slice(position) for position in positions]
        if sum(not isinstance(chosen, slice) for chosen in slices) <= 1:
            return tuple(chosen if isinstance(chosen, slice) else self.xp.asarray(chosen) for chosen in slices)
        return self.xp.ix_(*(self.xp.asarray(position) for position in positions))

    def _decode(self, array: RemoteArray, buffers, chunk_bytes: int):
        if array.is_blosc_lz4:
            if self.is_gpu:
                return self.gpu_decoder.decode_packed(buffers, chunk_bytes, array.stored_dtype)
            return decode_on_cpu(buffers, chunk_bytes, array.stored_dtype, self.pool)
        compressor = numcodecs.get_codec(array.metadata["compressor"]) if array.metadata["compressor"] else None
        filters = [numcodecs.get_codec(item) for item in array.metadata.get("filters") or []]

        def decode(buffer) -> numpy.ndarray:
            values = compressor.decode(bytes(buffer)) if compressor else buffer
            for codec in reversed(filters):
                values = codec.decode(values)
            return numpy.frombuffer(values, dtype=array.stored_dtype)

        return self.xp.asarray(numpy.stack(list(self.pool.map(decode, buffers))))

    def _to_physical_values(self, values, array: RemoteArray):
        """Same rule as xarray: the fill value is missing, then scale and offset."""
        if values.dtype.kind not in "fiu" or values.dtype == array.dtype and values.dtype.kind != "f":
            return values
        is_missing = None
        if array.fill_value is not None and not (
            isinstance(array.fill_value, float) and numpy.isnan(array.fill_value)
        ):
            is_missing = values == array.fill_value
        values = values.astype(array.dtype, copy=False)
        if "scale_factor" in array.attributes:
            values = values * array.dtype.type(array.attributes["scale_factor"])
        if "add_offset" in array.attributes:
            values = values + array.dtype.type(array.attributes["add_offset"])
        if is_missing is not None:
            values[is_missing] = numpy.nan
        return values
