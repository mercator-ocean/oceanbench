# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""What each process of the evaluation on the GPU does, moment by moment, written to one file for each process."""

import ctypes
import gc
import json
import os
import pickle
import resource
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import dask.local

from fine_grid import use_fine_grid
from oceanbench.core import classIV_support, gpu_decoding, gpu_evaluation, gpu_reading, lagrangian_trajectory, metrics

OPTIONS = "MEASURED_OPTIONS"
FOLDER = "MEASURED_FOLDER"
INTERVALS = []
READS = []
HOST_MEMORY = []
BYTES = {"copernicus": 0, "bucket": 0, "decoded": 0}
REQUESTS = {"copernicus": 0, "bucket": 0}
RESULT_OF_TASK = gpu_evaluation._result_of_task


def timed(kind, function):
    def run(*arguments, **options):
        began = time.perf_counter()
        try:
            return function(*arguments, **options)
        finally:
            INTERVALS.append((kind, began, time.perf_counter()))

    return run


def measured_chunk_reader(chunk_reader):
    def reader_of(store):
        read = chunk_reader(store)
        source = "copernicus" if read.func is gpu_reading._read_from_copernicus else "bucket"

        def measured_read(keys):
            chunks = timed(f"wait {source}", read)(keys)
            BYTES[source] += sum(len(chunk) for chunk in chunks if chunk is not None)
            REQUESTS[source] += len(keys)
            if "floor" in json.loads(os.environ[OPTIONS]):
                READS.append((source, read, keys))
            return chunks

        return measured_read

    return reader_of


def measured_decode(decoded_chunks):
    run = timed("decode", decoded_chunks)

    def decode(chunks, chunk_bytes):
        BYTES["decoded"] += len(chunks) * chunk_bytes
        return run(chunks, chunk_bytes)

    return decode


def change_constant(name, number):
    for module in (gpu_reading, gpu_decoding, gpu_evaluation):
        if hasattr(module, name):
            setattr(module, name, float(number) if "." in number else int(number))


@cache
def apply_options() -> None:
    options = json.loads(os.environ[OPTIONS])
    if "plain-reading" in options:
        gpu_reading._is_field_decodable_on_gpu = lambda _array: False
    if "fine-grid" in options:
        use_fine_grid()
    for name, number in [option.split("=") for option in options if option.startswith("_")]:
        change_constant(name, number)


@cache
def measure() -> None:
    gpu_reading._chunk_reader = measured_chunk_reader(gpu_reading._chunk_reader)
    gpu_reading.decode_chunks = timed("queue", gpu_reading.decode_chunks)
    gpu_decoding._decoded_chunks = measured_decode(gpu_decoding._decoded_chunks)
    gpu_decoding._joined_in_pinned_memory = timed("pack", gpu_decoding._joined_in_pinned_memory)
    for module, name, kind in (
        (gpu_evaluation, "compute_mixed_layer_depth", "score mixed"),
        (gpu_evaluation, "_scores", "score"),
        (lagrangian_trajectory, "particle_positions", "score drift"),
        (classIV_support, "_interpolate_model_to_observations", "observed variable"),
        (metrics, "observations_by_start", "observations opened"),
    ):
        setattr(module, name, timed(kind, getattr(module, name)))
    dask.local.execute_task = timed("task", dask.local.execute_task)


def read_again(reads):
    """The same requests as in the evaluation, with nothing else to do: what the network and the libraries allow."""
    began = time.process_time()
    with ThreadPoolExecutor(32) as threads:
        sizes = threads.map(lambda read: sum(len(chunk) for chunk in read[1](read[2]) if chunk is not None), reads)
        return sum(sizes), time.process_time() - began


def print_large_arrays(task):
    import cupy

    pool = cupy.get_default_memory_pool()
    arrays = {
        array.data.mem.ptr: (array.data.mem.size, str(array.dtype), array.shape)
        for array in gc.get_objects()
        if isinstance(array, cupy.ndarray)
    }
    print("OUT OF MEMORY in", task[0].__name__, *task[2:], f"used {pool.used_bytes() / 1e9:.2f} GB", flush=True)
    for (size, *others), count in Counter(arrays.values()).most_common():
        if size * count > 5e7:
            print(f"  {count} times {size / 1e9:.2f} GB", *others, flush=True)


def host_memory():
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def result_of_task(evaluation, task):
    import cupy

    apply_options()
    measure()
    began = time.perf_counter()
    try:
        result = RESULT_OF_TASK(evaluation, task)
    except cupy.cuda.memory.OutOfMemoryError:
        print_large_arrays(task)
        raise
    INTERVALS.append((f"whole {task[0].__name__}", began, time.perf_counter()))
    before = host_memory()
    if "trim" in json.loads(os.environ[OPTIONS]):
        ctypes.CDLL(None).malloc_trim(0)
    HOST_MEMORY.append((time.perf_counter(), task[0].__name__, before, host_memory()))
    measures = {
        "intervals": INTERVALS,
        "reads": READS,
        "host memory": HOST_MEMORY,
        "bytes": BYTES,
        "requests": REQUESTS,
        "processor": time.process_time(),
        "host": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "card": cupy.get_default_memory_pool().total_bytes(),
    }
    (Path(os.environ[FOLDER]) / str(os.getpid())).write_bytes(pickle.dumps(measures))
    return result
