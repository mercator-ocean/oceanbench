# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python time_split.py CHALLENGER.py WAY [NAME=NUMBER]...

Where the time of an evaluation goes, with each step on the processor or on the card. WAY is one of
  today                      the code that is found, without the GPU
  today-cpu, today-card      the same order of work with the new reading, chunks decompressed on the CPU or on the card
  new-DECODING-CALCULATION   the new order of work, DECODING and CALCULATION being cpu or card.
                             With the decoding row, the CPU decodes one chunk after the other to the same memory

Each thread has one state at a time. A moment is shared equally between the threads that do something then, so that the
seconds of the states add up to the total. With several processes the seconds are the mean of the processes.
"""

import json
import os
import pickle
import sys
import threading
import time
from collections import Counter
from functools import cache, partial, wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import dask.threaded
import numcodecs.blosc
import numpy
import xarray.backends.zarr
import zarr

from oceanbench.core import classIV_support, evaluate, metrics

OPTIONS = "TIME_SPLIT_OPTIONS"
FOLDER = "TIME_SPLIT_FOLDER"
PIECES = []
TASKS = []
LOCAL = threading.local()
FAMILY = ["preparation"]
BLOCKED = "blocked"
READING_THREADS = "reading threads"
ORDER = [
    "waiting for data",
    "opening datasets",
    "decompression",
    "gridded scores",
    "Class IV",
    "mixed layer depth",
    "drift",
    "copies",
    "preparation",
    "no task left",
    "rest",
]


def change_state(state):
    now, processor = time.perf_counter(), time.thread_time()
    previous = getattr(LOCAL, "state", None)
    if previous is not None:
        PIECES.append((previous, LOCAL.began, now, processor - LOCAL.processor))
    LOCAL.state, LOCAL.began, LOCAL.processor = state, now, processor
    return previous


def timed(state, function):
    @wraps(function)  # the name of a reference is a key of the mixed layer depths
    def run(*arguments, **options):
        previous = change_state(FAMILY[0] if state is None else state)
        try:
            return function(*arguments, **options)
        finally:
            change_state(previous)

    return run


def in_family(family_of, function):
    @wraps(function)
    def run(*arguments, **options):
        previous, FAMILY[0] = FAMILY[0], family_of(*arguments)
        try:
            return timed(None, function)(*arguments, **options)
        finally:
            FAMILY[0] = previous

    return run


def family_of_metric(name, *_arguments):
    for part, family in (("observations", "Class IV"), ("lagrangian", "drift"), ("mixed_layer", "mixed layer depth")):
        if part in name:
            return family
    return "gridded scores"


def replace(owner, name, function_of):
    if hasattr(owner, name):
        setattr(owner, name, function_of(getattr(owner, name)))


@cache
def measure_steps():
    replace(zarr.core.Array, "_get_selection", partial(timed, "waiting for data"))
    replace(zarr.core.Array, "_process_chunk", partial(timed, "decompression"))
    replace(dask.threaded, "get_async", partial(timed, BLOCKED))
    replace(dask.local, "execute_task", partial(timed, None))
    replace(classIV_support, "_interpolate_model_to_observations", partial(timed, None))
    open_group = xarray.backends.zarr.ZarrStore.open_group.__func__
    xarray.backends.zarr.ZarrStore.open_group = classmethod(timed("opening datasets", open_group))
    for name in ("glorys_reanalysis_dataset", "glo12_analysis_dataset"):
        replace(metrics, name, partial(timed, "opening datasets"))
    replace(evaluate, "open_challenger_dataset", partial(timed, "opening datasets"))
    replace(evaluate, "_metric_result", partial(in_family, family_of_metric))


def decoded_on_cpu(chunks, chunk_bytes):
    rows = numpy.empty((len(chunks), chunk_bytes), dtype=numpy.uint8)
    for row, chunk in zip(rows, chunks):
        numcodecs.blosc.decompress(chunk, row)
    return rows


def decoded_on_cpu_for_card(chunks, chunk_bytes):
    import cupy

    rows = timed("decompression", decoded_on_cpu)(chunks, chunk_bytes)

    def copied():
        on_card = cupy.asarray(rows)
        cupy.cuda.get_current_stream().synchronize()
        return on_card

    return timed("copies", copied)()


def decoded_row_by_row_for_card(chunks, chunk_bytes):
    import cupy

    rows = cupy.empty((len(chunks), chunk_bytes), dtype=cupy.uint8)
    decoded = numpy.empty(chunk_bytes, dtype=numpy.uint8)
    for row, chunk in zip(rows, chunks):
        timed("decompression", numcodecs.blosc.decompress)(chunk, decoded)
        timed("copies", row.set)(decoded)
    return rows


def selection_on_cpu(decode, original, array, indexer, out=None, fields=None):
    from oceanbench.core import gpu_reading

    if out is not None or fields or 0 in indexer.shape or not gpu_reading._is_field_decodable_on_gpu(array):
        return original(array, indexer, out=out, fields=fields)
    coordinates, chunk_selections, selections = zip(*indexer)
    chunks = gpu_reading._chunk_reader(array.chunk_store)([array._chunk_key(place) for place in coordinates])
    present = [position for position, chunk in enumerate(chunks) if chunk is not None]
    selected = numpy.full(indexer.shape, array.fill_value or 0, dtype=array.dtype)
    if present:
        chunk_bytes = int(numpy.prod(array.chunks)) * array.dtype.itemsize
        decoded = decode([chunks[position] for position in present], chunk_bytes)
        for position, chunk in zip(present, decoded.view(array.dtype).reshape(-1, *array.chunks)):
            values = chunk[chunk_selections[position]]
            selected[selections[position]] = values.squeeze(indexer.drop_axes) if indexer.drop_axes else values
    return selected if selected.shape else selected[()]


def decoded_on_card_for_cpu(decode_chunks, chunks, chunk_bytes):
    import cupy

    return timed("copies", cupy.asnumpy)(decode_chunks(chunks, chunk_bytes))


@cache
def apply_way():
    way, *constants = json.loads(os.environ[OPTIONS])
    measure_steps()
    if way == "today":
        return
    from oceanbench.core import gpu_decoding, gpu_evaluation, gpu_reading

    order, decoding, *calculation = way.split("-")
    calculation = calculation[0] if calculation else "cpu"
    read_from_copernicus, chunk_reader = gpu_reading._read_from_copernicus, gpu_reading._chunk_reader

    class TimedStore:
        def __init__(self, store):
            self.get = timed(READING_THREADS, store.get)

    gpu_reading._read_from_copernicus = lambda store, keys: read_from_copernicus(TimedStore(store), keys)
    gpu_reading._chunk_reader = lambda store: timed("waiting for data", chunk_reader(store))
    gpu_decoding._decoded_chunks = timed("decompression", gpu_decoding._decoded_chunks)
    gpu_decoding._joined_in_pinned_memory = timed("copies", gpu_decoding._joined_in_pinned_memory)
    decode_chunks = timed(BLOCKED, gpu_decoding.decode_chunks)
    if calculation == "cpu":
        decode_for_cpu = {
            "cpu": timed(
                "decompression",
                decoded_on_cpu,
            ),
            "card": partial(decoded_on_card_for_cpu, decode_chunks),
        }[decoding]
        gpu_reading._selection_on_gpu = timed("copies", partial(selection_on_cpu, decode_for_cpu))
        calculate_on_cpu(gpu_evaluation)
    else:
        gpu_reading.decode_chunks = {
            "card": decode_chunks,
            "cpu": decoded_on_cpu_for_card,
            "row": timed(BLOCKED, decoded_row_by_row_for_card),
        }[decoding]
        gpu_reading._selection_on_gpu = timed("copies", gpu_reading._selection_on_gpu)
        replace(gpu_evaluation, "_mixed_layer_depth", finished_on_card)
    replace(gpu_evaluation, "_mixed_layer_depth", partial(in_family, lambda *_arguments: "mixed layer depth"))
    replace(gpu_evaluation, "_scores", partial(in_family, lambda *arguments: family_of_metric(arguments[2].key())))
    replace(gpu_evaluation, "_class4_sums", partial(in_family, lambda *_arguments: "Class IV"))
    for constant in constants:
        name, number = constant.split("=")
        setattr(gpu_evaluation, name, float(number) if "." in number else int(number))
    if order == "today":
        evaluate._gpu_tables = partial(tables_in_the_order_of_today, gpu_reading.reading_on_gpu)


def finished_on_card(function):
    def run(*arguments):
        import cupy

        result = function(*arguments)
        cupy.cuda.get_current_stream().synchronize()
        return result

    return run


def tables_in_the_order_of_today(reading_on_gpu, *arguments):
    with reading_on_gpu():
        return evaluate._cpu_tables(*arguments)


def calculate_on_cpu(gpu_evaluation):
    """The functions of the usual evaluation, on small blocks, so that Dask can compute them together."""
    mixed_layer_depth = gpu_evaluation._mixed_layer_depth
    gpu_evaluation.on_gpu = lambda data: data
    gpu_evaluation.on_cpu = lambda data: data.compute()
    gpu_evaluation.read_on_gpu = (
        lambda fields: fields.chunk()
        .compute()
        .chunk({"lead_day_index": 1, "latitude": fields.sizes["latitude"] // 8 + 1})
    )
    gpu_evaluation._mixed_layer_depth = lambda *arguments: mixed_layer_depth(*arguments).compute()
    gpu_evaluation._MEMORY_OF_THE_FIELDS_OF_A_DENSITY = 0.3


def processor_of_reading_threads():
    """Threads of obstore, and the one where fsspec reads. Python does not see the first ones."""
    import fsspec.asyn

    io_thread = fsspec.asyn.iothread[0]
    seconds = 0.0
    for folder in Path("/proc/self/task").iterdir():
        try:
            name, numbers = (folder / "stat").read_text().split("(", 1)[1].rsplit(")", 1)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if "tokio" in name or (io_thread is not None and int(folder.name) == io_thread.native_id):
            fields = numbers.split()
            seconds += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return seconds


def measures():
    return {"pieces": PIECES, "tasks": TASKS, "reading": processor_of_reading_threads()}


FAMILIES = {"_drift": "drift", "_gridded_scores": "gridded scores"}


def result_of_task(evaluation, task):
    from oceanbench.core.gpu_evaluation import _result_of_task as result_of

    apply_way()
    began = time.perf_counter()
    result = in_family(lambda _evaluation, task: FAMILIES[task[0].__name__], result_of)(evaluation, task)
    TASKS.append((began, time.perf_counter()))
    (Path(os.environ[FOLDER]) / str(os.getpid())).write_bytes(pickle.dumps(measures()))
    return result


def is_inside(moment, bounds):
    return any(begin <= moment < end for begin, end in bounds)


def wall_split(process, opened, began, ended):
    changes = sorted(
        change
        for state, begin, end, _ in process["pieces"]
        if state not in (BLOCKED, READING_THREADS)
        for change in ((begin, 1, state), (end, -1, state))
    )
    active, split, previous = Counter(), Counter(), began
    for moment, step, state in [*changes, (ended, 0, "rest")]:
        seconds = max(0.0, min(moment, ended) - max(previous, began))
        threads = sum(active.values())
        if threads:
            for name, count in active.items():
                split[name] += seconds * count / threads
            split["ONLY WAITING"] += seconds * (active["waiting for data"] == threads)
        elif seconds and process["tasks"] and not is_inside(previous, process["tasks"]):
            split["opening datasets" if is_inside(previous, opened) else "no task left"] += seconds
        else:
            split["rest"] += seconds
        active[state] += step
        previous = moment
    return split


def processor_split(processes):
    split = Counter()
    for process in processes:
        split["waiting for data"] += process["reading"]
        for state, _, _, processor in process["pieces"]:
            name = {READING_THREADS: "waiting for data", BLOCKED: "rest"}.get(state, state)
            split[name] += processor
    return split


def processor_and_received():
    processor = int(Path("/sys/fs/cgroup/cpu.stat").read_text().split()[1]) / 1e6
    lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    return processor, sum(int(line.split()[1]) for line in lines) / 1e9


def main():
    challenger, *options = sys.argv[1:]
    os.environ[OPTIONS] = json.dumps(options)
    uses_new_code = options[0] != "today"
    if uses_new_code:
        from oceanbench.core import gpu_evaluation

        import time_split

        gpu_evaluation._result_of_task = time_split.result_of_task
        time_split.apply_way()
        own = time_split
    else:
        own = sys.modules["__main__"]
        apply_way()
    with TemporaryDirectory() as folder:
        os.environ[FOLDER] = folder
        first = processor_and_received()
        began = time.perf_counter()
        evaluate.evaluate_challenger(challenger, **({"gpu": True} if uses_new_code else {}))
        ended = time.perf_counter()
        last = processor_and_received()
        parent = own.measures()
        children = [pickle.loads(path.read_bytes()) for path in Path(folder).iterdir()]
    processes = children or [parent]
    opened = [(begin, end) for state, begin, end, _ in parent["pieces"] if state != BLOCKED]
    wall = sum((wall_split(process, opened, began, ended) for process in processes), Counter())
    processor = processor_split([parent, *children] if children else [parent])
    processor["rest"] = last[0] - first[0] - sum(seconds for name, seconds in processor.items() if name != "rest")
    row = {
        "way": options[0],
        "total": ended - began,
        "processor": last[0] - first[0],
        "received": last[1] - first[1],
        "processes": len(processes),
        "only waiting": wall.pop("ONLY WAITING") / len(processes),
        "wall": {name: wall[name] / len(processes) for name in ORDER},
        "processor split": {name: processor[name] for name in ORDER},
    }
    print("ROW " + json.dumps(row, default=float))


if __name__ == "__main__":
    main()
