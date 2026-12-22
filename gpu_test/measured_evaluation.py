# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python measured_evaluation.py CHALLENGER.py [plain-reading] [plain-order] [fine-grid] [NAME=NUMBER]...

The evaluation on the GPU, with a split of its time that adds up. plain-reading leaves the reading to xarray and Zarr.
plain-order computes one metric after the other, as the evaluation without a GPU does. fine-grid is a 1/36 degree test.
NAME=NUMBER changes a constant of the reading or of the evaluation, such as _TOOLBOX_PROCESSES=8.
"""

import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import cupy
from dask.callbacks import Callback

from fine_grid import use_fine_grid
from oceanbench.core import evaluate, gpu_decoding, gpu_evaluation, gpu_reading

INTERVALS = []
BYTES = {"copernicus": 0, "bucket": 0, "decoded": 0}
REQUESTS = {"copernicus": 0, "bucket": 0}
SAMPLES = []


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
            return chunks

        return measured_read

    return reader_of


def measured_decode(decode_chunks):
    run = timed("decode", decode_chunks)

    def decode(chunks, chunk_bytes):
        BYTES["decoded"] += len(chunks) * chunk_bytes
        return run(chunks, chunk_bytes)

    return decode


class Tasks(Callback):
    begun = {}

    def _pretask(self, key, dsk, state):
        self.begun[(id(state), key)] = time.perf_counter()

    def _posttask(self, key, result, dsk, state, worker_id):
        INTERVALS.append(("task", self.begun.pop((id(state), key)), time.perf_counter()))


def split_of(began, ended):
    """Each moment is counted once: computing (or decoding) with or without a read going on, only reading, nothing."""
    events = sorted(
        [(begin, kind.split()[0], 1) for kind, begin, _ in INTERVALS]
        + [(end, kind.split()[0], -1) for kind, _, end in INTERVALS]
        + [(began, "none", 0), (ended, "none", 0)]
    )
    active = {"wait": 0, "decode": 0, "pack": 0, "start": 0, "task": 0, "none": 0}
    split = {}
    previous = began
    for moment, kind, step in events:
        reading = active["wait"] > 0
        decoding = active["decode"] > 0
        computing = active["task"] > active["wait"] + active["decode"]
        works = " + ".join(name for name, on in [("compute", computing), ("decode", decoding)] if on)
        name = (works or "no work") + (", reading" if reading else ", nothing read")
        split[name] = split.get(name, 0.0) + max(0.0, min(moment, ended) - max(previous, began))
        active[kind] += step
        previous = moment
    return split


def counters():
    processor = int(Path("/sys/fs/cgroup/cpu.stat").read_text().split()[1]) / 1e6
    received = sum(int(line.split()[1]) for line in Path("/proc/net/dev").read_text().splitlines()[2:])
    card = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.split(",")
    memory = int(Path("/sys/fs/cgroup/memory.current").read_text()) / 1e9
    return (
        time.perf_counter(),
        processor,
        received / 1e6,
        float(card[0]),
        cupy.get_default_memory_pool().used_bytes() / 1e9,
        memory,
    )


def sample(stop):
    while not stop.wait(1.0):
        SAMPLES.append(counters())


def print_samples(rows=16):
    print("  from s  cores  MB/s  card busy %  card GB (in use)  pod GB")
    step = max(1, len(SAMPLES) // rows)
    for first, last in zip(SAMPLES[::step], SAMPLES[step::step]):
        seconds = last[0] - first[0]
        inside = [row for row in SAMPLES if first[0] <= row[0] < last[0]]
        busy = sum(row[3] for row in inside) / len(inside)
        print(
            f"{first[0] - SAMPLES[0][0]:8.0f} {(last[1] - first[1]) / seconds:6.1f}"
            f" {(last[2] - first[2]) / seconds:5.0f}"
            f" {busy:12.0f} {max(row[4] for row in inside):8.1f} {max(row[5] for row in inside):7.1f}"
        )


def metrics_one_after_the_other(challenger_dataset, region):
    return evaluate.evaluate_metrics(gpu_evaluation.on_gpu(challenger_dataset), region, {}).tables


def main():
    challenger, *options = sys.argv[1:]
    if "plain-reading" in options:
        gpu_reading._is_field_decodable_on_gpu = lambda _array: False
    if "plain-order" in options:
        gpu_evaluation.metric_tables_on_gpu = metrics_one_after_the_other
    if "fine-grid" in options:
        use_fine_grid()
    for name, number in [option.split("=") for option in options if "=" in option]:
        module = gpu_reading if hasattr(gpu_reading, name) else gpu_evaluation
        assert hasattr(module, name)
        setattr(module, name, int(number))
    gpu_reading._chunk_reader = measured_chunk_reader(gpu_reading._chunk_reader)
    gpu_reading.decode_chunks = measured_decode(gpu_reading.decode_chunks)
    gpu_decoding._joined_in_pinned_memory = timed("pack", gpu_decoding._joined_in_pinned_memory)
    gpu_evaluation._gridded_scores_of_start = timed("start", gpu_evaluation._gridded_scores_of_start)
    evaluate._printed = lambda name, result: result
    stop = threading.Event()
    threading.Thread(target=sample, args=(stop,), daemon=True).start()
    first = counters()
    with Tasks():
        evaluate.evaluate_challenger(challenger)
    last = counters()
    stop.set()
    began, ended = first[0], last[0]
    print(
        f"TOTAL {ended - began:.1f} s, processor {last[1] - first[1]:.0f} s,"
        f" received {(last[2] - first[2]) / 1e3:.1f} GB"
    )
    print(f"peak host {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9:.1f} GB,", end=" ")
    print(f"card {max(row[4] for row in SAMPLES):.1f} GB in use at most,", end=" ")
    print(f"pool {cupy.get_default_memory_pool().total_bytes() / 1e9:.1f} GB")
    for kind in sorted({interval[0] for interval in INTERVALS}):
        lengths = [end - begin for name, begin, end in INTERVALS if name == kind]
        bounds = [bound for name, *times in INTERVALS if name == kind for bound in times]
        print(
            f"  {kind:16} {len(lengths):6} times, sum {sum(lengths):8.1f} s, mean {sum(lengths) / len(lengths):6.3f} s,"
            f" from {min(bounds) - began:6.1f} to {max(bounds) - began:6.1f} s"
        )
    print("  GB", {name: round(value / 1e9, 1) for name, value in BYTES.items()}, "requests", REQUESTS)
    for name, seconds in sorted(split_of(began, ended).items(), key=lambda item: -item[1]):
        print(f"  {seconds:7.1f} s  {name}")
    print_samples()


if __name__ == "__main__":
    main()
