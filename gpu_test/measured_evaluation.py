# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python measured_evaluation.py CHALLENGER.py [plain-reading] [fine-grid] [card=GB] [NAME=NUMBER]...

The evaluation on the GPU, with a split of its time that adds up. plain-reading leaves the reading to xarray and Zarr.
fine-grid is a 1/36 degree test. card=12 limits the memory to the one of a 12 GB card.
NAME=NUMBER changes a constant of the reading, the decoding or the evaluation, such as _TOOLBOX_PROCESSES=8.
"""

import multiprocessing
import os
import resource
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cupy
import dask.local

from fine_grid import use_fine_grid
from oceanbench.core import (
    classIV_support as classIV,
    evaluate,
    gpu_decoding,
    gpu_evaluation,
    gpu_reading,
    lagrangian_trajectory,
    metrics,
)

INTERVALS = []
BYTES = {"copernicus": 0, "bucket": 0, "decoded": 0}
REQUESTS = {"copernicus": 0, "bucket": 0}
SAMPLES = []
THREADS = {}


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


def measured_decode(decoded_chunks):
    run = timed("decode", decoded_chunks)

    def decode(chunks, chunk_bytes):
        BYTES["decoded"] += len(chunks) * chunk_bytes
        return run(chunks, chunk_bytes)

    return decode


def split_of(began, ended):
    """Each moment is counted once: computing (or decoding) with or without a read going on, only reading, nothing."""
    events = sorted(
        [(begin, kind.split()[0], 1) for kind, begin, _ in INTERVALS]
        + [(end, kind.split()[0], -1) for kind, _, end in INTERVALS]
        + [(began, "none", 0), (ended, "none", 0)]
    )
    active = Counter()
    split = {}
    previous = began
    for moment, kind, step in events:
        reading = active["wait"] > 0
        decoding = active["decode"] > 0
        computing = active["score"] > 0 or active["task"] > active["wait"] + active["queue"]
        works = " + ".join(name for name, on in [("compute", computing), ("decode", decoding)] if on)
        name = (works or "no work") + (", reading" if reading else ", nothing read")
        split[name] = split.get(name, 0.0) + max(0.0, min(moment, ended) - max(previous, began))
        active[kind] += step
        previous = moment
    return split


def seconds_held_back():
    """How long the pod had to wait because it had used its share of the processors."""
    lines = dict(line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    return int(lines.get("throttled_usec", 0)) / 1e6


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
        (cupy.cuda.Device().mem_info[1] - cupy.cuda.Device().mem_info[0]) / 1e9,
    )


def look_at_threads():
    """The processor seconds of each thread, by the user and by the system, with the last value of the ended ones."""
    ticks = os.sysconf("SC_CLK_TCK")
    names = {thread.native_id: thread.name.rsplit("_", 1)[0] for thread in threading.enumerate()}
    for process in [os.getpid(), *(child.pid for child in multiprocessing.active_children())]:
        for thread in Path(f"/proc/{process}/task").iterdir():
            try:
                name, values = (thread / "stat").read_text().rsplit(")", 1)
            except OSError:
                continue
            name = names.get(int(thread.name), name.split("(", 1)[1])
            kind = name if process == os.getpid() else f"other process {name}"
            THREADS[(process, thread.name)] = (kind, *(int(value) / ticks for value in values.split()[11:13]))


def print_threads():
    look_at_threads()
    print("  processor seconds by the user and by the system, number of threads")
    kinds = {kind for kind, _, _ in THREADS.values()}
    rows = [(kind, [times for name, *times in THREADS.values() if name == kind]) for kind in kinds]
    for kind, times in sorted(rows, key=lambda row: -sum(map(sum, row[1])))[:14]:
        print(f"  {sum(time[0] for time in times):7.1f} {sum(time[1] for time in times):7.1f} {len(times):5}  {kind}")


def sample(stop):
    while not stop.wait(1.0):
        SAMPLES.append(counters())
        look_at_threads()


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


def change_constant(name, number):
    module = next(module for module in (gpu_reading, gpu_decoding, gpu_evaluation) if hasattr(module, name))
    setattr(module, name, float(number) if "." in number else int(number))


def main():
    challenger, *options = sys.argv[1:]
    if "plain-reading" in options:
        gpu_reading._is_field_decodable_on_gpu = lambda _array: False
    if "fine-grid" in options:
        use_fine_grid()
    for name, number in [option.split("=") for option in options if "=" in option]:
        if name == "card":
            cupy.get_default_memory_pool().set_limit(size=int(number) * 10**9)
        else:
            change_constant(name, number)
    gpu_reading._chunk_reader = measured_chunk_reader(gpu_reading._chunk_reader)
    gpu_reading.decode_chunks = timed("queue", gpu_reading.decode_chunks)
    gpu_decoding._decoded_chunks = measured_decode(gpu_decoding._decoded_chunks)
    gpu_decoding._joined_in_pinned_memory = timed("pack", gpu_decoding._joined_in_pinned_memory)
    for name, kind in (
        ("_scores_of_task", "quantity"),
        ("compute_mixed_layer_depth", "score mixed"),
        ("_scores", "score"),
    ):
        setattr(gpu_evaluation, name, timed(kind, getattr(gpu_evaluation, name)))
    for module, name, kind in (
        (lagrangian_trajectory, "particle_positions", "drift of a start"),
        (metrics, "rmsd_of_variables_compared_to_observations", "all observations"),
        (metrics, "deviation_of_lagrangian_trajectories_compared_to_glorys_reanalysis", "all drift glorys"),
        (metrics, "deviation_of_lagrangian_trajectories_compared_to_glo12_analysis", "all drift glo12"),
        (classIV, "_interpolate_model_to_observations", "observed variable"),
    ):
        setattr(module, name, timed(kind, getattr(module, name)))
    evaluate._printed = lambda name, result: result
    stop = threading.Event()
    threading.Thread(target=sample, args=(stop,), daemon=True).start()
    held_back = seconds_held_back()
    first = counters()
    dask.local.execute_task = timed("task", dask.local.execute_task)
    evaluate.evaluate_challenger(challenger, gpu=True)
    last = counters()
    stop.set()
    began, ended = first[0], last[0]
    print(
        f"TOTAL {ended - began:.1f} s, processor {last[1] - first[1]:.0f} s,"
        f" received {(last[2] - first[2]) / 1e3:.1f} GB"
    )
    print(f"threads held back {seconds_held_back() - held_back:.0f} s by the limit of the processors")
    print(f"peak host {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9:.1f} GB,", end=" ")
    print(f"card {max(row[4] for row in SAMPLES):.1f} GB in use at most,", end=" ")
    print(f"pool {cupy.get_default_memory_pool().total_bytes() / 1e9:.1f} GB,", end=" ")
    print(f"everything on the card {max(row[6] for row in SAMPLES):.1f} GB")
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
    print_threads()


if __name__ == "__main__":
    main()
