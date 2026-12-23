# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python measured_evaluation.py CHALLENGER.py [plain-reading] [fine-grid] [floor] [card=GB] [NAME=NUMBER]...

The evaluation on the GPU, with a split of its time that adds up. plain-reading leaves the reading to xarray and Zarr.
fine-grid is a 1/36 degree test. floor reads the same chunks again without any calculation.
card=12 limits the memory to the one of a 12 GB card.
NAME=NUMBER changes a constant of the reading, the decoding or the evaluation, such as _TOOLBOX_THREADS=8.
"""

import json
import os
import pickle
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import measured_process
from host_memory import resident_memory
from oceanbench.core import evaluate, gpu_evaluation
from oceanbench.core.processes import started_processes

SAMPLES = []
_OWN_GROUP = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[1].strip().lstrip("/")


def split_of(intervals, began, ended):
    """Each moment is counted once: computing (or decoding) with or without a read going on, only reading, nothing."""
    events = sorted(
        [(begin, kind.split()[0], 1) for kind, begin, _ in intervals]
        + [(end, kind.split()[0], -1) for kind, _, end in intervals]
        + [(began, "none", 0), (ended, "none", 0)]
    )
    active = Counter()
    split = Counter()
    previous = began
    for moment, kind, step in events:
        reading = active["wait"] > 0
        computing = active["score"] > 0 or active["task"] > active["wait"] + active["queue"]
        if active["whole"] == 0:
            name = "between two tasks"
        elif active["decode"] > 0:
            name = "decode"
        elif computing:
            name = "compute"
        else:
            name = "only reading" if reading else "other work of a task"
        split[name] += max(0.0, min(moment, ended) - max(previous, began))
        active[kind] += step
        previous = moment
    return split


def seconds_held_back():
    """How long the pod had to wait because it had used its share of the processors."""
    lines = dict(line.split() for line in (_OWN_GROUP / "cpu.stat").read_text().splitlines())
    return int(lines.get("throttled_usec", 0)) / 1e6


def counters():
    processor = int((_OWN_GROUP / "cpu.stat").read_text().split()[1]) / 1e6
    received = sum(int(line.split()[1]) for line in Path("/proc/net/dev").read_text().splitlines()[2:])
    card = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    ).stdout.split(",")
    memory = int((_OWN_GROUP / "memory.current").read_text()) / 1e9
    files = (_OWN_GROUP / "memory.stat").read_text().split("\nfile ")[1].split("\n")[0]
    return (
        time.perf_counter(),
        processor,
        received / 1e6,
        float(card[0]),
        float(card[1]) * 2**20 / 1e9,
        memory - int(files) / 1e9,
        resident_memory(),
    )


def sample(stop):
    while not stop.wait(1.0):
        SAMPLES.append(counters())


def print_samples(rows=16):
    print("  from s  cores  MB/s  card busy %  card GB  pod GB without files  first process GB")
    step = max(1, len(SAMPLES) // rows)
    for first, last in zip(SAMPLES[::step], SAMPLES[step::step]):
        seconds = last[0] - first[0]
        inside = [row for row in SAMPLES if first[0] <= row[0] < last[0]]
        busy = sum(row[3] for row in inside) / len(inside)
        print(
            f"{first[0] - SAMPLES[0][0]:8.0f} {(last[1] - first[1]) / seconds:6.1f}"
            f" {(last[2] - first[2]) / seconds:5.0f}"
            f" {busy:12.0f} {max(row[4] for row in inside):8.1f} {max(row[5] for row in inside):7.1f}"
            f" {last[6]:21.1f}"
        )


def print_processes(processes, began, ended):
    intervals = [interval for process in processes for interval in process["intervals"]]
    for kind in sorted({interval[0] for interval in intervals}):
        lengths = [end - begin for name, begin, end in intervals if name == kind]
        bounds = [bound for name, *times in intervals if name == kind for bound in times]
        print(
            f"  {kind:22} {len(lengths):6} times, sum {sum(lengths):8.1f} s, mean {sum(lengths) / len(lengths):6.3f} s,"
            f" from {min(bounds) - began:6.1f} to {max(bounds) - began:6.1f} s"
        )
    for name in ("bytes", "requests"):
        print(" ", name, dict(sum((Counter(process[name]) for process in processes), Counter())))
    print(f"  {len(processes)} processes, processor s", [round(process["processor"]) for process in processes])
    for name in ("host", "card"):
        print(f"  largest {name} GB of each process", [round(process[name] / 1e9, 1) for process in processes])
    split = sum((split_of(process["intervals"], began, ended) for process in processes), Counter())
    print("  mean of the processes, adds up to the total")
    for name, seconds in split.most_common():
        print(f"  {seconds / len(processes):7.1f} s  {name}")


def print_host_memory(processes, began):
    print("  host GB of each process after its tasks, without the pinned memory, and what Python still uses")
    for process in processes:
        rows = process["host memory"][:: max(1, len(process["host memory"]) // 12)]
        print(
            "   ",
            *(
                f"{end - began:.0f}s{name[:4]} {before:.1f} {after:.1f} {used:.1f},"
                for end, name, before, after, used in rows
            ),
        )


def print_floor(processes, source):
    reads = [read for process in processes for read in process["reads"] if read[0] == source]
    if not reads:
        return
    with started_processes(8, gpu_evaluation.__name__) as readers:
        list(readers.map(abs, range(8)))
        began = time.perf_counter()
        results = list(readers.map(measured_process.read_again, [reads[first::8] for first in range(8)]))
        seconds = time.perf_counter() - began
    size = sum(size for size, _ in results) / 1e9
    processor = sum(processor for _, processor in results)
    print(f"reading {source} again, nothing else: {size:.1f} GB in {seconds:.1f} s, processor {processor:.0f} s")


def main():
    challenger, *options = sys.argv[1:]
    os.environ[measured_process.OPTIONS] = json.dumps(options)
    measured_process.apply_options()
    gpu_evaluation._result_of_task = measured_process.result_of_task
    for option in options:
        if option.startswith("card="):
            card_memory = int(option.removeprefix("card=")) * 10**9
            gpu_evaluation.gpu_memory = lambda: card_memory
    evaluate._printed = lambda name, result: result
    stop = threading.Event()
    held_back = seconds_held_back()
    with TemporaryDirectory() as folder:
        os.environ[measured_process.FOLDER] = folder
        threading.Thread(target=sample, args=(stop,), daemon=True).start()
        first = counters()
        try:
            evaluate.evaluate_challenger(challenger, gpu=True)
        finally:
            last = counters()
            stop.set()
            processes = [pickle.loads(path.read_bytes()) for path in Path(folder).iterdir()]
            print_samples()
            print_host_memory(processes, first[0])
    began, ended = first[0], last[0]
    print(
        f"TOTAL {ended - began:.1f} s, processor {last[1] - first[1]:.0f} s,"
        f" received {(last[2] - first[2]) / 1e3:.1f} GB"
    )
    print(f"threads held back {seconds_held_back() - held_back:.0f} s by the limit of the processors")
    print(
        f"largest memory: host {max(row[5] for row in SAMPLES):.1f} GB without files,"
        f" card {max(row[4] for row in SAMPLES):.1f} GB"
    )
    print_processes(processes, began, ended)
    if "floor" in options:
        print_floor(processes, "bucket")
        print_floor(processes, "copernicus")


if __name__ == "__main__":
    main()
