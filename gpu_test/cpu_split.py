# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python cpu_split.py CHALLENGER_FILE [threads] [_NAME=NUMBER]...: time, processor seconds and memory of an evaluation.

A _NAME=NUMBER replaces a constant of evaluate.py, to try another number of processes."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from oceanbench.core import evaluate

_GROUP = Path("/sys/fs/cgroup")


def _statistic(file_name, *names):
    lines = (line.split() for line in (_GROUP / file_name).read_text().splitlines())
    return sum(int(value) for name, value in lines if name in names)


def _memory():
    return _statistic("memory.stat", "anon", "shmem") / 1e9


def _received():
    lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    return sum(int(line.split(":")[1].split()[0]) for line in lines if not line.strip().startswith("lo:")) / 1e9


def _sample(peaks, stop):
    while not stop.wait(0.5):
        peaks.append(_memory())


if __name__ == "__main__":
    options = sys.argv[2:]
    if "threads" in options:
        evaluate._processes = ThreadPoolExecutor
    for name, number in (option.split("=") for option in options if "=" in option):
        assert hasattr(evaluate, name), name
        setattr(evaluate, name, float(number))
    peaks, stop = [_memory()], threading.Event()
    threading.Thread(target=_sample, args=(peaks, stop), daemon=True).start()
    processor, received, began = _statistic("cpu.stat", "usage_usec"), _received(), time.perf_counter()
    evaluate.evaluate_challenger(sys.argv[1])
    row = {
        "total": round(time.perf_counter() - began, 1),
        "processor": round((_statistic("cpu.stat", "usage_usec") - processor) / 1e6, 1),
        "received": round(_received() - received, 2),
        "peak": round(max(peaks), 2),
    }
    stop.set()
    print("ROW", json.dumps(row))
