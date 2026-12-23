# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python cpu_split.py CHALLENGER_FILE [_NAME=NUMBER]...: time, processor seconds and memory of an evaluation.

A _NAME=NUMBER replaces a constant of evaluate.py, to try another number of processes."""

import json
import sys
import threading
import time
from pathlib import Path

import psutil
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


def _sample(peaks, children, stop):
    while not stop.wait(0.5):
        peaks.append(_memory())
        children.append(len(psutil.Process().children(recursive=True)))


if __name__ == "__main__":
    for name, number in (option.split("=") for option in sys.argv[2:]):
        assert hasattr(evaluate, name), name
        setattr(evaluate, name, float(number))
    peaks, children, stop = [_memory()], [0], threading.Event()
    threading.Thread(target=_sample, args=(peaks, children, stop), daemon=True).start()
    processor, received, began = _statistic("cpu.stat", "usage_usec"), _received(), time.perf_counter()
    evaluate.evaluate_challenger(sys.argv[1])
    row = {
        "total": round(time.perf_counter() - began, 1),
        "processor": round((_statistic("cpu.stat", "usage_usec") - processor) / 1e6, 1),
        "received": round(_received() - received, 2),
        "peak": round(max(peaks), 2),
        "children": max(children),
    }
    stop.set()
    print("ROW", json.dumps(row))
