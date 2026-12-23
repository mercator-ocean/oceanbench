# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python metric_memory.py CHALLENGER_FILE fresh|kept: the memory of each group of metrics, one group at a time.

With "fresh" each group has a new process, with "kept" one process computes them all, to see what it does not give back.
"""

import ctypes
import gc
import json
import sys
import threading
import time
from functools import partial
from pathlib import Path

import metric_memory
import psutil
from host_memory import allocated_memory, resident_memory
from oceanbench.core import evaluate, processes
from oceanbench.core.runtime_configuration import runtime_configuration_from_environment


def computed(tables_of, names):
    began, before = time.perf_counter(), resident_memory()
    kept = tables_of(names)
    del kept
    seconds, after, allocated = time.perf_counter() - began, resident_memory(), allocated_memory()
    gc.collect()
    collected = allocated_memory()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return {
        "metrics": names[0][:44],
        "seconds": round(seconds, 1),
        "before": round(before, 2),
        "after": round(after, 2),
        "allocated": round(allocated, 2),
        "allocated after gc": round(collected, 2),
        "after trim": round(resident_memory(), 2),
    }


def sample(peaks, stop):
    while not stop.wait(0.1):
        for child in psutil.Process().children(recursive=True):
            try:
                peaks.append(resident_memory(child.pid))
            except (OSError, ValueError):
                continue


def measured(pool, tables_of, names):
    peaks, stop = [0.0], threading.Event()
    sampler = threading.Thread(target=sample, args=(peaks, stop), daemon=True)
    sampler.start()
    row = pool.submit(metric_memory.computed, tables_of, names).result()
    stop.set()
    sampler.join()
    print("ROW", json.dumps({**row, "peak": round(max(peaks), 2)}), flush=True)


if __name__ == "__main__":
    code = Path(sys.argv[1]).read_text(encoding="utf8")
    configuration = runtime_configuration_from_environment()
    tables_of = partial(
        evaluate._tables_of_metrics,
        code,
        evaluate.start_date_selection_from_environment(),
        evaluate.resolve_evaluation_region(None),
        configuration,
    )
    groups = evaluate._METRICS_COMPUTED_TOGETHER
    for groups_of_a_process in [groups] if sys.argv[2] == "kept" else [(group,) for group in groups]:
        with processes.started_processes(1, evaluate.__name__) as pool:
            for names in groups_of_a_process:
                measured(pool, tables_of, names)
