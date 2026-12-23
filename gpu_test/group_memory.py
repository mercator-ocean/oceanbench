# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python group_memory.py CHALLENGER_FILE [_NAME=NUMBER]...: a whole evaluation, with the memory inside each process.

For each group of metrics: the largest memory of its process, and the largest part that Python really used."""

import json
import sys
import threading
import time
from pathlib import Path

import group_memory
from host_memory import allocated_memory, resident_memory
from oceanbench.core import evaluate


def _sample(rows, stop):
    while not stop.wait(0.1):
        rows.append((resident_memory(), allocated_memory()))


def recorded(*arguments):
    rows, stop, began = [(0.0, 0.0)], threading.Event(), time.perf_counter()
    threading.Thread(target=_sample, args=(rows, stop), daemon=True).start()
    result = evaluate._tables_of_metrics(*arguments)
    stop.set()
    quarters = [rows[position * len(rows) // 4 : (position + 1) * len(rows) // 4] for position in range(4)]
    row = {
        "seconds": round(time.perf_counter() - began, 1),
        "memory by quarter": [round(max((row[0] for row in quarter), default=0), 2) for quarter in quarters],
        "used by quarter": [round(max((row[1] for row in quarter), default=0), 2) for quarter in quarters],
    }
    print("ROW", arguments[-1][0][:46], json.dumps(row), flush=True)
    return result


if __name__ == "__main__":
    for name, number in (option.split("=") for option in sys.argv[2:]):
        assert hasattr(evaluate, name), name
        setattr(evaluate, name, float(number))
    evaluate._tables_of_metrics = group_memory.recorded
    from cpu_split import _memory

    peaks, stop, began = [_memory()], threading.Event(), time.perf_counter()

    def _sample_all():
        while not stop.wait(0.5):
            peaks.append(_memory())

    threading.Thread(target=_sample_all, daemon=True).start()
    evaluate.evaluate_challenger(str(Path(sys.argv[1])))
    print("ROW", json.dumps({"total": round(time.perf_counter() - began, 1), "peak": round(max(peaks), 2)}))
