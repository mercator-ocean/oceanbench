# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Step markers of an EDITO shard job: lines "epoch begin|end step tasks computes" at each step of the evaluation, so
memory samples can be matched to the metric running (tasks is the sum of the dask graph sizes computed in the step).
"""

import logging
import time
from pathlib import Path

from dask.callbacks import Callback

from oceanbench.core import evaluate


class StepMarkers(logging.Handler):
    def __init__(self, markers_file: Path) -> None:
        super().__init__()
        self.markers_file = Path(markers_file)
        self.counts = {"tasks": 0, "computes": 0}
        self.callback = Callback(start=self._count_tasks)

    def _count_tasks(self, graph) -> None:
        self.counts["tasks"] += len(graph)
        self.counts["computes"] += 1

    def _write(self, line: str) -> None:
        with self.markers_file.open("a") as file:
            file.write(line + "\n")
        print(f"[step marker] {line}", flush=True)

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "event", None)
        if event not in ("begin", "end"):
            return
        if event == "begin":
            self.counts.update(tasks=0, computes=0)
        self._write(f"{time.time():.1f} {event} {record.step} {self.counts['tasks']} {self.counts['computes']}")

    def __enter__(self) -> "StepMarkers":
        self.callback.register()
        evaluate.STEP_LOGGER.addHandler(self)
        if not evaluate.STEP_LOGGER.isEnabledFor(logging.INFO):
            evaluate.STEP_LOGGER.setLevel(logging.INFO)
        return self

    def __exit__(self, *exception) -> None:
        evaluate.STEP_LOGGER.removeHandler(self)
        Callback.active.discard(self.callback._callback)
