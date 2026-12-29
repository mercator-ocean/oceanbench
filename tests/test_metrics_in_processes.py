# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import multiprocessing
import os
import subprocess
import sys

import numpy
import pytest
import xarray

from oceanbench import cli
from oceanbench.core import evaluate, processes
from oceanbench.core.runtime_configuration import RuntimeConfiguration
from oceanbench.core.scores import METRIC_FUNCTION_NAMES

QUARTER_DEGREE = xarray.Dataset(coords={"latitude": numpy.zeros(672), "longitude": numpy.zeros(1440)})
TWELFTH_DEGREE = xarray.Dataset(coords={"latitude": numpy.zeros(2041), "longitude": numpy.zeros(4320)})


def test_every_metric_is_computed_once() -> None:
    names = [name for group in evaluate._METRICS_COMPUTED_TOGETHER for name in group]

    assert sorted(names) == sorted(METRIC_FUNCTION_NAMES)


@pytest.mark.parametrize(
    ("dataset", "gigabytes", "expected"),
    [(QUARTER_DEGREE, 2, 1), (QUARTER_DEGREE, 15, 3), (QUARTER_DEGREE, 500, 7), (TWELFTH_DEGREE, 30, 3)],
)
def test_number_of_processes_follows_the_memory(monkeypatch, dataset, gigabytes, expected) -> None:
    monkeypatch.setattr(evaluate, "CPU_COUNT", 64)
    monkeypatch.setattr(processes, "_usable_memory", lambda: gigabytes * 10**9)

    assert evaluate._number_of_processes(dataset, RuntimeConfiguration()) == expected


def test_a_worker_of_several_evaluations_starts_no_process(monkeypatch) -> None:
    monkeypatch.setattr(evaluate.multiprocessing, "parent_process", lambda: object())

    assert evaluate._number_of_processes(QUARTER_DEGREE, RuntimeConfiguration()) == 1


def test_the_command_evaluates_one_challenger_outside_a_worker(monkeypatch) -> None:
    parents = []
    monkeypatch.setattr(evaluate, "evaluate_challenger", lambda **_: parents.append(multiprocessing.parent_process()))

    cli._evaluate_all(["challenger.py"], None, None, 1, RuntimeConfiguration(), None)

    assert parents == [None]


def test_a_process_does_not_run_the_main_script_again(tmp_path) -> None:
    script = tmp_path / "script.py"
    script.write_text(
        "from oceanbench.core.processes import started_processes\n"
        "print('evaluation')\n"
        "with started_processes(2, 'oceanbench.core.evaluate') as processes:\n"
        "    print(*processes.map(abs, [-1, -2]))\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)

    assert result.stdout.split() == ["evaluation", "1", "2"]


def test_a_stopped_process_says_that_memory_was_missing() -> None:
    with pytest.raises(MemoryError, match="memory was missing"):
        with processes.started_processes(1, "oceanbench.core.evaluate") as started:
            started.submit(os._exit, 1).result()


def test_the_memory_of_the_container_is_the_limit(monkeypatch, tmp_path) -> None:
    limit = tmp_path / "memory.max"
    limit.write_text("4000000\n")
    monkeypatch.setattr(processes, "_CONTAINER_MEMORY_LIMIT", limit)

    assert processes.number_of_processes(largest_number=8, process_memory=10**6) == 4
    assert processes.number_of_processes(largest_number=8, process_memory=10**9) == 1
