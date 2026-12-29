# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import multiprocessing
import os
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import psutil

_CONTAINER_MEMORY_LIMIT = Path("/sys/fs/cgroup/memory.max")
_START_METHOD = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"


def _usable_memory() -> int:
    limit = _CONTAINER_MEMORY_LIMIT.read_text().strip() if _CONTAINER_MEMORY_LIMIT.exists() else "max"
    available = psutil.virtual_memory().available
    return available if limit == "max" else min(available, int(limit))


def number_of_processes(largest_number: int, process_memory: float) -> int:
    """As many processes as the memory of the computer or of the container allows."""
    return max(1, min(largest_number, int(_usable_memory() // process_memory)))


@contextmanager
def started_processes(count: int, module_name: str) -> Iterator[ProcessPoolExecutor]:
    """
    New processes run the main script again, which would start a second evaluation. An empty script takes its place.

    Each computes one task, so that nothing it keeps in memory adds up. Where the system allows it, it is a copy of a
    process that has imported the module, which starts in some hundredths of a second.
    """
    # Otherwise the C library of Linux keeps freed memory apart for each thread, up to 4 GB more in an evaluation.
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    context = multiprocessing.get_context(_START_METHOD)
    context.set_forkserver_preload([module_name])
    main_script = sys.modules["__main__"]
    sys.modules["__main__"] = ModuleType("__main__")
    try:
        with ProcessPoolExecutor(count, mp_context=context, max_tasks_per_child=1) as processes:
            yield processes
    except BrokenProcessPool:
        raise MemoryError("A process of the evaluation was stopped, most likely because memory was missing.") from None
    finally:
        sys.modules["__main__"] = main_script
