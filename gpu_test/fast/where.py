# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Run evaluate.py and show which lines the threads spend their time on.

python fast/where.py ARGUMENTS_OF_EVALUATE
"""

import sys
import threading
import time
from collections import Counter

from fast import evaluate

STEP_SECONDS = 0.02
LINES_SHOWN = 14


def _place(frame) -> str:
    """The innermost line of our own code, and the function it waits for."""
    innermost = f"{frame.f_code.co_filename.rpartition('/')[2]}:{frame.f_code.co_name}"
    while frame is not None and "/fast/" not in frame.f_code.co_filename:
        frame = frame.f_back
    if frame is None:
        return f"outside, {innermost}"
    return f"{frame.f_code.co_filename.rpartition('/')[2]}:{frame.f_lineno} {frame.f_code.co_name}, in {innermost}"


def _look(counts: dict, over: threading.Event) -> None:
    own = threading.get_ident()
    last = time.perf_counter()
    while not over.wait(STEP_SECONDS):
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        now = time.perf_counter()
        for identity, frame in sys._current_frames().items():
            if identity != own:
                name = names.get(identity, "other").rpartition("_")[0] or names.get(identity, "other")
                counts.setdefault(name, Counter())[_place(frame)] += now - last
        last = now


def main() -> None:
    counts, over = {}, threading.Event()
    watcher = threading.Thread(target=_look, args=(counts, over), daemon=True)
    watcher.start()
    evaluate.main()
    over.set()
    watcher.join()
    for name, places in counts.items():
        print(f"-- {name}, {sum(places.values()):.1f} s")
        for place, seconds in places.most_common(LINES_SHOWN):
            print(f"{seconds:8.1f}  {place}")


if __name__ == "__main__":
    main()
