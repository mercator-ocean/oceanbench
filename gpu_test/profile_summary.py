# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python profile_summary.py FOLDED.txt: where the threads are when they run, alone and with what they call."""

import re
import sys
from collections import Counter
from pathlib import Path

groups, alone, with_calls = Counter(), Counter(), Counter()
total = 0
for line in Path(sys.argv[1]).read_text().splitlines():
    stack, count = line.rsplit(" ", 1)
    frames = [frame.split("site-packages/")[-1] for frame in stack.split(";")]
    names = [frame.rsplit(":", 1)[0] for frame in frames if not frame.startswith(("process ", "thread "))]
    group = next((frame for frame in frames if frame.startswith("thread ")), "all")
    total += int(count)
    groups[re.sub(r"\(0x\w+\)|\d+", "", group)] += int(count)
    alone[" < ".join(reversed(names[-2:]))] += int(count)
    for name in set(names):
        with_calls[name] += int(count)
print("samples", total)
for title, counter, length in (("threads", groups, 12), ("alone", alone, 50), ("with calls", with_calls, 90)):
    print(f"-- {title}")
    for name, count in counter.most_common(length):
        print(f"{100 * count / total:6.1f} % {name[:170]}")
