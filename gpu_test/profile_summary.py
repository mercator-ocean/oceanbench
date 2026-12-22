# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python profile_summary.py FOLDED.txt: the functions that hold the Python lock most, alone and with what they call."""

import sys
from collections import Counter
from pathlib import Path

alone, with_calls = Counter(), Counter()
total = 0
for line in Path(sys.argv[1]).read_text().splitlines():
    stack, count = line.rsplit(" ", 1)
    frames = [frame.split("site-packages/")[-1] for frame in stack.split(";")]
    names = [frame.rsplit(":", 1)[0] for frame in frames]
    total += int(count)
    alone[frames[-1]] += int(count)
    for name in set(names):
        with_calls[name] += int(count)
print("samples with the lock", total)
for title, counter, length in (("alone", alone, 45), ("with calls", with_calls, 90)):
    print(f"-- {title}")
    for name, count in counter.most_common(length):
        print(f"{100 * count / total:6.1f} % {name[:150]}")
