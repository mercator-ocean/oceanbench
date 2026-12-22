# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""python fast/compare.py EXPECTED.json FOUND.json: the largest gap of each score and of its missing fraction.

Both may be links."""

import json
import sys
from urllib.request import urlopen

KEYS = ("metric", "reference", "variable", "depth", "lead_day")


def rows_of(path: str) -> dict:
    with urlopen(path) if path.startswith("https://") else open(path) as file:
        return {tuple(row.get(key) for key in KEYS): row for row in json.load(file)["rows"]}


def main() -> None:
    expected, found = rows_of(sys.argv[1]), rows_of(sys.argv[2])
    print(
        f"{len(expected)} scores expected, {len(found)} found, {len(expected.keys() ^ found.keys())} only on one side"
    )
    groups = {}
    for key in expected.keys() & found.keys():
        for name, value in expected[key].items():
            if name in KEYS or not isinstance(value, (int, float)):
                if value != found[key].get(name):
                    print("DIFFERENT", key, name, value, found[key].get(name))
                continue
            gap = abs(found[key][name] - value)
            relative = gap / abs(value) if value else gap
            group = groups.setdefault((key[0], key[1] or "", key[2], name), [0.0, 0.0, 0])
            group[0], group[1], group[2] = max(group[0], gap), max(group[1], relative), group[2] + 1
    for (metric, reference, variable, name), (gap, relative, count) in sorted(groups.items()):
        print(f"{metric:28.28} {reference:18.18} {variable:38.38} {name:16} {count:4} {gap:9.1e} {relative:9.1e}")


if __name__ == "__main__":
    main()
