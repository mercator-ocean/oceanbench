# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Write poetry.lock as pip constraints, so `pip install -c constraints.txt .` installs exactly the locked versions.

Used by the CI workflows and the EDITO process job, which install with pip and not with poetry.
Usage: python3 helper_scripts/lock_constraints.py [poetry.lock] > constraints.txt
"""

import sys
import tomllib
from pathlib import Path


def constraints(lock_path: Path) -> list[str]:
    with open(lock_path, "rb") as lock_file:
        packages = tomllib.load(lock_file)["package"]
    lines = []
    for package in sorted(packages, key=lambda package: package["name"].lower()):
        line = f"{package['name']}=={package['version']}"
        markers = package.get("markers")
        if isinstance(markers, str) and markers:
            line += f" ; {markers}"
        lines.append(line)
    return lines


def main() -> None:
    lock_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).resolve().parent.parent / "poetry.lock"
    )
    print("\n".join(constraints(lock_path)))


if __name__ == "__main__":
    main()
