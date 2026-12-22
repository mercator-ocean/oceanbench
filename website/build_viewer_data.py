# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the yearly files of the ocean viewer from a folder of match-ups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from helpers.position_errors import build_position_errors
from helpers.yearly_errors import build_yearly_errors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matchups", help="folder with observations/ and errors/")
    parser.add_argument("output", type=Path, help="folder for the yearly files")
    parser.add_argument("--processes", type=int, default=4)
    arguments = parser.parse_args()
    with ProcessPoolExecutor(arguments.processes) as executor:
        build_yearly_errors(arguments.matchups, arguments.output, executor)
        build_position_errors(arguments.matchups, arguments.output / "positions", executor)
