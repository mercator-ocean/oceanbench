# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the yearly files of the ocean viewer from a folder of match-ups."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from helpers.matchup_update import update_matchups
from helpers.position_errors import build_position_errors
from helpers.score_check import compared_scores, is_equal, with_published_errors
from helpers.yearly_errors import build_yearly_errors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matchups", help="folder with observations/ and errors/")
    parser.add_argument("output", type=Path, help="folder for the yearly files")
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--observations", help="address of the daily stores of another version of the observations")
    parser.add_argument("--scores", type=Path, help="folder of scores files to check the yearly files with")
    arguments = parser.parse_args()
    matchups = str(arguments.output / "matchups") if arguments.observations else arguments.matchups
    with ProcessPoolExecutor(arguments.processes) as executor:
        if arguments.observations:
            update_matchups(arguments.matchups, Path(matchups), arguments.observations, executor)
        build_yearly_errors(matchups, arguments.output, executor)
        build_position_errors(matchups, arguments.output / "positions", executor)
    if arguments.scores:
        catalog_file = arguments.output / "catalog.json"
        catalog = json.loads(catalog_file.read_text())
        scores = compared_scores(catalog, arguments.scores)
        catalog_file.write_text(json.dumps(with_published_errors(catalog, scores), separators=(",", ":")) + "\n")
        different = [score for score in scores if not is_equal(score)]
        print(*different, sep="\n")
        print(f"{len(scores) - len(different)} of {len(scores)} scores are equal to the scores files.")
        sys.exit(1 if different or not scores else 0)
