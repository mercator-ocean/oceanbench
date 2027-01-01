# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Test only: the viewer data of an `update viewer data` run with one more model of an evaluation run.

Both runs used the observations of OceanBench 0.9.0. The errors of the new model are put in the order of the observations
of the present data, and all scores are compared with the scores files.
"""

import argparse
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

PROCESS_DIRECTORY = Path(__file__).resolve().parent
sys.path[:0] = [str(PROCESS_DIRECTORY), str(PROCESS_DIRECTORY.parents[1] / "website")]
from edito_job import download_shard, s3_client  # noqa: E402
from planning import BUCKET  # noqa: E402
from helpers.matchup_alignment import align_errors, use_averages  # noqa: E402

OBSERVATIONS = f"https://s3.waw3-1.cloudferro.com/{BUCKET}/public/observations2024-v5"
SCORES = "dev/benchmark/julien-test-y23-090/evaluation-reports-090/0.9.0"
MODEL = "glonet3"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="update_viewer_data")
    parser.add_argument("present", help="output prefix of the run with the present viewer data")
    parser.add_argument("run", help="output prefix of the evaluation run of the new model")
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    matchups = arguments.output_dir.resolve() / "matchups"
    download_shard(BUCKET, f"{arguments.present}/viewer-data/merged/viewer/matchups", matchups)
    with TemporaryDirectory(dir=arguments.output_dir.resolve().parent) as directory:
        source, scores = Path(directory) / "matchups", Path(directory) / "scores"
        merged = f"{arguments.run}/{MODEL}/merged"
        for folder in ("observations", f"errors/{MODEL}"):
            download_shard(BUCKET, f"{merged}/viewer/matchups/global/{folder}", source / folder)
        with ProcessPoolExecutor(2) as executor:
            changed = use_averages(source, matchups, OBSERVATIONS, executor)
            print(f"{changed} observations are now the average of several drifters, as in the scores.", flush=True)
            align_errors(source, MODEL, matchups, executor)
        download_shard(BUCKET, SCORES, scores)
        name = f"{MODEL}.global.scores.json"
        s3_client().download_file(BUCKET, f"{merged}/{name}", str(scores / name))
        subprocess.run(
            [
                sys.executable,
                "build_viewer_data.py",
                str(matchups),
                str(arguments.output_dir.resolve()),
                "--scores",
                str(scores),
            ],
            cwd=PROCESS_DIRECTORY.parents[1] / "website",
            check=True,
        )
