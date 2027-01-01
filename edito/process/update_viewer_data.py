# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Test only: the viewer data of a run again, with the observations and the scores of OceanBench 0.9.0."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROCESS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(PROCESS_DIRECTORY))
from edito_job import download_shard  # noqa: E402
from planning import BUCKET  # noqa: E402

OBSERVATIONS = f"https://s3.waw3-1.cloudferro.com/{BUCKET}/public/observations2024-v5"
SCORES = "dev/benchmark/julien-test-next-site/evaluation-reports-090/0.9.0"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="update_viewer_data")
    parser.add_argument("run", help="output prefix of the run with the present viewer data")
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    with TemporaryDirectory(dir=arguments.output_dir.parent) as directory:
        matchups, scores = Path(directory) / "matchups", Path(directory) / "scores"
        download_shard(BUCKET, f"{arguments.run}/viewer-data/merged/viewer/matchups", matchups)
        download_shard(BUCKET, SCORES, scores)
        command = ["build_viewer_data.py", str(matchups), str(arguments.output_dir.resolve())]
        subprocess.run(
            [sys.executable, *command, "--observations", OBSERVATIONS, "--scores", str(scores)],
            cwd=PROCESS_DIRECTORY.parents[1] / "website",
            check=True,
        )
