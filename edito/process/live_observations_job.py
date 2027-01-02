# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the observations of some days from the current Copernicus files, in one EDITO job."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

from edito_job import DONE_MARKER, put_marker
from memory_monitor import MemoryMonitor, alert_bytes, kernel_peak_bytes, summary_line

_BUILDER = Path(__file__).resolve().parents[2] / "helper_scripts" / "observations2024_v2" / "build_observations.py"
_OPTIONS = (
    "--workers 2 --overwrite --obs-basis-version 2026-v4.0.0 --near-real-time-sla"
    " --allow-missing-in-situ --allow-missing-sla"
).split()


def _python_with_s3fs(folder: Path) -> str:
    # s3fs asks for an older botocore than the one of OceanBench: it is installed apart
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(folder)], check=True)
    python = str(folder / "bin" / "python")
    subprocess.run([python, "-m", "pip", "install", "--no-cache-dir", "s3fs==2025.2.0"], check=True)
    return python


def main() -> None:
    folder = Path(mkdtemp())
    python = _python_with_s3fs(folder / "environment")
    days, target = os.environ["OBSERVATION_DAYS"].split(","), os.environ["OBSERVATIONS_TARGET"]
    with MemoryMonitor(folder / "memory.csv", print, alert_bytes(0)) as monitor:
        build = subprocess.run([python, str(_BUILDER), "--dates", *days, "--target", target, *_OPTIONS])
    print(summary_line(monitor.job_peak(), kernel_peak_bytes()), flush=True)
    result = "some days could not be built, see the log" if build.returncode else f"built {' '.join(days)}"
    put_marker(os.environ["OUTPUT_BUCKET"], os.environ["OUTPUT_PREFIX"], DONE_MARKER, f"observations: {result}")


if __name__ == "__main__":
    main()
