# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Score a list of live forecasts one after the other, in one EDITO job. One that fails does not stop the others."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from edito_job import DONE_MARKER, put_marker, s3_client, scores_file_name

FORECASTS_FILE = "forecasts.json"
_CHALLENGER = Path(__file__).resolve().parent / "live_challenger.py"


def forecast_scores_key(prefix: str, forecast: dict) -> str:
    return f"{prefix}/{forecast['forecast_date']}/{forecast['model']}.json"


def _score(client, bucket: str, prefix: str, forecast: dict) -> str:
    """Upload the scores of one forecast and return an empty text, or return what went wrong."""
    folder = mkdtemp()
    environment = {
        **os.environ,
        "FORECAST_URL": forecast["url"],
        "LAST_OBSERVED_DAY": forecast["last_observed_day"],
    }
    command = ["oceanbench", "evaluate", str(_CHALLENGER), "--max-workers", "1"]
    evaluation = subprocess.run(
        command, cwd=folder, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    print(evaluation.stdout, flush=True)
    if evaluation.returncode:
        last_line = (evaluation.stdout.strip().splitlines() or ["no output"])[-1]
        return f"{forecast['model']} {forecast['forecast_date']}: {last_line}"
    scores_file = Path(folder) / scores_file_name(str(_CHALLENGER), "")
    client.upload_file(str(scores_file), bucket, forecast_scores_key(prefix, forecast))
    return ""


def main() -> None:
    client, bucket, prefix = s3_client(), os.environ["OUTPUT_BUCKET"], os.environ["OUTPUT_PREFIX"]
    forecasts = json.loads(client.get_object(Bucket=bucket, Key=f"{prefix}/{FORECASTS_FILE}")["Body"].read())
    failures = [failure for forecast in forecasts if (failure := _score(client, bucket, prefix, forecast))]
    put_marker(bucket, prefix, DONE_MARKER, "; ".join(failures))


if __name__ == "__main__":
    main()
