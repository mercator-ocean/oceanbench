# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Score the live forecasts of one date: read each forecast where octo keeps it, or make it again with octo's process,
score it on EDITO and keep only the scores."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

from edito_client import JOB_PREFIX, Edito, delete_service, job_state, own_events, pass_events
from edito_job import s3_client, scores_file_name
from planning import BUCKET, dev_prefix, launch_body, service_name

SERVICE_PREFIX = f"{JOB_PREFIX}live-"
_STORE_URL = "https://s3.waw3-1.cloudferro.com"
_OCTO_BUCKET = "moiai-octo-bucket"
_CHALLENGER = "edito/process/live_challenger.py"
_OBSERVATIONS_FINAL_AFTER = timedelta(days=42)
_SECONDS_BETWEEN_CHECKS = 60
# The clone fails in the first minutes of a new node, and a new pod starts about every 15 seconds: 7 minutes in all
_SCORING_RETRIES = 30

# The images are octo's processes: they start from the ocean and weather that octo saved that day, without any login
_FORECAST_IMAGES = {
    "glonet": "docker.io/llimercator/glonet-inference"
    "@sha256:ac44d01bde050c23e77b2b63f2798210916bf4a52b315cf8da6d43dfbb93f85c",
    "wenhai": "docker.io/llimercator/wenhai-inference"
    "@sha256:f5ee18db9c17f7f0cdfd7f080be3e8f17cfd435cd2ea701da29d835dad9e3cd0",
    "xihe": "docker.io/llimercator/xihe-inference"
    "@sha256:36737f80307733f6bb43dea37c40d02c46f1b1804b9ba127caf9eeb4a9b34c03",
    "langya": "docker.io/llimercator/langya-inference"
    "@sha256:c055cc888d423715ee2b24eae56fb5fdb43ae6139898087567e4dfb5e571c779",
}


def _exists(url: str) -> bool:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60):
            return True
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise


def _octo_forecast(model: str, forecast_date: str) -> str:
    return f"{_OCTO_BUCKET}/public/octo/v0/ai-gallery/octo-{model}-p1d/{forecast_date}/{forecast_date}.zarr"


def _body(name: str, inputs: dict, arguments: argparse.Namespace) -> dict:
    body = launch_body(name, inputs, arguments.repository, arguments.branch)
    options = {key: value for key, value in body["options"].items() if key != "copernicusMarine"}
    return {**body, "options": options}


def _start_command(model: str) -> str:
    # The code of the images reads the weights in a bucket that has moved: the name is corrected before the start.
    # The chart runs /code/<command>, absent from these images: the first word only absorbs that prefix.
    return (
        "none 2>/dev/null; cp -r /app /tmp/app && cd /tmp/app"
        f" && sed -i s/project-moiai-octo/{_OCTO_BUCKET}/ *.py"
        f" && exec /usr/local/bin/_entrypoint.sh python run_{model}_inference.py # .sh"
    )


def _forecast_body(name: str, model: str, forecast_date: str, output: str, arguments: argparse.Namespace) -> dict:
    inputs = {
        "FORECAST_DATE": forecast_date,
        "S3_OUTPUT_FOLDER": output,
        "GLO12_BACKUP_URL": f"{_OCTO_BUCKET}/public/data_backup/glo12",
        "IFS_BACKUP_URL": f"{_OCTO_BUCKET}/public/data_backup/ifs",
    }
    body = _body(name, inputs, arguments)
    options = {
        **body["options"],
        "configuration": {
            "source": "My code is based on Docker",
            # without a path the chart adds a second container, which fails and asks for a second GPU
            "containerImage": {"imageIsBuilt": True, "tag": _FORECAST_IMAGES[model], "path": "Dockerfile"},
            "script": {"entrypointPath": _start_command(model), "environmentPath": ""},
        },
        "target": {
            **body["options"]["target"],
            "gpu": {"enabled": True},
            "edito": {
                **body["options"]["target"]["edito"],
                "requests": {"cpu": "1000m", "memory": "4Gi"},
                "limits": {"cpu": "15200m", "memory": "107Gi"},
            },
        },
    }
    return {**body, "options": options}


def _scoring_body(name: str, forecast: str, output_prefix: str, arguments: argparse.Namespace) -> dict:
    inputs = {
        "CHALLENGER": _CHALLENGER,
        "FORECAST_URL": f"{_STORE_URL}/{forecast}",
        "OCEANBENCH_OBSERVATIONS_STORE": arguments.observations_store,
        "LAST_OBSERVED_DAY": arguments.last_observed_day,
        "OUTPUT_BUCKET": BUCKET,
        "OUTPUT_PREFIX": output_prefix,
        "COMMIT": arguments.commit,
        "OVERWRITE": "true",
    }
    body = _body(name, inputs, arguments)
    target = body["options"]["target"]
    edito = {**target["edito"], "backoffLimit": _SCORING_RETRIES}
    return {**body, "options": {**body["options"], "target": {**target, "edito": edito}}}


def _launch(edito: Edito, name: str, body: dict) -> None:
    status, _payload = edito.call("PUT", "/my-lab/app", body)
    if status != 200:
        sys.exit(f"Launching {name} failed with HTTP {status}")
    print(f"launched {name}", flush=True)


def _failed(events: list[dict], name: str, result: str) -> bool:
    # A scoring job that stops on an error still completes for EDITO, without its result
    completed = any(event["reason"] == "Completed" for event in own_events(events, name))
    return job_state(events, name) == "failed" or (completed and not _exists(result))


def _wait_for_results(edito: Edito, results: dict[str, str], deadline: float) -> None:
    waiting = list(results)
    while waiting := [name for name in waiting if not _exists(results[name])]:
        events = pass_events(edito)() or []
        failed = [name for name in waiting if _failed(events, name, results[name])]
        if failed:
            sys.exit(f"Failed on EDITO: {', '.join(failed)}")
        if time.monotonic() > deadline:
            sys.exit(f"Not finished in time: {', '.join(waiting)}")
        time.sleep(_SECONDS_BETWEEN_CHECKS)


def _run_jobs(edito: Edito, bodies: dict[str, dict], results: dict[str, str], deadline: float) -> None:
    try:
        for name, body in bodies.items():
            _launch(edito, name, body)
        _wait_for_results(edito, results, deadline)
    finally:
        for name in bodies:
            print(f"deleted {name}: {delete_service(edito, name)}", flush=True)


def live_status(forecast_date: str, lead_days: int, today: date) -> str:
    last_day = date.fromisoformat(forecast_date) + timedelta(days=lead_days)
    return "final" if today - last_day >= _OBSERVATIONS_FINAL_AFTER else "provisional"


def _with_status(scores: dict, forecast_date: str, today: date) -> dict:
    status = live_status(forecast_date, scores["lead_days_count"], today)
    return {**scores, "live": {"forecast_date": forecast_date, "status": status, "scored_on": today.isoformat()}}


def _publish_scores(client, source_key: str, key: str, forecast_date: str, today: date) -> None:
    scores = json.loads(client.get_object(Bucket=BUCKET, Key=source_key)["Body"].read())
    published = _with_status(scores, forecast_date, today)
    client.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(published).encode(), ContentType="application/json")
    print(f"{published['live']['status']} scores in s3://{BUCKET}/{key}", flush=True)


def _delete_folder(client, folder: str) -> None:
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{folder}/"):
        if keys := [{"Key": entry["Key"]} for entry in page.get("Contents", [])]:
            errors = client.delete_objects(Bucket=BUCKET, Delete={"Objects": keys, "Quiet": True}).get("Errors")
            if errors:
                sys.exit(f"{len(errors)} objects of {folder} could not be deleted")


def score_live_forecasts(arguments: argparse.Namespace) -> None:
    models, forecast_date = arguments.models.replace(" ", "").split(","), arguments.forecast_date
    prefix = dev_prefix(arguments.output_prefix)
    run_folder = f"{prefix}/runs/{arguments.run_id}"
    deadline = time.monotonic() + arguments.max_minutes * 60
    remade = [model for model in models if not _exists(f"{_STORE_URL}/{_octo_forecast(model, forecast_date)}/_SUCCESS")]
    if unknown := [model for model in remade if model not in _FORECAST_IMAGES]:
        sys.exit(f"octo no longer keeps the forecast of {', '.join(unknown)}, and it cannot be made again here yet")
    # The process reads its start date from the parent folder of the forecast
    remade_forecasts = {
        model: f"{BUCKET}/{run_folder}/forecasts/{model}/{forecast_date}/{forecast_date}.zarr" for model in remade
    }
    forecasts = {model: _octo_forecast(model, forecast_date) for model in models} | remade_forecasts
    forecast_names = {model: service_name(SERVICE_PREFIX, model, arguments.run_id, "forecast") for model in remade}
    scoring_names = {model: service_name(SERVICE_PREFIX, model, arguments.run_id, "scores") for model in models}
    scores_keys = {model: f"{run_folder}/scores/{model}/{scores_file_name(_CHALLENGER, '')}" for model in models}
    edito, client = Edito(), s3_client()
    # One forecast at a time: the project shares a few GPUs
    for model, name in forecast_names.items():
        body = _forecast_body(name, model, forecast_date, forecasts[model], arguments)
        _run_jobs(edito, {name: body}, {name: f"{_STORE_URL}/{forecasts[model]}/_SUCCESS"}, deadline)
    _run_jobs(
        edito,
        {
            name: _scoring_body(name, forecasts[model], f"{run_folder}/scores/{model}", arguments)
            for model, name in scoring_names.items()
        },
        {name: f"{_STORE_URL}/{BUCKET}/{scores_keys[model]}" for model, name in scoring_names.items()},
        deadline,
    )
    today = datetime.now(timezone.utc).date()
    for model in models:
        _publish_scores(
            client, scores_keys[model], f"{prefix}/scores/{forecast_date}/{model}.json", forecast_date, today
        )
    _delete_folder(client, run_folder)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-date", required=True, help="date octo ran, the day before the first predicted day")
    parser.add_argument("--models", required=True, help="models separated by commas, scored on the same observations")
    parser.add_argument("--observations-store", required=True, help="folder of the daily observation stores")
    parser.add_argument("--last-observed-day", required=True, help="later predicted days are not scored")
    parser.add_argument("--output-prefix", required=True, help="folder of the scores, under dev/")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--max-minutes", type=float, default=300)
    return parser.parse_args()


if __name__ == "__main__":
    score_live_forecasts(_arguments())
