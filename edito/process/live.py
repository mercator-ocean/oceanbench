# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Keep the live scores up to date, once a day: build the observations that can still change, score the forecasts octo
keeps, then make the older ones again and score them on the final observations. A start without any score is made again
before its observations are final."""

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from itertools import islice, takewhile

from edito_client import JOB_PREFIX, Edito, delete_service, job_state, own_events, pass_events
from edito_job import DONE_MARKER, marker_message, s3_client
from live_job import FORECASTS_FILE, forecast_scores_key
from live_plan import (
    OCTO_BUCKET,
    OCTO_INPUTS_DAYS,
    STORE_URL,
    early_forecasts,
    exists,
    forecasts_to_make_again,
    live_forecast,
    models_without_scores,
    observation_days,
    predicted_days,
    read_json,
    scores_key,
)
from planning import BUCKET, dev_prefix, launch_body, service_name

SERVICE_PREFIX = f"{JOB_PREFIX}live-"
_SECONDS_BETWEEN_CHECKS = 60
_SECONDS_BEFORE_LOOKING = 120
# With the wait for a free GPU, which can be hours: a job that fails is seen at once
_FORECAST_MINUTES = 240
_SCORING_MINUTES = 240
_OBSERVATIONS_MINUTES = 120
# Normally 20 minutes: the other starts of the run wait for it, and it is tried again the next day
_EARLY_SCORING_MINUTES = 60
# The clone fails in the first minutes of a new node, and a new pod starts about every 15 seconds: 7 minutes in all
_JOB_RETRIES = 30
# EDITO itself sometimes refuses a launch (5xx) for some minutes
_LAUNCHES = 4
_MINUTES_BETWEEN_LAUNCHES = 5
# To read octo's bucket little by little
_MINUTES_BETWEEN_STARTS = 10
# octo makes its own forecasts from 08:30 to 10:00 UTC, and one start takes up to 75 minutes
_HOURS_WITHOUT_NEW_STARTS = range(7, 10)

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


def _body(edito: Edito, name: str, inputs: dict, arguments: argparse.Namespace) -> dict:
    body = launch_body(edito, name, inputs, arguments.repository, arguments.branch)
    options = {key: value for key, value in body["options"].items() if key != "copernicusMarine"}
    return {**body, "options": options}


def _start_command(model: str) -> str:
    # The code of the images reads the weights in a bucket that has moved: the name is corrected before the start.
    # The chart runs /code/<command>, absent from these images: the first word only absorbs that prefix.
    return (
        "none 2>/dev/null; cp -r /app /tmp/app && cd /tmp/app"
        f" && sed -i s/project-moiai-octo/{OCTO_BUCKET}/ *.py"
        f" && exec /usr/local/bin/_entrypoint.sh python run_{model}_inference.py # .sh"
    )


def _forecast_body(
    edito: Edito, name: str, model: str, forecast_date: str, output: str, arguments: argparse.Namespace
) -> dict:
    inputs = {
        "FORECAST_DATE": forecast_date,
        "S3_OUTPUT_FOLDER": output,
        "GLO12_BACKUP_URL": f"{OCTO_BUCKET}/public/data_backup/glo12",
        "IFS_BACKUP_URL": f"{OCTO_BUCKET}/public/data_backup/ifs",
    }
    body = _body(edito, name, inputs, arguments)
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


def _script_body(edito: Edito, name: str, output_prefix: str, inputs: dict, arguments: argparse.Namespace) -> dict:
    output = {"OUTPUT_BUCKET": BUCKET, "OUTPUT_PREFIX": output_prefix, "COMMIT": arguments.commit}
    body = _body(edito, name, {**inputs, **output}, arguments)
    target = body["options"]["target"]
    settings = {**target["edito"], "backoffLimit": _JOB_RETRIES}
    return {**body, "options": {**body["options"], "target": {**target, "edito": settings}}}


def _result_exists(url: str) -> bool:
    try:
        return exists(url)
    except OSError as error:
        print(f"{url} could not be read, it is read again later: {error}", flush=True)
        return False


def _ended_without_result(events: list[dict], name: str, result: str) -> bool:
    # A job that stops on an error can still complete for EDITO, without its result
    completed = any(event["reason"] == "Completed" for event in own_events(events, name))
    return job_state(events, name) == "failed" or (completed and not _result_exists(result))


def _wait_for_result(edito: Edito, name: str, result: str, deadline: float) -> bool:
    while not _result_exists(result):
        if _ended_without_result(pass_events(edito)() or [], name, result):
            print(f"{name} failed on EDITO", flush=True)
            return False
        if time.monotonic() > deadline:
            print(f"{name} did not finish in time", flush=True)
            return False
        time.sleep(_SECONDS_BETWEEN_CHECKS)
    return True


def _launch(edito: Edito, name: str, body: dict) -> int:
    try:
        return edito.call("PUT", "/my-lab/app", body)[0]
    except OSError as error:
        print(f"EDITO did not answer the launch: {error}", flush=True)
    # The service can exist all the same
    time.sleep(_SECONDS_BEFORE_LOOKING)
    return 200 if name in {service.get("id") for service in edito.services()} else 503


def _run_job(edito: Edito, name: str, body: dict, result: str, minutes: float) -> bool:
    """Run one job, delete it, and tell whether its result exists. What failed is tried again the next day."""
    for launch in range(_LAUNCHES):
        if launch:
            time.sleep(_MINUTES_BETWEEN_LAUNCHES * 60)
        try:
            status = _launch(edito, name, body)
            print(f"launched {name}: {status}", flush=True)
            if status < 500:
                return status == 200 and _wait_for_result(edito, name, result, time.monotonic() + minutes * 60)
        finally:
            print(f"deleted {name}: {delete_service(edito, name)}", flush=True)
    return False


def _run_script(edito: Edito, client, name: str, folder: str, inputs: dict, minutes: float, arguments) -> bool:
    """Run one script of this folder in a job, print what it says, and tell whether it went to its end."""
    marker = f"{folder}/{DONE_MARKER}"
    body = _script_body(edito, name, folder, inputs, arguments)
    if not _run_job(edito, name, body, f"{STORE_URL}/{BUCKET}/{marker}", minutes):
        return False
    print(marker_message(client.get_object(Bucket=BUCKET, Key=marker)["Body"].read()), flush=True)
    return True


def _build_observations(edito: Edito, client, days: list[date], prefix: str, arguments: argparse.Namespace) -> None:
    """Build these days in one job. A day that fails keeps its earlier file, and the scoring goes on."""
    inputs = {
        "JOB_SCRIPT": "live_observations_job.py",
        "OBSERVATION_DAYS": ",".join(map(str, days)),
        "OBSERVATIONS_TARGET": f"s3://{BUCKET}/{prefix}/observations",
    }
    name = service_name(SERVICE_PREFIX, "observations", arguments.run_id, f"{days[-1]:%m%d}")
    folder = f"{prefix}/runs/{arguments.run_id}/observations"
    _run_script(edito, client, name, folder, inputs, _OBSERVATIONS_MINUTES, arguments)


def _make_again(edito: Edito, start: date, model: str, run_folder: str, arguments: argparse.Namespace) -> dict | None:
    # The process reads its start date from the parent folder of the forecast
    output = f"{BUCKET}/{run_folder}/forecasts/{model}/{start}/{start}.zarr"
    name = service_name(SERVICE_PREFIX, model, arguments.run_id, f"{start:%m%d}")
    body = _forecast_body(edito, name, model, start.isoformat(), output, arguments)
    made = _run_job(edito, name, body, f"{STORE_URL}/{output}/_SUCCESS", _FORECAST_MINUTES)
    return live_forecast(start, model, output, predicted_days(start)[-1]) if made else None


def _score(
    edito: Edito,
    client,
    forecasts: list[dict],
    status: str,
    prefix: str,
    arguments: argparse.Namespace,
    minutes: float = _SCORING_MINUTES,
) -> None:
    """Score these forecasts in one job, then publish one file per start."""
    # The events of a job stay after it: each job of a run needs its own name
    label = f"{status}-{date.fromisoformat(forecasts[0]['forecast_date']):%m%d}"
    folder = f"{prefix}/runs/{arguments.run_id}/{label}"
    client.put_object(Bucket=BUCKET, Key=f"{folder}/{FORECASTS_FILE}", Body=json.dumps(forecasts).encode())
    name = service_name(SERVICE_PREFIX, "scores", arguments.run_id, label)
    inputs = {
        "JOB_SCRIPT": "live_job.py",
        "OCEANBENCH_OBSERVATIONS_STORE": f"{STORE_URL}/{BUCKET}/{prefix}/observations",
    }
    if not _run_script(edito, client, name, folder, inputs, minutes, arguments):
        return
    for start in sorted({forecast["forecast_date"] for forecast in forecasts}):
        of_start = [forecast for forecast in forecasts if forecast["forecast_date"] == start]
        results = {forecast["model"]: read_json(client, forecast_scores_key(folder, forecast)) for forecast in of_start}
        scored = {model: {"rows": scores["rows"]} for model, scores in results.items() if scores}
        if scored:
            _publish(client, prefix, start, status, scored)


def _publish(client, prefix: str, start: str, status: str, scored: dict) -> None:
    key = scores_key(prefix, date.fromisoformat(start))
    published = read_json(client, key)
    # Final observations never change, so final scores can be added later. Early ones are only compared within one run.
    kept = published["models"] if status == published.get("status") == "final" else {}
    scores = {"forecast_date": start, "status": status, "scored_on": f"{_today()}", "models": {**kept, **scored}}
    client.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(scores).encode(), ContentType="application/json")
    print(f"{status} scores of {', '.join(scored)} in s3://{BUCKET}/{key}", flush=True)


def _delete_folder(client, folder: str) -> None:
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{folder}/"):
        if keys := [{"Key": entry["Key"]} for entry in page.get("Contents", [])]:
            errors = client.delete_objects(Bucket=BUCKET, Delete={"Objects": keys, "Quiet": True}).get("Errors")
            if errors:
                sys.exit(f"{len(errors)} objects of {folder} could not be deleted")


def _score_again(
    edito: Edito, client, start: date, status: str, models: list[str], prefix: str, arguments: argparse.Namespace
) -> None:
    """Make the forecasts of one start again, score them and delete them. After an error nothing more is launched."""
    run_folder = f"{prefix}/runs/{arguments.run_id}"
    try:
        # One forecast at a time: the project shares a few GPUs
        attempts = (_make_again(edito, start, model, run_folder, arguments) for model in models)
        if made_again := list(takewhile(bool, attempts)):
            _score(edito, client, made_again, status, prefix, arguments)
    finally:
        _delete_folder(client, run_folder)
    if missing := set(models) & set(models_without_scores(client, prefix, start, status)):
        sys.exit(f"Stopped: no {status} scores of {', '.join(sorted(missing))} for {start}")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _today() -> date:
    return _now().date()


def score_live_forecasts(arguments: argparse.Namespace) -> None:
    # The run can go on after midnight: it keeps the day it started
    edito, client, prefix, today = Edito(), s3_client(), dev_prefix(arguments.output_prefix), _today()
    # After that day octo has no inputs to make a forecast again
    _delete_folder(client, f"{prefix}/observations/{today - timedelta(days=OCTO_INPUTS_DAYS + 1):%Y%m%d}.zarr")
    try:
        if days := observation_days(client, prefix, today):
            _build_observations(edito, client, days, prefix, arguments)
        if early := early_forecasts(client, prefix, today):
            _score(edito, client, early, "provisional", prefix, arguments, _EARLY_SCORING_MINUTES)
    finally:
        _delete_folder(client, f"{prefix}/runs/{arguments.run_id}")
    starts = islice(forecasts_to_make_again(client, prefix, today), arguments.maximum_final_starts)
    for position, (start, status, models) in enumerate(starts):
        if position:
            time.sleep(_MINUTES_BETWEEN_STARTS * 60)
        if _now().hour in _HOURS_WITHOUT_NEW_STARTS:
            print(f"{start} and the starts after it wait for the next run: octo starts soon", flush=True)
            return
        _score_again(edito, client, start, status, models, prefix, arguments)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-prefix", required=True, help="folder of scores and observations, under dev/")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--maximum-final-starts", type=int, default=2, help="starts to make again in one run")
    return parser.parse_args()


if __name__ == "__main__":
    score_live_forecasts(_arguments())
