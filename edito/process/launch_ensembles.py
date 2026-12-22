# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Launch the EDITO jobs that score ensembles, and say how they are doing. Service settings are never printed."""

import argparse
import json
import os
import re
import sys
import urllib.parse

import pandas
from edito_client import (
    JOB_CPU,
    JOB_MEMORY,
    Edito,
    delete_service,
    own_events,
    read_service_state,
    without_secrets,
)

_NAME = "julien-test-ensembles"
_SHOWN_LOG_LINES = 12
_WEDNESDAYS = pandas.date_range("2024-01-03", "2024-12-25", freq="7D").strftime("%Y-%m-%d").tolist()
PARTS = {
    "one-start": _WEDNESDAYS[:1],
    **{f"quarter-{quarter + 1}": _WEDNESDAYS[13 * quarter : 13 * (quarter + 1)] for quarter in range(4)},
}


def _launch_body(name: str, start_dates: list[str], output_prefix: str) -> dict:
    size = {"cpu": JOB_CPU, "memory": JOB_MEMORY}
    inputs = {"OUTPUT_PREFIX": output_prefix, "OCEANBENCH_START_DATES": ",".join(start_dates)}
    return {
        "catalogId": "core-processes",
        "packageName": "generic",
        "packageVersion": "1.4.2",
        "name": name,
        "friendlyName": name,
        "share": True,
        "options": {
            "catalogType": "Process",
            "configuration": {
                "source": "My code is based on a Python or Shell script",
                "script": {
                    "entrypointPath": "edito/process/run-ensembles.sh",
                    "environmentPath": "edito/process/environment.yaml",
                },
                "git": {"repository": os.environ["REPOSITORY"], "branch": os.environ["BRANCH"]},
            },
            "target": {
                "type": "My process should execute on EDITO Cloud",
                "edito": {"requests": size, "limits": size, "backoffLimit": 0},
            },
            "processInputs": [{"name": key, "value": value} for key, value in inputs.items()],
            "s3": {
                "enabled": True,
                "accessKeyId": os.environ["AWS_ACCESS_KEY_ID"],
                "secretAccessKey": os.environ["AWS_SECRET_ACCESS_KEY"],
                "sessionToken": "",
                "endpoint": os.environ["AWS_S3_ENDPOINT"],
                "defaultRegion": os.environ.get("AWS_DEFAULT_REGION", ""),
            },
            "copernicusMarine": {
                "enabled": True,
                "username": os.environ["COPERNICUSMARINE_SERVICE_USERNAME"],
                "password": os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"],
            },
        },
    }


def _show_room(edito: Edito) -> int:
    capacity, free, limit = edito.room()
    print(f"jobs that fit now: {free} of {capacity}. {limit}")
    return free


def _launch(edito: Edito, parts: list[str], run_number: str) -> None:
    if not set(parts) <= set(PARTS):
        sys.exit(f"The parts are {list(PARTS)}")
    if _show_room(edito) < len(parts):
        sys.exit("Not enough room, nothing was launched")
    for part in parts:
        name = f"{_NAME}-{part}-{run_number}"
        output_prefix = f"dev/benchmark/{_NAME}/{part}-{run_number}"
        status, payload = edito.call("PUT", "/my-lab/app", _launch_body(name, PARTS[part], output_prefix))
        print(f"{name}: HTTP {status}, {len(PARTS[part])} start dates, writes to {output_prefix}")
        if status != 200:
            detail = str(payload.get("detail") or payload.get("error") or "") if isinstance(payload, dict) else ""
            print("\n".join(without_secrets(detail.splitlines()))[:2000])
            sys.exit(f"{name} was not launched")


# The end of the log of a pod. EDITO lists no pods for a finished or running Job, their names are in its events.
def _show_log(edito: Edito, pod: str) -> None:
    service = pod.rsplit("-", 1)[0]
    query = urllib.parse.urlencode({"serviceId": service, "taskId": pod})
    status, log = edito.call("GET", f"/my-lab/app/logs?{query}")
    lines = log if isinstance(log, str) else json.dumps(log).replace("\\n", "\n")
    print(f"{pod}: log HTTP {status}")
    print("\n".join(f"  {line[:200]}" for line in without_secrets(lines.splitlines()[-_SHOWN_LOG_LINES:])))


def _delete(edito: Edito, services: list[str]) -> None:
    if not all(re.fullmatch(rf"{_NAME}-(one-start|quarter-[1-4])-\d+", name) for name in services):
        sys.exit("Only the test jobs of this branch can be deleted")
    for name in services:
        print(f"{name}: delete HTTP {delete_service(edito, name)}")


def _show_state(edito: Edito) -> None:
    _show_room(edito)
    names = sorted(
        str(service.get("id"))
        for service in edito.services()
        if str(service.get("id")).startswith((f"{_NAME}-one-start-", f"{_NAME}-quarter-"))
    )
    events = edito.events(seconds=20)
    for name in names:
        print(f"{name}: {read_service_state(edito, name)}")
        reasons = [f"{event.get('reason')}: {event.get('message')}" for event in own_events(events, name)]
        print("\n".join(f"  {line}" for line in without_secrets(reasons)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["state", "launch", "log", "delete"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--run-number", default="0")
    arguments = parser.parse_args()
    edito = Edito()
    if arguments.action == "launch":
        _launch(edito, arguments.names, arguments.run_number)
    elif arguments.action == "log":
        for pod in arguments.names:
            _show_log(edito, pod)
    elif arguments.action == "delete":
        _delete(edito, arguments.names)
    else:
        _show_state(edito)


if __name__ == "__main__":
    main()
