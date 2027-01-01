# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Launch the EDITO jobs that score the Njord members, and say how they are doing. Settings are never printed."""

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
from datetime import date, datetime, timedelta, timezone

from edito_client import JOB_CPU, JOB_MEMORY, Edito, delete_service, own_events, read_service_state, without_secrets
from planning import _current_package_version

_NAME = "julien-test-members"
_SHOWN_LOG_LINES = 25
_WATCHED_SECONDS = 360
# A node that was just added cannot clone for some minutes, and the wait between two attempts doubles each time.
_ATTEMPTS_AFTER_A_FAILURE = 6
_START_DATES = [(date(2024, 1, 3) + timedelta(weeks=week)).isoformat() for week in range(52)]
PARTS = {
    "trial": _START_DATES[:1],
    **{f"part-{part + 1}": _START_DATES[13 * part : 13 * (part + 1)] for part in range(4)},
}


def _launch_body(edito: Edito, name: str, start_dates: list[str], stop_at: str) -> dict:
    size = {"cpu": JOB_CPU, "memory": JOB_MEMORY}
    inputs = {"START_DATES": ",".join(start_dates), "STOP_AT": stop_at}
    return {
        "catalogId": "core-processes",
        "packageName": "generic",
        "packageVersion": _current_package_version(edito),
        "name": name,
        "friendlyName": name,
        "share": True,
        "options": {
            "catalogType": "Process",
            "configuration": {
                "source": "My code is based on a Python or Shell script",
                "script": {
                    "entrypointPath": "edito/process/run-members.sh",
                    "environmentPath": "edito/process/environment.yaml",
                },
                "git": {"repository": os.environ["REPOSITORY"], "branch": os.environ["BRANCH"]},
            },
            "target": {
                "type": "My process should execute on EDITO Cloud",
                "edito": {"requests": size, "limits": size, "backoffLimit": _ATTEMPTS_AFTER_A_FAILURE},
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
        },
    }


def _show_room(edito: Edito) -> int:
    capacity, free, limit, near_full = edito.room()
    print(f"jobs that fit now: {free} (at most {capacity} at once). {limit}. near the pod limit: {near_full}")
    return free


def _launch(edito: Edito, parts: list[str], run_number: str, stop_at: str) -> None:
    if not set(parts) <= set(PARTS):
        sys.exit(f"The parts are {list(PARTS)}")
    if datetime.fromisoformat(stop_at) < datetime.now(timezone.utc) + timedelta(minutes=30):
        sys.exit("The stop time is over or too near, nothing was launched")
    if _show_room(edito) < len(parts):
        sys.exit("Not enough room, nothing was launched")
    for part in parts:
        name = f"{_NAME}-{part}-{run_number}"
        status, payload = edito.call("PUT", "/my-lab/app", _launch_body(edito, name, PARTS[part], stop_at))
        print(f"{name}: HTTP {status}, {len(PARTS[part])} start dates")
        if status != 200:
            detail = str(payload.get("detail") or payload.get("error") or "") if isinstance(payload, dict) else ""
            print("\n".join(without_secrets(detail.splitlines()))[:2000])
            sys.exit(f"{name} was not launched")


def _show_log(edito: Edito, pod: str) -> None:
    query = urllib.parse.urlencode({"serviceId": pod.rsplit("-", 1)[0], "taskId": pod})
    status, log = edito.call("GET", f"/my-lab/app/logs?{query}")
    lines = log if isinstance(log, str) else json.dumps(log).replace("\\n", "\n")
    print(f"{pod}: log HTTP {status}")
    print("\n".join(f"  {line[:200]}" for line in without_secrets(lines.splitlines()[-_SHOWN_LOG_LINES:])))


def _watch_first_pods(edito: Edito, name: str) -> None:
    # The log of a pod is gone once the pod is dead, so the reason of a failed clone is only readable while it runs.
    deadline = time.monotonic() + _WATCHED_SECONDS
    shown = set()
    while time.monotonic() < deadline:
        pods = {(event.get("involvedObject") or {}).get("name", "") for event in own_events(edito.events(5), name)}
        for pod in sorted(pods - {name}):
            query = urllib.parse.urlencode({"serviceId": name, "taskId": pod})
            status, log = edito._call_once("GET", f"/my-lab/app/logs?{query}")
            text = log if isinstance(log, str) else json.dumps(log).replace("\\n", "\n")
            if (pod, status, text) not in shown and status != 500:
                shown.add((pod, status, text))
                print(f"{datetime.now(timezone.utc):%H:%M:%S} {pod}: log HTTP {status}")
                print("\n".join(f"  {line[:200]}" for line in without_secrets(text.splitlines()[-_SHOWN_LOG_LINES:])))
        time.sleep(1)


def _delete(edito: Edito, services: list[str]) -> None:
    if not all(re.fullmatch(rf"{_NAME}-(trial|part-[1-4])-\d+", name) for name in services):
        sys.exit("Only the test jobs of this branch can be deleted")
    for name in services:
        print(f"{name}: delete HTTP {delete_service(edito, name)}")


def _show_state(edito: Edito) -> None:
    _show_room(edito)
    names = sorted(
        str(service.get("id")) for service in edito.services() if str(service.get("id")).startswith(f"{_NAME}-")
    )
    print(f"{len(names)} jobs of this branch")
    events = edito.events(seconds=20) if names else []
    for name in names:
        print(f"{name}: {read_service_state(edito, name)}")
        reasons = [
            f"{(event.get('involvedObject') or {}).get('name')} {event.get('reason')}: {event.get('message')}"
            for event in own_events(events, name)
        ]
        print("\n".join(f"  {line[:250]}" for line in without_secrets(reasons)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["state", "launch", "watch", "log", "delete"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--run-number", default="0")
    parser.add_argument("--stop-at", default="")
    arguments = parser.parse_args()
    edito = Edito()
    if arguments.action == "launch":
        _launch(edito, arguments.names, arguments.run_number, arguments.stop_at)
    elif arguments.action == "watch":
        _launch(edito, arguments.names[:1], arguments.run_number, arguments.stop_at)
        _watch_first_pods(edito, f"{_NAME}-{arguments.names[0]}-{arguments.run_number}")
    elif arguments.action == "log":
        for pod in arguments.names:
            _show_log(edito, pod)
    elif arguments.action == "delete":
        _delete(edito, arguments.names)
    else:
        _show_state(edito)


if __name__ == "__main__":
    main()
