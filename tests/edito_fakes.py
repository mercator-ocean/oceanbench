# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Fakes and helpers shared by the tests of the EDITO launch modules."""

import argparse
import json
import sys
import time
from pathlib import Path

import botocore.exceptions

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_client  # noqa: E402
import planning  # noqa: E402
import publish  # noqa: E402
import run_state  # noqa: E402
import job_launch  # noqa: E402
import report  # noqa: E402
import watch  # noqa: E402
import launch  # noqa: E402

EDITO_MODULES = (edito_client, planning, run_state, job_launch, report, watch, launch)


# Patch ``name`` in every EDITO module that holds it, since the modules import each other's names.
def patch_edito(monkeypatch, name: str, value) -> None:
    holders = [module for module in EDITO_MODULES if hasattr(module, name)]
    assert holders, name
    for module in holders:
        monkeypatch.setattr(module, name, value)


# The arguments of an action other than launch, as the parser gives them, without the pause between waves.
def action_arguments(**arguments):
    defaults = {"output_prefix": "dev/benchmark/test", "wave_size": "10"}
    defaults.update(wave_pause_seconds="0", deadline_hours="", cancelled=False, run_id="")
    return argparse.Namespace(**{**defaults, **arguments})


def plan_of(**arguments):
    defaults = {"challengers": "glo12", "shards": "auto", "scope": "year", "output_prefix": "dev/benchmark/test"}
    defaults["max_runtime_hours"] = "12"
    return planning.plan(
        argparse.Namespace(
            **{**defaults, **arguments},
            run_id="7",
            job_prefix="ob-",
        )
    )


def event(name, reason, message="", kind="Pod"):
    return {"involvedObject": {"name": name, "kind": kind}, "reason": reason, "message": message}


# An in-memory bucket with the calls launch.py makes.
class StubS3:

    def __init__(self, objects=None, times=None):
        self.objects = dict(objects or {})
        self.times = dict(times or {})
        # The user metadata of each object, as S3 keeps it: replaced by every put.
        self.metadata = {}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, Delimiter=None):
        import datetime

        keys = sorted(key for key in self.objects if key.startswith(Prefix))
        stamp = lambda key: datetime.datetime.fromtimestamp(self.times.get(key, 0.0), datetime.timezone.utc)  # noqa
        if Delimiter:
            folders = sorted(
                {
                    Prefix + key[len(Prefix) :].split(Delimiter, 1)[0] + Delimiter
                    for key in keys
                    if Delimiter in key[len(Prefix) :]
                }
            )
            keys = [key for key in keys if Delimiter not in key[len(Prefix) :]]
            listing = {"CommonPrefixes": [{"Prefix": folder} for folder in folders]}
            return {**listing, "KeyCount": len(keys) + len(folders), "Contents": [{"Key": key} for key in keys]}
        keys = keys[:MaxKeys]
        return {"KeyCount": len(keys), "Contents": [{"Key": key, "LastModified": stamp(key)} for key in keys]}

    def get_paginator(self, _name):
        stub = self

        class _Paginator:
            def paginate(self, Bucket, Prefix, Delimiter=None):
                yield stub.list_objects_v2(Bucket, Prefix, Delimiter=Delimiter)

        return _Paginator()

    def get_object(self, Bucket, Key):
        import io

        if Key not in self.objects:
            raise StoreError("NoSuchKey")
        return {
            "Body": io.BytesIO(self.objects[Key]),
            "Metadata": dict(self.metadata.get(Key, {})),
            "ETag": etag(self.objects[Key]),
        }

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise StoreError("NoSuchKey")
        return {"Metadata": dict(self.metadata.get(Key, {}))}

    def delete_object(self, Bucket, Key, **_):
        self.objects.pop(Key, None)
        self.metadata.pop(Key, None)

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, IfMatch=None, Metadata=None, **_):
        if IfNoneMatch == "*" and Key in self.objects:
            raise StoreError("PreconditionFailed")
        if IfMatch is not None and Key not in self.objects:
            raise StoreError("NoSuchKey")
        if IfMatch is not None and etag(self.objects[Key]) != IfMatch:
            raise StoreError("PreconditionFailed")
        self.objects[Key] = Body
        self.metadata[Key] = dict(Metadata or {})


class StubEdito:
    def __init__(self, services=(), quota=(128.0, 512.0), states=None, room=(1000, 1000), room_limit=""):
        self.deleted, self.launched, self.quota_spec = [], [], quota
        self.retry_gets = True
        self._services = list(services)
        self.states = dict(states or {})
        self.free_room, self.room_limit = room, room_limit

    def room(self):
        return (*self.free_room, self.room_limit)

    def podless_minutes(self, name):
        return None

    def service_state(self, name):
        return self.states.get(name, "running" if name in self._services else "missing")

    def services(self):
        return [{"id": name} for name in self._services]

    def quota(self):
        return self.quota_spec

    def call(self, method, path, body=None):
        if method == "DELETE":
            self.deleted.append(path.rsplit("=", 1)[1])
        return 200, {}


def cleanup_bucket(*extra):
    entry = plan_of(challengers="glo12", shards="2", scope="quick")[0]
    s3 = StubS3()
    run_state.write_manifest(s3, entry)
    shard_1 = entry["jobs"][0]["inputs"]["OUTPUT_PREFIX"]
    s3.objects[f"{shard_1}/_SHARD_DONE"] = b"{}"
    for key in extra:
        s3.objects[f"{entry['prefix']}/{key}"] = b"{}"
    return entry, s3


def run_cleanup(monkeypatch, entry, s3, state="succeeded"):
    names = [job["name"] for job in entry["jobs"]]
    edito = StubEdito(services=names, states={name: state for name in names})
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: edito)
    launch.cleanup(action_arguments())
    return edito.deleted


def cancel(monkeypatch, s3, edito, run_id):
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: edito)
    command = ["cleanup", "--cancelled", "--output-prefix", "dev/benchmark/test"]
    launch.cleanup(launch._parser().parse_args([*command, "--run-id", run_id] if run_id else command))


# EDITO whose DELETE answers ``answer`` (a status and payload, or an exception) for the names in ``broken``.
class UninstallEdito(StubEdito):

    def __init__(self, broken, answer, **kwargs):
        super().__init__(**kwargs)
        self.broken, self.answer = broken, answer

    def call(self, method, path, body=None):
        if method == "DELETE" and path.rsplit("=", 1)[1] in self.broken:
            self.deleted.append(path.rsplit("=", 1)[1])
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer
        return super().call(method, path, body)


def launch_arguments(**arguments):
    defaults = {
        "challengers": "all",
        "shards": "auto",
        "scope": "year",
        "output_prefix": "dev/benchmark/test",
        "run_id": "7-1",
        "job_prefix": "ob-",
        "max_runtime_hours": "12",
        "repository": "x",
        "branch": "b",
        "wave_size": "10",
        "wave_pause_seconds": "0",
    }
    return argparse.Namespace(**{**defaults, **arguments})


def run_launch(monkeypatch, edito, s3, **arguments):
    launched = []
    patch_edito(monkeypatch, "Edito", lambda *_: edito)
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "put_job", lambda _edito, job: launched.append(job["name"]))
    patch_edito(monkeypatch, "write_launch_summary", lambda *_: None)
    launch.launch(launch_arguments(**arguments))
    return launched


# A glo12 quick test in 2 shards launched 4 h ago: shard 1 done, shard 2 killed without a marker.
def resume_bucket(now, scope="quick"):
    entry = plan_of(challengers="glo12", shards="2", scope=scope)[0]
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="feature")
    s3 = StubS3()
    entry["launched_at"] = now - 4 * 3600
    run_state.write_manifest(s3, entry)
    manifest_key = f"{entry['prefix']}/_services.json"
    shard_1, shard_2 = (job["inputs"]["OUTPUT_PREFIX"] for job in entry["jobs"])
    s3.objects.update({f"{shard_1}/_SHARD_DONE": b"{}", f"{shard_2}/_SHARD_HEARTBEAT": b"{}"})
    s3.times.update({manifest_key: now - 4 * 3600, f"{shard_2}/_SHARD_HEARTBEAT": now - 2 * 3600})
    return entry, s3, manifest_key


# A job log tail as the job runner uploads it: a traceback (``exception`` its last line), then its failure line.
def failed_log_tail(exception: str) -> bytes:
    return (
        "[12:17:43] Traceback (most recent call last):\n"
        '[12:17:43]   File "/opt/oceanbench/core/remote.py", line 12, in read\n'
        f"[12:17:43] {exception}\n"
        "[2026-12-07T12:17:44Z] failed: CalledProcessError: Command 'oceanbench' returned non-zero exit status 1.\n"
    ).encode()


# A glonet quick test (one evaluate job) whose attempt, launched 1 h ago, wrote the log tail ``log`` and, unless
# ``message`` is empty, its failed marker with that message, ``age`` seconds ago. Its job as the manifest holds it.
def failed_quick_test(
    now, log: bytes, message: str = "failed in stage oceanbench evaluate: CalledProcessError", age=60.0
):
    entry = plan_of(challengers="glonet", shards="1", scope="quick")[0]
    entry["launched_at"] = now - 4 * 3600
    s3 = StubS3()
    run_state.write_manifest(s3, entry)
    manifest_key = f"{entry['prefix']}/_services.json"
    manifest = run_state._read_manifest(s3, manifest_key)
    (job,) = manifest["jobs"]
    job["launched_at"] = now - 3600
    s3.objects[manifest_key] = json.dumps(manifest).encode()
    heartbeat = f"{job['inputs']['OUTPUT_PREFIX']}-heartbeat"
    folder = f"{heartbeat}/diagnostics/{job['name']}"
    beat = f"2026-12-07T12:17:44Z\t{job['name']}\toceanbench evaluate\tsea_surface_height\t9.10 GB\n"
    written = {
        f"{folder}/log-tail.txt": log,
        f"{folder}/heartbeat.txt": beat.encode(),
        f"{heartbeat}/_SHARD_HEARTBEAT": b"{}",
    }
    if message:
        written[f"{heartbeat}/_SHARD_FAILED"] = json.dumps({"message": message}).encode()
    s3.objects.update(written)
    s3.times.update({key: now - age for key in written})
    return job, s3


# Run as on GitHub Actions or not, whatever the environment of the tests (``on_github``). The prefix of the error lines
# that ``report.report_failures`` then prints.
def on_github_actions(monkeypatch, github: bool) -> str:
    if github:
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        return "::error::"
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return "error: "


def run_resume(monkeypatch, s3, services=(), states=None):
    put = []
    edito = StubEdito(services=services, states=states)
    patch_edito(monkeypatch, "Edito", lambda *_: edito)
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "put_job", lambda _e, job: put.append((dict(job), job["branch"])))
    watch.resume(action_arguments())
    return put


def merge_inputs_pass_the_job_runner(inputs):
    import job_runner

    environment = {**inputs, "AWS_S3_ENDPOINT": "s3.example.org", "AWS_ACCESS_KEY_ID": "key"}
    settings = job_runner._settings_from_environment(environment)
    job_runner._validate(settings, environment)
    return settings


def setup_marker(s3, prefix, message):
    s3.objects[f"{prefix}/_SHARD_FAILED"] = json.dumps({"message": f"setup: {message}"}).encode()


# EDITO answering each PUT with the next status of ``puts`` (200 by default), or raising it.
class PutEdito(StubEdito):

    def __init__(self, puts=(), **kwargs):
        super().__init__(**kwargs)
        self.puts, self.put_names = list(puts), []

    def call(self, method, path, body=None):
        if method != "PUT":
            return super().call(method, path, body)
        self.put_names.append(body["name"])
        answer = self.puts.pop(0) if self.puts else 200
        if isinstance(answer, Exception):
            raise answer
        return answer, ({"detail": "exceeded quota"} if answer == 403 else {})


def run_pass(monkeypatch, s3, edito, cap=run_state.MAX_RELAUNCHES):
    patch_edito(monkeypatch, "launch_body", lambda name, *_: {"name": name})
    arguments = action_arguments()
    return watch._resume_pass(arguments, s3, edito, "dev/benchmark/test", cap=cap)


def shard_2(s3, manifest_key):
    return run_state._read_manifest(s3, manifest_key)["jobs"][1]


# An EDITO whose app GET fails for every service, like the HTTP 500 of glo12 s1 on t10.
class UnreadEdito(PutEdito):

    def __init__(self, delete_status=200, **kw):
        super().__init__(**kw)
        self.deleted, self.delete_status = [], delete_status

    def service_state(self, name):
        raise RuntimeError("HTTP 500")

    def events(self, **_):
        return []

    def call(self, method, path, *args, **kw):
        if method == "DELETE":
            self.deleted.append(path)
            if isinstance(self.delete_status, Exception):
                raise self.delete_status
            return self.delete_status, b""
        return super().call(method, path, *args, **kw)


# The services a pass deleted, but shard 1: done long ago with no merge claim, its service is deleted too.
def shard_2_deletions(edito, entry) -> list[str]:
    return [deleted for deleted in edito.deleted if entry["jobs"][0]["name"] not in deleted]


def run_watch(monkeypatch, s3, tmp_path, passes, part="1", parts="1", edito=None, sites=None):
    sites = [] if sites is None else sites
    monkeypatch.setattr(publish, "_update_site", lambda branch, prefix: sites.append((branch, prefix)) or (True, "ok"))
    patch_edito(monkeypatch, "s3_client", lambda: s3)
    patch_edito(monkeypatch, "Edito", lambda *_: edito or StubEdito())
    patch_edito(monkeypatch, "_resume_pass", lambda *_a, **_k: next(passes)())
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    arguments = action_arguments(
        for_minutes="320",
        max_start_minutes="15",
        part=part,
        parts=parts,
    )
    error = None
    try:
        watch.watch(arguments)
    except SystemExit as exit_:
        error = exit_
    return error, (tmp_path / "summary").read_text(), clock[0]


# Onyxia listing shard 2 as deployed with no pod (``tasks`` empty) since ``minutes``. ``events`` None fails.
class PodlessEdito(PutEdito):

    def __init__(self, minutes, events=(), **kwargs):
        super().__init__(**kwargs)
        self.minutes, self._events = minutes, events

    def service_state(self, name):
        return "pending" if self.minutes is not None or name in self.states else super().service_state(name)

    def podless_minutes(self, name):
        return self.minutes

    def events(self, seconds):
        if self._events is None:
            raise RuntimeError("Reading the EDITO events failed with HTTP 503")
        return list(self._events)


def quota_event(name):
    return {
        "reason": "FailedCreate",
        "message": "pods is forbidden: exceeded quota",
        "involvedObject": {"kind": "Job", "name": name},
    }


def diagnostics_settings(tmp_path):
    import job_runner

    settings = job_runner._settings_from_environment(
        {
            "MODE": "shard",
            "CHALLENGER": "glo12",
            "OUTPUT_BUCKET": "bucket",
            "OUTPUT_PREFIX": "dev/t/glo12/shards/shard-1",
            "JOB_NAME": "ob-glo12-s1-r2",
            "WORK_DIR": str(tmp_path),
        }
    )
    return job_runner, settings, job_runner._JobPaths(tmp_path)


class StoreError(botocore.exceptions.ClientError):
    def __init__(self, code):
        super().__init__({"Error": {"Code": code}}, "S3")


def etag(body) -> str:
    import hashlib

    return f'"{hashlib.md5(body).hexdigest()}"'


# A store with no conditional delete. ``conditional_put`` False answers a conditional put with NotImplemented.
class LeaseS3:

    def __init__(self, lease, conditional_put=True):
        self.lease, self.conditional_put, self.deleted = lease, conditional_put, []

    def get_object(self, Bucket, Key):
        if self.lease is None:
            raise StoreError("NoSuchKey")
        return {"Body": Body(json.dumps(self.lease).encode()), "ETag": etag(json.dumps(self.lease).encode())}

    def delete_object(self, Bucket, Key, **conditions):
        if conditions:
            raise StoreError("NotImplemented")
        self.deleted.append(Key)
        self.lease = None

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, IfMatch=None):
        if (IfNoneMatch or IfMatch) and not self.conditional_put:
            raise StoreError("NotImplemented")
        if IfNoneMatch and self.lease is not None:
            raise StoreError("PreconditionFailed")
        if IfMatch and (self.lease is None or etag(json.dumps(self.lease).encode()) != IfMatch):
            raise StoreError("PreconditionFailed")
        self.lease = json.loads(Body)


class Body:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data


class CountingEdito:
    def __init__(self):
        self.calls, self.retry_gets = [], True

    def service_state(self, name):
        self.calls.append(name)
        raise RuntimeError("HTTP 500")


def paced_launch(monkeypatch, room, **arguments):
    s3 = StubS3()
    launched = run_launch(monkeypatch, StubEdito(room=room), s3, **arguments)
    manifest_key = next(key for key in s3.objects if key.endswith("_services.json"))
    return s3, launched, manifest_key


# Watch passes every 10 min of runs {name: (jobs, first pass)} with jobs of ``job_passes`` passes sharing
# ``capacity``: the pass each run ends at, and each run's live jobs at each pass.
def simulate(runs: dict[str, tuple[int, int]], capacity=17, job_passes=6, pass_limit=48 * 6):
    waiting = {name: jobs for name, (jobs, _) in runs.items()}
    live: dict[str, list[int]] = {name: [] for name in runs}
    ended, history = {}, {name: [] for name in runs}
    for step in range(pass_limit):
        for name in sorted(runs, key=lambda run: (step + list(runs).index(run)) % len(runs)):
            if step < runs[name][1] or name in ended:
                continue
            live[name] = [end for end in live[name] if end > step]
            others = sum(1 for other in runs if other != name and waiting[other] and step >= runs[other][1])
            free = capacity - sum(len(ends) for ends in live.values())
            count = job_launch.jobs_to_launch(capacity, free, waiting[name], len(live[name]), others)
            waiting[name] -= count
            live[name] += [step + job_passes] * count
            if not waiting[name] and not live[name]:
                ended[name] = step
        for name in runs:
            history[name].append(len(live[name]))
        if len(ended) == len(runs):
            break
    return ended, history


# EDITO with an event stream. Records the order of the events read and the DELETE calls.
class EventsEdito(PutEdito):

    def __init__(self, events=(), **kwargs):
        super().__init__(**kwargs)
        self._events, self.calls = list(events), []

    def events(self, seconds):
        self.calls.append("events")
        return list(self._events)

    def call(self, method, path, body=None):
        if method == "DELETE":
            self.calls.append("delete")
        return super().call(method, path, body)


def done_shard_1(s3, entry, minutes_ago, now):
    done = f"{entry['jobs'][0]['inputs']['OUTPUT_PREFIX']}/_SHARD_DONE"
    s3.times[done] = now - minutes_ago * 60
