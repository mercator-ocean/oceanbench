# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import contextlib
import io
import json
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from oceanbench.core.runtime_configuration import parse_boolean, parse_integer

PROCESS_DIRECTORY = Path(__file__).resolve().parents[1] / "edito" / "process"
sys.path.insert(0, str(PROCESS_DIRECTORY))

import edito_job  # noqa: E402
import job_runner  # noqa: E402
import memory_monitor  # noqa: E402
from edito_fakes import StubS3  # noqa: E402

S3_ENVIRONMENT = {"AWS_S3_ENDPOINT": "s3.example.org", "AWS_ACCESS_KEY_ID": "key"}


@pytest.mark.parametrize(
    "text, expected", [("TRUE", True), (" yes ", True), ("On", True), ("0", False), ("off", False)]
)
def test_booleans_are_case_insensitive(text, expected):
    assert parse_boolean("NAME", text, not expected) is expected


@pytest.mark.parametrize("text, default", [(None, True), ("", False), ("  ", True)])
def test_blank_booleans_take_the_default(text, default):
    assert parse_boolean("NAME", text, default) is default


def test_integers_are_validated():
    assert parse_integer("NAME", " 3 ", 1) == 3
    assert parse_integer("NAME", "", 7) == 7
    with pytest.raises(ValueError):
        parse_integer("NAME", "three", 1)
    with pytest.raises(ValueError):
        parse_integer("NAME", "0", 1, minimum=1)


def _settings(**environment):
    return job_runner._settings_from_environment({"CHALLENGER": "glonet", **environment})


def test_settings_defaults_match_the_job_form():
    settings = _settings()
    assert (settings.mode, settings.overwrite) == ("evaluate", False)
    assert settings.work_directory == Path("/tmp/oceanbench-job")


def test_upload_false_ignores_the_bucket():
    settings = _settings(OUTPUT_BUCKET="bucket", UPLOAD="False")
    assert settings.output_bucket == "" and settings.ignored_output_bucket == "bucket"


def test_shard_prefixes_are_trimmed():
    assert _settings(SHARD_PREFIXES=" a , ,b ").shard_prefixes == ("a", "b")


def test_garbage_booleans_are_refused():
    with pytest.raises(ValueError, match="OVERWRITE must be one of"):
        _settings(OVERWRITE="sure")


@pytest.mark.parametrize(
    "environment, message",
    [
        ({"CHALLENGER": ""}, "CHALLENGER is not set"),
        ({"START_DATES": "2024-01-03", "START_COUNT": "2"}, "not both"),
        ({"MODE": "other"}, "MODE is one of"),
        ({"MODE": "shard", "LAST_START_DATE": "x"}, "LAGRANGIAN_SEEDING_START_DATE"),
        ({"MODE": "merge", "SHARD_PREFIXES": "a"}, "needs the upload"),
        ({"MODE": "merge"}, "needs SHARD_PREFIXES"),
        ({"OUTPUT_BUCKET": "bucket"}, "OUTPUT_PREFIX is not set"),
        ({"VIEWER": "all"}, "VIEWER is all with MODE=shard"),
        ({"VIEWER": "data"}, "VIEWER_RUNS goes with VIEWER=data"),
    ],
)
def test_inconsistent_inputs_are_refused(environment, message):
    with pytest.raises(job_runner.JobInputError, match=message):
        job_runner._validate(_settings(**environment), S3_ENVIRONMENT)


def test_a_bucket_without_s3_variables_is_refused():
    settings = _settings(OUTPUT_BUCKET="bucket", OUTPUT_PREFIX="dev/run")
    job_runner._validate(settings, S3_ENVIRONMENT)
    with pytest.raises(job_runner.JobInputError, match="S3 variables"):
        job_runner._validate(settings, {})


PATHS = job_runner._JobPaths(Path("/work"))
CHALLENGER_FILE = Path("/work/challenger/glonet.py")


def _command(**environment):
    return job_runner._main_command(_settings(**environment), PATHS, CHALLENGER_FILE, [Path("/s/1"), Path("/s/2")])


def test_evaluate_dispatch():
    assert _command(REGION="arctic")[:5] == ["oceanbench", "evaluate", str(CHALLENGER_FILE), "--max-workers", "1"]
    assert _command(REGION="arctic")[5:] == ["--region", "arctic"]


@pytest.mark.parametrize(
    "mode, subcommand",
    [("shard", "evaluate-shard"), ("merge", "merge")],
)
def test_shard_modes_dispatch_to_the_shards_helper(mode, subcommand):
    command = _command(MODE=mode, LAGRANGIAN_SEEDING_START_DATE="a", LAST_START_DATE="b")
    assert command[1:4] == [str(job_runner._SHARDS_HELPER), subcommand, str(CHALLENGER_FILE)]
    assert ("/s/1" in command) == mode.endswith("merge")
    assert "--step-markers" in command if mode == "shard" else "--step-markers" not in command


def test_the_viewer_files_of_the_shards_are_written_merged_and_uploaded():
    shard = {"LAGRANGIAN_SEEDING_START_DATE": "a", "LAST_START_DATE": "b"}
    bucket = {"OUTPUT_BUCKET": "bucket", "OUTPUT_PREFIX": "dev/run"}
    for mode in ("shard", "merge"):
        assert "--viewer" in _command(MODE=mode, VIEWER="all", **shard)
        assert "--viewer" not in _command(MODE=mode, **shard)
        assert job_runner._upload_sources(_settings(MODE=mode, VIEWER="all", **bucket), PATHS)[-1] == PATHS.viewer


def test_a_job_without_scores_uploads_the_viewer_files_and_marks_its_end(monkeypatch):
    markers = []
    monkeypatch.setattr(job_runner.edito_job, "put_marker", lambda *arguments: markers.append(arguments))
    settings = _settings(OUTPUT_BUCKET="bucket", OUTPUT_PREFIX="dev/run/merged", VIEWER="maps", COMMIT="abc")
    job_runner._mark_shard(settings, job_runner.edito_job.DONE_MARKER, settings.commit)
    assert _command(VIEWER="maps")[2:] == ["maps", str(CHALLENGER_FILE), "--output-dir", str(PATHS.run)]
    assert job_runner._upload_sources(settings, PATHS) == [PATHS.viewer]
    assert markers == [("bucket", "dev/run/merged", "_SHARD_DONE", "abc")]
    inputs = {"CHALLENGER": "glonet", "VIEWER": "maps"}
    assert job_runner.edito_job.merged_result_key("dev/run", inputs) == "dev/run/merged/_SHARD_DONE"


def test_viewer_runs_start_the_update_of_the_viewer_data():
    command = _command(CHALLENGER="viewer-data", VIEWER="data", VIEWER_RUNS="dev/a/1-1,dev/a/2-1")
    helper = str(job_runner._VIEWER_DATA_HELPER)
    assert command[1:] == [helper, "dev/a/1-1", "dev/a/2-1", "--output-dir", str(PATHS.viewer)]


def test_the_challenger_and_region_name_the_scores_file():
    assert job_runner.scores_file_name(_settings(CHALLENGER="https://x/y/model.py", REGION="arctic")) == (
        "model.arctic.scores.json"
    )
    assert job_runner.scores_file_name(_settings()) == "glonet.global.scores.json"


def test_upload_sources_per_mode():
    bucket = {"OUTPUT_BUCKET": "bucket", "OUTPUT_PREFIX": "dev/run"}
    assert job_runner._upload_sources(_settings(), PATHS) == []
    shard = job_runner._upload_sources(_settings(**bucket, MODE="shard"), PATHS)
    assert shard[1:] == [PATHS.merge_inputs, PATHS.memory_csv, PATHS.step_markers]


def test_child_environment_drops_the_output_variables():
    child = job_runner._child_environment({"OCEANBENCH_OUTPUT_BUCKET": "b", "KEEP": "1"}, _settings(START_COUNT="3"))
    assert "OCEANBENCH_OUTPUT_BUCKET" not in child and child["KEEP"] == "1"
    assert (child["OCEANBENCH_START_COUNT"], child["OCEANBENCH_START_DATES"]) == ("3", "")


def test_run_with_timestamps_keeps_a_last_line_without_newline(capsys, tmp_path):
    job_runner._run_with_timestamps(["printf", "first\\nlast"], tmp_path, {"PATH": "/usr/bin:/bin"})
    assert [line.split("] ", 1)[1] for line in capsys.readouterr().out.splitlines()] == ["first", "last"]


def test_run_with_timestamps_raises_on_failure(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        job_runner._run_with_timestamps(["false"], tmp_path, {"PATH": "/usr/bin:/bin"})


@pytest.mark.skipif(
    not (job_runner.REPOSITORY_DIRECTORY / ".git").exists(), reason="needs a git checkout of the repository"
)
def test_repository_commit_reads_a_worktree():
    commit = job_runner._repository_commit()
    assert commit != "unknown" and len(commit) == 40
    assert job_runner._repository_commit(Path("/")) == "unknown"


def test_memory_sample_reads_cgroup_v2_files(tmp_path):
    (tmp_path / "memory.current").write_text("300\n")
    (tmp_path / "memory.stat").write_text("anon 200\nfile 100\n")
    (tmp_path / "memory.events").write_text("low 0\nhigh 1\nmax 2\noom 3\noom_kill 4\n")
    (tmp_path / "memory.peak").write_text("400\n")
    sample = memory_monitor.read_sample(tmp_path)
    assert (sample.usage_bytes, sample.anonymous_bytes, sample.events) == (300, 200, (1, 2, 3, 4))
    assert memory_monitor.kernel_peak_bytes(tmp_path) == 400


def test_memory_sample_reads_cgroup_v1_files(tmp_path):
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "memory.usage_in_bytes").write_text("30")
    (tmp_path / "memory" / "memory.stat").write_text("rss 10\ntotal_rss 20\n")
    sample = memory_monitor.read_sample(tmp_path)
    assert (sample.usage_bytes, sample.anonymous_bytes, sample.events) == (30, 20, (-1, -1, -1, -1))
    assert memory_monitor.kernel_peak_bytes(tmp_path) is None


def _fake_reads(values):
    samples = iter(
        memory_monitor._MemorySample(index, usage, anonymous, (0, 0, 0, 0))
        for index, (usage, anonymous) in enumerate(values)
    )
    return lambda: next(samples)


def test_memory_monitor_keeps_stage_and_job_peaks(tmp_path):
    lines = []
    monitor = memory_monitor.MemoryMonitor(
        tmp_path / "memory.csv",
        lines.append,
        alert_bytes=50,
        read=_fake_reads([(10, 5), (90, 60), (20, 8)]),
    )
    (tmp_path / "memory.csv").write_text(memory_monitor._CSV_HEADER)
    monitor.sample()
    monitor.sample()
    monitor.start_stage()
    monitor.sample()
    assert monitor.stage_peak() == memory_monitor.MemoryPeak(20, 8)
    assert monitor.job_peak() == memory_monitor.MemoryPeak(90, 60)
    assert len((tmp_path / "memory.csv").read_text().splitlines()) == 4
    assert sum("[memory high]" in line for line in lines) == 1
    assert sum(line.startswith("[memory]") for line in lines) == 1


def test_memory_monitor_thread_stops_and_never_prints_the_csv(tmp_path, capsys):
    lines = []
    with memory_monitor.MemoryMonitor(
        tmp_path / "memory.csv",
        lines.append,
        10**12,
        read=lambda: memory_monitor._MemorySample(1, 2, 3, (0, 0, 0, 0)),
        sample_seconds=0.01,
    ):
        pass
    assert not any(thread.name == "memory-monitor" for thread in threading.enumerate())
    assert "epoch," not in capsys.readouterr().out and "epoch," not in "".join(lines)


def test_memory_summary_line():
    line = memory_monitor.summary_line(memory_monitor.MemoryPeak(3_000_000_000, 2_000_000_000), None)
    assert line == "peak memory: anonymous (RSS) 2.00 GB, with page cache 3.00 GB, cgroup peak not exposed"
    assert memory_monitor.summary_line(memory_monitor.MemoryPeak(), 5 * 10**9).endswith("cgroup peak 5.00 GB")


def test_upload_sends_every_file_of_a_directory(monkeypatch, tmp_path):
    results = tmp_path / "results"
    for relative in ["data/field.zarr/0.0", "data/field.zarr/.zarray", "index.json"]:
        (results / relative).parent.mkdir(parents=True, exist_ok=True)
        (results / relative).write_text("{}")
    uploaded = []
    monkeypatch.setattr(edito_job, "s3_client", lambda: None)
    monkeypatch.setattr(edito_job, "_upload_one", lambda client, bucket, path, key: uploaded.append(key))
    edito_job.upload("bucket", "dev/run", [str(results)])
    assert sorted(uploaded) == [
        "dev/run/results/data/field.zarr/.zarray",
        "dev/run/results/data/field.zarr/0.0",
        "dev/run/results/index.json",
    ]


def test_main_reports_invalid_inputs_without_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        job_runner.memory_monitor,
        "read_sample",
        lambda *_arguments: memory_monitor._MemorySample(0, 0, 0, (0, 0, 0, 0)),
    )
    status = job_runner.main({"WORK_DIR": str(tmp_path), "CHALLENGER": "", "MEMORY_ALERT_GB": "1"}, print_line=print)
    assert status == 1
    assert "FAILED in stage 'setup'" in capsys.readouterr().out


def test_a_failure_recorded_in_the_failed_marker_has_its_own_exit_status(tmp_path, monkeypatch):
    monkeypatch.setattr(
        job_runner.memory_monitor,
        "read_sample",
        lambda *_arguments: memory_monitor._MemorySample(0, 0, 0, (0, 0, 0, 0)),
    )
    monkeypatch.setattr(job_runner, "_mark_failed_shard", lambda *_: True)
    status = job_runner.main({"WORK_DIR": str(tmp_path), "CHALLENGER": "", "MEMORY_ALERT_GB": "1"}, print_line=print)
    assert status == job_runner._RECORDED_FAILURE_STATUS == 3


def test_the_job_log_opens_with_the_memory_warning_threshold_as_a_setting(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        job_runner.memory_monitor,
        "read_sample",
        lambda *_arguments: memory_monitor._MemorySample(0, 0, 0, (0, 0, 0, 0)),
    )
    job_runner.main({"WORK_DIR": str(tmp_path), "CHALLENGER": "", "MEMORY_ALERT_GB": "24.05"}, print_line=print)
    output = capsys.readouterr().out
    assert "memory warning threshold: 24.05 GB of anonymous memory (each 5 s sample above it" in output
    assert "memory alert" not in output


@pytest.mark.parametrize("ahead_count", [0, 1, 2, 5])
def test_read_ahead_keeps_the_order(ahead_count):
    from oceanbench.core.classIV_support import read_ahead

    assert list(read_ahead(lambda item: item * 10, range(4), ahead_count)) == [0, 10, 20, 30]
    assert list(read_ahead(lambda item: item, [], ahead_count)) == []


def test_tables_prepared_ahead_keep_the_order():
    from oceanbench.core.classIV import _prepared_ahead

    assert list(_prepared_ahead(iter(range(4)))) == [0, 1, 2, 3]
    assert list(_prepared_ahead(iter([]))) == []


def test_tables_prepared_ahead_stop_on_an_early_stop():
    from oceanbench.core.classIV import _prepared_ahead

    produced = []

    def items():
        for index in range(100):
            produced.append(index)
            yield index

    reader = _prepared_ahead(items())
    assert next(reader) == 0
    reader.close()
    assert len(produced) <= 4


def test_tables_prepared_ahead_raise_the_producer_error():
    from oceanbench.core.classIV import _prepared_ahead

    def items():
        yield 0
        raise RuntimeError("read failed")

    with pytest.raises(RuntimeError, match="read failed"):
        list(_prepared_ahead(items()))


@pytest.mark.parametrize(
    "environment, label",
    [({}, "all"), ({"START_COUNT": "4"}, "first 4"), ({"START_DATES": "2024-01-03"}, "2024-01-03")],
)
def test_summary_names_the_start_dates_of_the_job(environment, label):
    assert job_runner._start_dates_label(_settings(**environment)) == label


def test_run_with_timestamps_stops_a_command_after_its_time(tmp_path):
    with pytest.raises(TimeoutError):
        job_runner._run_with_timestamps(["sleep", "30"], tmp_path, {"PATH": "/usr/bin:/bin"}, timeout_seconds=0.2)


@pytest.mark.parametrize(
    "environment",
    [
        {"MERGE_OUTPUT_PREFIX": "p/merged"},
        {"MODE": "merge", "SHARD_PREFIXES": "p/s1", "MERGE_START_COUNT": "4"},
    ],
)
def test_button_inputs_are_refused_in_other_modes(environment):
    with pytest.raises(job_runner.JobInputError):
        job_runner._validate(_settings(**environment), {})


def test_the_scores_file_is_uploaded_first():
    bucket = {"OUTPUT_BUCKET": "bucket", "OUTPUT_PREFIX": "dev/run", "CHALLENGER": "glonet"}
    sources = job_runner._upload_sources(_settings(**bucket), PATHS)
    assert sources == [PATHS.run / "glonet.global.scores.json"]


@pytest.mark.parametrize(
    "start_count, shard_count, sizes",
    [(52, 4, [14, 14, 12, 12]), (4, 2, [2, 2]), (5, 2, [4, 1]), (3, 4, [2, 1]), (52, 1, [52])],
)
def test_shards_hold_pairs_of_start_dates(start_count, shard_count, sizes):
    assert edito_job.shard_sizes(start_count, shard_count) == sizes


class _MarkerBucket:
    def __init__(self):
        self.objects = {}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        keys = sorted(key for key in self.objects if key.startswith(Prefix))[:MaxKeys]
        return {"KeyCount": len(keys), "Contents": [{"Key": key, "LastModified": self.objects[key]} for key in keys]}


def _modified_at(seconds):
    import datetime as _datetime

    return _datetime.datetime.fromtimestamp(seconds, tz=_datetime.timezone.utc)


class _ConditionalBucket(_MarkerBucket):

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **_):
        with self.lock:
            if IfNoneMatch == "*" and Key in self.objects:
                raise RuntimeError("An error occurred (PreconditionFailed) when calling the PutObject operation")
            self.objects[Key] = _modified_at(0)

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(b"{}")}


class _StubClock:
    current = "setup"

    @contextlib.contextmanager
    def stage(self, name):
        self.current = name
        yield


SHARD_ENVIRONMENT = {
    **S3_ENVIRONMENT,
    "MODE": "shard",
    "OUTPUT_BUCKET": "b",
    "SHARD_PREFIXES": "p/shards/shard-1,p/shards/shard-2",
    "MERGE_OUTPUT_PREFIX": "p/merged",
    "LAGRANGIAN_SEEDING_START_DATE": "2024-01-03",
    "LAST_START_DATE": "2024-01-24",
}


def _shard(index, tmp_path):
    settings = _settings(
        **SHARD_ENVIRONMENT, OUTPUT_PREFIX=f"p/shards/shard-{index}", WORK_DIR=str(tmp_path / f"shard-{index}")
    )
    job_runner._validate(settings, SHARD_ENVIRONMENT)
    return settings


def _record_merges(monkeypatch):
    merges = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(
        job_runner, "_compute_and_upload", lambda settings, *_: merges.append((settings.mode, settings.output_prefix))
    )
    return merges


def test_two_shards_that_finish_together_merge_once(monkeypatch, tmp_path):
    bucket, merges = _ConditionalBucket(), _record_merges(monkeypatch)
    shards = [_shard(index, tmp_path) for index in (1, 2)]
    for settings in shards:
        bucket.objects[f"{settings.output_prefix}/_SHARD_DONE"] = _modified_at(0)
    together = threading.Barrier(2)
    states = edito_job.shard_states

    def shard_states_then_wait(*arguments):
        result = states(*arguments)
        together.wait(timeout=10)
        return result

    monkeypatch.setattr(edito_job, "shard_states", shard_states_then_wait)
    results = {}
    threads = [
        threading.Thread(
            target=lambda shard_settings=settings: results.__setitem__(
                shard_settings.output_prefix,
                job_runner._merge_if_last(shard_settings, PATHS, _StubClock(), {}, client=bucket),
            )
        )
        for settings in shards
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results.values()) == [False, True]
    assert merges == [("merge", "p/merged")]
    assert "p/_MERGE_CLAIM" in bucket.objects


def test_the_last_shard_to_finish_merges(monkeypatch, tmp_path):
    bucket, merges = _ConditionalBucket(), _record_merges(monkeypatch)
    first, last = _shard(1, tmp_path), _shard(2, tmp_path)
    bucket.objects["p/shards/shard-1/_SHARD_DONE"] = _modified_at(0)
    assert not job_runner._merge_if_last(first, PATHS, _StubClock(), {}, client=bucket)
    bucket.objects["p/shards/shard-2/_SHARD_DONE"] = _modified_at(0)
    assert job_runner._merge_if_last(last, PATHS, _StubClock(), {}, client=bucket)
    assert merges == [("merge", "p/merged")]


def test_a_failed_sibling_means_no_merge(monkeypatch, tmp_path):
    bucket, merges = _ConditionalBucket(), _record_merges(monkeypatch)
    bucket.objects["p/shards/shard-1/_SHARD_FAILED"] = _modified_at(0)
    bucket.objects["p/shards/shard-2/_SHARD_DONE"] = _modified_at(0)
    assert not job_runner._merge_if_last(_shard(2, tmp_path), PATHS, _StubClock(), {}, client=bucket)
    assert merges == [] and "p/_MERGE_CLAIM" not in bucket.objects


def test_the_merge_inputs_are_those_of_a_merge_job(tmp_path):
    merge = job_runner._merge_settings(_shard(2, tmp_path))
    assert (merge.mode, merge.output_prefix, merge.start_dates) == ("merge", "p/merged", "")
    assert merge.work_directory == tmp_path / "shard-2" / "merge"
    job_runner._validate(merge, SHARD_ENVIRONMENT)
    assert job_runner._upload_sources(merge, job_runner._JobPaths(merge.work_directory))[0].name == (
        job_runner.scores_file_name(merge)
    )


def test_a_failed_merge_marks_the_merge_not_the_shard(monkeypatch, tmp_path):
    bucket = _ConditionalBucket()
    for index in (1, 2):
        bucket.objects[f"p/shards/shard-{index}/_SHARD_DONE"] = _modified_at(0)
    markers = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(edito_job, "put_marker", lambda bucket_name, prefix, name, message="": markers.append(name))
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    settings = _shard(2, tmp_path)
    with pytest.raises(job_runner.MergeFailed) as error:
        job_runner._merge_if_last(settings, PATHS, _StubClock(), {}, client=bucket)
    assert markers == [edito_job.MERGE_FAILED]
    assert not job_runner._mark_failed_shard(settings, "merge shards", error.value)
    assert markers == [edito_job.MERGE_FAILED]


def test_a_merge_out_of_the_shard_time_is_marked_for_a_merge_job(monkeypatch, tmp_path):
    bucket = _ConditionalBucket()
    for index in (1, 2):
        bucket.objects[f"p/shards/shard-{index}/_SHARD_DONE"] = _modified_at(0)
    messages = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(edito_job, "put_marker", lambda _bucket, _prefix, _name, message="": messages.append(message))
    timeout = TimeoutError("python shards.py stopped after MAX_RUNTIME_HOURS")
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: (_ for _ in ()).throw(timeout))
    with pytest.raises(job_runner.MergeFailed):
        job_runner._merge_if_last(_shard(2, tmp_path), PATHS, _StubClock(), {}, client=bucket)
    assert messages[0].startswith(edito_job.SHARD_TIME_FAILURE)


def test_a_timeout_marks_the_shard_relaunchable_not_an_evaluation_failure(monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(job_runner, "_mark_shard", lambda _settings, _name, message: messages.append(message))
    monkeypatch.setattr(edito_job, "s3_client", lambda: StubS3())
    clock = _StubClock()
    clock.computing, clock.shard_done = True, False
    error = TimeoutError("python shards.py stopped after MAX_RUNTIME_HOURS")
    job_runner._mark_failed_shard(_shard(2, tmp_path), "evaluate shard", error, clock)
    assert messages[0].startswith(edito_job.TIMEOUT_FAILURE)


@pytest.mark.parametrize("recorded, status", [(True, 3), (False, 1)])
def test_a_job_stuck_past_its_time_limit_records_the_timeout_and_stops(monkeypatch, tmp_path, recorded, status):
    messages, statuses, stopped = [], [], threading.Event()

    def mark(_settings, _name, message):
        messages.append(message)
        if not recorded:
            raise OSError("no network")

    monkeypatch.setattr(job_runner, "_mark_shard", mark)
    monkeypatch.setattr(edito_job, "s3_client", lambda: StubS3())
    monkeypatch.setattr(job_runner.os, "_exit", lambda value: (statuses.append(value), stopped.set()))
    monkeypatch.setattr(job_runner, "_TIME_LIMIT_MARGIN_SECONDS", 0)
    clock = _StubClock()
    clock.computing, clock.shard_done, clock.job_start = True, False, time.time() - 7200
    with job_runner._time_limit(replace(_shard(2, tmp_path), max_runtime_hours=1), clock):
        assert stopped.wait(10)
    assert statuses == [status] and messages[0].startswith(edito_job.TIMEOUT_FAILURE)


def test_a_job_within_its_time_limit_or_without_one_is_not_stopped(monkeypatch, tmp_path):
    monkeypatch.setattr(job_runner, "_stop_stuck_job", lambda *_: pytest.fail("stopped"))
    clock = _StubClock()
    clock.job_start = time.time()
    before = threading.active_count()
    with job_runner._time_limit(replace(_shard(2, tmp_path), max_runtime_hours=0), clock):
        assert threading.active_count() == before
    with job_runner._time_limit(replace(_shard(2, tmp_path), max_runtime_hours=1), clock):
        assert threading.active_count() == before + 1


def test_a_failed_evaluate_job_writes_its_failed_marker_in_its_heartbeat_prefix(monkeypatch, tmp_path):
    markers = []
    monkeypatch.setattr(
        edito_job, "put_marker", lambda _bucket, prefix, name, message="": markers.append((prefix, name, message))
    )
    environment = {"OUTPUT_BUCKET": "b", "OUTPUT_PREFIX": "dev/t/glonet/merged", "MODE": "evaluate"}
    settings = _settings(**environment, WORK_DIR=str(tmp_path))
    assert job_runner._mark_failed_shard(settings, "oceanbench evaluate", ValueError("shapes differ"))
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert edito_job._mark_failed_shard("failed before job_runner.py (exit 1)")
    assert markers == [
        ("dev/t/glonet/merged-heartbeat", edito_job.FAILED_MARKER, "failed in stage oceanbench evaluate: ValueError"),
        ("dev/t/glonet/merged-heartbeat", edito_job.FAILED_MARKER, "setup: failed before job_runner.py (exit 1)"),
    ]


def test_a_dead_shard_has_a_stale_heartbeat_or_none_long_after_its_launch():
    bucket, now = _MarkerBucket(), 1_000_000.0
    assert edito_job.dead_shard_reason(bucket, "b", "p/s1", now, now - 600) == ""
    assert "no heartbeat" in edito_job.dead_shard_reason(bucket, "b", "p/s1", now, now - 4 * 3600)
    bucket.objects["p/s1/_SHARD_HEARTBEAT"] = _modified_at(now - 3600)
    assert "last heartbeat 60 min ago" in edito_job.dead_shard_reason(bucket, "b", "p/s1", now, now - 4 * 3600)
    bucket.objects["p/s1/_SHARD_HEARTBEAT"] = _modified_at(now - 60)
    assert edito_job.dead_shard_reason(bucket, "b", "p/s1", now, now - 4 * 3600) == ""


def test_a_marker_key_is_matched_exactly():
    bucket = _MarkerBucket()
    bucket.objects["p/s1/_SHARD_DONE.tmp"] = _modified_at(0)
    assert not edito_job.key_exists(bucket, "b", "p/s1/_SHARD_DONE")


def test_the_mixed_layer_depth_store_hits_and_misses_are_summed_into_the_summary(tmp_path):
    markers = tmp_path / "step_markers.txt"
    assert job_runner._mixed_layer_depth_store_line(markers) == ""
    markers.write_text("1.0 mld store 40 hits 2 misses\n2.0 begin x 1 1\n3.0 mld store 5 hits 0 misses\n")
    assert job_runner._mixed_layer_depth_store_line(markers) == "MLD store: 45 hits, 2 misses"


def test_the_memory_alert_follows_the_pod_limit(tmp_path):
    assert memory_monitor.alert_bytes(1.5, tmp_path) == 1_500_000_000
    assert memory_monitor.alert_bytes(0, tmp_path) == memory_monitor._FALLBACK_ALERT_BYTES
    (tmp_path / "memory.max").write_text("max\n")
    assert memory_monitor.alert_bytes(0, tmp_path) == memory_monitor._FALLBACK_ALERT_BYTES
    (tmp_path / "memory.max").write_text(f"{28 * 2**30}\n")
    assert memory_monitor.alert_bytes(0, tmp_path) == int(28 * 2**30 * 0.8)


@pytest.mark.parametrize("overwrite", [True, False])
def test_a_shard_clears_its_folder_only_with_overwrite(monkeypatch, tmp_path, overwrite):
    cleared = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(edito_job, "clear_shard_output", lambda *arguments: cleared.append(arguments))
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: None)
    monkeypatch.setattr(job_runner, "_mark_shard", lambda *_: None)
    monkeypatch.setattr(job_runner, "_heartbeat", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(edito_job, "s3_client", lambda: StubS3())
    settings = replace(_shard(1, tmp_path), overwrite=overwrite, shard_prefixes=())
    job_runner._run_job(settings, PATHS, _StubClock(), {})
    assert bool(cleared) == overwrite


JOB = "ob-glonet-1-s1"
EARLIER_POD, POD, LATER_POD = (f"{JOB}-{suffix}" for suffix in ("aaaaa", "bbbbb", "ccccc"))
OWNED_PREFIX = "dev/t/glonet/shards/shard-1"
PARTIAL = f"{OWNED_PREFIX}/results/2024-01-03.json"
EARLIER_DIAGNOSTICS = f"{OWNED_PREFIX}/diagnostics/{JOB}/{EARLIER_POD}/heartbeat.txt"


def _shard_left_by(monkeypatch, tmp_path, writer):
    heartbeat = f"{OWNED_PREFIX}/{edito_job.HEARTBEAT_MARKER}"
    body = json.dumps({"status": edito_job.HEARTBEAT_MARKER, "message": writer}).encode()
    s3 = StubS3({heartbeat: body, PARTIAL: b"partial", EARLIER_DIAGNOSTICS: b"beat\n"}, {heartbeat: time.time() - 60})
    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    monkeypatch.setattr(edito_job.socket, "gethostname", lambda: POD)
    settings = replace(_shard(1, tmp_path), output_prefix=OWNED_PREFIX, shard_prefixes=(), job_name=JOB)
    return s3, settings


def _take_over(s3, pod=LATER_POD):
    body = json.dumps({"status": edito_job.HEARTBEAT_MARKER, "message": f"{JOB} {pod}"}).encode()
    s3.objects[f"{OWNED_PREFIX}/{edito_job.HEARTBEAT_MARKER}"] = body


def test_a_new_pod_of_the_same_job_takes_its_shard_over(monkeypatch, tmp_path):
    s3, settings = _shard_left_by(monkeypatch, tmp_path, f"{JOB} {EARLIER_POD}")
    computed = []
    monkeypatch.setattr(job_runner, "_heartbeat", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: computed.append(sorted(s3.objects)))
    job_runner._run_job(settings, PATHS, _StubClock(), {})
    assert computed == [[f"{OWNED_PREFIX}/{edito_job.HEARTBEAT_MARKER}", EARLIER_DIAGNOSTICS]]
    assert edito_job.heartbeat_writer(s3, "b", OWNED_PREFIX) == f"{JOB} {POD}"
    assert f"{OWNED_PREFIX}/{edito_job.DONE_MARKER}" in s3.objects


@pytest.mark.parametrize("writer", ["ob-glonet-2-s1 ob-glonet-2-s1-aaaaa", f"{JOB}-r1 {JOB}-r1-aaaaa"])
@pytest.mark.parametrize("overwrite", [True, False])
def test_a_shard_another_job_beats_in_is_refused_and_left_as_it_is(monkeypatch, tmp_path, writer, overwrite):
    s3, settings = _shard_left_by(monkeypatch, tmp_path, writer)
    before = dict(s3.objects)
    computed = []
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: computed.append(True))
    with pytest.raises(SystemExit):
        job_runner._run_job(replace(settings, overwrite=overwrite), PATHS, _StubClock(), {})
    assert s3.objects == before and not computed


def test_a_pod_taken_over_while_computing_writes_no_marker(monkeypatch, tmp_path):
    s3, settings = _shard_left_by(monkeypatch, tmp_path, f"{JOB} {EARLIER_POD}")
    monkeypatch.setattr(job_runner, "_heartbeat", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: _take_over(s3))
    clock = _StubClock()
    with pytest.raises(job_runner.Superseded) as error:
        job_runner._run_job(settings, PATHS, clock, {})
    clock.shard_done = False
    assert not job_runner._mark_failed_shard(settings, clock.current, error.value, clock)
    assert not job_runner._mark_failed_shard(settings, "evaluate shard", RuntimeError("killed"), clock)
    markers = {key.rsplit("/", 1)[1] for key in s3.objects if not key.startswith(f"{OWNED_PREFIX}/diagnostics/")}
    assert markers == {edito_job.HEARTBEAT_MARKER}


def test_a_pod_that_owns_its_folder_writes_its_failed_marker(monkeypatch, tmp_path):
    s3, settings = _shard_left_by(monkeypatch, tmp_path, f"{JOB} {POD}")
    clock = _StubClock()
    clock.computing, clock.shard_done = True, False
    assert job_runner._mark_failed_shard(settings, "evaluate shard", RuntimeError("killed"), clock)
    assert f"{OWNED_PREFIX}/{edito_job.FAILED_MARKER}" in s3.objects


def test_a_pod_taken_over_while_computing_uploads_nothing(monkeypatch, tmp_path):
    s3, settings = _shard_left_by(monkeypatch, tmp_path, f"{JOB} {POD}")
    uploads = []
    monkeypatch.setattr(job_runner, "_challenger_source", lambda *_: "")
    monkeypatch.setattr(
        edito_job, "write_challenger", lambda _source, path: (path.parent.mkdir(parents=True), path.write_text(""))
    )
    monkeypatch.setattr(job_runner, "_run_with_timestamps", lambda *_: _take_over(s3))
    monkeypatch.setattr(edito_job, "upload", lambda *arguments: uploads.append(arguments))
    with pytest.raises(job_runner.Superseded, match=f"{LATER_POD} took s3://b/{OWNED_PREFIX}/ over"):
        job_runner._compute_and_upload(
            settings, job_runner._JobPaths(tmp_path), _StubClock(), {"OCEANBENCH_JOB_START_SECONDS": str(time.time())}
        )
    assert not uploads


def test_a_pod_stops_beating_once_another_pod_took_its_folder_over(monkeypatch, tmp_path):
    s3, settings = _shard_left_by(monkeypatch, tmp_path, f"{JOB} {EARLIER_POD}")
    monkeypatch.setattr(edito_job, "HEARTBEAT_MINUTES", 0.005)
    with job_runner._heartbeat(settings):
        assert edito_job.heartbeat_writer(s3, "b", OWNED_PREFIX) == f"{JOB} {POD}"
        _take_over(s3)
        (beating,) = [thread for thread in threading.enumerate() if thread.name == "shard-heartbeat"]
        beating.join(timeout=10)
        assert not beating.is_alive()
    assert edito_job.heartbeat_writer(s3, "b", OWNED_PREFIX) == f"{JOB} {LATER_POD}"


def test_a_merge_of_a_pod_taken_over_writes_no_merge_failed_marker(monkeypatch, tmp_path):
    bucket = _ConditionalBucket()
    for index in (1, 2):
        bucket.objects[f"p/shards/shard-{index}/_SHARD_DONE"] = _modified_at(0)
    markers = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(edito_job, "put_marker", lambda _bucket, _prefix, name, message="": markers.append(name))
    superseded = job_runner.Superseded("another pod took the merge over")
    monkeypatch.setattr(job_runner, "_compute_and_upload", lambda *_: (_ for _ in ()).throw(superseded))
    with pytest.raises(job_runner.Superseded):
        job_runner._merge_if_last(_shard(2, tmp_path), PATHS, _StubClock(), {}, client=bucket)
    assert markers == []


MERGED_PREFIX = "dev/t/glonet/merged"
SHARDS = [f"dev/t/glonet/shards/shard-{index}" for index in (1, 2)]
OTHER_RUN = "dev/earlier/glonet/shards/shard-1"


def _merge_of_viewer_files(monkeypatch, tmp_path, viewer="all", shards=SHARDS):
    s3, paths = StubS3(), job_runner._JobPaths(tmp_path)
    for folder in (*SHARDS, OTHER_RUN):
        for name in ("viewer/glonet.zarr/0.0", "viewer/matchups/0.bin", "merge-inputs/rmsd.json", "_SHARD_DONE"):
            s3.objects[f"{folder}/{name}"] = f"{folder} {name}".encode()

    def fetch(_settings, _paths):
        directories = [paths.shards / str(index) for index in (1, 2)]
        for prefix, directory in zip(shards, directories):
            for key in [key for key in s3.objects if key.startswith(f"{prefix}/")]:
                path = directory / key[len(prefix) + 1 :]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(s3.objects[key])
        return directories

    def merge(*_):
        for name in ("glonet.zarr/0.0", "matchups/0.bin"):
            path = paths.viewer / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"merged {name}")
        (paths.run / "glonet.global.scores.json").write_text("{}")

    def write_challenger(_source, path):
        path.parent.mkdir(parents=True)
        path.write_text("")

    monkeypatch.setattr(edito_job, "s3_client", lambda: s3)
    monkeypatch.setattr(edito_job, "write_challenger", write_challenger)
    monkeypatch.setattr(edito_job, "_upload_one", lambda _, bucket, path, key: s3.put_object(bucket, key, _read(path)))
    monkeypatch.setattr(job_runner, "_challenger_source", lambda *_: "")
    monkeypatch.setattr(job_runner, "_fetch_shards", fetch)
    monkeypatch.setattr(job_runner, "_run_with_timestamps", merge)
    environment = {
        **S3_ENVIRONMENT,
        "MODE": "merge",
        "CHALLENGER": "glonet",
        "OUTPUT_BUCKET": "b",
        "OUTPUT_PREFIX": MERGED_PREFIX,
        "SHARD_PREFIXES": ",".join(shards),
        "VIEWER": viewer,
        "OCEANBENCH_JOB_START_SECONDS": str(time.time()),
    }
    settings = _settings(**environment, WORK_DIR=str(tmp_path))
    run = lambda: job_runner._compute_and_upload(settings, paths, _StubClock(), environment)  # noqa: E731
    return s3, run


def _read(path):
    return Path(path).read_bytes()


def _removed_keys(s3, run):
    before = set(s3.objects)
    run()
    assert f"{MERGED_PREFIX}/glonet.global.scores.json" in s3.objects
    return sorted(before - set(s3.objects))


def test_a_checked_merge_removes_the_viewer_folders_of_its_own_shards(monkeypatch, tmp_path, capsys):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path)
    removed = _removed_keys(s3, run)
    assert removed == [f"{shard}/viewer/{name}" for shard in SHARDS for name in ("glonet.zarr/0.0", "matchups/0.bin")]
    assert s3.objects[f"{MERGED_PREFIX}/viewer/matchups/0.bin"] == b"merged matchups/0.bin"
    assert f"Removed s3://b/{SHARDS[1]}/viewer/ after its merge: 2 files" in capsys.readouterr().out


def test_a_merge_without_viewer_files_removes_nothing(monkeypatch, tmp_path):
    assert not _removed_keys(*_merge_of_viewer_files(monkeypatch, tmp_path, viewer=""))


@pytest.mark.parametrize("stored", [None, b"", b"MERGED matchups/0.bin"], ids=["missing", "empty", "different"])
def test_the_shard_folders_stay_when_a_merged_file_is_not_in_the_bucket(monkeypatch, tmp_path, capsys, stored):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path)

    def upload_one(_client, bucket, path, key):
        body = stored if key.endswith("merged/viewer/matchups/0.bin") else _read(path)
        if body is not None:
            s3.put_object(bucket, key, body)

    monkeypatch.setattr(edito_job, "_upload_one", upload_one)
    assert not _removed_keys(s3, run)
    printed = capsys.readouterr().out
    assert "viewer folders of the shards stay: 1 of the 2 merged files are not in the bucket" in printed
    assert "matchups/0.bin" in printed


def test_the_shard_folders_stay_when_one_holds_other_files_than_those_merged(monkeypatch, tmp_path, capsys):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path)
    fetch = job_runner._fetch_shards

    def fetch_then_write_one_more(*arguments):
        directories = fetch(*arguments)
        s3.objects[f"{SHARDS[1]}/viewer/late.bin"] = b"late"
        return directories

    monkeypatch.setattr(job_runner, "_fetch_shards", fetch_then_write_one_more)
    assert not _removed_keys(s3, run)
    assert f"{SHARDS[1]}/viewer/ does not hold the files that were merged" in capsys.readouterr().out


def test_the_shard_folders_stay_when_one_is_of_another_run(monkeypatch, tmp_path, capsys):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path, shards=[SHARDS[0], OTHER_RUN])
    assert not _removed_keys(s3, run)
    assert f"stay: {OTHER_RUN} is not a shard of this run" in capsys.readouterr().out


def test_a_failed_check_keeps_the_shard_folders_and_the_merge(monkeypatch, tmp_path, capsys):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path)
    monkeypatch.setattr(s3, "get_paginator", lambda _: (_ for _ in ()).throw(OSError("no answer")))
    assert not _removed_keys(s3, run)
    assert "the merge is complete, but viewer files of its shards stay: OSError: no answer" in capsys.readouterr().out


def test_a_failed_upload_keeps_the_shard_folders(monkeypatch, tmp_path):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path)
    monkeypatch.setattr(edito_job, "upload", lambda *_: (_ for _ in ()).throw(OSError("no answer")))
    before = dict(s3.objects)
    with pytest.raises(OSError, match="no answer"):
        run()
    assert s3.objects == before


def test_a_merge_taken_over_after_its_upload_keeps_the_shard_folders(monkeypatch, tmp_path):
    s3, run = _merge_of_viewer_files(monkeypatch, tmp_path)
    before = dict(s3.objects)
    owners = iter(["", "ob-later ob-later-aaaaa"])
    monkeypatch.setattr(job_runner, "_other_owner", lambda *_: next(owners))
    with pytest.raises(job_runner.Superseded):
        run()
    assert before.items() <= s3.objects.items()


def test_clearing_another_prefix_than_dev_says_why():
    with pytest.raises(SystemExit, match="clears only a dev/"):
        edito_job.clear_shard_output("b", "benchmark/run/glonet/shards/shard-1")


@pytest.mark.parametrize("prefix", ["/dev/benchmark/run", "dev/benchmark/run/", "/dev/benchmark/run/"])
def test_check_destination_lists_the_prefix_upload_writes_to(prefix):
    listed_prefixes = []

    class Client:
        def list_objects_v2(self, Bucket, Prefix, Delimiter, MaxKeys):
            listed_prefixes.append(Prefix)
            return {}

    edito_job._existing_keys(Client(), "bucket", prefix)
    assert listed_prefixes == ["dev/benchmark/run/"]


SHARD = "dev/benchmark/run/glonet/shards/shard-1"


def test_a_shard_holding_only_diagnostics_is_writable(monkeypatch, capsys):
    events = f"{SHARD}/diagnostics/run-glonet-s1/events.txt"
    monkeypatch.setattr(edito_job, "s3_client", lambda: StubS3({events: b"FailedScheduling"}))
    edito_job.check_destination("bucket", SHARD, overwrite=False)
    assert "is writable" in capsys.readouterr().out


@pytest.mark.parametrize(
    "output",
    ["results/glonet.json", "_SHARD_DONE", "_SHARD_HEARTBEAT", "merge-inputs/a.json", "diagnostics.txt"],
)
def test_a_shard_holding_outputs_besides_diagnostics_is_refused(monkeypatch, capsys, output):
    objects = {f"{SHARD}/diagnostics/run-glonet-s1/events.txt": b"", f"{SHARD}/{output}": b"{}"}
    monkeypatch.setattr(edito_job, "s3_client", lambda: StubS3(objects))
    with pytest.raises(SystemExit) as stop:
        edito_job.check_destination("bucket", SHARD, overwrite=False)
    assert stop.value.code == 2
    assert f"{SHARD}/{output.split('/')[0]}" in capsys.readouterr().err
    edito_job.check_destination("bucket", SHARD, overwrite=True)


def test_only_the_top_diagnostics_folder_is_skipped(monkeypatch):
    nested = f"{SHARD}/results/diagnostics/a.json"
    monkeypatch.setattr(edito_job, "s3_client", lambda: StubS3({nested: b"{}"}))
    with pytest.raises(SystemExit):
        edito_job.check_destination("bucket", SHARD, overwrite=False)


def test_destination_prefix_never_is_the_bucket_root():
    with pytest.raises(ValueError):
        edito_job._normalized_prefix("/")


def test_upload_refuses_missing_sources(monkeypatch, tmp_path):
    monkeypatch.setattr(edito_job, "s3_client", lambda: None)
    with pytest.raises(FileNotFoundError):
        edito_job.upload("bucket", "dev/run", [str(tmp_path / "missing.json")])


def test_the_shared_s3_client_module_is_loaded_once():
    assert edito_job._shared_s3_client_module() is edito_job._shared_s3_client_module()


def test_the_uploaded_log_tail_hides_the_lines_that_may_hold_a_secret(monkeypatch, tmp_path):
    uploads = {}
    monkeypatch.setattr(
        edito_job, "put_diagnostics", lambda _client, _bucket, _prefix, _name, files: uploads.update(files)
    )
    tail = job_runner._LogTail(io.StringIO())
    tail.write("computing rmsd\nAWS_SECRET_ACCESS_KEY=abc\nAuthorization: Bearer abc\ndone\n")
    monkeypatch.setattr(sys, "stdout", tail)
    settings = job_runner._JobSettings(output_bucket="bucket", output_prefix="prefix", job_name="job")
    job_runner._upload_diagnostics(settings, job_runner._JobPaths(tmp_path), "running", 0, [], client=object())
    lines = uploads["log-tail.txt"].decode().splitlines()
    assert lines[0] == "computing rmsd" and lines[-1] == "done"
    assert "abc" not in uploads["log-tail.txt"].decode()
