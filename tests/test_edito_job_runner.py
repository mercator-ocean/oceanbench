# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import contextlib
import io
import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from oceanbench.core.runtime_configuration import parse_boolean, parse_integer

PROCESS_DIRECTORY = Path(__file__).resolve().parents[1] / "edito" / "process"
sys.path.insert(0, str(PROCESS_DIRECTORY))

import edito_job  # noqa: E402
import job_runner  # noqa: E402
import memory_monitor  # noqa: E402

S3_ENVIRONMENT = {"AWS_S3_ENDPOINT": "s3.example.org", "AWS_ACCESS_KEY_ID": "key"}


@pytest.mark.parametrize(
    "text, expected",
    [("TRUE", True), (" yes ", True), ("On", True), ("0", False), ("off", False)],
)
def test_booleans_are_case_insensitive(text, expected):
    assert parse_boolean("NAME", text, not expected) is expected


@pytest.mark.parametrize("text, default", [(None, True), ("", False), ("  ", True)])
def test_blank_booleans_take_the_default(text, default):
    assert parse_boolean("NAME", text, default) is default


def test_unknown_booleans_are_refused():
    with pytest.raises(ValueError, match="NAME must be one of"):
        parse_boolean("NAME", "maybe", False)


def test_integers_are_validated():
    assert parse_integer("NAME", " 3 ", 1) == 3
    assert parse_integer("NAME", "", 7) == 7
    with pytest.raises(ValueError):
        parse_integer("NAME", "three", 1)
    with pytest.raises(ValueError):
        parse_integer("NAME", "0", 1, minimum=1)


def _settings(**environment):
    return job_runner.settings_from_environment({"CHALLENGER": "glonet", **environment})


def test_settings_defaults_match_the_job_form():
    settings = _settings()
    assert (settings.mode, settings.overwrite) == ("evaluate", False)
    assert settings.print_scores is None and settings.work_directory == Path(
        "/tmp/oceanbench-job"
    )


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
        ({"MODE": "mld-store"}, "needs OCEANBENCH_MLD_STORE"),
        (
            {"MODE": "mld-store", "OCEANBENCH_MLD_STORE": "s3://b", "REGION": "arctic"},
            "global store",
        ),
        ({"OUTPUT_BUCKET": "bucket"}, "OUTPUT_PREFIX is not set"),
    ],
)
def test_inconsistent_inputs_are_refused(environment, message):
    with pytest.raises(job_runner.JobInputError, match=message):
        job_runner.validate(_settings(**environment), S3_ENVIRONMENT)


def test_a_bucket_without_s3_variables_is_refused():
    settings = _settings(OUTPUT_BUCKET="bucket", OUTPUT_PREFIX="dev/run")
    job_runner.validate(settings, S3_ENVIRONMENT)
    with pytest.raises(job_runner.JobInputError, match="S3 variables"):
        job_runner.validate(settings, {})


def test_global_mld_store_is_accepted():
    job_runner.validate(
        _settings(MODE="mld-store", OCEANBENCH_MLD_STORE="s3://b", REGION="Global"), {}
    )


PATHS = job_runner.JobPaths(Path("/work"))
CHALLENGER_FILE = Path("/work/challenger/glonet.py")


def _command(**environment):
    return job_runner.main_command(
        _settings(**environment), PATHS, CHALLENGER_FILE, [Path("/s/1"), Path("/s/2")]
    )


def test_evaluate_dispatch():
    assert _command(REGION="arctic")[:5] == [
        "oceanbench",
        "evaluate",
        str(CHALLENGER_FILE),
        "--max-workers",
        "1",
    ]
    assert _command(REGION="arctic")[5:] == ["--region", "arctic"]


@pytest.mark.parametrize(
    "mode, subcommand",
    [("shard", "evaluate-shard"), ("merge", "merge")],
)
def test_shard_modes_dispatch_to_the_shards_helper(mode, subcommand):
    command = _command(
        MODE=mode, LAGRANGIAN_SEEDING_START_DATE="a", LAST_START_DATE="b"
    )
    assert command[1:4] == [
        str(job_runner.SHARDS_HELPER),
        subcommand,
        str(CHALLENGER_FILE),
    ]
    assert ("/s/1" in command) == mode.endswith("merge")
    assert (
        "--step-markers" in command
        if mode == "shard"
        else "--step-markers" not in command
    )


def test_mld_store_dispatch():
    command = _command(MODE="mld-store")
    assert (
        command[1] == "-c"
        and "mixed_layer_depth_store.build" in command[2]
        and command[3] == str(CHALLENGER_FILE)
    )


def test_run_name_and_region_name_the_scores_file():
    assert job_runner.scores_file_name(
        _settings(CHALLENGER="https://x/y/model.py", REGION="arctic")
    ) == ("model.arctic.scores.json")
    assert (
        job_runner.scores_file_name(_settings(RUN_NAME="run"))
        == "run.global.scores.json"
    )


def test_upload_sources_per_mode():
    bucket = {"OUTPUT_BUCKET": "bucket", "OUTPUT_PREFIX": "dev/run"}
    assert job_runner.upload_sources(_settings(), PATHS) == []
    assert job_runner.upload_sources(_settings(**bucket, MODE="mld-store"), PATHS) == []
    shard = job_runner.upload_sources(_settings(**bucket, MODE="shard"), PATHS)
    assert shard[1:] == [PATHS.merge_inputs, PATHS.memory_csv, PATHS.step_markers]


@pytest.mark.parametrize(
    "environment, printed",
    [
        ({}, True),
        ({"OUTPUT_BUCKET": "b"}, False),
        ({"OUTPUT_BUCKET": "b", "PRINT_SCORES": "yes"}, True),
    ]
    + [({"PRINT_SCORES": "false"}, False), ({"PRINT_SCORES": "true"}, True)],
)
def test_scores_are_printed_without_upload_or_on_request(environment, printed):
    assert job_runner.should_print_scores(_settings(**environment)) is printed


def test_child_environment_drops_the_output_variables():
    child = job_runner.child_environment(
        {"OCEANBENCH_OUTPUT_BUCKET": "b", "KEEP": "1"}, _settings(START_COUNT="3")
    )
    assert "OCEANBENCH_OUTPUT_BUCKET" not in child and child["KEEP"] == "1"
    assert (child["OCEANBENCH_START_COUNT"], child["OCEANBENCH_START_DATES"]) == (
        "3",
        "",
    )


def test_run_with_timestamps_keeps_a_last_line_without_newline(capsys, tmp_path):
    job_runner.run_with_timestamps(
        ["printf", "first\\nlast"], tmp_path, {"PATH": "/usr/bin:/bin"}
    )
    assert [
        line.split("] ", 1)[1] for line in capsys.readouterr().out.splitlines()
    ] == ["first", "last"]


def test_run_with_timestamps_raises_on_failure(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        job_runner.run_with_timestamps(["false"], tmp_path, {"PATH": "/usr/bin:/bin"})


def test_repository_commit_reads_a_worktree():
    commit = job_runner.repository_commit()
    assert commit != "unknown" and len(commit) == 40
    assert job_runner.repository_commit(Path("/")) == "unknown"


def test_memory_sample_reads_cgroup_v2_files(tmp_path):
    (tmp_path / "memory.current").write_text("300\n")
    (tmp_path / "memory.stat").write_text("anon 200\nfile 100\n")
    (tmp_path / "memory.events").write_text("low 0\nhigh 1\nmax 2\noom 3\noom_kill 4\n")
    (tmp_path / "memory.peak").write_text("400\n")
    sample = memory_monitor.read_sample(tmp_path)
    assert (sample.usage_bytes, sample.anonymous_bytes, sample.events) == (
        300,
        200,
        (1, 2, 3, 4),
    )
    assert memory_monitor.kernel_peak_bytes(tmp_path) == 400


def test_memory_sample_reads_cgroup_v1_files(tmp_path):
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "memory.usage_in_bytes").write_text("30")
    (tmp_path / "memory" / "memory.stat").write_text("rss 10\ntotal_rss 20\n")
    sample = memory_monitor.read_sample(tmp_path)
    assert (sample.usage_bytes, sample.anonymous_bytes, sample.events) == (
        30,
        20,
        (-1, -1, -1, -1),
    )
    assert memory_monitor.kernel_peak_bytes(tmp_path) is None


def _fake_reads(values):
    samples = iter(
        memory_monitor.MemorySample(index, usage, anonymous, (0, 0, 0, 0))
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
    (tmp_path / "memory.csv").write_text(memory_monitor.CSV_HEADER)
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
        read=lambda: memory_monitor.MemorySample(1, 2, 3, (0, 0, 0, 0)),
        sample_seconds=0.01,
    ):
        pass
    assert not any(thread.name == "memory-monitor" for thread in threading.enumerate())
    assert "epoch," not in capsys.readouterr().out and "epoch," not in "".join(lines)


def test_memory_summary_line():
    line = memory_monitor.summary_line(
        memory_monitor.MemoryPeak(3_000_000_000, 2_000_000_000), None
    )
    assert (
        line
        == "peak memory: anonymous (RSS) 2.00 GB, with page cache 3.00 GB, cgroup peak not exposed"
    )
    assert memory_monitor.summary_line(
        memory_monitor.MemoryPeak(), 5 * 10**9
    ).endswith("cgroup peak 5.00 GB")


def test_upload_sends_every_file_of_a_directory(monkeypatch, tmp_path):
    results = tmp_path / "results"
    for relative in ["data/field.zarr/0.0", "data/field.zarr/.zarray", "index.json"]:
        (results / relative).parent.mkdir(parents=True, exist_ok=True)
        (results / relative).write_text("{}")
    uploaded = []
    monkeypatch.setattr(edito_job, "_s3_client", lambda: None)
    monkeypatch.setattr(
        edito_job, "_upload_one", lambda client, bucket, path, key: uploaded.append(key)
    )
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
        lambda *a: memory_monitor.MemorySample(0, 0, 0, (0, 0, 0, 0)),
    )
    status = job_runner.main(
        {"WORK_DIR": str(tmp_path), "CHALLENGER": "", "MEMORY_ALERT_GB": "1"},
        print_line=print,
    )
    assert status == 1
    assert "FAILED in stage 'setup'" in capsys.readouterr().out


@pytest.mark.parametrize("ahead_count", [0, 1, 2, 5])
def test_read_ahead_keeps_the_order(ahead_count):
    from oceanbench.core.classIV import _read_ahead

    assert list(_read_ahead(iter(range(4)), ahead_count)) == [0, 1, 2, 3]
    assert list(_read_ahead(iter([]), ahead_count)) == []


def test_read_ahead_drops_queued_reads_on_an_early_stop():
    from oceanbench.core.classIV import _read_ahead

    produced = []

    def items():
        for index in range(100):
            produced.append(index)
            yield index

    reader = _read_ahead(items(), 2)
    assert next(reader) == 0
    reader.close()
    assert len(produced) <= 4


def test_read_ahead_raises_the_producer_error():
    from oceanbench.core.classIV import _read_ahead

    def items():
        yield 0
        raise RuntimeError("read failed")

    with pytest.raises(RuntimeError, match="read failed"):
        list(_read_ahead(items(), 1))


@pytest.mark.parametrize(
    "environment, label",
    [
        ({}, "all"),
        ({"START_COUNT": "4"}, "first 4"),
        ({"START_DATES": "2024-01-03"}, "2024-01-03"),
    ],
)
def test_summary_names_the_start_dates_of_the_job(environment, label):
    assert job_runner._start_dates_label(_settings(**environment)) == label


def test_run_with_timestamps_stops_a_command_after_its_time(tmp_path):
    with pytest.raises(TimeoutError):
        job_runner.run_with_timestamps(
            ["sleep", "30"], tmp_path, {"PATH": "/usr/bin:/bin"}, timeout_seconds=0.2
        )


@pytest.mark.parametrize(
    "environment",
    [
        {"COMPARE_WITH_MAIN": "true", "MODE": "shard"},
        {"MERGE_OUTPUT_PREFIX": "p/merged"},
        {"MODE": "merge", "SHARD_PREFIXES": "p/s1", "MERGE_START_COUNT": "4"},
    ],
)
def test_button_inputs_are_refused_in_other_modes(environment):
    with pytest.raises(job_runner.JobInputError):
        job_runner.validate(_settings(**environment), {})


def test_the_comparison_with_main_is_uploaded():
    bucket = {
        "OUTPUT_BUCKET": "bucket",
        "OUTPUT_PREFIX": "dev/run",
        "COMPARE_WITH_MAIN": "true",
    }
    sources = job_runner.upload_sources(_settings(**bucket), PATHS)
    assert sources[0] == PATHS.run / edito_job.COMPARISON_FILE_NAME


@pytest.mark.parametrize(
    "start_count, shard_count, sizes",
    [
        (52, 4, [14, 14, 12, 12]),
        (4, 2, [2, 2]),
        (5, 2, [4, 1]),
        (3, 4, [2, 1]),
        (52, 1, [52]),
    ],
)
def test_shards_hold_pairs_of_start_dates(start_count, shard_count, sizes):
    assert edito_job.shard_sizes(start_count, shard_count) == sizes


def test_comparison_with_main_matches_rows_and_averages_lead_days():
    def row(lead_day, value, metric="rmsd"):
        return {
            "metric": metric,
            "reference": "glorys",
            "variable": "thetao",
            "depth": 0,
            "lead_day": lead_day,
            "value": value,
        }

    ours = {
        "challenger": "glo12",
        "region": {"id": "global", "display_name": "Global"},
        "rows": [row(1, 1.0), row(2, 3.0), row(1, 5.0, "bias")],
    }
    main = {"rows": [row(1, 2.0), row(2, 2.0), row(3, 9.0)]}
    lines = edito_job.comparison_lines(ours, main, "published 0.6.0")
    assert lines[0] == "### glo12 (Global) compared with main"
    assert "2 rows in both files, 1 only in this branch, 1 only in main" in lines[2]
    assert lines[-1] == "| rmsd | glorys | thetao | 0 | 2 | 2 | +0.00% |"


class _MarkerBucket:
    def __init__(self):
        self.objects = {}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        keys = sorted(key for key in self.objects if key.startswith(Prefix))[:MaxKeys]
        return {
            "KeyCount": len(keys),
            "Contents": [{"Key": k, "LastModified": self.objects[k]} for k in keys],
        }


def _at(seconds):
    import datetime as _datetime

    return _datetime.datetime.fromtimestamp(seconds, tz=_datetime.timezone.utc)


class _ConditionalBucket(_MarkerBucket):
    """A bucket whose conditional put is atomic, as on S3."""

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **_):
        with self.lock:
            if IfNoneMatch == "*" and Key in self.objects:
                raise RuntimeError(
                    "An error occurred (PreconditionFailed) when calling the PutObject operation"
                )
            self.objects[Key] = _at(0)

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
    "COMPARE_WITH_MAIN": "true",
    "LAGRANGIAN_SEEDING_START_DATE": "2024-01-03",
    "LAST_START_DATE": "2024-01-24",
}


def _shard(index, tmp_path):
    settings = _settings(
        **SHARD_ENVIRONMENT,
        OUTPUT_PREFIX=f"p/shards/shard-{index}",
        WORK_DIR=str(tmp_path / f"shard-{index}"),
    )
    job_runner.validate(settings, SHARD_ENVIRONMENT)
    return settings


def _record_merges(monkeypatch):
    merges = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(
        job_runner,
        "_compute_and_upload",
        lambda settings, *_: merges.append((settings.mode, settings.output_prefix)),
    )
    return merges


def test_two_shards_that_finish_together_merge_once(monkeypatch, tmp_path):
    bucket, merges = _ConditionalBucket(), _record_merges(monkeypatch)
    shards = [_shard(index, tmp_path) for index in (1, 2)]
    for settings in shards:
        bucket.objects[f"{settings.output_prefix}/_SHARD_DONE"] = _at(0)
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
            target=lambda s=settings: results.__setitem__(
                s.output_prefix,
                job_runner.merge_if_last(s, PATHS, _StubClock(), {}, client=bucket),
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
    bucket.objects["p/shards/shard-1/_SHARD_DONE"] = _at(0)
    assert not job_runner.merge_if_last(first, PATHS, _StubClock(), {}, client=bucket)
    bucket.objects["p/shards/shard-2/_SHARD_DONE"] = _at(0)
    assert job_runner.merge_if_last(last, PATHS, _StubClock(), {}, client=bucket)
    assert merges == [("merge", "p/merged")]


def test_a_failed_sibling_means_no_merge(monkeypatch, tmp_path):
    bucket, merges = _ConditionalBucket(), _record_merges(monkeypatch)
    bucket.objects["p/shards/shard-1/_SHARD_FAILED"] = _at(0)
    bucket.objects["p/shards/shard-2/_SHARD_DONE"] = _at(0)
    assert not job_runner.merge_if_last(
        _shard(2, tmp_path), PATHS, _StubClock(), {}, client=bucket
    )
    assert merges == [] and "p/_MERGE_CLAIM" not in bucket.objects


def test_the_merge_inputs_are_those_of_a_merge_job(tmp_path):
    merge = job_runner.merge_settings(_shard(2, tmp_path))
    assert (
        merge.mode,
        merge.output_prefix,
        merge.start_dates,
        merge.compare_with_main,
    ) == (
        "merge",
        "p/merged",
        "",
        True,
    )
    assert merge.work_directory == tmp_path / "shard-2" / "merge"
    job_runner.validate(merge, SHARD_ENVIRONMENT)
    assert job_runner.upload_sources(merge, job_runner.JobPaths(merge.work_directory))[
        0
    ].name == (edito_job.COMPARISON_FILE_NAME)


def test_a_failed_merge_marks_the_merge_not_the_shard(monkeypatch, tmp_path):
    bucket = _ConditionalBucket()
    for index in (1, 2):
        bucket.objects[f"p/shards/shard-{index}/_SHARD_DONE"] = _at(0)
    markers = []
    monkeypatch.setattr(edito_job, "check_destination", lambda *_: None)
    monkeypatch.setattr(
        edito_job,
        "put_marker",
        lambda bucket_name, prefix, name, message="": markers.append(name),
    )
    monkeypatch.setattr(
        job_runner,
        "_compute_and_upload",
        lambda *_: (_ for _ in ()).throw(OSError("disk full")),
    )
    settings = _shard(2, tmp_path)
    with pytest.raises(job_runner.MergeFailed) as error:
        job_runner.merge_if_last(settings, PATHS, _StubClock(), {}, client=bucket)
    assert markers == [edito_job.MERGE_FAILED]
    job_runner._mark_failed_shard(settings, "merge shards", error.value)
    assert markers == [edito_job.MERGE_FAILED]


def test_a_timeout_marks_the_shard_relaunchable_not_an_evaluation_failure(
    monkeypatch, tmp_path
):
    messages = []
    monkeypatch.setattr(
        job_runner, "_mark_shard", lambda _s, _name, message: messages.append(message)
    )
    clock = _StubClock()
    clock.computing, clock.shard_done = True, False
    error = TimeoutError("python shards.py stopped after MAX_RUNTIME_HOURS")
    job_runner._mark_failed_shard(_shard(2, tmp_path), "evaluate shard", error, clock)
    body = json.dumps({"message": messages[0]}).encode()
    assert messages[0].startswith(edito_job.TIMEOUT_FAILURE)
    assert edito_job.is_timeout_failure(body) and not edito_job.is_setup_failure(body)
    assert not edito_job.is_timeout_failure(
        json.dumps({"message": "setup: failed"}).encode()
    )


def test_a_dead_shard_has_a_stale_heartbeat_or_none_long_after_its_launch():
    bucket, now = _MarkerBucket(), 1_000_000.0
    assert edito_job.dead_shard_reason(bucket, "b", "p/s1", now, now - 600) == ""
    assert "no heartbeat" in edito_job.dead_shard_reason(
        bucket, "b", "p/s1", now, now - 4 * 3600
    )
    bucket.objects["p/s1/_SHARD_HEARTBEAT"] = _at(now - 3600)
    assert "last heartbeat 60 min ago" in edito_job.dead_shard_reason(
        bucket, "b", "p/s1", now, now - 4 * 3600
    )
    bucket.objects["p/s1/_SHARD_HEARTBEAT"] = _at(now - 60)
    assert edito_job.dead_shard_reason(bucket, "b", "p/s1", now, now - 4 * 3600) == ""


def test_a_marker_key_is_matched_exactly():
    bucket = _MarkerBucket()
    bucket.objects["p/s1/_SHARD_DONE.tmp"] = _at(0)
    assert not edito_job._key_exists(bucket, "b", "p/s1/_SHARD_DONE")


def test_a_quick_test_comparison_says_it_is_not_comparable():
    row = {
        "metric": "rmsd",
        "reference": "glorys",
        "variable": "t",
        "depth": "0",
        "lead_day": 1,
        "value": 1.0,
    }
    lines = edito_job.comparison_lines(
        {"rows": [row]}, {"rows": [row]}, "main", "the first 4 start dates"
    )
    assert any("Not comparable" in line for line in lines)
    assert not any(
        "Not comparable" in line
        for line in edito_job.comparison_lines({"rows": []}, {"rows": []}, "m")
    )


def test_the_mld_store_hits_and_misses_are_summed_into_the_summary(tmp_path):
    markers = tmp_path / "step_markers.txt"
    assert job_runner.mld_store_line(markers) == ""
    markers.write_text(
        "1.0 sub mld store 40 hits 2 misses 3.00s\n2.0 begin x 1 1\n3.0 sub mld store 5 hits 0 misses 1.00s\n"
    )
    assert job_runner.mld_store_line(markers) == "MLD store: 45 hits, 2 misses"


def test_the_memory_alert_follows_the_pod_limit(tmp_path):
    assert memory_monitor.alert_bytes(1.5, tmp_path) == 1_500_000_000
    assert (
        memory_monitor.alert_bytes(0, tmp_path) == memory_monitor.FALLBACK_ALERT_BYTES
    )
    (tmp_path / "memory.max").write_text("max\n")
    assert (
        memory_monitor.alert_bytes(0, tmp_path) == memory_monitor.FALLBACK_ALERT_BYTES
    )
    (tmp_path / "memory.max").write_text(f"{28 * 2**30}\n")
    assert memory_monitor.alert_bytes(0, tmp_path) == int(28 * 2**30 * 0.8)


def test_a_missing_main_file_is_a_visible_warning(monkeypatch, tmp_path):
    settings = _settings(CHALLENGER="glonet")
    paths = job_runner.JobPaths(tmp_path)
    paths.run.mkdir(parents=True, exist_ok=True)
    (paths.run / job_runner.scores_file_name(settings)).write_text("{}")
    monkeypatch.setattr(
        job_runner, "_main_scores_url", lambda _s: (_ for _ in ()).throw(OSError("404"))
    )
    job_runner.compare_with_main(settings, paths)
    assert (
        edito_job.NOT_COMPARED
        in (paths.run / edito_job.COMPARISON_FILE_NAME).read_text()
    )


def test_clearing_another_prefix_than_dev_says_why():
    with pytest.raises(SystemExit, match="clears only a dev/"):
        edito_job.clear_shard_output("b", "benchmark/run/glonet/shards/shard-1")
