# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
The EDITO process job after the install done by ``run-evaluation.sh``: reads the job inputs (environment variables,
described in README.md), checks them, runs the mode in stages with their timing and memory, uploads the results and
prints a summary. Never log the environment: it holds credentials.
"""

import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import re
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

import edito_job
import memory_monitor
from oceanbench.core.runtime_configuration import parse_boolean

PROCESS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_DIRECTORY = PROCESS_DIRECTORY.parent.parent
SHARDS_HELPER = PROCESS_DIRECTORY / "shards.py"
MODES = ("evaluate", "shard", "merge", "mld-store")
CHILD_UNSET_VARIABLES = ("OCEANBENCH_OUTPUT_BUCKET", "OCEANBENCH_OUTPUT_PREFIX")
STAGE_NAMES = {
    "evaluate": "oceanbench evaluate",
    "shard": "oceanbench evaluate shard",
    "merge": "merge shards",
    "mld-store": "build reference mixed layer depth store",
}
MAIN_REPORTS_URL = (
    "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/evaluation-reports"
)
MLD_STORE_CODE = (
    "import logging, sys; from oceanbench.core import mixed_layer_depth_store;"
    " logging.basicConfig(level=logging.INFO); mixed_layer_depth_store.build(open(sys.argv[1]).read())"
)


class JobInputError(ValueError):
    pass


class MergeFailed(RuntimeError):
    """The merge run by the last shard failed: its own shard is done, only the merge is marked failed."""


class LogTail:
    """Standard output that also keeps its last lines, so the heartbeat can upload the tail of the job's log."""

    def __init__(self, stream, lines: int = edito_job.LOG_TAIL_LINES):
        self.stream, self.lines, self._partial = stream, deque(maxlen=lines), ""
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        with self._lock:
            *complete, self._partial = (self._partial + text).split("\n")
            self.lines.extend(complete)
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()

    def text(self) -> str:
        with self._lock:
            return "".join(line + "\n" for line in self.lines) + self._partial

    def __getattr__(self, name):
        return getattr(self.stream, name)


def log(message: str) -> None:
    print(
        f"[{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {message}",
        flush=True,
    )


@dataclass(frozen=True)
class JobSettings:
    challenger: str = ""
    mode: str = "evaluate"
    shard_prefixes: tuple[str, ...] = ()
    start_dates: str = ""
    start_count: str = ""
    lagrangian_seeding_start_date: str = ""
    last_start_date: str = ""
    region: str = ""
    run_name: str = ""
    output_bucket: str = ""
    output_prefix: str = ""
    job_name: str = ""
    overwrite: bool = False
    print_scores: bool | None = None
    work_directory: Path = Path("/tmp/oceanbench-job")
    memory_alert_gigabytes: float = (
        0.0  # 0: a fraction of the pod memory limit (memory_monitor.alert_bytes)
    )
    mixed_layer_depth_store: str = ""
    ignored_output_bucket: str = ""
    merge_output_prefix: str = ""
    merge_start_count: str = ""
    max_runtime_hours: float = 0.0
    compare_with_main: bool = False
    commit: str = ""


def _boolean(environment: dict, name: str, default: bool) -> bool:
    return parse_boolean(name, environment.get(name), default)


def settings_from_environment(environment: dict) -> JobSettings:
    """The job inputs; ``UPLOAD=false`` clears ``OUTPUT_BUCKET``, ``PRINT_SCORES=auto`` gives None."""
    upload = _boolean(environment, "UPLOAD", True)
    bucket = environment.get("OUTPUT_BUCKET", "").strip()
    print_scores_text = environment.get("PRINT_SCORES", "auto").strip()
    return JobSettings(
        challenger=environment.get("CHALLENGER", "").strip(),
        mode=environment.get("MODE", "evaluate").strip() or "evaluate",
        shard_prefixes=tuple(
            prefix.strip().strip("/")
            for prefix in environment.get("SHARD_PREFIXES", "").split(",")
            if prefix.strip().strip("/")
        ),
        start_dates=environment.get("START_DATES", "").strip(),
        start_count=environment.get("START_COUNT", "").strip(),
        lagrangian_seeding_start_date=environment.get(
            "LAGRANGIAN_SEEDING_START_DATE", ""
        ).strip(),
        last_start_date=environment.get("LAST_START_DATE", "").strip(),
        region=environment.get("REGION", "").strip(),
        run_name=environment.get("RUN_NAME", "").strip(),
        output_bucket=bucket if upload else "",
        ignored_output_bucket="" if upload else bucket,
        output_prefix=environment.get("OUTPUT_PREFIX", "").strip().strip("/"),
        job_name=environment.get("JOB_NAME", "").strip(),
        overwrite=_boolean(environment, "OVERWRITE", False),
        print_scores=(
            None
            if print_scores_text.lower() in ("", "auto")
            else parse_boolean("PRINT_SCORES", print_scores_text, False)
        ),
        work_directory=Path(environment.get("WORK_DIR") or "/tmp/oceanbench-job"),
        memory_alert_gigabytes=float(environment.get("MEMORY_ALERT_GB") or 0),
        mixed_layer_depth_store=environment.get("OCEANBENCH_MLD_STORE", "").strip(),
        merge_output_prefix=environment.get("MERGE_OUTPUT_PREFIX", "")
        .strip()
        .strip("/"),
        merge_start_count=environment.get("MERGE_START_COUNT", "").strip(),
        max_runtime_hours=float(environment.get("MAX_RUNTIME_HOURS") or 0),
        compare_with_main=_boolean(environment, "COMPARE_WITH_MAIN", False),
        commit=environment.get("COMMIT", "").strip(),
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise JobInputError(message)


def validate(settings: JobSettings, environment: dict) -> None:
    """Refuse inconsistent inputs before anything is computed."""
    _require(
        bool(settings.challenger),
        "CHALLENGER is not set (for example glonet or an https URL)",
    )
    _require(
        not (settings.start_dates and settings.start_count),
        "set START_DATES or START_COUNT, not both",
    )
    _require(
        settings.mode in MODES,
        f"MODE is one of {', '.join(MODES)}, not {settings.mode}",
    )
    if settings.mode == "shard":
        _require(
            bool(settings.lagrangian_seeding_start_date),
            "MODE=shard needs LAGRANGIAN_SEEDING_START_DATE",
        )
        _require(bool(settings.last_start_date), "MODE=shard needs LAST_START_DATE")
    if settings.mode == "merge":
        _require(
            bool(settings.shard_prefixes), f"MODE={settings.mode} needs SHARD_PREFIXES"
        )
        _require(
            bool(settings.output_bucket),
            f"MODE={settings.mode} reads the shards from OUTPUT_BUCKET: it needs the upload",
        )
    if settings.mode == "mld-store":
        _require(
            bool(settings.mixed_layer_depth_store),
            "MODE=mld-store needs OCEANBENCH_MLD_STORE",
        )
        _require(
            settings.region.lower() in ("", "global"),
            f"MODE=mld-store builds the global store, not REGION={settings.region}",
        )
    if settings.mode == "shard" and settings.shard_prefixes:
        _require(
            bool(settings.output_bucket),
            "MODE=shard with SHARD_PREFIXES reads its siblings: it needs the upload",
        )
        _require(
            bool(settings.merge_output_prefix),
            "MODE=shard with SHARD_PREFIXES needs MERGE_OUTPUT_PREFIX",
        )
        _require(
            settings.output_prefix.strip("/") in settings.shard_prefixes,
            "MODE=shard with SHARD_PREFIXES: OUTPUT_PREFIX must be one of them",
        )
    _require(
        not (settings.merge_output_prefix or settings.merge_start_count)
        or settings.mode == "shard",
        "MERGE_OUTPUT_PREFIX and MERGE_START_COUNT are only for MODE=shard",
    )
    _require(
        not settings.compare_with_main
        or settings.mode in ("evaluate", "merge")
        or (settings.mode == "shard" and bool(settings.shard_prefixes)),
        "COMPARE_WITH_MAIN=true needs MODE=evaluate, MODE=merge or MODE=shard with SHARD_PREFIXES",
    )
    if settings.output_bucket:
        _require(
            bool(settings.output_prefix),
            "OUTPUT_PREFIX is not set: the job never writes at the root of a bucket",
        )
        _require(
            bool(
                environment.get("AWS_S3_ENDPOINT")
                or environment.get("BOTO3_ENDPOINT_URL")
            )
            and bool(environment.get("AWS_ACCESS_KEY_ID")),
            "OUTPUT_BUCKET is set but the S3 variables are missing: enable S3 in the job form",
        )


@dataclass(frozen=True)
class JobPaths:
    work: Path

    @property
    def monitor(self) -> Path:
        return self.work / "monitor"

    @property
    def run(self) -> Path:
        return self.work / "run"

    @property
    def challenger_directory(self) -> Path:
        return self.work / "challenger"

    @property
    def shards(self) -> Path:
        return self.work / "shards"

    @property
    def merge_inputs(self) -> Path:
        return self.run / "merge-inputs"

    @property
    def memory_csv(self) -> Path:
        return self.monitor / "memory.csv"

    @property
    def pip_freeze(self) -> Path:
        """The installed versions, written by run-evaluation.sh after the install."""
        return self.work / "pip-freeze.txt"

    @property
    def step_markers(self) -> Path:
        return self.monitor / "step_markers.txt"


def challenger_source(challenger: str, repository: Path = REPOSITORY_DIRECTORY) -> str:
    if challenger.startswith(("http://", "https://", "/")):
        return challenger
    if challenger.endswith(".py"):
        return str(repository / challenger)
    return str(repository / "challenger_datasets" / f"{challenger}.py")


def challenger_name(settings: JobSettings) -> str:
    return settings.run_name or Path(settings.challenger.rsplit("/", 1)[-1]).stem


def scores_file_name(settings: JobSettings) -> str:
    return f"{challenger_name(settings)}.{(settings.region or 'global').lower()}.scores.json"


def _region_arguments(settings: JobSettings) -> list[str]:
    return ["--region", settings.region] if settings.region else []


def main_command(
    settings: JobSettings,
    paths: JobPaths,
    challenger_file: Path,
    shard_directories: list[Path],
) -> list[str]:
    """The command line of the mode."""
    python = [sys.executable]
    if settings.mode == "shard":
        return python + [
            str(SHARDS_HELPER),
            "evaluate-shard",
            str(challenger_file),
            "--output-dir",
            str(paths.run),
            "--lagrangian-seeding-start-date",
            settings.lagrangian_seeding_start_date,
            "--last-start-date",
            settings.last_start_date,
            "--step-markers",
            str(paths.step_markers),
            *_region_arguments(settings),
        ]
    if settings.mode == "merge":
        return python + [
            str(SHARDS_HELPER),
            "merge",
            str(challenger_file),
            *map(str, shard_directories),
            "--output-dir",
            str(paths.run),
            *_region_arguments(settings),
        ]
    if settings.mode == "mld-store":
        return python + ["-c", MLD_STORE_CODE, str(challenger_file)]
    return [
        "oceanbench",
        "evaluate",
        str(challenger_file),
        "--max-workers",
        "1",
        *_region_arguments(settings),
    ]


def upload_sources(settings: JobSettings, paths: JobPaths) -> list[Path]:
    """What the mode uploads under ``OUTPUT_PREFIX``; nothing for ``mld-store``, which writes its own store."""
    if not settings.output_bucket or settings.mode == "mld-store":
        return []
    comparison = (
        [paths.run / edito_job.COMPARISON_FILE_NAME]
        if settings.compare_with_main and settings.mode != "shard"
        else []
    )
    scores = comparison + [paths.run / scores_file_name(settings)]
    shard = (
        [paths.merge_inputs, paths.memory_csv, paths.step_markers]
        if settings.mode == "shard"
        else []
    )
    return scores + shard


def should_print_scores(settings: JobSettings) -> bool:
    return (
        not settings.output_bucket
        if settings.print_scores is None
        else settings.print_scores
    )


def repository_commit(repository: Path = REPOSITORY_DIRECTORY) -> str:
    try:
        return subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={repository}",
                "-C",
                str(repository),
                "rev-parse",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def check_commit(
    settings: JobSettings, repository: Path = REPOSITORY_DIRECTORY
) -> None:
    """Refuse to run code other than the commit the workflow asked for (``COMMIT``): the job clones a branch, which
    may have moved since the launch."""
    if settings.commit:
        head = repository_commit(repository)
        _require(
            head == settings.commit,
            f"COMMIT={settings.commit} but the cloned repository is at {head}",
        )


def child_environment(environment: dict, settings: JobSettings) -> dict:
    """The environment of the computing commands: start dates as OceanBench variables, unbuffered output."""
    child = {
        key: value
        for key, value in environment.items()
        if key not in CHILD_UNSET_VARIABLES
    }
    return {
        **child,
        "OCEANBENCH_START_DATES": settings.start_dates,
        "OCEANBENCH_START_COUNT": settings.start_count,
        "PYTHONUNBUFFERED": "1",
    }


def run_with_timestamps(
    command: list[str],
    directory: Path,
    environment: dict,
    timeout_seconds: float | None = None,
) -> None:
    """Run a command, each line of its output prefixed with the UTC time; raise on a non-zero exit, and kill it after
    ``timeout_seconds`` when given."""
    process = subprocess.Popen(
        command,
        cwd=directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    timed_out = threading.Event()

    def _stop() -> None:
        # The whole process group: dask workers and other children would keep the output pipe open otherwise.
        timed_out.set()
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    watchdog = (
        threading.Timer(max(timeout_seconds, 0), _stop)
        if timeout_seconds is not None
        else None
    )
    if watchdog:
        watchdog.start()
    try:
        for line in process.stdout:
            print(
                f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {line.rstrip(chr(10))}",
                flush=True,
            )
        returncode = process.wait()
    finally:
        if watchdog:
            watchdog.cancel()
    if timed_out.is_set():
        raise TimeoutError(f"{' '.join(command[:2])} stopped after MAX_RUNTIME_HOURS")
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, command[:2])


def _free_disk(path: Path) -> str:
    return f"{shutil.disk_usage(path).free / 1e9:.1f} GB"


@dataclass
class StageClock:
    """Times the stages of the job and logs the memory peaks of each."""

    monitor: memory_monitor.MemoryMonitor
    disk_path: Path
    current: str = "setup"
    job_start: float = field(default_factory=time.time)
    durations: list[tuple[str, int]] = field(default_factory=list)
    shard_done: bool = False
    computing: bool = False

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self.current = name
        self.monitor.start_stage()
        start = time.monotonic()
        log(f"=== begin stage: {name}")
        yield
        self.monitor.sample()
        seconds = round(time.monotonic() - start)
        self.durations.append((name, seconds))
        log(
            f"=== end stage: {name} after {seconds} s; peak in stage: {self.monitor.stage_peak().text()};"
            f" peak in job: {self.monitor.job_peak().text()}; free disk {_free_disk(self.disk_path)}"
        )


def _start_dates_label(settings: JobSettings) -> str:
    if settings.start_dates:
        return settings.start_dates
    return f"first {settings.start_count}" if settings.start_count else "all"


def mld_store_line(step_markers: Path) -> str:
    """The mixed layer depth store hits and misses summed from the step markers, empty when the store was not used."""
    hits = misses = 0
    found = False
    text = step_markers.read_text() if step_markers.is_file() else ""
    for match in re.finditer(r" sub mld store ([0-9]+) hits ([0-9]+) misses ", text):
        found = True
        hits, misses = hits + int(match.group(1)), misses + int(match.group(2))
    return f"MLD store: {hits} hits, {misses} misses" if found else ""


def summary_lines(
    settings: JobSettings,
    durations: list[tuple[str, int]],
    total_seconds: int,
    job_peak: memory_monitor.MemoryPeak,
    kernel_peak: int | None,
    commit: str,
    mld_store: str = "",
) -> list[str]:
    return [
        "BEGIN JOB SUMMARY",
        f"challenger: {challenger_name(settings)}; mode: {settings.mode}; start dates: {_start_dates_label(settings)};"
        f" commit: {commit}",
        "wall time per stage (s):",
        *[f"    {seconds}\t{name}" for name, seconds in durations],
        f"total wall time: {total_seconds} s",
        memory_monitor.summary_line(job_peak, kernel_peak),
        *([mld_store] if mld_store else []),
        "END JOB SUMMARY",
    ]


def _log_oceanbench() -> None:
    import oceanbench

    log(f"oceanbench {oceanbench.__version__} from {oceanbench.__file__}")


def _log_resources(work_directory: Path) -> None:
    usable = edito_job._cgroup_cpu_limit() or os.cpu_count()
    log(
        f"usable CPUs: {usable}; memory in use: {memory_monitor.gigabytes(memory_monitor.read_sample().usage_bytes)};"
        f" free disk in {work_directory}: {_free_disk(work_directory)}"
    )


def _log_inputs(settings: JobSettings, environment: dict) -> None:
    if settings.ignored_output_bucket:
        log(
            "UPLOAD=false: OUTPUT_BUCKET is ignored, nothing is read from or written to S3"
        )
    log(f"mode: {settings.mode}; shards: {','.join(settings.shard_prefixes) or 'none'}")
    log(
        f"challenger: {settings.challenger} ({challenger_source(settings.challenger)}),"
        f" name: {challenger_name(settings)}"
    )
    log(
        f"start dates: {settings.start_dates or 'all'}; start count: {settings.start_count or 'all'};"
        f" region: {settings.region or 'global'}"
    )
    destination = (
        f"s3://{settings.output_bucket}/{settings.output_prefix}/"
        if settings.output_bucket
        else "none"
    )
    log(f"output: {destination}; overwrite: {settings.overwrite}")
    log(
        f"Copernicus Marine credentials: {'set' if environment.get('COPERNICUSMARINE_SERVICE_USERNAME') else 'not set'}"
    )
    threads = (
        "DASK_NUM_WORKERS",
        "DASK_SCHEDULER",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    )
    log(" ".join(f"{name}={environment.get(name, 'unset')}" for name in threads))
    log(f"repository: {REPOSITORY_DIRECTORY} at commit {repository_commit()}")
    if not settings.output_bucket:
        log(
            f"no upload: the results stay in {settings.work_directory}; the scores are printed to the log at the end"
        )


def _fetch_shards(settings: JobSettings, paths: JobPaths) -> list[Path]:
    directories = [
        paths.shards / str(index)
        for index in range(1, len(settings.shard_prefixes) + 1)
    ]
    for prefix, directory in zip(settings.shard_prefixes, directories):
        edito_job.download_shard(settings.output_bucket, prefix, directory)
    return directories


def _main_scores_url(settings: JobSettings) -> tuple[str, str]:
    """The published scores file of the same challenger and region in the default version of main, and its label."""
    with urllib.request.urlopen(
        f"{MAIN_REPORTS_URL}/index.json", timeout=60
    ) as response:
        version = json.load(response)["default"]
    return (
        f"{MAIN_REPORTS_URL}/{version}/{scores_file_name(settings)}",
        f"published scores of version {version}",
    )


def _partial_label(settings: JobSettings) -> str:
    """The start dates of a run that scores part of the year (quick test), empty for a full year."""
    if settings.start_dates:
        return f"{len(settings.start_dates.split(','))} start dates"
    return (
        f"the first {settings.start_count} start dates" if settings.start_count else ""
    )


NOT_COMPARED = edito_job.NOT_COMPARED


def compare_with_main(settings: JobSettings, paths: JobPaths) -> None:
    """Write and log the comparison of the scores with those published by main; a missing main file is written as a
    ``NOT_COMPARED`` warning, which the report lists apart."""
    ours = json.loads((paths.run / scores_file_name(settings)).read_text())
    try:
        url, label = _main_scores_url(settings)
        with urllib.request.urlopen(url, timeout=120) as response:
            lines = edito_job.comparison_lines(
                ours, json.load(response), f"{label} ({url})", _partial_label(settings)
            )
    except (OSError, ValueError, KeyError) as error:
        lines = [
            f"### {challenger_name(settings)} compared with main",
            "",
            f"{NOT_COMPARED}: no published scores of main ({error})",
        ]
    text = "\n".join(lines) + "\n"
    (paths.run / edito_job.COMPARISON_FILE_NAME).write_text(text)
    print(
        "BEGIN COMPARISON WITH MAIN\n" + text + "END COMPARISON WITH MAIN", flush=True
    )


def _remaining_seconds(settings: JobSettings, job_start: float) -> float | None:
    return (
        settings.max_runtime_hours * 3600 - (time.time() - job_start)
        if settings.max_runtime_hours
        else None
    )


def _mark_shard(settings: JobSettings, name: str, message: str = "") -> None:
    if settings.mode == "shard" and settings.output_bucket:
        edito_job.put_marker(
            settings.output_bucket, settings.output_prefix, name, message
        )


def _last_line(path: Path) -> str:
    try:
        lines = path.read_text(errors="replace").strip().splitlines()
    except OSError:
        return ""
    return lines[-1].replace("\t", " ") if lines else ""


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        return b""


def upload_diagnostics(
    settings: JobSettings,
    paths: JobPaths,
    stage: str,
    peak_bytes: int,
    history: list[str],
    client=None,
) -> None:
    """Write the memory samples, step markers, log tail, heartbeat history and installed versions (pip freeze)
    of this attempt under the shard's
    ``diagnostics/<job name>/`` folder, one small PUT each, so each attempt keeps its own.
    """
    history.append(
        edito_job.heartbeat_line(
            time.time(),
            settings.job_name,
            stage,
            _last_line(paths.step_markers),
            peak_bytes,
        )
    )
    tail = sys.stdout.text() if isinstance(sys.stdout, LogTail) else ""
    edito_job.put_diagnostics(
        client or edito_job._s3_client(),
        settings.output_bucket,
        settings.output_prefix,
        settings.job_name or "job",
        {
            "memory.csv": _read_bytes(paths.memory_csv),
            "step_markers.txt": _read_bytes(paths.step_markers),
            "log-tail.txt": tail.encode(errors="replace"),
            "heartbeat.txt": "".join(history).encode(),
            "pip-freeze.txt": _read_bytes(paths.pip_freeze),
        },
    )


@contextmanager
def _heartbeat(
    settings: JobSettings, paths: JobPaths | None = None, clock=None
) -> Iterator[None]:
    """While a job runs, rewrite its heartbeat marker every few minutes: ``launch.py report`` takes a shard whose
    heartbeat stopped for a dead one (killed before it could write the failed marker) and suggests ``resume``, and the
    watch tells a dead merge or evaluate job from a live one by it. Each beat also uploads the diagnostics of the
    attempt, so a job killed mid-run leaves its last step and memory. A merge or evaluate job writes both under
    ``<output prefix>-heartbeat`` (``edito_job.heartbeat_prefix``), so that its output folder holds only results.
    """
    if (
        settings.mode not in ("shard", "merge", "evaluate")
        or not settings.output_bucket
    ):
        yield
        return
    settings = replace(
        settings,
        output_prefix=edito_job.heartbeat_prefix(settings.mode, settings.output_prefix),
    )
    stop = threading.Event()
    history: list[str] = []

    def beat() -> None:
        while True:
            try:
                edito_job.put_marker(
                    settings.output_bucket,
                    settings.output_prefix,
                    edito_job.HEARTBEAT_MARKER,
                    settings.job_name,
                    quiet=True,
                )
            except Exception as error:
                log(f"could not write the heartbeat: {type(error).__name__}")
            if paths is not None:
                try:
                    peak = (
                        clock.monitor.job_peak().usage_bytes if clock is not None else 0
                    )
                    upload_diagnostics(
                        settings, paths, getattr(clock, "current", ""), peak, history
                    )
                except Exception as error:
                    log(f"could not write the diagnostics: {type(error).__name__}")
            if stop.wait(edito_job.HEARTBEAT_MINUTES * 60):
                return

    thread = threading.Thread(target=beat, name="shard-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    except BaseException as error:
        log(f"failed: {type(error).__name__}: {error}")
        raise
    finally:
        stop.set()
        thread.join(timeout=30)
        # A last upload, before any failed marker: the log tail then ends with the traceback of the failure.
        if paths is not None:
            try:
                peak = clock.monitor.job_peak().usage_bytes if clock is not None else 0
                upload_diagnostics(
                    settings, paths, getattr(clock, "current", ""), peak, history
                )
            except Exception as error:
                log(f"could not write the final diagnostics: {type(error).__name__}")


def _run_job(
    settings: JobSettings, paths: JobPaths, clock: StageClock, environment: dict
) -> None:
    if settings.output_bucket and settings.mode != "mld-store":
        with clock.stage("check S3 destination"):
            edito_job.check_destination(
                settings.output_bucket, settings.output_prefix, settings.overwrite
            )
    if settings.mode == "merge":
        commits = edito_job.shard_commits(
            edito_job._s3_client(),
            settings.output_bucket,
            list(settings.shard_prefixes),
        )
        _require(
            len(set(commits.values())) <= 1,
            f"the shards were built from different commits: {commits}",
        )
    if settings.mode == "shard" and settings.output_bucket:
        edito_job.clear_shard_output(
            settings.output_bucket, settings.output_prefix, settings.job_name
        )
    clock.computing = True
    with _heartbeat(settings, paths, clock):
        _compute_and_upload(settings, paths, clock, environment)
    _mark_shard(settings, edito_job.DONE_MARKER, settings.commit)
    clock.shard_done = True
    if settings.mode == "shard" and settings.shard_prefixes:
        merge_if_last(settings, paths, clock, environment)


def merge_settings(settings: JobSettings) -> JobSettings:
    """The inputs of the merge that the last shard runs: those of a ``MODE=merge`` job over the same shards."""
    return replace(
        settings,
        mode="merge",
        output_prefix=settings.merge_output_prefix,
        start_dates="",
        start_count=settings.merge_start_count,
        lagrangian_seeding_start_date="",
        last_start_date="",
        merge_output_prefix="",
        merge_start_count="",
        work_directory=settings.work_directory / "merge",
    )


def challenger_prefix(settings: JobSettings) -> str:
    """Where the merge claim and the merge failed marker live: the parent of ``MERGE_OUTPUT_PREFIX``."""
    return str(PurePosixPath(settings.merge_output_prefix).parent)


def merge_if_last(
    settings: JobSettings,
    paths: JobPaths,
    clock: StageClock,
    environment: dict,
    client=None,
) -> bool:
    """After its done marker, merge the shards when every sibling is done and this job wins the merge claim.

    Each shard writes its done marker before it reads the others, so the last one to finish sees them all done; when
    several finish together, the conditional write of ``_MERGE_CLAIM`` lets exactly one merge. A failed sibling means
    no merge. A failed merge writes ``_MERGE_FAILED`` next to the claim; ``MODE=merge`` by hand retries it.
    """
    client = client or edito_job._s3_client()
    with clock.stage("check sibling shards"):
        states = edito_job.shard_states(
            client, settings.output_bucket, list(settings.shard_prefixes)
        )
        failed = [prefix for prefix, state in states.items() if state == "failed"]
        running = [prefix for prefix, state in states.items() if state == "running"]
        if failed or running:
            log(
                f"no merge here: {len(failed)} shard(s) failed, {len(running)} still running or queued"
            )
            return False
        commits = edito_job.shard_commits(
            client, settings.output_bucket, list(settings.shard_prefixes)
        )
        if len(set(commits.values())) > 1:
            raise MergeFailed(
                f"the shards were built from different commits, no merge: {commits}"
            )
        claim_key = f"{challenger_prefix(settings)}/{edito_job.MERGE_CLAIM}"
        if not edito_job.claim_once(
            client, settings.output_bucket, claim_key, settings.output_prefix
        ):
            log(
                f"every shard is done; another shard holds s3://{settings.output_bucket}/{claim_key} and merges"
            )
            return False
        log(
            f"every shard is done and this job won s3://{settings.output_bucket}/{claim_key}: merging"
        )
    merge = merge_settings(settings)
    merge_paths = JobPaths(merge.work_directory)
    for directory in (merge_paths.run, merge_paths.challenger_directory):
        directory.mkdir(parents=True, exist_ok=True)
    try:
        with clock.stage("check S3 destination of the merge"):
            edito_job.check_destination(
                merge.output_bucket, merge.output_prefix, merge.overwrite
            )
        with _heartbeat(merge, merge_paths, clock):
            _compute_and_upload(merge, merge_paths, clock, environment)
    except (Exception, SystemExit) as error:
        try:
            edito_job.put_marker(
                settings.output_bucket,
                challenger_prefix(settings),
                edito_job.MERGE_FAILED,
                f"{_failure_prefix(error, merge_stage=clock.current)}failed in stage {clock.current}:"
                f" {type(error).__name__}",
            )
        except Exception as marker_error:
            log(
                f"could not write the merge failed marker: {type(marker_error).__name__}"
            )
        raise MergeFailed(f"merge failed in stage {clock.current}: {error}") from error
    return True


def _compute_and_upload(
    settings: JobSettings, paths: JobPaths, clock: StageClock, environment: dict
) -> None:
    challenger_file = paths.challenger_directory / f"{challenger_name(settings)}.py"
    with clock.stage("prepare challenger"):
        edito_job.write_challenger(
            challenger_source(settings.challenger), challenger_file
        )
        log(f"challenger file: {challenger_file}")
        print(
            "\n".join(
                f"    {line}" for line in challenger_file.read_text().splitlines()
            ),
            flush=True,
        )
    shard_directories = []
    if settings.mode == "merge":
        with clock.stage("fetch shards"):
            shard_directories = _fetch_shards(settings, paths)
    command = main_command(settings, paths, challenger_file, shard_directories)
    with clock.stage(STAGE_NAMES[settings.mode]):
        log(f"command: {' '.join(command)}")
        run_with_timestamps(
            command,
            paths.run,
            child_environment(environment, settings),
            _remaining_seconds(
                settings,
                float(
                    environment.get("OCEANBENCH_JOB_START_SECONDS") or clock.job_start
                ),
            ),
        )
    if settings.compare_with_main and settings.mode != "shard":
        with clock.stage("compare with main"):
            compare_with_main(settings, paths)
    sources = upload_sources(settings, paths)
    if sources:
        with clock.stage("upload results"):
            edito_job.upload(
                settings.output_bucket, settings.output_prefix, list(map(str, sources))
            )
            log(f"results in s3://{settings.output_bucket}/{settings.output_prefix}/")


# Local file errors are deterministic, not setup failures worth a relaunch.
LOCAL_FILE_ERRORS = (
    FileNotFoundError,
    PermissionError,
    IsADirectoryError,
    NotADirectoryError,
    FileExistsError,
)
# The stages of a merge before its computation, where a network or S3 error is a setup failure.
MERGE_SETUP_STAGES = (
    "check S3 destination of the merge",
    "prepare challenger",
    "fetch shards",
)


def _setup_failure(error: BaseException, clock=None) -> bool:
    """A network or S3 error before the computation began: maybe transient, so the watch may relaunch the job (twice
    at most, and not when the same message repeats)."""
    if isinstance(error, (TimeoutError, *LOCAL_FILE_ERRORS)) or (
        clock is not None and clock.computing
    ):
        return False
    return isinstance(error, (OSError, ConnectionError)) or type(
        error
    ).__module__.startswith(("botocore", "boto3"))


def _failure_prefix(
    error: BaseException, clock=None, merge_stage: str | None = None
) -> str:
    """The prefix of a failed marker: ``edito_job.TIMEOUT_FAILURE`` for a stop at MAX_RUNTIME_HOURS,
    ``edito_job.SETUP_FAILURE`` for a setup failure (for a merge run by the last shard: an error of the kind in one
    of ``MERGE_SETUP_STAGES``), else ''."""
    if isinstance(error, TimeoutError):
        return edito_job.TIMEOUT_FAILURE
    if merge_stage is not None:
        cause = error.__cause__ or error
        return (
            edito_job.SETUP_FAILURE
            if merge_stage in MERGE_SETUP_STAGES
            and _setup_failure(cause)
            and not isinstance(cause, TimeoutError)
            else ""
        )
    return edito_job.SETUP_FAILURE if _setup_failure(error, clock) else ""


def _mark_failed_shard(
    settings: JobSettings, stage: str, error: BaseException, clock=None
) -> None:
    """Tell the sibling shards and report; not when the destination check refused, since the prefix belongs to another
    run, nor when the shard was already done (merge failed or an S3 error while checking the siblings). A setup
    failure is marked as such (``edito_job.SETUP_FAILURE``, relaunched by the watch twice at most), and a stop at
    MAX_RUNTIME_HOURS as a timeout (``edito_job.TIMEOUT_FAILURE``, reported, not relaunched at the same size).
    A ``MODE=merge`` job that fails writes ``_MERGE_FAILED``
    next to the merge claim, as the merge run by the last shard does."""
    if (
        stage == "check S3 destination"
        or isinstance(error, MergeFailed)
        or (clock is not None and clock.shard_done)
    ):
        return
    setup = _failure_prefix(error, clock)
    if setup == edito_job.TIMEOUT_FAILURE:
        log(
            "TIMEOUT: stopped at MAX_RUNTIME_HOURS; not relaunched at this size, rerun with more shards"
        )
    message = f"{setup}failed in stage {stage}: {type(error).__name__}"
    try:
        if settings.mode == "merge" and settings.output_bucket:
            parent = str(PurePosixPath(settings.output_prefix).parent)
            edito_job.put_marker(
                settings.output_bucket, parent, edito_job.MERGE_FAILED, message
            )
        else:
            _mark_shard(settings, edito_job.FAILED_MARKER, message)
    except Exception as marker_error:
        log(f"could not write the failed marker: {type(marker_error).__name__}")


def main(
    environment: dict = os.environ, print_line: Callable[[str], None] = print
) -> int:
    job_start = float(environment.get("OCEANBENCH_JOB_START_SECONDS") or time.time())
    try:
        settings = settings_from_environment(environment)
    except (Exception, SystemExit) as error:
        log(f"FAILED reading the job inputs: {error}")
        return 1
    paths = JobPaths(settings.work_directory)
    for directory in (paths.monitor, paths.run, paths.challenger_directory):
        directory.mkdir(parents=True, exist_ok=True)
    alert_bytes = memory_monitor.alert_bytes(settings.memory_alert_gigabytes)
    log(
        f"memory alert above {memory_monitor.gigabytes(alert_bytes)} of anonymous memory"
    )
    with memory_monitor.MemoryMonitor(paths.memory_csv, log, alert_bytes) as monitor:
        clock = StageClock(
            monitor,
            paths.work,
            job_start=job_start,
            durations=[("install", round(time.time() - job_start))],
        )
        try:
            _log_resources(paths.work)
            validate(settings, environment)
            check_commit(settings)
            _log_inputs(settings, environment)
            _log_oceanbench()
            _run_job(settings, paths, clock, environment)
        except (Exception, SystemExit) as error:
            log(
                f"FAILED in stage '{clock.current}' after {round(time.time() - job_start)} s: {error}"
            )
            _mark_failed_shard(settings, clock.current, error, clock)
            if paths.step_markers.is_file():
                print_line(f"step markers (also in {paths.step_markers}):")
                print_line(paths.step_markers.read_text().rstrip("\n"))
            return 1
    _log_resources(paths.work)
    for line in summary_lines(
        settings,
        clock.durations,
        round(time.time() - job_start),
        monitor.job_peak(),
        memory_monitor.kernel_peak_bytes(),
        repository_commit(),
        mld_store_line(paths.step_markers),
    ):
        print_line(line)
    scores = paths.run / scores_file_name(settings)
    if should_print_scores(settings) and scores.is_file():
        edito_job.print_scores(scores)
    log(
        f"Job finished after {round(time.time() - job_start)} s; memory samples in {paths.memory_csv}"
    )
    return 0


if __name__ == "__main__":
    sys.stdout = LogTail(sys.stdout)
    sys.exit(main())
