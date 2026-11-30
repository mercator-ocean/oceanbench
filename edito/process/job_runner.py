# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
The EDITO process job after the install done by ``run-evaluation.sh``: reads the job inputs (environment variables,
described in README.md), checks them, runs the mode in stages with their timing and memory, uploads the results and
prints a summary. Never log the environment: it holds credentials.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import edito_job
import memory_monitor
from oceanbench.core.runtime_configuration import parse_boolean

PROCESS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_DIRECTORY = PROCESS_DIRECTORY.parent.parent
SHARDS_HELPER = PROCESS_DIRECTORY / "shards.py"
MODES = ("evaluate", "shard", "merge", "eddy", "eddy-merge", "mld-store")
CHILD_UNSET_VARIABLES = ("OCEANBENCH_OUTPUT_BUCKET", "OCEANBENCH_OUTPUT_PREFIX", "OCEANBENCH_VIEWER_ARTIFACTS_DIR")
STAGE_NAMES = {
    "evaluate": "oceanbench evaluate",
    "shard": "oceanbench evaluate shard",
    "merge": "merge shards",
    "eddy": "eddy census",
    "eddy-merge": "merge eddy census",
    "mld-store": "build reference mixed layer depth store",
}
MAIN_REPORTS_URL = "https://s3.waw3-1.cloudferro.com/oceanbench-bucket/public/evaluation-reports"
MLD_STORE_CODE = (
    "import logging, sys; from oceanbench.core import mixed_layer_depth_store;"
    " logging.basicConfig(level=logging.INFO); mixed_layer_depth_store.build(open(sys.argv[1]).read())"
)


class JobInputError(ValueError):
    pass


def log(message: str) -> None:
    print(f"[{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}] {message}", flush=True)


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
    viewer: bool = True
    viewer_only: bool = False
    scores_file: str = ""
    output_bucket: str = ""
    output_prefix: str = ""
    overwrite: bool = False
    print_scores: bool | None = None
    work_directory: Path = Path("/tmp/oceanbench-job")
    memory_alert_gigabytes: float = 20.0
    py_eddy_tracker_spec: str = ""
    mixed_layer_depth_store: str = ""
    ignored_output_bucket: str = ""
    wait_for_shards_hours: float = 0.0
    max_runtime_hours: float = 0.0
    compare_with_main: bool = False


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
            prefix.strip() for prefix in environment.get("SHARD_PREFIXES", "").split(",") if prefix.strip()
        ),
        start_dates=environment.get("START_DATES", "").strip(),
        start_count=environment.get("START_COUNT", "").strip(),
        lagrangian_seeding_start_date=environment.get("LAGRANGIAN_SEEDING_START_DATE", "").strip(),
        last_start_date=environment.get("LAST_START_DATE", "").strip(),
        region=environment.get("REGION", "").strip(),
        run_name=environment.get("RUN_NAME", "").strip(),
        viewer=_boolean(environment, "VIEWER", True),
        viewer_only=_boolean(environment, "VIEWER_ONLY", False),
        scores_file=environment.get("SCORES_FILE", "").strip(),
        output_bucket=bucket if upload else "",
        ignored_output_bucket="" if upload else bucket,
        output_prefix=environment.get("OUTPUT_PREFIX", "").strip(),
        overwrite=_boolean(environment, "OVERWRITE", False),
        print_scores=(
            None
            if print_scores_text.lower() in ("", "auto")
            else parse_boolean("PRINT_SCORES", print_scores_text, False)
        ),
        work_directory=Path(environment.get("WORK_DIR") or "/tmp/oceanbench-job"),
        memory_alert_gigabytes=float(environment.get("MEMORY_ALERT_GB") or 20),
        py_eddy_tracker_spec=environment.get("OCEANBENCH_PY_EDDY_TRACKER_SPEC", "").strip(),
        mixed_layer_depth_store=environment.get("OCEANBENCH_MLD_STORE", "").strip(),
        wait_for_shards_hours=float(environment.get("WAIT_FOR_SHARDS_HOURS") or 0),
        max_runtime_hours=float(environment.get("MAX_RUNTIME_HOURS") or 0),
        compare_with_main=_boolean(environment, "COMPARE_WITH_MAIN", False),
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise JobInputError(message)


def validate(settings: JobSettings, environment: dict) -> None:
    """Refuse inconsistent inputs before anything is computed."""
    _require(bool(settings.challenger), "CHALLENGER is not set (for example glonet or an https URL)")
    _require(not (settings.start_dates and settings.start_count), "set START_DATES or START_COUNT, not both")
    _require(settings.mode in MODES, f"MODE is one of {', '.join(MODES)}, not {settings.mode}")
    if settings.mode in ("shard", "eddy", "eddy-merge"):
        _require(settings.viewer, f"MODE={settings.mode} needs VIEWER=true")
    if settings.mode in ("shard", "merge", "eddy", "eddy-merge"):
        _require(not settings.viewer_only, f"MODE={settings.mode} does not take VIEWER_ONLY")
    if settings.mode == "shard":
        _require(bool(settings.lagrangian_seeding_start_date), "MODE=shard needs LAGRANGIAN_SEEDING_START_DATE")
        _require(bool(settings.last_start_date), "MODE=shard needs LAST_START_DATE")
    if settings.mode in ("merge", "eddy-merge"):
        _require(bool(settings.shard_prefixes), f"MODE={settings.mode} needs SHARD_PREFIXES")
        _require(
            bool(settings.output_bucket),
            f"MODE={settings.mode} reads the shards from OUTPUT_BUCKET: it needs the upload",
        )
    if settings.mode == "mld-store":
        _require(bool(settings.mixed_layer_depth_store), "MODE=mld-store needs OCEANBENCH_MLD_STORE")
        _require(
            settings.region.lower() in ("", "global"),
            f"MODE=mld-store builds the global store, not REGION={settings.region}",
        )
    _require(not settings.viewer_only or settings.viewer, "VIEWER_ONLY=true needs VIEWER=true")
    _require(
        not settings.wait_for_shards_hours or settings.mode in ("merge", "eddy-merge"),
        "WAIT_FOR_SHARDS_HOURS is only for MODE=merge or MODE=eddy-merge",
    )
    _require(
        not settings.compare_with_main or (settings.mode in ("evaluate", "merge") and not settings.viewer_only),
        "COMPARE_WITH_MAIN=true needs MODE=evaluate or MODE=merge and a scores file",
    )
    if settings.output_bucket:
        _require(bool(settings.output_prefix), "OUTPUT_PREFIX is not set: the job never writes at the root of a bucket")
        _require(
            bool(environment.get("AWS_S3_ENDPOINT") or environment.get("BOTO3_ENDPOINT_URL"))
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
    def viewer(self) -> Path:
        return self.work / "viewer"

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
    return f"{challenger_name(settings)}.{settings.region or 'global'}.scores.json"


def _region_arguments(settings: JobSettings) -> list[str]:
    return ["--region", settings.region] if settings.region else []


def main_command(
    settings: JobSettings, paths: JobPaths, challenger_file: Path, shard_directories: list[Path]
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
            "--viewer-artifacts-dir",
            str(paths.viewer),
            "--lagrangian-seeding-start-date",
            settings.lagrangian_seeding_start_date,
            "--last-start-date",
            settings.last_start_date,
            "--step-markers",
            str(paths.step_markers),
            *_region_arguments(settings),
        ]
    if settings.mode == "merge":
        viewer = ["--viewer-artifacts-dir", str(paths.viewer)] if settings.viewer else []
        return python + [
            str(SHARDS_HELPER),
            "merge",
            str(challenger_file),
            *map(str, shard_directories),
            "--output-dir",
            str(paths.run),
            *viewer,
            *_region_arguments(settings),
        ]
    if settings.mode == "eddy":
        return python + [
            str(SHARDS_HELPER),
            "eddy-census",
            str(challenger_file),
            "--viewer-artifacts-dir",
            str(paths.viewer),
            *_region_arguments(settings),
        ]
    if settings.mode == "eddy-merge":
        return python + [
            str(SHARDS_HELPER),
            "eddy-merge",
            str(challenger_file),
            *map(str, shard_directories),
            "--viewer-artifacts-dir",
            str(paths.viewer),
            *_region_arguments(settings),
        ]
    if settings.mode == "mld-store":
        return python + ["-c", MLD_STORE_CODE, str(challenger_file)]
    viewer = ["--viewer-artifacts-dir", str(paths.viewer)] if settings.viewer else []
    viewer_only = (
        ["--viewer-only", "--scores-file", str(paths.run / scores_file_name(settings))] if settings.viewer_only else []
    )
    return [
        "oceanbench",
        "evaluate",
        str(challenger_file),
        "--max-workers",
        "1",
        *_region_arguments(settings),
        *viewer,
        *viewer_only,
    ]


def upload_sources(settings: JobSettings, paths: JobPaths) -> list[Path]:
    """What the mode uploads under ``OUTPUT_PREFIX``; nothing for ``mld-store``, which writes its own store."""
    if not settings.output_bucket or settings.mode == "mld-store":
        return []
    comparison = [paths.run / edito_job.COMPARISON_FILE_NAME] if settings.compare_with_main else []
    scores = comparison + (
        [] if settings.viewer_only or settings.mode.startswith("eddy") else [paths.run / scores_file_name(settings)]
    )
    shard = [paths.merge_inputs, paths.memory_csv, paths.step_markers] if settings.mode == "shard" else []
    viewer = [paths.viewer] if settings.viewer else []
    return scores + shard + viewer


def should_print_scores(settings: JobSettings) -> bool:
    if settings.viewer_only:
        return False
    return not settings.output_bucket if settings.print_scores is None else settings.print_scores


def repository_commit(repository: Path = REPOSITORY_DIRECTORY) -> str:
    try:
        return subprocess.run(
            ["git", "-c", f"safe.directory={repository}", "-C", str(repository), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def child_environment(environment: dict, settings: JobSettings) -> dict:
    """The environment of the computing commands: start dates as OceanBench variables, unbuffered output."""
    child = {key: value for key, value in environment.items() if key not in CHILD_UNSET_VARIABLES}
    return {
        **child,
        "OCEANBENCH_START_DATES": settings.start_dates,
        "OCEANBENCH_START_COUNT": settings.start_count,
        "PYTHONUNBUFFERED": "1",
    }


def run_with_timestamps(
    command: list[str], directory: Path, environment: dict, timeout_seconds: float | None = None
) -> None:
    """Run a command, each line of its output prefixed with the UTC time; raise on a non-zero exit, and kill it after
    ``timeout_seconds`` when given."""
    process = subprocess.Popen(
        command, cwd=directory, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    timed_out = threading.Event()

    def _stop() -> None:
        timed_out.set()
        process.kill()

    watchdog = threading.Timer(max(timeout_seconds, 0), _stop) if timeout_seconds is not None else None
    if watchdog:
        watchdog.start()
    try:
        for line in process.stdout:
            print(f"[{datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}] {line.rstrip(chr(10))}", flush=True)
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


def _viewer_data_line(viewer_directory: Path) -> str:
    files = [path for path in viewer_directory.rglob("*") if path.is_file()]
    return f"viewer data: {sum(path.stat().st_size for path in files) / 1e9:.2f} GB, {len(files)} files"


def _start_dates_label(settings: JobSettings) -> str:
    if settings.start_dates:
        return settings.start_dates
    return f"first {settings.start_count}" if settings.start_count else "all"


def summary_lines(
    settings: JobSettings,
    viewer_directory: Path,
    durations: list[tuple[str, int]],
    total_seconds: int,
    job_peak: memory_monitor.MemoryPeak,
    kernel_peak: int | None,
    commit: str,
) -> list[str]:
    return [
        "BEGIN JOB SUMMARY",
        f"challenger: {challenger_name(settings)}; mode: {settings.mode}; start dates: {_start_dates_label(settings)};"
        f" viewer: {settings.viewer}; commit: {commit}",
        "wall time per stage (s):",
        *[f"    {seconds}\t{name}" for name, seconds in durations],
        f"total wall time: {total_seconds} s",
        memory_monitor.summary_line(job_peak, kernel_peak),
        *([_viewer_data_line(viewer_directory)] if settings.viewer and viewer_directory.is_dir() else []),
        "END JOB SUMMARY",
    ]


def _check_eddy_tracker(settings: JobSettings) -> None:
    import oceanbench

    log(f"oceanbench {oceanbench.__version__} from {oceanbench.__file__}")
    try:
        import py_eddy_tracker.dataset.grid  # noqa: F401
    except ImportError:
        if settings.py_eddy_tracker_spec:
            raise JobInputError("py-eddy-tracker from OCEANBENCH_PY_EDDY_TRACKER_SPEC does not import")
        log("py-eddy-tracker is not installed: the eddy census is skipped (set OCEANBENCH_PY_EDDY_TRACKER_SPEC)")
        return
    log("py-eddy-tracker is installed: the viewer data include the eddy census")


def _log_resources(work_directory: Path) -> None:
    usable = edito_job._cgroup_cpu_limit() or os.cpu_count()
    log(
        f"usable CPUs: {usable}; memory in use: {memory_monitor.gigabytes(memory_monitor.read_sample().usage_bytes)};"
        f" free disk in {work_directory}: {_free_disk(work_directory)}"
    )


def _log_inputs(settings: JobSettings, environment: dict) -> None:
    if settings.ignored_output_bucket:
        log("UPLOAD=false: OUTPUT_BUCKET is ignored, nothing is read from or written to S3")
    log(f"mode: {settings.mode}; shards: {','.join(settings.shard_prefixes) or 'none'}")
    log(
        f"challenger: {settings.challenger} ({challenger_source(settings.challenger)}),"
        f" name: {challenger_name(settings)}"
    )
    log(
        f"start dates: {settings.start_dates or 'all'}; start count: {settings.start_count or 'all'};"
        f" region: {settings.region or 'global'}; viewer: {settings.viewer}; viewer only: {settings.viewer_only}"
    )
    destination = f"s3://{settings.output_bucket}/{settings.output_prefix}/" if settings.output_bucket else "none"
    log(f"output: {destination}; overwrite: {settings.overwrite}")
    log(
        f"Copernicus Marine credentials: {'set' if environment.get('COPERNICUSMARINE_SERVICE_USERNAME') else 'not set'}"
    )
    threads = ("DASK_NUM_WORKERS", "DASK_SCHEDULER", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")
    log(" ".join(f"{name}={environment.get(name, 'unset')}" for name in threads))
    log(f"repository: {REPOSITORY_DIRECTORY} at commit {repository_commit()}")
    if not settings.output_bucket:
        log(f"no upload: the results stay in {settings.work_directory}; the scores are printed to the log at the end")


def _fetch_shards(settings: JobSettings, paths: JobPaths) -> list[Path]:
    directories = [paths.shards / str(index) for index in range(1, len(settings.shard_prefixes) + 1)]
    for prefix, directory in zip(settings.shard_prefixes, directories):
        edito_job.download_shard(
            argparse.Namespace(bucket=settings.output_bucket, prefix=prefix, destination=directory)
        )
    return directories


def _main_scores_url(settings: JobSettings) -> tuple[str, str]:
    """The published scores file of the same challenger and region in the default version of main, and its label."""
    with urllib.request.urlopen(f"{MAIN_REPORTS_URL}/index.json", timeout=60) as response:
        version = json.load(response)["default"]
    return f"{MAIN_REPORTS_URL}/{version}/{scores_file_name(settings)}", f"published scores of version {version}"


def compare_with_main(settings: JobSettings, paths: JobPaths) -> None:
    """Write and log the comparison of the scores with those published by main; a missing main file is noted."""
    ours = json.loads((paths.run / scores_file_name(settings)).read_text())
    try:
        url, label = _main_scores_url(settings)
        with urllib.request.urlopen(url, timeout=120) as response:
            lines = edito_job.comparison_lines(ours, json.load(response), f"{label} ({url})")
    except (OSError, ValueError, KeyError) as error:
        lines = [f"### {challenger_name(settings)} compared with main", "", f"No published scores of main: {error}"]
    text = "\n".join(lines) + "\n"
    (paths.run / edito_job.COMPARISON_FILE_NAME).write_text(text)
    print("BEGIN COMPARISON WITH MAIN\n" + text + "END COMPARISON WITH MAIN", flush=True)


def _remaining_seconds(settings: JobSettings, job_start: float) -> float | None:
    return settings.max_runtime_hours * 3600 - (time.time() - job_start) if settings.max_runtime_hours else None


def _mark_shard(settings: JobSettings, name: str, message: str = "") -> None:
    if settings.mode == "shard" and settings.output_bucket:
        edito_job.put_marker(settings.output_bucket, settings.output_prefix, name, message)


def _run_job(settings: JobSettings, paths: JobPaths, clock: StageClock, environment: dict) -> None:
    if settings.output_bucket and settings.mode != "mld-store":
        prefix = f"{settings.output_prefix}/viewer" if settings.viewer_only else settings.output_prefix
        with clock.stage("check S3 destination"):
            edito_job.check_destination(
                argparse.Namespace(bucket=settings.output_bucket, prefix=prefix, overwrite=settings.overwrite)
            )
    challenger_file = paths.challenger_directory / f"{challenger_name(settings)}.py"
    with clock.stage("prepare challenger"):
        edito_job.write_challenger(
            argparse.Namespace(source=challenger_source(settings.challenger), destination=challenger_file)
        )
        log(f"challenger file: {challenger_file}")
        print("\n".join(f"    {line}" for line in challenger_file.read_text().splitlines()), flush=True)
    shard_directories = []
    if settings.wait_for_shards_hours:
        with clock.stage("wait for shards"):
            edito_job.wait_shards(settings.output_bucket, list(settings.shard_prefixes), settings.wait_for_shards_hours)
    if settings.mode in ("merge", "eddy-merge"):
        with clock.stage("fetch shards"):
            shard_directories = _fetch_shards(settings, paths)
    if settings.viewer_only:
        source = settings.scores_file or (
            f"s3://{settings.output_bucket}/{settings.output_prefix}/{scores_file_name(settings)}"
            if settings.output_bucket
            else ""
        )
        _require(bool(source), "VIEWER_ONLY=true needs SCORES_FILE or OUTPUT_BUCKET")
        with clock.stage("fetch scores file"):
            log(f"scores file: {source}")
            edito_job.download(argparse.Namespace(source=source, destination=paths.run / scores_file_name(settings)))
    command = main_command(settings, paths, challenger_file, shard_directories)
    with clock.stage(STAGE_NAMES[settings.mode]):
        log(f"command: {' '.join(command)}")
        run_with_timestamps(
            command,
            paths.run,
            child_environment(environment, settings),
            _remaining_seconds(settings, float(environment.get("OCEANBENCH_JOB_START_SECONDS") or clock.job_start)),
        )
    if settings.compare_with_main:
        with clock.stage("compare with main"):
            compare_with_main(settings, paths)
    sources = upload_sources(settings, paths)
    if sources:
        with clock.stage("upload results"):
            edito_job.upload(
                argparse.Namespace(
                    bucket=settings.output_bucket, prefix=settings.output_prefix, sources=list(map(str, sources))
                )
            )
            log(f"results in s3://{settings.output_bucket}/{settings.output_prefix}/")
    _mark_shard(settings, edito_job.DONE_MARKER)


def _mark_failed_shard(settings: JobSettings, stage: str, error: BaseException) -> None:
    """Tell the waiting merge job; not when the destination check refused, since the prefix belongs to another run."""
    if stage == "check S3 destination":
        return
    try:
        _mark_shard(settings, edito_job.FAILED_MARKER, f"failed in stage {stage}: {type(error).__name__}")
    except Exception as marker_error:
        log(f"could not write the failed marker: {type(marker_error).__name__}")


def main(environment: dict = os.environ, print_line: Callable[[str], None] = print) -> int:
    job_start = float(environment.get("OCEANBENCH_JOB_START_SECONDS") or time.time())
    settings = settings_from_environment(environment)
    paths = JobPaths(settings.work_directory)
    for directory in (paths.monitor, paths.run, paths.viewer, paths.challenger_directory):
        directory.mkdir(parents=True, exist_ok=True)
    alert_bytes = int(settings.memory_alert_gigabytes * 1e9)
    with memory_monitor.MemoryMonitor(paths.memory_csv, log, alert_bytes) as monitor:
        clock = StageClock(
            monitor, paths.work, job_start=job_start, durations=[("install", round(time.time() - job_start))]
        )
        try:
            _log_resources(paths.work)
            validate(settings, environment)
            _log_inputs(settings, environment)
            _check_eddy_tracker(settings)
            _run_job(settings, paths, clock, environment)
        except (Exception, SystemExit) as error:
            log(f"FAILED in stage '{clock.current}' after {round(time.time() - job_start)} s: {error}")
            _mark_failed_shard(settings, clock.current, error)
            if paths.step_markers.is_file():
                print_line(f"step markers (also in {paths.step_markers}):")
                print_line(paths.step_markers.read_text().rstrip("\n"))
            return 1
    _log_resources(paths.work)
    for line in summary_lines(
        settings,
        paths.viewer,
        clock.durations,
        round(time.time() - job_start),
        monitor.job_peak(),
        memory_monitor.kernel_peak_bytes(),
        repository_commit(),
    ):
        print_line(line)
    scores = paths.run / scores_file_name(settings)
    if should_print_scores(settings) and scores.is_file():
        edito_job.print_scores(argparse.Namespace(scores_file=str(scores), max_bytes=2_000_000))
    log(f"Job finished after {round(time.time() - job_start)} s; memory samples in {paths.memory_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
