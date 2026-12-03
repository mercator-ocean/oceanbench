# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Memory of the job from its cgroup, sampled by a background thread to a CSV file, with the peaks of the job and
of the current stage. The CSV file is never printed: the log gets a line per minute, with the CPU used and the
network bytes received since the previous line, and a summary."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

CGROUP_DIRECTORY = Path("/sys/fs/cgroup")
NETWORK_STATISTICS = Path("/proc/net/dev")
SAMPLE_SECONDS = 5.0
SAMPLES_PER_LOG_LINE = 12
CSV_HEADER = "epoch,current_bytes,anon_bytes,events_high,events_max,events_oom,events_oom_kill\n"


def gigabytes(byte_count: int) -> str:
    return f"{byte_count / 1e9:.2f} GB"


@dataclass(frozen=True)
class MemorySample:
    epoch: int
    usage_bytes: int
    anonymous_bytes: int
    events: tuple[int, int, int, int]

    def csv_line(self) -> str:
        return ",".join(map(str, (self.epoch, self.usage_bytes, self.anonymous_bytes, *self.events))) + "\n"


@dataclass(frozen=True)
class MemoryPeak:
    usage_bytes: int = 0
    anonymous_bytes: int = 0

    def with_sample(self, sample: MemorySample) -> "MemoryPeak":
        return MemoryPeak(max(self.usage_bytes, sample.usage_bytes), max(self.anonymous_bytes, sample.anonymous_bytes))

    def text(self) -> str:
        return f"anonymous {gigabytes(self.anonymous_bytes)}, with page cache {gigabytes(self.usage_bytes)}"


def _first_readable(directory: Path, *names: str) -> Path | None:
    return next((directory / name for name in names if (directory / name).is_file()), None)


def _read_integer(path: Path | None) -> int:
    try:
        return int(path.read_text().split()[0]) if path else 0
    except (OSError, ValueError, IndexError):
        return 0


def _statistics(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    return {name: int(value) for name, value in (line.split()[:2] for line in lines if len(line.split()) >= 2)}


# Without MEMORY_ALERT_GB, the alert is this fraction of the pod memory limit, or FALLBACK_ALERT_BYTES with no limit.
ALERT_FRACTION_OF_LIMIT = 0.8
FALLBACK_ALERT_BYTES = 20 * 10**9


def memory_limit_bytes(cgroup_directory: Path = CGROUP_DIRECTORY) -> int | None:
    """The memory limit of the cgroup (v2 ``memory.max`` or v1 ``memory.limit_in_bytes``), None when unlimited."""
    path = _first_readable(cgroup_directory, "memory.max", "memory/memory.limit_in_bytes")
    limit = _read_integer(path)
    # v2 writes "max" when unlimited (read as 0 here); v1 writes a huge number near 2**63.
    return limit if 0 < limit < 2**60 else None


def alert_bytes(alert_gigabytes: float, cgroup_directory: Path = CGROUP_DIRECTORY) -> int:
    """The memory alert: ``alert_gigabytes`` when set, else ``ALERT_FRACTION_OF_LIMIT`` of the pod limit."""
    if alert_gigabytes > 0:
        return int(alert_gigabytes * 1e9)
    limit = memory_limit_bytes(cgroup_directory)
    return int(limit * ALERT_FRACTION_OF_LIMIT) if limit else FALLBACK_ALERT_BYTES


def read_sample(cgroup_directory: Path = CGROUP_DIRECTORY) -> MemorySample:
    """Memory in use (with page cache) and anonymous memory of the cgroup, v2 or v1; 0 when not exposed."""
    usage = _read_integer(_first_readable(cgroup_directory, "memory.current", "memory/memory.usage_in_bytes"))
    statistics = _statistics(_first_readable(cgroup_directory, "memory.stat", "memory/memory.stat"))
    anonymous = statistics.get("anon", statistics.get("total_rss", statistics.get("rss", 0)))
    events = _statistics(_first_readable(cgroup_directory, "memory.events"))
    event_counts = tuple(events.get(name, -1) for name in ("high", "max", "oom", "oom_kill"))
    return MemorySample(int(time.time()), usage, anonymous, event_counts)


@dataclass(frozen=True)
class Activity:
    epoch: float
    cpu_microseconds: int
    received_bytes: int


def _received_bytes(network_statistics: Path) -> int:
    """Bytes received by every interface of the pod but the loopback, 0 when not readable."""
    try:
        lines = network_statistics.read_text().splitlines()[2:]
    except OSError:
        return 0
    interfaces = (line.split(":", 1) for line in lines if ":" in line)
    return sum(int(counters.split()[0]) for name, counters in interfaces if name.strip() != "lo")


def read_activity(cgroup_directory: Path = CGROUP_DIRECTORY, network_statistics: Path = NETWORK_STATISTICS) -> Activity:
    """CPU time used by the cgroup (v2 ``cpu.stat`` usage_usec, or v1 ``cpuacct.usage`` in ns) and bytes received."""
    usage = _statistics(_first_readable(cgroup_directory, "cpu.stat")).get("usage_usec")
    if usage is None:
        usage = _read_integer(_first_readable(cgroup_directory, "cpuacct/cpuacct.usage", "cpuacct.usage")) // 1000
    return Activity(time.time(), usage, _received_bytes(network_statistics))


def activity_text(previous: Activity, current: Activity) -> str:
    seconds = current.epoch - previous.epoch
    if seconds <= 0:
        return "CPU and network not measured yet"
    cores = (current.cpu_microseconds - previous.cpu_microseconds) / 1e6 / seconds
    megabytes_per_second = (current.received_bytes - previous.received_bytes) / 1e6 / seconds
    return f"CPU {cores:.2f} cores, network received {megabytes_per_second:.1f} MB/s"


def kernel_peak_bytes(cgroup_directory: Path = CGROUP_DIRECTORY) -> int | None:
    path = _first_readable(cgroup_directory, "memory.peak", "memory/memory.max_usage_in_bytes")
    return _read_integer(path) if path else None


class MemoryMonitor:
    """Samples the memory every ``sample_seconds`` into ``csv_path`` until stopped."""

    def __init__(
        self,
        csv_path: Path,
        log: Callable[[str], None],
        alert_bytes: int,
        read: Callable[[], MemorySample] = read_sample,
        sample_seconds: float = SAMPLE_SECONDS,
        read_activity: Callable[[], Activity] = read_activity,
    ):
        self._csv_path = csv_path
        self._log = log
        self._alert_bytes = alert_bytes
        self._read = read
        self._sample_seconds = sample_seconds
        self._read_activity = read_activity
        self._activity: Activity | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sample_count = 0
        self._job_peak = MemoryPeak()
        self._stage_peak = MemoryPeak()
        self._minute_peak = MemoryPeak()

    def __enter__(self) -> "MemoryMonitor":
        self._csv_path.write_text(CSV_HEADER)
        self._thread = threading.Thread(target=self._run, name="memory-monitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exception) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _run(self) -> None:
        while True:
            self.sample()
            if self._stop.wait(self._sample_seconds):
                return

    def sample(self) -> MemorySample:
        sample = self._read()
        with self._csv_path.open("a") as csv_file:
            csv_file.write(sample.csv_line())
        with self._lock:
            self._job_peak = self._job_peak.with_sample(sample)
            self._stage_peak = self._stage_peak.with_sample(sample)
            self._minute_peak = self._minute_peak.with_sample(sample)
            minute_peak = self._minute_peak
            log_line = self._sample_count % SAMPLES_PER_LOG_LINE == 0
            if log_line:
                self._minute_peak = MemoryPeak()
            self._sample_count += 1
        if sample.anonymous_bytes > self._alert_bytes:
            current = MemoryPeak(sample.usage_bytes, sample.anonymous_bytes)
            self._log(f"[memory high] {current.text()}")
        if log_line:
            high, maximum, oom, oom_kill = sample.events
            activity = self._read_activity()
            since_last_line = activity_text(self._activity or activity, activity)
            self._activity = activity
            self._log(
                f"[memory] {MemoryPeak(sample.usage_bytes, sample.anonymous_bytes).text()};"
                f" events high {high} max {maximum} oom {oom} oom_kill {oom_kill};"
                f" max of the samples since the last line: {minute_peak.text()};"
                f" since the last line: {since_last_line}"
            )
        return sample

    def start_stage(self) -> None:
        with self._lock:
            self._stage_peak = MemoryPeak()

    def stage_peak(self) -> MemoryPeak:
        with self._lock:
            return self._stage_peak

    def job_peak(self) -> MemoryPeak:
        with self._lock:
            return self._job_peak


def summary_line(job_peak: MemoryPeak, kernel_peak: int | None) -> str:
    kernel = gigabytes(kernel_peak) if kernel_peak is not None else "not exposed"
    return (
        f"peak memory: anonymous (RSS) {gigabytes(job_peak.anonymous_bytes)},"
        f" with page cache {gigabytes(job_peak.usage_bytes)}, cgroup peak {kernel}"
    )
