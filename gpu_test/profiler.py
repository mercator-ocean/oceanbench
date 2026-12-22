# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Measure where the wall time of an evaluation goes, with a stack sampler and counters.

Every sample looks at the Python stack of every thread. The time since the last sample is shared equally between
the threads that work. When no thread works, the time goes to the network if a request is in flight, else to waiting.
"""

from collections import Counter, defaultdict
import os
import sys
import threading
import time

WAITING_FILES = ("/threading.py", "/queue.py", "/selectors.py", "/concurrent/futures/", "/asyncio/", "/subprocess.py")
NETWORK_FILES = ("/aiohttp/", "/ssl.py", "/http/client.py", "/urllib3/", "/requests/", "/botocore/", "/socket.py")
LIBRARIES = (
    ("/parcels/", "parcels"),
    ("/gsw/", "gsw"),
    ("/scipy/", "scipy"),
    ("/pandas/", "pandas"),
    ("/numcodecs/", "decompress"),
    ("/zarr/", "zarr"),
)
DECODE_FUNCTIONS = ("_decode_chunk", "_decodes")
WRITE_FUNCTIONS = ("_encode_chunk", "_tofile", "_chunk_setitems", "_process_for_setitem")


def _frames(frame):
    while frame is not None:
        yield frame.f_code.co_filename, frame.f_code.co_name
        frame = frame.f_back


def _category(stack):
    leaf_file, leaf_name = stack[0]
    names = [name for _, name in stack[:12]]
    if any(name in WRITE_FUNCTIONS for name in names):
        return "write"
    if any(name in DECODE_FUNCTIONS for name in names):
        return "decompress"
    if any(part in leaf_file for part in WAITING_FILES) or leaf_name == "select":
        return None
    if any(part in file for part in NETWORK_FILES for file, _ in stack[:6]):
        return "network"
    if "/fsspec/" in leaf_file and leaf_name in ("sync", "_runner"):
        return None
    for part, library in LIBRARIES:
        if any(part in file for file, _ in stack[:8]):
            return library
    if any("importlib" in file for file, _ in stack[:12]):
        return "import"
    return "compute"


def _place(stack):
    own = next(
        (f"{file.rsplit('/', 1)[-1][:-3]}.{name}" for file, name in stack if "/oceanbench/" in file),
        "",
    )
    file, name = stack[0]
    return own, f"{'/'.join(file.split('/')[-2:])}:{name}"


def _network_bytes():
    try:
        with open("/proc/net/dev") as lines:
            rows = [line.split(":") for line in lines if ":" in line]
    except OSError:
        return 0
    return sum(int(values.split()[0]) for name, values in rows if name.strip() != "lo")


def _resident_bytes():
    with open("/proc/self/statm") as line:
        return int(line.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _container_bytes():
    try:
        with open("/sys/fs/cgroup/memory.stat") as lines:
            values = dict(line.split() for line in lines)
        return int(values["anon"]) + int(values.get("shmem", 0))
    except (OSError, KeyError, ValueError):
        return 0


def _cpu_seconds():
    times = os.times()
    return times.user + times.system, times.children_user + times.children_system


class Profiler:
    def __init__(self, interval=0.02):
        self.interval = interval
        self.step = "start"
        self.wall = defaultdict(Counter)
        self.thread_seconds = defaultdict(Counter)
        self.places = defaultdict(Counter)
        self.active = defaultdict(Counter)
        self.steps = {}
        self.in_flight = 0
        self.decode_seconds = Counter()
        self.requests = Counter()
        self.request_seconds = Counter()
        self.request_bytes = Counter()
        self.peak = Counter()
        self.container_peak = Counter()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="profiler")

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()

    def _run(self):
        own = threading.get_ident()
        last = time.perf_counter()
        count = 0
        while not self._stop.is_set():
            time.sleep(self.interval)
            now = time.perf_counter()
            elapsed, last = now - last, now
            step = self.step
            working, network = [], False
            for ident, frame in sys._current_frames().items():
                if ident == own:
                    continue
                stack = list(_frames(frame))
                category = _category(stack)
                if category == "network":
                    network = True
                elif category is not None:
                    working.append((category, *_place(stack)))
            del frame
            self.active[step][len(working)] += elapsed
            if working:
                share = elapsed / len(working)
                for category, own_place, leaf in working:
                    self.wall[step][category] += share
                    self.thread_seconds[step][category] += elapsed
                    self.places[step][(category, own_place, leaf)] += share
            else:
                self.wall[step]["network" if network or self.in_flight else "waiting"] += elapsed
            count += 1
            if count % 10 == 0:
                self.peak[step] = max(self.peak[step], _resident_bytes())
                self.container_peak[step] = max(self.container_peak[step], _container_bytes())

    def request(self, seconds, size):
        with self._lock:
            self.requests[self.step] += 1
            self.request_seconds[self.step] += seconds
            self.request_bytes[self.step] += size

    def timed(self, step, function):
        before = (time.perf_counter(), *_cpu_seconds(), _network_bytes())
        previous, self.step = self.step, step
        try:
            return function()
        finally:
            after = (time.perf_counter(), *_cpu_seconds(), _network_bytes())
            wall, cpu, children, received = (b - a for a, b in zip(before, after))
            self.steps[step] = {"wall": wall, "cpu": cpu, "children_cpu": children, "received_bytes": received}
            self.step = previous

    def report(self):
        steps = {}
        for step, totals in self.steps.items():
            steps[step] = {
                **totals,
                "wall_by_category": dict(self.wall[step]),
                "thread_seconds_by_category": dict(self.thread_seconds[step]),
                "wall_by_working_threads": {str(key): value for key, value in self.active[step].items()},
                "decode_cpu_seconds": self.decode_seconds[step],
                "requests": self.requests[step],
                "request_seconds": self.request_seconds[step],
                "request_bytes": self.request_bytes[step],
                "peak_resident_bytes": self.peak[step],
                "peak_container_bytes": self.container_peak[step],
                "places": [[*place, seconds] for place, seconds in self.places[step].most_common(60)],
            }
        return steps


def hook_requests(profiler):
    """Count the requests of both readers: our bucket (aiohttp) and the Copernicus Marine store (requests)."""
    import requests

    from oceanbench.core.remote_http import RetryingHTTPFileSystem

    cat_file = RetryingHTTPFileSystem._cat_file

    async def measured_cat_file(self, url, start=None, end=None, **kwargs):
        begin = time.perf_counter()
        profiler.in_flight += 1
        size = 0
        try:
            data = await cat_file(self, url, start=start, end=end, **kwargs)
            size = len(data)
            return data
        finally:
            profiler.in_flight -= 1
            profiler.request(time.perf_counter() - begin, size)

    RetryingHTTPFileSystem._cat_file = measured_cat_file
    send = requests.Session.send

    def measured_send(self, request, **kwargs):
        begin = time.perf_counter()
        size = 0
        try:
            response = send(self, request, **kwargs)
            size = int(response.headers.get("Content-Length") or 0)
            return response
        finally:
            profiler.request(time.perf_counter() - begin, size)

    requests.Session.send = measured_send


def hook_decompression(profiler):
    """Add up the CPU time of every chunk decompression, in the thread that does it."""
    import numcodecs

    def measured(decode):
        def decode_measured(self, *arguments, **keyword_arguments):
            begin = time.thread_time()
            try:
                return decode(self, *arguments, **keyword_arguments)
            finally:
                with profiler._lock:
                    profiler.decode_seconds[profiler.step] += time.thread_time() - begin

        return decode_measured

    for codec in (numcodecs.Blosc, numcodecs.Zstd, numcodecs.Zlib, numcodecs.LZ4, numcodecs.GZip):
        codec.decode = measured(codec.decode)
