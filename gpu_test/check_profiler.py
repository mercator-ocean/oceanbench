# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Check the profiler on made-up steps whose split is known."""

import sys
import time

import numpy
import zarr

from profiler import Profiler, hook_decompression, hook_requests


def main():
    folder = sys.argv[1]
    profiler = Profiler()
    hook_requests(profiler)
    hook_decompression(profiler)
    profiler.start()
    values = numpy.random.default_rng(0).normal(size=(40, 1000, 1000)).astype("float32")

    def write():
        zarr.save(folder, values)

    def read():
        return [zarr.load(folder).shape for _ in range(5)]

    def compute():
        return [numpy.sort(values, axis=0).sum() for _ in range(2)]

    for name, function in (("write", write), ("read", read), ("compute", compute), ("wait", lambda: time.sleep(1))):
        profiler.timed(name, function)
    profiler.stop()
    for name, step in profiler.report().items():
        shares = {key: round(value, 2) for key, value in step["wall_by_category"].items()}
        print(name, round(step["wall"], 2), "decode", round(step["decode_cpu_seconds"], 2), shares)


if __name__ == "__main__":
    main()
