# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""One-off: what one score costs on the card at 1/12 degree, and what one GB costs to read on this node."""

import cProfile
import itertools
import os
import pstats
import resource
import sys
import time
from collections.abc import Callable
from functools import partial

import copernicusmarine
import cupy
import numpy
import pandas
import xarray

from oceanbench.core import gpu_evaluation, gpu_reading
from oceanbench.core.arrays import on_gpu
from oceanbench.core.dataset_utils import Dimension, Variable

BUCKET = "s3.waw3-1.cloudferro.com/oceanbench-bucket/public/ml-forecast-outputs/xihe/20240103.zarr"


def fields(number_type: str) -> xarray.Dataset:
    coordinates = {
        Dimension.FIRST_DAY_DATETIME.key(): pandas.to_datetime(["2024-01-03"]),
        Dimension.LEAD_DAY_INDEX.key(): [0],
        Dimension.DEPTH.key(): gpu_evaluation._SCORED_DEPTHS,
        Dimension.LATITUDE.key(): numpy.linspace(-80, 90, 2041),
        Dimension.LONGITUDE.key(): -180 + numpy.arange(4320) / 12,
    }
    shape = [len(values) for values in coordinates.values()]
    values = numpy.random.default_rng(0).normal(size=shape).astype(number_type)
    values[..., :300] = numpy.nan
    name = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    return on_gpu(xarray.Dataset({name: (list(coordinates), values)}, coordinates))


def score_cost() -> None:
    challenger, reference = fields("f4"), fields("f8")
    variable = Variable.SEA_WATER_POTENTIAL_TEMPERATURE
    for _ in range(4):
        began, processor = time.perf_counter(), time.process_time()
        gpu_evaluation._scores(challenger, reference, variable)
        print(f"one score {time.perf_counter() - began:.3f} s, processor {time.process_time() - processor:.3f} s")
    pool = cupy.get_default_memory_pool()
    print(f"card memory {pool.total_bytes() / 1e9:.2f} GB for {(challenger.nbytes + reference.nbytes) / 1e9:.2f}")
    profile = cProfile.Profile()
    profile.runcall(gpu_evaluation._scores, challenger, reference, variable)
    pstats.Stats(profile).sort_stats("cumulative").print_stats(70)
    pstats.Stats(profile).sort_stats("tottime").print_stats(30)


def used() -> tuple[float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime, usage.ru_stime


def print_cost(name: str, read: Callable[[list[str]], list], keys: list[str]) -> None:
    for repetition in range(2):
        before, began = used(), time.perf_counter()
        sizes = [len(chunk) for chunk in read(keys) if chunk is not None]
        seconds = time.perf_counter() - began
        user, system = (after - first for after, first in zip(used(), before))
        size = sum(sizes) / 1e9
        print(
            f"{name}, {repetition}: {len(sizes)} chunks, {size:.2f} GB in {seconds:.1f} s, "
            f"CPU s per GB: user {user / size:.1f}, system {system / size:.1f}"
        )


def bucket_cost(protocol: str) -> None:
    """The same chunks with and without encryption, to see where the processor time goes."""
    blocks = itertools.product(range(4), range(6), range(8), range(9))
    keys = [f"thetao/{lead}.{depth}.{row}.{column}" for lead, depth, row, column in blocks]
    threads_count = os.environ.get("TOKIO_WORKER_THREADS")
    print_cost(
        f"{protocol}, tokio {threads_count}", partial(gpu_reading._read_from_url, f"{protocol}://{BUCKET}"), keys
    )


def copernicus_cost(threads_count: str) -> None:
    stores = []
    remembered = gpu_reading._CopernicusStore.__init__

    def remember(store, **options):
        remembered(store, **options)
        stores.append(store)

    gpu_reading._CopernicusStore.__init__ = remember
    gpu_reading._TOOLBOX_THREADS = int(threads_count)
    with gpu_reading.reading_on_gpu():
        copernicusmarine.open_dataset(
            dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
            variables=["thetao"],
            start_datetime="2024-01-03",
            end_datetime="2024-01-04",
        )
    blocks = itertools.product(range(11300, 11310), range(25), range(4), range(3))
    keys = [f"thetao/{day}.{depth}.{row}.{column}" for day, depth, row, column in blocks]
    print_cost(f"copernicus, {threads_count} threads", partial(gpu_reading._read_from_copernicus, stores[-1]), keys)


{"score": score_cost, "bucket": bucket_cost, "copernicus": copernicus_cost}[sys.argv[1]](*sys.argv[2:])
