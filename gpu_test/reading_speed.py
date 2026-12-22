# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Speed of the network alone: Copernicus through the toolbox, processes already warm. One line for each setting."""

import itertools
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import copernicusmarine
import numpy
from copernicusmarine.core_functions import custom_open_zarr

from oceanbench.core import gpu_reading

DATASETS = {
    "glorys": ("cmems_mod_glo_phy_my_0.083deg_P1D-m", ["thetao", "so"]),
    "glo12 analysis": ("cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m", ["thetao"]),
}


def copernicus_store(dataset_id):
    stores = []

    class Remembered(gpu_reading._CopernicusStore):
        def __init__(self, **options):
            super().__init__(**options)
            stores.append(self)

    with patch.object(custom_open_zarr, "CustomS3Store", Remembered):
        dataset = copernicusmarine.open_dataset(dataset_id, chunk_size_limit=0)
    first_day = int(numpy.searchsorted(dataset.time.values, numpy.datetime64("2024-02-01")))
    return stores[-1], first_day


def keys_of(store, variables, days, levels):
    metadata = json.loads(store[".zmetadata"])["metadata"][f"{variables[0]}/.zarray"]
    shape, chunks = metadata["shape"], metadata["chunks"]
    rows, columns = -(-shape[2] // chunks[2]), -(-shape[3] // chunks[3])
    for variable, day, level in itertools.product(variables, days, levels):
        yield [f"{variable}/{day}.{level}.{row}.{column}" for row in range(rows) for column in range(columns)]


def measure(name, store, fields, processes, threads):
    gpu_reading._TOOLBOX_THREADS = threads
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(processes, mp_context=context, initializer=set_threads, initargs=(threads,)) as pool:
        warm, timed = fields[: processes * 2], fields[processes * 2 :]
        list(pool.map(gpu_reading._read_with_toolbox, [store.options] * len(warm), warm))
        began = time.perf_counter()
        parts = list(pool.map(gpu_reading._read_with_toolbox, [store.options] * len(timed), timed))
        seconds = time.perf_counter() - began
    size = sum(len(chunk) for part in parts for chunk in part if chunk is not None) / 1e6
    print(
        f"{name:15} {processes:2} x {threads:2} {size:6.0f} MB {seconds:6.1f} s {size / seconds:6.0f} MB/s", flush=True
    )


def set_threads(threads):
    gpu_reading._TOOLBOX_THREADS = threads


def main():
    for name, (dataset_id, variables) in DATASETS.items():
        store, first = copernicus_store(dataset_id)
        for number, (processes, threads) in enumerate([(4, 24), (4, 48), (8, 12), (8, 24), (12, 16), (4, 24)]):
            days = numpy.arange(first + 20 * number, first + 20 * number + 14)
            measure(name, store, list(keys_of(store, variables, days, [49, 40, 35, 30])), processes, threads)


if __name__ == "__main__":
    main()
