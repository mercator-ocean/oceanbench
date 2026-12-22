# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Prepare the observations one day file at a time, in parallel. A day is prepared once for all the starts that use it.

The rules are those of the repo: same rows, same order, same depth bins, same shared population.
"""

import asyncio
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy
import pandas
from fast.datasets import EASTWARD, HEIGHT, NORTHWARD, TEMPERATURE
from fast.observations import PreparedObservations
from fast.reader import ChunkReader, WebStore, open_arrays

from oceanbench.core.classIV_support import (
    VELOCITY_TARGET_DEPTH_METERS,
    _interpolate_observations_to_target_depth,
    class4_observations_in_shared_population,
)
from oceanbench.core.dataset_utils import DEPTH_BINS_DEFAULT
from oceanbench.core.references.observations import (
    _OBSERVATION_FILE_DAYS_AFTER_OBSERVATION_DAY,
    EXPECTED_OBSERVATIONS_BASIS_VERSION,
    OBSERVATIONS_BASIS_VERSION_ATTRIBUTE,
    observation_path,
)

POSITIONS = ("time", "latitude", "longitude", "depth")
VELOCITIES = (EASTWARD, NORTHWARD)
BIN_LABELS = [*DEPTH_BINS_DEFAULT, "surface"]
ONE_DAY = numpy.timedelta64(1, "D")


@dataclass
class Rows:
    """Observations of one variable in one day file, in the order of the file."""

    time: numpy.ndarray
    latitude: numpy.ndarray
    longitude: numpy.ndarray
    depth: numpy.ndarray
    value: numpy.ndarray
    bin_code: numpy.ndarray | None

    def chosen(self, rows) -> "Rows":
        return Rows(*(None if column is None else column[rows] for column in vars(self).values()))


def bin_codes(key: str, depth: numpy.ndarray) -> numpy.ndarray:
    """The place of each depth in BIN_LABELS, or -1 out of all bins."""
    if key == HEIGHT:
        return numpy.full(depth.size, len(BIN_LABELS) - 1)
    codes = numpy.full(depth.size, -1)
    for code, (top, bottom) in enumerate(DEPTH_BINS_DEFAULT.values()):
        codes[(depth >= top) & (depth < bottom)] = code
    if key == TEMPERATURE:
        codes[(depth >= -1) & (depth < 1)] = len(BIN_LABELS) - 1
    return codes


def in_population(rows, layers) -> numpy.ndarray:
    positions = pandas.DataFrame({name: getattr(rows, name) for name in ("latitude", "longitude", "depth")})
    return class4_observations_in_shared_population(positions, layers).index.to_numpy()


class ObservationDays:
    """`start` gives a future with the observations of a start date, by variable."""

    def __init__(self, variable_keys, leads: int, starts, population, requests_at_once: int = 48):
        self.variable_keys, self.leads, self.population = variable_keys, leads, population
        self.last_day = self._day(starts[-1]) + leads - 1
        threads = len(os.sched_getaffinity(0))
        self.reader = ChunkReader(numpy, requests_at_once, min(8, threads))
        self.day_pool, self.start_pool = ThreadPoolExecutor(min(4, threads)), ThreadPoolExecutor(1)
        self.days: dict[numpy.datetime64, Future] = {}

    @staticmethod
    def _day(time) -> numpy.datetime64:
        return numpy.datetime64(time, "D")

    def start(self, start) -> Future:
        """Starts are asked in increasing order: the days before this one are forgotten."""
        first = self._day(start)
        last = min(first + self.leads - 1 + _OBSERVATION_FILE_DAYS_AFTER_OBSERVATION_DAY, self.last_day)
        for day in numpy.arange(first, last + 1):
            if day not in self.days:
                self.days[day] = self.day_pool.submit(self._read_day, day)
        days = [self.days[day] for day in numpy.arange(first, last + 1)]
        self.days = {day: rows for day, rows in self.days.items() if day >= first}
        return self.start_pool.submit(self._join_days, start, days)

    def _read_day(self, day: numpy.datetime64) -> dict[str, Rows]:
        store = WebStore(observation_path(day))
        arrays = open_arrays(store)
        attributes = json.loads(bytes(asyncio.run(store.get(".zattrs"))))
        version = attributes.get(OBSERVATIONS_BASIS_VERSION_ATTRIBUTE)
        if version != EXPECTED_OBSERVATIONS_BASIS_VERSION:
            raise ValueError(f"The observations of {day} have version {version}")
        names = (*POSITIONS, *self.variable_keys)
        pending = [self.reader.request(arrays[name], None) for name in names]
        columns = dict(zip(names, map(self.reader.result, pending)))
        time = columns["time"].astype("datetime64[ns]")
        days = {}
        for key in self.variable_keys:
            values = columns[key]
            present = numpy.flatnonzero(~numpy.isnan(values))
            place = (columns[name][present] for name in ("latitude", "longitude", "depth"))
            rows = Rows(time[present], *place, values[present], None)
            if key not in VELOCITIES:
                rows.bin_code = bin_codes(key, rows.depth)
                rows = rows.chosen(numpy.flatnonzero(rows.bin_code >= 0))
                rows = rows.chosen(in_population(rows, self.population))
            days[key] = rows
        return days

    def _join_days(self, start, days: list[Future]) -> dict[str, PreparedObservations]:
        start = numpy.datetime64(start, "ns")
        days = [day.result() for day in days]
        prepared = {}
        for key in self.variable_keys:
            parts = []
            for day in days:
                time = day[key].time
                is_scored = (time >= start) & (time < start + self.leads * ONE_DAY)
                parts.append(day[key].chosen(numpy.flatnonzero(is_scored)))
            columns = [
                None if columns[0] is None else numpy.concatenate(columns)
                for columns in zip(*(vars(part).values() for part in parts))
            ]
            rows = Rows(*columns)
            if key in VELOCITIES:
                rows = self._at_velocity_depth(rows, start)
            if not rows.time.size:
                continue
            lead = (rows.time - start) // ONE_DAY
            order = numpy.argsort(lead, kind="stable")
            rows = rows.chosen(order)
            prepared[key] = PreparedObservations(
                start,
                ["15m"] if key in VELOCITIES else BIN_LABELS,
                numpy.searchsorted(lead[order], numpy.arange(self.leads + 1)),
                rows.latitude,
                rows.longitude,
                rows.depth,
                rows.value,
                rows.bin_code.astype("i8"),
            )
        return prepared

    def _at_velocity_depth(self, rows: Rows, start) -> Rows:
        table = pandas.DataFrame(
            {
                "observation_value": rows.value,
                "time": rows.time,
                "latitude": rows.latitude,
                "longitude": rows.longitude,
                "first_day": start,
                "depth": rows.depth,
                "lead_day": (rows.time - start) // ONE_DAY,
            }
        )
        table = _interpolate_observations_to_target_depth(table, VELOCITY_TARGET_DEPTH_METERS)
        table = table.dropna(subset=["observation_value"])
        if table.empty:
            return Rows(*[numpy.empty(0)] * 5, numpy.empty(0))
        names = ("time", "latitude", "longitude", "depth", "observation_value")
        rows = Rows(*(table[name].to_numpy() for name in names), numpy.zeros(len(table), dtype="i8"))
        return rows.chosen(in_population(rows, self.population))
