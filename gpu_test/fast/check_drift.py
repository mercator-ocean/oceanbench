# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Compare drift.py with the Parcels run of the repo on made-up currents. Add the argument gpu to use a card."""

import sys
import time

import numpy
import xarray

from fast.drift import Drift, mean_distance
from oceanbench.core.lagrangian_trajectory import _get_all_particles_positions, euclidean_distance

DAYS = 4


def made_up_currents(random, latitude, longitude):
    """Smooth strong currents with land, so that many particles cross the date line and the coast."""
    y, x = numpy.deg2rad(latitude)[:, None], numpy.deg2rad(longitude)
    currents = []
    for _ in range(2):
        field = numpy.zeros((DAYS, latitude.size, longitude.size))
        for _ in range(12):
            waves, phase = random.integers(1, 12, 2), random.uniform(0, 6, 2)
            speed = random.normal(0, 0.5, DAYS)[:, None, None]
            field += speed * numpy.cos(waves[0] * x + phase[0]) * numpy.sin(waves[1] * y + phase[1])
        currents.append(field.astype("f4"))
    is_land = random.random(currents[0].shape[1:]) < 0.1
    for field in currents:
        field[:, is_land] = numpy.nan
    return currents


def check(xp, latitude, longitude, is_global):
    to_host = xp.asnumpy if xp.__name__ == "cupy" else numpy.asarray
    random = numpy.random.default_rng(3)
    sets = [made_up_currents(random, latitude, longitude) for _ in range(2)]
    start_latitude = random.choice(latitude[2:-2], 3000) + 0.0
    start_longitude = random.choice(longitude[1:-1], 3000) + 0.0
    times = numpy.arange("2024-01-03", "2024-01-07", dtype="datetime64[D]").astype("datetime64[ns]")
    theirs = []
    started = time.perf_counter()
    for eastward, northward in sets:
        names = {"eastward_sea_water_velocity": eastward, "northward_sea_water_velocity": northward}
        dataset = xarray.Dataset(
            {name: (("time", "latitude", "longitude"), field) for name, field in names.items()},
            coords={"time": times, "latitude": latitude, "longitude": longitude},
        )
        theirs.append(_get_all_particles_positions(dataset, start_latitude, start_longitude))
    parcels_seconds = time.perf_counter() - started

    started = time.perf_counter()
    drift = Drift(xp, latitude, longitude, is_global, start_latitude, start_longitude, len(sets))
    currents = [
        drift.surface_current(*(xp.asarray(numpy.stack([pair[part][day] for pair in sets])) for part in range(2)))
        for day in range(DAYS)
    ]
    positions = [(drift.y, drift.x)]
    positions += [drift.advance_one_day(currents[day], currents[day + 1]) for day in range(DAYS - 1)]
    distances = to_host(xp.stack([mean_distance(xp, y[0], x[0], y[1], x[1]) for y, x in positions]))
    seconds = time.perf_counter() - started
    for index in range(2):
        for part, name in enumerate(("lat", "lon")):
            ours = numpy.stack([to_host(position[part])[index] for position in positions], axis=1)
            parcels = theirs[index][name].values
            gap = numpy.abs(ours - parcels)
            gap = numpy.minimum(gap, numpy.abs(gap - 360))
            print(
                f"  dataset {index} {name}: largest gap {numpy.nanmax(gap):.1e} degrees, mean {numpy.nanmean(gap):.1e},"
                f" lost particles {numpy.isnan(ours).sum()} and {numpy.isnan(parcels).sum()}"
            )
    expected = euclidean_distance(*theirs)
    print(f"  distances {distances}, Parcels {expected}, largest gap {numpy.abs(distances - expected).max():.1e} km")
    print(f"  {seconds:.2f} s, Parcels {parcels_seconds:.2f} s")


if __name__ == "__main__":
    if "gpu" in sys.argv:
        import cupy as array_module
    else:
        array_module = numpy
    for Drift.with_library in (True, False) if "gpu" in sys.argv else (True,):
        for attempt in ("first", "second") if "gpu" in sys.argv else ("only",):
            print(f"global, {'library' if Drift.with_library else 'own kernel'}, {attempt} call")
            check(array_module, numpy.arange(-78, 90, 1.0), numpy.arange(-180, 180, 1.0), True)
        print("region")
        check(array_module, numpy.arange(20, 50, 0.25), numpy.arange(-60, 0, 0.25), False)
