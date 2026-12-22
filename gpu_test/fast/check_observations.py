# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Compare observations.py with the repo on made-up fields and observations. Add the argument gpu to use a card."""

import sys
import time

import numpy
import pandas
import xarray

from fast.observations import ObservationScores, PreparedObservations
from oceanbench.core.classIV import _class4_start_sums, _interpolate_model_to_observations

LEADS = 3
START = numpy.datetime64("2024-01-03", "ns")


def made_up_observations(random, latitude, longitude, depths, count=60_000) -> pandas.DataFrame:
    """Some observations sit exactly on grid points and levels, some in the seam or off the grid."""
    y = random.uniform(-89, 90, count)
    x = random.uniform(-180, 180, count)
    depth = random.uniform(0, 700, count)
    y[:9000] = random.choice(latitude, 9000)
    x[6000:15000] = random.choice(longitude, 9000)
    y[15000:15100], x[15100:15200] = latitude[-1], longitude[-1]
    x[16000:17000] = random.uniform(longitude[-1], 180, 1000)
    depth[20000:30000] = random.choice(depths, 10000)
    return pandas.DataFrame(
        {
            "observation_value": random.normal(10, 3, count),
            "latitude": y,
            "longitude": x,
            "first_day": START,
            "depth": depth if len(depths) > 1 else 0.0,
            "lead_day": random.integers(0, LEADS, count),
            "depth_bin": numpy.where(depth < 100, "0-100m", "100-700m"),
        }
    )


def as_prepared(table: pandas.DataFrame) -> PreparedObservations:
    table = table.sort_values("lead_day", kind="stable")
    bins = pandas.Categorical(table["depth_bin"])
    return PreparedObservations(
        START,
        list(bins.categories),
        numpy.searchsorted(table["lead_day"].to_numpy(), numpy.arange(LEADS + 1)),
        *(table[name].to_numpy() for name in ("latitude", "longitude", "depth", "observation_value")),
        bins.codes.astype("i8"),
    )


def check(xp, latitude, longitude, depths, is_global, dtype):
    to_host = xp.asnumpy if xp.__name__ == "cupy" else numpy.asarray
    random = numpy.random.default_rng(5)
    field = random.normal(10, 3, (LEADS, len(depths), latitude.size, longitude.size)).astype(dtype)
    field[:, :, random.random(field.shape[2:]) < 0.1] = numpy.nan
    field[:, -1][:, random.random(field.shape[2:]) < 0.2] = numpy.nan
    observations = made_up_observations(random, latitude, longitude, depths).sort_values("lead_day", kind="stable")
    model = xarray.DataArray(
        field[None],
        dims=("first_day_datetime", "lead_day_index", "depth", "latitude", "longitude"),
        coords={
            "first_day_datetime": [START],
            "lead_day_index": range(LEADS),
            "depth": depths,
            "latitude": latitude,
            "longitude": longitude,
        },
    )
    if len(depths) == 1:
        model = model.isel(depth=0, drop=True)
    began = time.perf_counter()
    theirs = _interpolate_model_to_observations(model, observations)
    their_sums = _class4_start_sums(observations.assign(model_value=theirs), "any")
    their_seconds = time.perf_counter() - began

    began = time.perf_counter()
    scores = ObservationScores(xp, latitude, longitude, depths, is_global, as_prepared(observations), LEADS)
    fields = [xp.asarray(field[lead, : scores.levels]) for lead in range(LEADS)]
    for lead in range(LEADS):
        scores.add(lead, fields[lead])
    sums = scores.table("any")
    seconds = time.perf_counter() - began
    ours = numpy.concatenate([to_host(scores.model_values(lead, fields[lead])) for lead in range(LEADS)])

    differently_missing = (numpy.isnan(ours) != numpy.isnan(theirs)).sum()
    keys = ["depth_bin", "lead_day"]
    their_sums, sums = (table.sort_values(keys).reset_index(drop=True) for table in (their_sums, sums))
    same_counts = all((their_sums[name] == sums[name]).all() for name in (*keys, "scored", "count", "missing"))
    relative = (sums["sum_of_squares"] / their_sums["sum_of_squares"] - 1).abs().max()
    print(
        f"  {dtype}: missing {numpy.isnan(ours).sum()} and {numpy.isnan(theirs).sum()}, {differently_missing} differ,"
        f" largest gap {numpy.nanmax(numpy.abs(ours - theirs)):.1e}, sums {relative:.1e} relative,"
        f" same counts {same_counts}, {seconds:.3f} s against {their_seconds:.3f} s"
    )
    assert differently_missing == 0 and same_counts and relative < 1e-6


if __name__ == "__main__":
    if "gpu" in sys.argv:
        import cupy as array_module
    else:
        array_module = numpy
    levels = numpy.array([0.494025, 5.078224, 47.37369, 92.32607, 222.4752, 318.12741, 541.08893, 643.56677])
    grids = {
        "global": (numpy.arange(-80, 90.5, 0.5), numpy.arange(-180, 180, 0.5), True),
        "region": (numpy.arange(20, 50, 0.25), numpy.arange(-60, 0, 0.25), False),
    }
    for name, (rows, columns, is_whole) in grids.items():
        for depths in (levels, levels[:1]):
            print(name, len(depths), "levels")
            for kind in ("f4", "f8"):
                check(array_module, rows, columns, depths, is_whole, kind)
