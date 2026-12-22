# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Surface drift of many particles in several datasets at once, for numpy and cupy arrays.

Same scheme and same float32 steps as the Parcels run of OceanBench: Runge-Kutta 4 with steps of one hour, currents
linear in space and time, no current on land.
"""

import numpy

SECONDS_PER_DAY = 86400.0
STEP_SECONDS = 3600.0
STEPS_PER_DAY = 24
METERS_PER_DEGREE = 1000.0 * 1.852 * 60.0
HALO = 5
KILOMETERS_PER_DEGREE = 111


class Drift:
    """Moves particles [dataset, particle] one day at a time. A particle that leaves the grid becomes NaN."""

    def __init__(self, xp, latitude, longitude, is_global: bool, start_latitude, start_longitude, datasets_count: int):
        self.xp = xp
        self.halo = HALO if is_global else 0
        self.first_longitude = float(longitude[0])
        if is_global:
            longitude = numpy.concatenate([longitude[-HALO:] - 360, longitude, longitude[:HALO] + 360])
        self.latitude = xp.asarray(latitude.astype("f4"))
        self.longitude = xp.asarray(longitude.astype("f4"))
        shape = (datasets_count, start_latitude.size)
        self.y = xp.asarray(numpy.broadcast_to(start_latitude.astype("f4"), shape).copy())
        self.x = xp.asarray(numpy.broadcast_to(start_longitude.astype("f4"), shape).copy())
        self.dataset = xp.arange(datasets_count)[:, None]

    def surface_current(self, eastward, northward):
        """The two components [dataset, latitude, longitude] of one day as the particles see them."""
        currents = self.xp.stack([eastward, northward]).astype("f4")
        self.xp.nan_to_num(currents, copy=False, nan=0.0)
        if self.halo:
            currents = self.xp.concatenate(
                [currents[..., -self.halo :], currents, currents[..., : self.halo]], axis=-1
            )
        return currents

    def _cell(self, coordinate, position):
        """Index of the grid cell and the place in it, between 0 and 1."""
        xp = self.xp
        index = xp.clip(xp.searchsorted(coordinate, position) - 1, 0, coordinate.size - 2)
        lower = coordinate[index]
        return index, ((position - lower) / (coordinate[index + 1] - lower)).astype("f8")

    def _velocity(self, today, tomorrow, day_fraction, y, x):
        """Degrees per second, with the values outside the grid as NaN."""
        xp = self.xp
        if self.halo:
            x = xp.where(x < self.longitude[0], x + 360, xp.where(x > self.longitude[-1], x - 360, x)).astype("f4")
        row, eta = self._cell(self.latitude, y)
        column, xsi = self._cell(self.longitude, x)
        weights = ((1 - xsi) * (1 - eta), xsi * (1 - eta), xsi * eta, (1 - xsi) * eta)
        cell = (self.dataset * self.latitude.size + row) * self.longitude.size + column
        corners = (cell, cell + 1, cell + self.longitude.size + 1, cell + self.longitude.size)
        components = []
        for component in range(2):
            days = []
            for currents in (today, tomorrow):
                flat = currents[component].ravel()
                days.append(sum(weight * flat[corner] for weight, corner in zip(weights, corners)).astype("f4"))
            components.append(days[0] + (days[1] - days[0]) * numpy.float32(day_fraction))
        is_outside = (y < self.latitude[0]) | (y > self.latitude[-1])
        if not self.halo:
            is_outside |= (x < self.longitude[0]) | (x > self.longitude[-1])
        eastward = components[0] / (METERS_PER_DEGREE * xp.cos(y.astype("f8") * numpy.pi / 180))
        return (
            xp.where(is_outside, numpy.nan, components[1] / METERS_PER_DEGREE).astype("f4"),
            xp.where(is_outside, numpy.nan, eastward).astype("f4"),
        )

    def advance_one_day(self, today, tomorrow):
        """Moves all particles with the currents of two days, as given by surface_current, and returns their positions.

        Parcels still writes the last position of a particle that leaves the grid after the first step of a day.
        """
        xp = self.xp
        half = STEP_SECONDS / 2
        last_y = last_x = numpy.float32(numpy.nan)
        for step in range(STEPS_PER_DAY):
            y, x = self.y, self.x
            fractions = [(step + part) / STEPS_PER_DAY for part in (0, 0.5, 1)]
            v1, u1 = self._velocity(today, tomorrow, fractions[0], y, x)
            v2, u2 = self._velocity(today, tomorrow, fractions[1], y + v1 * half, x + u1 * half)
            v3, u3 = self._velocity(today, tomorrow, fractions[1], y + v2 * half, x + u2 * half)
            v4, u4 = self._velocity(today, tomorrow, fractions[2], y + v3 * STEP_SECONDS, x + u3 * STEP_SECONDS)
            moved_x = (u1 + 2 * u2 + 2 * u3 + u4) / 6 * STEP_SECONDS
            if self.halo:
                moved_x += 360 * (x < self.first_longitude).astype("f4")
                moved_x -= 360 * (x >= self.first_longitude + 360).astype("f4")
            self.y = (y + (v1 + 2 * v2 + 2 * v3 + v4) / 6 * STEP_SECONDS).astype("f4")
            self.x = (x + moved_x).astype("f4")
            if step > 0:
                is_lost = xp.isnan(self.y) & ~xp.isnan(y)
                last_y, last_x = xp.where(is_lost, y, last_y), xp.where(is_lost, x, last_x)
        is_gone = xp.isnan(self.y)
        return xp.where(is_gone, last_y, self.y), xp.where(is_gone, last_x, self.x)


def mean_distance(xp, y, x, reference_y, reference_x):
    """Mean distance in km over the particles, as euclidean_distance of the repo."""
    longitude_difference = x - reference_x
    longitude_difference = xp.where(
        xp.abs(longitude_difference) > 180,
        longitude_difference - 360 * xp.sign(longitude_difference),
        longitude_difference,
    )
    eastward = longitude_difference * KILOMETERS_PER_DEGREE * xp.cos(xp.deg2rad(reference_y))
    return xp.nanmean(xp.sqrt(((y - reference_y) * KILOMETERS_PER_DEGREE) ** 2 + eastward**2), axis=-1, dtype="f8")
