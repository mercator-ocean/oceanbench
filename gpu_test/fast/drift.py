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


# The same day of _advance_one_day_with_library, for one particle per thread. With the library each of the 96 velocities
# of a day takes about 60 small calls, and the time goes in starting them.
ONE_DAY_KERNEL = """
__device__ int cell_of(const float* coordinate, int size, float position, double* place)
{
    int low = 0, high = size;
    while (low < high) {
        int middle = (low + high) / 2;
        if (coordinate[middle] < position || position != position) low = middle + 1; else high = middle;
    }
    int index = low - 1;
    if (index > size - 2) index = size - 2;
    if (index < 0) index = 0;
    *place = (double)((position - coordinate[index]) / (coordinate[index + 1] - coordinate[index]));
    return index;
}

__device__ float at(const float* field, long long cell, int width, const double* weights)
{
    return (float)(weights[0] * field[cell] + weights[1] * field[cell + 1]
        + weights[2] * field[cell + width + 1] + weights[3] * field[cell + width]);
}

struct Grid {
    const float *latitude, *longitude, *eastward_today, *northward_today, *eastward_tomorrow, *northward_tomorrow;
    int height, width;
    bool has_halo;
    double meters_per_degree;
};

__device__ void velocity(const Grid& grid, float fraction, float y, float x, float* v, float* u)
{
    float west = grid.longitude[0], east = grid.longitude[grid.width - 1];
    if (grid.has_halo) {
        if (x < west) x = x + 360.0f;
        else if (x > east) x = x - 360.0f;
    }
    bool is_outside = y < grid.latitude[0] || y > grid.latitude[grid.height - 1];
    if (!grid.has_halo) is_outside = is_outside || x < west || x > east;
    if (is_outside || y != y || x != x) {
        *v = *u = nanf("");
        return;
    }
    double eta, xsi;
    int row = cell_of(grid.latitude, grid.height, y, &eta);
    int column = cell_of(grid.longitude, grid.width, x, &xsi);
    double weights[4] = {(1 - xsi) * (1 - eta), xsi * (1 - eta), xsi * eta, (1 - xsi) * eta};
    long long cell = (long long)row * grid.width + column;
    float eastward = at(grid.eastward_today, cell, grid.width, weights);
    float northward = at(grid.northward_today, cell, grid.width, weights);
    eastward += (at(grid.eastward_tomorrow, cell, grid.width, weights) - eastward) * fraction;
    northward += (at(grid.northward_tomorrow, cell, grid.width, weights) - northward) * fraction;
    *u = (float)(eastward / (grid.meters_per_degree * cos((double)y * 3.141592653589793 / 180)));
    *v = northward / (float)grid.meters_per_degree;
}

extern "C" __global__ void one_day(
    const float* latitude, const float* longitude, const float* today, const float* tomorrow,
    int height, int width, int datasets, int particles, int has_halo, float first_longitude,
    double meters_per_degree, float step_seconds, int steps, float* all_y, float* all_x, float* seen_y, float* seen_x)
{
    long long count = (long long)datasets * particles;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count; i += gridDim.x * (long long)blockDim.x) {
        long long size = (long long)height * width, offset = i / particles * size;
        Grid grid = {latitude, longitude, today + offset, today + datasets * size + offset,
            tomorrow + offset, tomorrow + datasets * size + offset, height, width, has_halo != 0, meters_per_degree};
        float y = all_y[i], x = all_x[i], last_y = nanf(""), last_x = nanf(""), half = step_seconds / 2;
        for (int step = 0; step < steps; step++) {
            float v1, u1, v2, u2, v3, u3, v4, u4;
            float middle = (float)((step + 0.5) / steps);
            velocity(grid, (float)((double)step / steps), y, x, &v1, &u1);
            velocity(grid, middle, y + v1 * half, x + u1 * half, &v2, &u2);
            velocity(grid, middle, y + v2 * half, x + u2 * half, &v3, &u3);
            velocity(grid, (float)((step + 1.0) / steps), y + v3 * step_seconds, x + u3 * step_seconds, &v4, &u4);
            float moved_x = (u1 + 2 * u2 + 2 * u3 + u4) / 6 * step_seconds;
            if (has_halo) {
                if (x < first_longitude) moved_x += 360;
                if (x >= first_longitude + 360) moved_x -= 360;
            }
            float new_y = y + (v1 + 2 * v2 + 2 * v3 + v4) / 6 * step_seconds;
            float new_x = x + moved_x;
            if (step > 0 && new_y != new_y && y == y) {
                last_y = y;
                last_x = x;
            }
            y = new_y;
            x = new_x;
        }
        all_y[i] = y;
        all_x[i] = x;
        seen_y[i] = y != y ? last_y : y;
        seen_x[i] = y != y ? last_x : x;
    }
}
"""


class Drift:
    """Moves particles [dataset, particle] one day at a time. A particle that leaves the grid becomes NaN."""

    kernel = None
    with_library = False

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
        if self.xp is numpy or self.with_library:
            return self._advance_one_day_with_library(today, tomorrow)
        xp = self.xp
        if Drift.kernel is None:
            # Without joined multiplications and additions, as on the CPU.
            Drift.kernel = xp.RawKernel(ONE_DAY_KERNEL, "one_day", options=("-fmad=false",))
        self.y, self.x = self.y.copy(), self.x.copy()
        seen_y, seen_x = xp.empty_like(self.y), xp.empty_like(self.x)
        block = 128
        sizes = (self.latitude.size, self.longitude.size, *self.y.shape, int(self.halo > 0))
        Drift.kernel(
            (-(-self.y.size // block),),
            (block,),
            (
                *(self.latitude, self.longitude, today, tomorrow),
                *(numpy.int32(size) for size in sizes),
                *(numpy.float32(self.first_longitude), numpy.float64(METERS_PER_DEGREE), numpy.float32(STEP_SECONDS)),
                *(numpy.int32(STEPS_PER_DAY), self.y, self.x, seen_y, seen_x),
            ),
        )
        return seen_y, seen_x

    def _advance_one_day_with_library(self, today, tomorrow):
        """The same with numpy or cupy calls."""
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
