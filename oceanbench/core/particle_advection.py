# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Particle positions of the Lagrangian metric in numpy or cupy, with the numbers of the Parcels simulation.

Same scheme and same rounding as Parcels: Runge-Kutta 4 with a step of one hour, bilinear in space, linear in time,
positions and currents in single precision, land as zero current, five halo columns on a global grid.
"""

from dataclasses import dataclass

import numpy
import xarray

from oceanbench.core.arrays import beside, on_cpu
from oceanbench.core.dataset_utils import Dimension, Variable, is_global_longitude_grid

_STEPS_PER_DAY = 24
_STEP_SECONDS = 3600
_HALO_COLUMNS = 5
_METERS_PER_DEGREE = 1000 * 1.852 * 60


@dataclass(frozen=True)
class _Grid:
    latitudes: numpy.ndarray
    longitudes: numpy.ndarray
    first_longitude: float | None


def _with_halo(values: numpy.ndarray, offset: float) -> numpy.ndarray:
    return numpy.concatenate(
        [values[..., -_HALO_COLUMNS:] - offset, values, values[..., :_HALO_COLUMNS] + offset], axis=-1
    )


def _grid(dataset: xarray.Dataset) -> _Grid:
    latitudes = dataset[Dimension.LATITUDE.key()].values.astype("f4")
    longitudes = dataset[Dimension.LONGITUDE.key()].values
    first_longitude = numpy.float32(longitudes[0]) if is_global_longitude_grid(longitudes) else None
    longitudes = longitudes.astype("f4") if first_longitude is None else _with_halo(longitudes.astype("f4"), 360)
    currents = dataset[Variable.NORTHWARD_SEA_WATER_VELOCITY.key()]
    return _Grid(beside(latitudes, currents), beside(longitudes, currents), first_longitude)


def _currents_of_day(dataset: xarray.Dataset, day: int, grid: _Grid) -> numpy.ndarray:
    components = [
        dataset[variable.key()].isel({Dimension.TIME.key(): day}).data
        for variable in (Variable.NORTHWARD_SEA_WATER_VELOCITY, Variable.EASTWARD_SEA_WATER_VELOCITY)
    ]
    currents = numpy.nan_to_num(numpy.stack(components).astype("f4"), nan=0.0)
    return (currents if grid.first_longitude is None else _with_halo(currents, 0)).reshape(2, -1)


def _cells_and_places(coordinates: numpy.ndarray, positions: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    cells = numpy.clip(numpy.searchsorted(coordinates, positions) - 1, 0, coordinates.size - 2)
    lower = coordinates[cells]
    return cells, ((positions - lower) / (coordinates[cells + 1] - lower)).astype("f8")


def _longitudes_in_grid(grid: _Grid, longitudes: numpy.ndarray) -> numpy.ndarray:
    if grid.first_longitude is None:
        return longitudes
    return (
        longitudes
        + numpy.float32(360) * (longitudes < grid.longitudes[0])
        - numpy.float32(360) * (longitudes > grid.longitudes[-1])
    )


def _velocities(
    grid: _Grid, today: numpy.ndarray, tomorrow: numpy.ndarray, day_fraction: float, positions: numpy.ndarray
) -> numpy.ndarray:
    latitudes, longitudes = positions[0], _longitudes_in_grid(grid, positions[1])
    rows, row_places = _cells_and_places(grid.latitudes, latitudes)
    columns, column_places = _cells_and_places(grid.longitudes, longitudes)
    width = grid.longitudes.size
    first_corners = rows * width + columns
    corners = numpy.stack([first_corners, first_corners + 1, first_corners + width + 1, first_corners + width])
    weights = numpy.stack(
        [
            (1 - column_places) * (1 - row_places),
            column_places * (1 - row_places),
            column_places * row_places,
            (1 - column_places) * row_places,
        ]
    )
    start, end = ((weights * currents[:, corners]).sum(axis=1).astype("f4") for currents in (today, tomorrow))
    meters_per_second = start + (end - start) * numpy.float32(day_fraction)
    meters_per_degree = _METERS_PER_DEGREE * numpy.stack(
        [numpy.ones_like(row_places), numpy.cos(latitudes.astype("f8") * numpy.pi / 180)]
    )
    is_inside = (
        (latitudes >= grid.latitudes[0])
        & (latitudes <= grid.latitudes[-1])
        & (longitudes >= grid.longitudes[0])
        & (longitudes <= grid.longitudes[-1])
    )
    return numpy.where(is_inside, meters_per_second / meters_per_degree, numpy.nan).astype("f4")


def _positions_after_step(
    grid: _Grid, today: numpy.ndarray, tomorrow: numpy.ndarray, step: int, positions: numpy.ndarray
) -> numpy.ndarray:
    def velocities(part_of_step: float, moved_positions: numpy.ndarray) -> numpy.ndarray:
        return _velocities(grid, today, tomorrow, (step + part_of_step) / _STEPS_PER_DAY, moved_positions)

    first = velocities(0, positions)
    second = velocities(0.5, positions + first * (_STEP_SECONDS / 2))
    third = velocities(0.5, positions + second * (_STEP_SECONDS / 2))
    fourth = velocities(1, positions + third * _STEP_SECONDS)
    move = (first + 2 * second + 2 * third + fourth) / 6 * _STEP_SECONDS
    if grid.first_longitude is None:
        return positions + move
    turns = (positions[1] < grid.first_longitude).astype("f4") - (positions[1] >= grid.first_longitude + 360)
    return positions + (move + numpy.stack([numpy.zeros_like(turns), 360 * turns])).astype("f4")


def _positions_after_day(
    grid: _Grid, today: numpy.ndarray, tomorrow: numpy.ndarray, positions: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    """
    The positions to go on with, NaN for the particles that left the grid, and the positions to write: Parcels writes
    the last position of a particle that leaves after the first step of the day.
    """
    after_first_step = _positions_after_step(grid, today, tomorrow, 0, positions)
    current, written = after_first_step, after_first_step
    for step in range(1, _STEPS_PER_DAY):
        current = _positions_after_step(grid, today, tomorrow, step, current)
        written = numpy.where(numpy.isnan(current).any(axis=0), written, current)
    return numpy.where(numpy.isnan(current).any(axis=0), numpy.float32(numpy.nan), current), written


def particle_positions(dataset: xarray.Dataset, latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> xarray.Dataset:
    """Daily positions, dimensions particle and time, of particles that start at the first time of the dataset."""
    grid = _grid(dataset)
    days_count = dataset.sizes[Dimension.TIME.key()]
    current = beside(numpy.stack([latitudes, longitudes]).astype("f4"), grid.latitudes)
    written_by_day = [current]
    tomorrow = _currents_of_day(dataset, 0, grid)
    for day in range(1, days_count):
        today, tomorrow = tomorrow, _currents_of_day(dataset, day, grid)
        current, written = _positions_after_day(grid, today, tomorrow, current)
        written_by_day = [*written_by_day, written]
    written_latitudes, written_longitudes = on_cpu(numpy.stack(written_by_day, axis=-1))
    return xarray.Dataset(
        {
            "lat": (["particle", "time"], written_latitudes),
            "lon": (["particle", "time"], written_longitudes),
        },
        coords={
            "time": dataset.time,
            "particle": numpy.arange(latitudes.size),
            "lat0": ("particle", latitudes),
            "lon0": ("particle", longitudes),
        },
    )
