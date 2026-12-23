# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The areas of the ocean viewer. Every map cell with sea is in exactly one area, so that their sums add up.

Boxes are [west, south, east, north] in degrees, on the edges of the map cells of 5 degrees.
"""

import numpy

CELL_DEGREES = 5
CELL_ROWS = 180 // CELL_DEGREES
CELL_COLUMNS = 360 // CELL_DEGREES
CELL_COUNT = CELL_ROWS * CELL_COLUMNS

AREAS = {
    "arctic": {
        "label": "Arctic, north of 65° N, and White Sea",
        "boxes": [[-180, 65, 180, 90], [30, 60, 45, 65]],
    },
    "north-atlantic": {
        "label": "North Atlantic",
        "boxes": [
            [-75, 0, 10, 10],
            [-85, 10, -10, 15],
            [-95, 15, -15, 20],
            [-100, 20, -10, 30],
            [-90, 30, -5, 35],
            [-80, 35, -5, 40],
            [-75, 40, 0, 45],
            [-70, 45, 5, 50],
            [-85, 50, 10, 55],
            [-95, 55, 10, 60],
            [-95, 60, 15, 65],
        ],
    },
    "baltic": {"label": "Baltic Sea", "boxes": [[10, 50, 30, 60], [15, 60, 30, 65]]},
    "mediterranean": {
        "label": "Mediterranean Sea",
        "boxes": [
            [-5, 35, 0, 40],
            [0, 35, 20, 45],
            [10, 45, 15, 50],
            [10, 30, 40, 35],
            [20, 35, 40, 40],
            [20, 40, 25, 45],
        ],
    },
    "black-sea": {"label": "Black Sea", "boxes": [[25, 40, 45, 50]]},
    "south-atlantic": {"label": "South Atlantic", "boxes": [[-70, -40, 20, 0]]},
    "indian-ocean": {
        "label": "Indian Ocean, with Red Sea and Gulf",
        "boxes": [[30, 0, 100, 30], [20, -5, 105, 0], [20, -20, 140, -5], [20, -40, 145, -20]],
    },
    "north-pacific": {
        "label": "North Pacific",
        "boxes": [
            [100, 0, 180, 30],
            [115, 30, 180, 45],
            [135, 45, 180, 65],
            [-180, 0, -75, 10],
            [-180, 10, -85, 15],
            [-180, 15, -95, 20],
            [-180, 20, -100, 50],
            [-180, 50, -120, 65],
        ],
    },
    "south-pacific": {
        "label": "South Pacific",
        "boxes": [[105, -5, 180, 0], [140, -20, 180, -5], [145, -40, 180, -20], [-180, -40, -70, 0]],
    },
    "southern-ocean": {"label": "Southern Ocean, south of 40° S", "boxes": [[-180, -90, 180, -40]]},
}


def cell_numbers(latitude: numpy.ndarray, longitude: numpy.ndarray) -> numpy.ndarray:
    """Number of the map cell of each position, eastward from 180 W, then northward from 90 S."""
    rows = numpy.clip((latitude + 90) // CELL_DEGREES, 0, CELL_ROWS - 1)
    columns = ((longitude + 180) % 360) // CELL_DEGREES
    return (rows * CELL_COLUMNS + columns).astype(int)


def cells_in(boxes: list[list[int]]) -> numpy.ndarray:
    """In how many of the boxes each map cell is."""
    rows, columns = numpy.divmod(numpy.arange(CELL_COUNT), CELL_COLUMNS)
    south, west = rows * CELL_DEGREES - 90, columns * CELL_DEGREES - 180
    return sum(((west >= box[0]) & (west < box[2]) & (south >= box[1]) & (south < box[3])).astype(int) for box in boxes)
