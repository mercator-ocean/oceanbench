# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Scores against observations (Class IV). The observations of a start are prepared once, whatever the model."""

from dataclasses import dataclass

import numpy
import pandas

from oceanbench.core.classIV import CLASS4_SUM_COLUMNS, _observations_in_shared_population
from oceanbench.core.classIV_support import reset_class4_observations_cache


@dataclass
class PreparedObservations:
    """The observations of one variable and one start, sorted by lead day."""

    first_day: numpy.datetime64
    bin_labels: list[str]
    lead_edges: numpy.ndarray
    latitude: numpy.ndarray
    longitude: numpy.ndarray
    depth: numpy.ndarray
    value: numpy.ndarray
    bin_code: numpy.ndarray


def prepare_start(observations, variable_keys, leads: int, population_layers) -> dict[str, PreparedObservations]:
    reset_class4_observations_cache()
    prepared = {}
    for key in variable_keys:
        table = _observations_in_shared_population(observations, key, leads, population_layers)
        if table is None:
            continue
        (first_day,) = table["first_day"].unique()
        table = table.sort_values("lead_day", kind="stable")
        bins = pandas.Categorical(table["depth_bin"])
        prepared[key] = PreparedObservations(
            numpy.datetime64(first_day),
            list(bins.categories),
            numpy.searchsorted(table["lead_day"].to_numpy(), numpy.arange(leads + 1)),
            *(table[column].to_numpy() for column in ("latitude", "longitude", "depth", "observation_value")),
            bins.codes.astype("i8"),
        )
    reset_class4_observations_cache()
    return prepared


def save_prepared(path, prepared: dict[str, PreparedObservations]) -> None:
    arrays = {}
    for key, item in prepared.items():
        for name, value in vars(item).items():
            arrays[f"{key}/{name}"] = numpy.asarray(value)
    with open(path, "wb") as file:
        numpy.savez(file, **arrays)


def load_prepared(path) -> dict[str, PreparedObservations]:
    with numpy.load(path) as arrays:
        fields = {}
        for name in arrays.files:
            key, attribute = name.split("/")
            fields.setdefault(key, {})[attribute] = arrays[name]
    for item in fields.values():
        item["first_day"] = item["first_day"][()]
        item["bin_labels"] = item["bin_labels"].tolist()
    return {key: PreparedObservations(**item) for key, item in fields.items()}


def needed_levels(depths: numpy.ndarray, observed_depths: numpy.ndarray) -> int:
    """How many model levels, from the surface, are needed to interpolate to these depths."""
    return min(len(depths), max(int(numpy.searchsorted(depths, observed_depths.max())) + 1, 2))


class ObservationScores:
    """Sums of squared errors at the observations of one variable and one start, for one model grid.

    `add` takes the levels of one lead day [level, latitude, longitude], from the surface down.
    """

    def __init__(self, xp, latitude, longitude, depths, is_global: bool, observations: PreparedObservations, leads: int):
        self.xp, self.observations, self.leads = xp, observations, leads
        self.bins = len(observations.bin_labels)
        self.levels = needed_levels(depths, observations.depth) if len(depths) > 1 else 1
        # Three sums for each depth bin and lead day: squared error, scored, all.
        self.sums = numpy.zeros((3, self.bins, leads))
        self.value = xp.asarray(observations.value)
        self.bin_code = xp.asarray(observations.bin_code)
        self._place_horizontally(latitude, longitude, is_global)
        self._place_vertically(depths[: self.levels])
        self.width = longitude.size

    def _place_horizontally(self, latitude, longitude, is_global: bool) -> None:
        xp = self.xp
        x = self.observations.longitude
        is_on_grid = (x >= longitude[0]) & (x <= longitude[-1])
        columns = longitude.astype("f8")
        if is_global and not is_on_grid.all():
            x = numpy.where(is_on_grid, x, longitude[0] + (x - longitude[0]) % 360)
            columns = numpy.append(columns, longitude[0] + 360)
        self.row, self.row_weight, is_in_rows = self._cell(latitude.astype("f8"), self.observations.latitude)
        self.west, self.west_weight, is_in_columns = self._cell(columns, x)
        # A point exactly on the last column belongs to the cell on its west side, not to the seam.
        is_last_column = xp.asarray(x == longitude[-1])
        self.west = xp.where(is_last_column, longitude.size - 2, self.west)
        self.west_weight = xp.where(is_last_column, 1.0, self.west_weight)
        self.east = (self.west + 1) % longitude.size
        self.is_inside = is_in_rows & is_in_columns
        self.row = self.row.astype(xp.int64)

    def _cell(self, grid: numpy.ndarray, positions: numpy.ndarray):
        xp = self.xp
        grid, positions = xp.asarray(grid), xp.asarray(positions).astype("f8")
        index = xp.clip(xp.searchsorted(grid, positions, side="right") - 1, 0, grid.size - 2)
        weight = (positions - grid[index]) / (grid[index + 1] - grid[index])
        return index, weight, (positions >= grid[0]) & (positions <= grid[-1])

    def _place_vertically(self, depths: numpy.ndarray) -> None:
        xp = self.xp
        target = self.observations.depth
        if len(depths) == 1:
            self.lower = self.upper = xp.zeros(target.size, dtype=xp.int64)
            self.depth_weight = xp.zeros(target.size)
            return
        insertion = numpy.searchsorted(depths, target)
        upper = numpy.clip(insertion, 0, len(depths) - 1)
        lower = numpy.where(depths[upper] == target, upper, numpy.clip(insertion - 1, 0, len(depths) - 1))
        thickness = depths[upper] - depths[lower]
        is_same = numpy.isclose(depths[lower], depths[upper])
        weight = numpy.where(is_same, 0, (target - depths[lower]) / numpy.where(is_same, 1, thickness))
        self.lower, self.upper, self.depth_weight = xp.asarray(lower), xp.asarray(upper), xp.asarray(weight)

    def model_values(self, lead: int, field):
        """The model at the observations of a lead day. A missing corner gives a missing value."""
        xp = self.xp
        chosen = slice(*self.observations.lead_edges[lead : lead + 2].tolist())
        flat = field.reshape(-1)
        plane = field.shape[-2] * field.shape[-1]
        south, west, east = self.row[chosen] * self.width, self.west[chosen], self.east[chosen]
        north_weight, east_weight = self.row_weight[chosen], self.west_weight[chosen]

        def at_level(level):
            corner = level * plane + south
            low = flat[corner + west] * (1 - east_weight) + flat[corner + east] * east_weight
            corner = corner + self.width
            high = flat[corner + west] * (1 - east_weight) + flat[corner + east] * east_weight
            return low * (1 - north_weight) + high * north_weight

        lower = at_level(self.lower[chosen])
        if self.levels > 1:
            lower = lower + self.depth_weight[chosen] * (at_level(self.upper[chosen]) - lower)
        return xp.where(self.is_inside[chosen], lower, numpy.nan)

    def add(self, lead: int, field) -> None:
        xp = self.xp
        chosen = slice(*self.observations.lead_edges[lead : lead + 2].tolist())
        if chosen.start == chosen.stop:
            return
        model = self.model_values(lead, field)
        is_scored = ~xp.isnan(model)
        squared_error = xp.where(is_scored, (model - self.value[chosen]) ** 2, 0.0)
        code = self.bin_code[chosen]
        sums = xp.stack(
            [
                xp.bincount(code, weights=weights, minlength=self.bins)
                for weights in (squared_error, is_scored.astype("f8"), xp.ones(code.size))
            ]
        )
        self.sums[..., lead] = sums if xp is numpy else xp.asnumpy(sums)

    def table(self, variable_key: str) -> pandas.DataFrame:
        """Same columns as the sums of the repo, one row for each depth bin and lead day with observations."""
        bins, leads = numpy.nonzero(self.sums[2])
        squared_error, scored, count = self.sums[:, bins, leads]
        columns = {
            "variable": variable_key,
            "first_day": pandas.Timestamp(self.observations.first_day),
            "depth_bin": numpy.array(self.observations.bin_labels, dtype=object)[bins],
            "lead_day": leads,
            "sum_of_squares": squared_error,
            "scored": scored.astype("i8"),
            "count": count.astype("i8"),
            "missing": (count - scored).astype("i8"),
        }
        return pandas.DataFrame(columns)[CLASS4_SUM_COLUMNS]
