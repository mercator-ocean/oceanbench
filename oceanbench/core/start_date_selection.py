# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
A selection of the start dates of a challenger: the given dates, or the first ones. The challengers of the library
open only the selected start dates when they are opened inside ``selecting_start_dates``; any other challenger is
opened whole, then reduced by ``select_start_dates``.
"""

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime

import pandas
import xarray

from oceanbench.core.runtime_configuration import parse_integer
from oceanbench.core.dataset_utils import Dimension


@dataclass(frozen=True)
class StartDateSelection:
    dates: tuple[date, ...] = ()
    count: int | None = None

    def __post_init__(self) -> None:
        if self.dates and self.count is not None:
            raise ValueError("Select start dates or a start date count, not both")
        if self.count is not None and self.count < 1:
            raise ValueError(f"The start date count must be at least 1, not {self.count}")
        if len(set(self.dates)) != len(self.dates):
            raise ValueError(f"The selected start dates repeat a date: {[day.isoformat() for day in self.dates]}")


def _parse_start_dates(text: str) -> tuple[date, ...]:
    try:
        return tuple(date.fromisoformat(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as error:
        raise ValueError(f"Start dates must be ISO dates separated by commas, not {text!r}: {error}") from error


def start_date_selection(dates_text: str = "", count_text: str = "") -> StartDateSelection:
    return StartDateSelection(
        dates=_parse_start_dates(dates_text),
        count=parse_integer("OCEANBENCH_START_COUNT", count_text, None),
    )


_current_selection: ContextVar[StartDateSelection] = ContextVar("start_date_selection", default=StartDateSelection())


@contextlib.contextmanager
def selecting_start_dates(selection: StartDateSelection):
    token = _current_selection.set(selection)
    try:
        yield
    finally:
        _current_selection.reset(token)


def _selected_positions(start_dates, selected_dates: tuple[date, ...]) -> list[int]:
    positions_by_date = {pandas.Timestamp(value).date(): position for position, value in enumerate(start_dates)}
    missing = [day.isoformat() for day in selected_dates if day not in positions_by_date]
    if missing:
        raise ValueError(f"The challenger has no start date {', '.join(missing)}")
    return [positions_by_date[day] for day in selected_dates]


def selected_first_day_datetimes(first_day_datetimes: list[datetime]) -> list[datetime]:
    selection = _current_selection.get()
    if selection.count is not None:
        return first_day_datetimes[: selection.count]
    if not selection.dates:
        return first_day_datetimes
    return [first_day_datetimes[position] for position in _selected_positions(first_day_datetimes, selection.dates)]


def select_start_dates(dataset: xarray.Dataset, selection: StartDateSelection) -> xarray.Dataset:
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    if selection.count is not None:
        return dataset.isel({start_date_dimension: slice(0, selection.count)})
    if not selection.dates:
        return dataset
    positions = _selected_positions(dataset[start_date_dimension].values, selection.dates)
    if positions == list(range(dataset.sizes[start_date_dimension])):
        return dataset
    return dataset.isel({start_date_dimension: positions})
