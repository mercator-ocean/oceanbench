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
            raise ValueError(
                f"The start date count must be at least 1, not {self.count}"
            )
        if len(set(self.dates)) != len(self.dates):
            raise ValueError(
                f"The selected start dates repeat a date: {[day.isoformat() for day in self.dates]}"
            )

    def is_empty(self) -> bool:
        return not self.dates and self.count is None


def parse_start_dates(text: str) -> tuple[date, ...]:
    """Comma separated ISO dates, such as ``2023-01-04,2023-01-11``."""
    try:
        return tuple(
            date.fromisoformat(part.strip()) for part in text.split(",") if part.strip()
        )
    except ValueError as error:
        raise ValueError(
            f"Start dates must be ISO dates separated by commas, not {text!r}: {error}"
        ) from error


def start_date_selection(
    dates_text: str = "", count_text: str = ""
) -> StartDateSelection:
    return StartDateSelection(
        dates=parse_start_dates(dates_text),
        count=parse_integer("OCEANBENCH_START_COUNT", count_text, None),
    )


_current_selection: ContextVar[StartDateSelection] = ContextVar(
    "start_date_selection", default=StartDateSelection()
)


@contextlib.contextmanager
def selecting_start_dates(selection: StartDateSelection):
    token = _current_selection.set(selection)
    try:
        yield
    finally:
        _current_selection.reset(token)


def selected_first_day_datetimes(first_day_datetimes: list[datetime]) -> list[datetime]:
    """The start dates of ``first_day_datetimes`` kept by the current selection, in the order of the selection."""
    selection = _current_selection.get()
    if selection.count is not None:
        return first_day_datetimes[: selection.count]
    if not selection.dates:
        return first_day_datetimes
    by_date = {pandas.Timestamp(value).date(): value for value in first_day_datetimes}
    missing = [day.isoformat() for day in selection.dates if day not in by_date]
    if missing:
        raise ValueError(f"The challenger has no start date {', '.join(missing)}")
    return [by_date[day] for day in selection.dates]


def select_start_dates(
    dataset: xarray.Dataset, selection: StartDateSelection
) -> xarray.Dataset:
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    if selection.count is not None:
        return dataset.isel({start_date_dimension: slice(0, selection.count)})
    if not selection.dates:
        return dataset
    available = {
        pandas.Timestamp(value).date(): position
        for position, value in enumerate(dataset[start_date_dimension].values)
    }
    missing = [day.isoformat() for day in selection.dates if day not in available]
    if missing:
        raise ValueError(f"The challenger has no start date {', '.join(missing)}")
    positions = [available[day] for day in selection.dates]
    if positions == list(range(dataset.sizes[start_date_dimension])):
        return dataset
    return dataset.isel({start_date_dimension: positions})
