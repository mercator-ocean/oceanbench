# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import importlib.util
import json
from pathlib import Path

import numpy

from helpers.challenger_metadata import CHALLENGERS, challenger_label
from helpers.published_regions import GLOBAL_REGION_NAME
from helpers.s3_discovery import (
    DOWNLOADED_SCORES_DIRECTORY,
    discover_downloaded_scores_files,
    downloaded_scores_file_path,
)
from helpers.scores_export import ONE_DEGREE_SUFFIX
from helpers.scores_file_reader import get_captured_drawn_from_scores_file

REFERENCE_CHALLENGER_NAME = "glo12_persistence"
ONE_DEGREE_RESOLUTION = "1°"
_CELL_KEYS = ("variable", "depth", "lead_day")
_POINT_KEYS = ("captured", "drawn")
_ERROR_BAR_KEYS = ("map_covariance", "captured", "drawn")
_PAGE_DIGITS = 4
_UNSMOOTHED_WIDTH_KM = 0.0
_START_DATE_BOOTSTRAP_PATH = Path(__file__).resolve().parents[2] / "oceanbench" / "core" / "start_date_bootstrap.py"


def load_start_date_bootstrap():
    """Load the start date bootstrap from the package source, which the website does not install."""
    specification = importlib.util.spec_from_file_location("start_date_bootstrap", _START_DATE_BOOTSTRAP_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _cell_key(cell: dict) -> tuple:
    return tuple(cell[key] for key in _CELL_KEYS)


def _rounded(values: list | None) -> list | None:
    return (
        None if values is None else [None if value is None else float(f"{value:.{_PAGE_DIGITS}g}") for value in values]
    )


def _error_bars(cell: dict) -> dict | None:
    error_bars = cell.get("error_bars")
    return {key: _rounded(error_bars[key]) for key in _ERROR_BAR_KEYS} if error_bars else None


def _error_sums_by_start(cell: dict, start_dates: list[str], error_sum_columns: list[str]) -> numpy.ndarray:
    error_sums_by_date = dict(
        zip(cell["start_dates"], numpy.array([cell["per_start"][column] for column in error_sum_columns]).T)
    )
    return numpy.array([error_sums_by_date[start_date] for start_date in start_dates])


def _has_per_start(cell: dict | None) -> bool:
    return cell is not None and "per_start" in cell and "start_dates" in cell


def _compared_with_reference(cell: dict, reference_cell: dict | None, start_date_bootstrap) -> list | None:
    if cell is reference_cell or not (_has_per_start(cell) and _has_per_start(reference_cell)):
        return None
    start_dates = sorted(set(cell["start_dates"]) & set(reference_cell["start_dates"]))
    if len(start_dates) < start_date_bootstrap.MINIMUM_START_DATES:
        return None
    error_sum_columns = start_date_bootstrap.ERROR_SUM_COLUMNS
    return _rounded(
        start_date_bootstrap.paired_error_ratio_interval(
            _error_sums_by_start(cell, start_dates, error_sum_columns),
            _error_sums_by_start(reference_cell, start_dates, error_sum_columns),
        )
    )


def _point_value(cell: dict, key: str) -> float | None:
    value = cell[key]
    if not isinstance(value, list):
        return value
    widths = cell.get("smoothing_widths_km", [])
    return value[widths.index(_UNSMOOTHED_WIDTH_KM)] if _UNSMOOTHED_WIDTH_KM in widths else None


def _page_cell(cell: dict, reference_cell: dict | None, start_date_bootstrap) -> dict:
    return (
        {key: cell[key] for key in _CELL_KEYS}
        | {key: _point_value(cell, key) for key in _POINT_KEYS}
        | {
            "error_bars": _error_bars(cell),
            "compared_with_reference": _compared_with_reference(cell, reference_cell, start_date_bootstrap),
        }
    )


def page_cells(cells_by_challenger: dict[str, list[dict]]) -> dict[str, list[dict]]:
    start_date_bootstrap = load_start_date_bootstrap()
    reference_cells = {_cell_key(cell): cell for cell in cells_by_challenger.get(REFERENCE_CHALLENGER_NAME, [])}
    return {
        challenger_name: [
            _page_cell(cell, reference_cells.get(_cell_key(cell)), start_date_bootstrap) for cell in challenger_cells
        ]
        for challenger_name, challenger_cells in cells_by_challenger.items()
    }


def _is_one_degree(challenger_name: str) -> bool:
    return (
        challenger_name.endswith(ONE_DEGREE_SUFFIX)
        or CHALLENGERS.get(challenger_name, {}).get("resolution") == ONE_DEGREE_RESOLUTION
    )


def map_challengers(challenger_names) -> list[str]:
    return [challenger_name for challenger_name in challenger_names if not _is_one_degree(challenger_name)]


def taylor_diagram_data(version: str) -> dict:
    challenger_names = discover_downloaded_scores_files(DOWNLOADED_SCORES_DIRECTORY, version).get(
        GLOBAL_REGION_NAME, []
    )
    cells = {
        challenger_name: challenger_cells
        for challenger_name in map_challengers(challenger_names)
        if (
            challenger_cells := get_captured_drawn_from_scores_file(
                downloaded_scores_file_path(DOWNLOADED_SCORES_DIRECTORY, version, challenger_name, GLOBAL_REGION_NAME)
            )
        )
    }
    return {
        "version": version,
        "reference": REFERENCE_CHALLENGER_NAME,
        "ellipse_scale": float(load_start_date_bootstrap().ELLIPSE_SCALE),
        "labels": {
            challenger_name: challenger_label(challenger_name)
            for challenger_name in [*cells, REFERENCE_CHALLENGER_NAME]
        },
        "cells": page_cells(cells),
    }


def taylor_diagram_data_block(data: dict) -> str:
    serialized_data = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (
        "```{=html}\n" f'<script type="application/json" id="taylor-diagram-data">{serialized_data}</script>\n' "```\n"
    )
