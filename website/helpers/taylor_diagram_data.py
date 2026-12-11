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
_UNSMOOTHED_WIDTH_KM = 0.0
_ERROR_BAR_KEYS = ("map_covariance", "captured", "drawn")
_PAGE_DIGITS = 4
# The website build does not install oceanbench: the bootstrap module, which needs numpy only, is loaded from its file.
_START_DATE_BOOTSTRAP_PATH = Path(__file__).resolve().parents[2] / "oceanbench" / "core" / "start_date_bootstrap.py"


def _load_start_date_bootstrap():
    specification = importlib.util.spec_from_file_location("start_date_bootstrap", _START_DATE_BOOTSTRAP_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


_start_date_bootstrap = _load_start_date_bootstrap()


def _cell_key(cell: dict) -> tuple:
    return tuple(cell[key] for key in _CELL_KEYS)


def _rounded(values: list | None) -> list | None:
    return (
        None if values is None else [None if value is None else float(f"{value:.{_PAGE_DIGITS}g}") for value in values]
    )


def _error_bars(cell: dict) -> dict | None:
    error_bars = cell.get("error_bars")
    return {key: _rounded(error_bars[key]) for key in _ERROR_BAR_KEYS} if error_bars else None


def _error_sums_by_start(cell: dict, start_dates: list[str]) -> numpy.ndarray:
    error_sums_by_date = dict(
        zip(
            cell["start_dates"],
            numpy.array([cell["per_start"][column] for column in _start_date_bootstrap.ERROR_SUM_COLUMNS]).T,
        )
    )
    zeros = numpy.zeros(len(_start_date_bootstrap.ERROR_SUM_COLUMNS))
    return numpy.array([error_sums_by_date.get(start_date, zeros) for start_date in start_dates])


def _has_per_start(cell: dict | None) -> bool:
    return cell is not None and "per_start" in cell and "start_dates" in cell


def _compared_with_reference(cell: dict, reference_cell: dict | None) -> list | None:
    """
    The 95 % interval of the error of a cell over that of the same cell of the reference, minus one, both on the same
    redrawn start dates: None for the reference itself or when either file has no per start sums.
    """
    if cell is reference_cell or not (_has_per_start(cell) and _has_per_start(reference_cell)):
        return None
    start_dates = sorted(set(cell["start_dates"]) | set(reference_cell["start_dates"]))
    return _rounded(
        _start_date_bootstrap.paired_error_ratio_interval(
            _error_sums_by_start(cell, start_dates), _error_sums_by_start(reference_cell, start_dates)
        )
    )


def _point_value(cell: dict, key: str) -> float | None:
    value = cell[key]
    if not isinstance(value, list):
        return value
    widths = cell.get("smoothing_widths_km", [])
    return value[widths.index(_UNSMOOTHED_WIDTH_KM)] if _UNSMOOTHED_WIDTH_KM in widths else None


def _page_cell(cell: dict, reference_cell: dict | None) -> dict:
    return (
        {key: cell[key] for key in _CELL_KEYS}
        | {key: _point_value(cell, key) for key in _POINT_KEYS}
        | {
            "error_bars": _error_bars(cell),
            "compared_with_reference": _compared_with_reference(cell, reference_cell),
        }
    )


def page_cells(cells_by_challenger: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """
    The cells the page draws: the captured and drawn point of every challenger, with its error bars and the interval
    of its error compared with the reference on the same redrawn start dates. Scores files written before the point
    became one number hold one value per smoothing width: the page takes the unsmoothed one.
    """
    reference_cells = {_cell_key(cell): cell for cell in cells_by_challenger.get(REFERENCE_CHALLENGER_NAME, [])}
    return {
        challenger_name: [_page_cell(cell, reference_cells.get(_cell_key(cell))) for cell in challenger_cells]
        for challenger_name, challenger_cells in cells_by_challenger.items()
    }


def _is_one_degree(challenger_name: str) -> bool:
    return (
        challenger_name.endswith(ONE_DEGREE_SUFFIX)
        or CHALLENGERS.get(challenger_name, {}).get("resolution") == ONE_DEGREE_RESOLUTION
    )


def map_challengers(challenger_names) -> list[str]:
    """The challengers the map draws: every challenger except the 1° ones."""
    return [challenger_name for challenger_name in challenger_names if not _is_one_degree(challenger_name)]


def taylor_diagram_data(version: str) -> dict:
    """The captured and drawn cells of each global challenger of a version that has them, without the 1° ones."""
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
        "ellipse_scale": float(_start_date_bootstrap.ELLIPSE_SCALE),
        "labels": {challenger_name: challenger_label(challenger_name) for challenger_name in cells},
        "cells": page_cells(cells),
    }


def taylor_diagram_data_block(data: dict) -> str:
    serialized_data = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (
        "```{=html}\n" f'<script type="application/json" id="taylor-diagram-data">{serialized_data}</script>\n' "```\n"
    )
