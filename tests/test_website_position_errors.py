# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import gzip
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))

from helpers.ocean_areas import cell_numbers  # noqa: E402
from helpers.position_errors import SATELLITE_VARIABLE, build_position_errors, write_part  # noqa: E402
from test_website_yearly_errors import VARIABLE, _matchups, _read  # noqa: E402

FIRST_CELL, SECOND_CELL = cell_numbers(numpy.array([2.5, 52.5]), numpy.array([-177.5, 12.5]))


def _built(tmp_path: Path) -> Path:
    with ThreadPoolExecutor(1) as executor:
        build_position_errors(_matchups(tmp_path / "matchups"), tmp_path / "positions", executor)
    return tmp_path / "positions" / VARIABLE / "0-5m"


def _block(directory: Path, table: int, name: str, cell: int, columns: int) -> list[list[int]]:
    lengths = _read(directory / "lengths.bin")[:, table].astype(int)
    start = lengths[:cell].sum()
    values = gzip.decompress((directory / name).read_bytes()[start : start + lengths[cell]])
    pairs = numpy.frombuffer(values, "u1").reshape(columns, 2, -1)
    return (pairs[:, 0] + 256 * pairs[:, 1].astype(int)).tolist()


def test_observations_of_one_position_and_start_date_are_joined(tmp_path):
    directory = _built(tmp_path) / "2"
    assert _block(directory, 0, "positions.bin", FIRST_CELL, 5) == [
        [0, 1],
        [25000, 25000],
        [25000, 25000],
        [2, 2],
        [1, 1],
    ]
    together = round(((0.1**2 + 0.3**2) / 2) ** 0.5 * 1000)
    assert _block(directory, 1, "error.glonet.bin", FIRST_CELL, 1) == [[together, together]]


def test_only_observations_of_every_model_with_this_lead_day_are_kept(tmp_path):
    directory = _built(tmp_path) / "1"
    assert _block(directory, 0, "positions.bin", FIRST_CELL, 5)[3] == [1, 1]
    assert _block(directory, 2, "error.langya.bin", SECOND_CELL, 1) == [[400, 400]]


def test_each_instrument_is_listed_once_for_each_start_date_in_a_cell(tmp_path):
    values = gzip.decompress((_built(tmp_path) / "1" / "instruments.bin").read_bytes())
    pairs = numpy.frombuffer(values, "u1").reshape(3, 2, -1)
    cells, starts, numbers = (pairs[:, 0] + 256 * pairs[:, 1].astype(int)).tolist()
    assert cells == [FIRST_CELL, FIRST_CELL, SECOND_CELL, SECOND_CELL]
    assert (starts, numbers) == ([0, 1, 0, 1], [1, 1, 2, 2])


def test_the_instrument_of_the_sea_level_is_the_mission(tmp_path):
    matchups = Path(_matchups(tmp_path / "matchups"))
    starts = [path.name for path in (matchups / "observations").glob("*-*")]
    for file in matchups.glob(f"*/**/{VARIABLE}.parquet"):
        file.rename(file.with_name(f"{SATELLITE_VARIABLE}.parquet"))
    write_part(str(matchups), tmp_path, ["glonet"], sorted(starts), SATELLITE_VARIABLE, (1, "0-5m"))
    directory = tmp_path / SATELLITE_VARIABLE / "0-5m" / "1"
    assert _block(directory, 0, "positions.bin", SECOND_CELL, 5)[4] == [1, 1]


def test_only_cells_and_models_with_numbers_take_place(tmp_path):
    directory = _built(tmp_path)
    lengths = _read(directory / "1" / "lengths.bin")
    assert lengths.shape[1] == 3
    assert numpy.flatnonzero(lengths[:, 0]).tolist() == sorted([FIRST_CELL, SECOND_CELL])
    assert _read(directory / "2" / "lengths.bin").shape[1] == 2
    assert lengths.sum(axis=0) == pytest.approx(
        [(directory / "1" / f"{name}.bin").stat().st_size for name in ("positions", "error.glonet", "error.langya")]
    )
