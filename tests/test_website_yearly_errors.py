# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
import pyarrow
import pyarrow.parquet
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))

from helpers.ocean_areas import AREAS, CELL_COUNT, cell_numbers, cells_in  # noqa: E402
from helpers.yearly_errors import build_yearly_errors, packed, rounded  # noqa: E402

VARIABLE = "sea_water_salinity"
STARTS = ["2024-01-03", "2024-01-10"]
LATITUDES = [2.5, 2.5, 52.5]
LONGITUDES = [-177.5, -177.5, 12.5]
OBSERVATIONS = {
    "latitude": [int(value * 10000) for value in LATITUDES],
    "longitude": [int(value * 10000) for value in LONGITUDES],
    "depth": [115, 200, 50],
    "time": [60, 60, 120],
    "observation": [35000, 35100, 7000],
    "platform": ["float 1", "float 1", "float 2"],
    "instrument": ["argo", "argo", "argo"],
}
OBSERVATION_STEPS = {"latitude": 0.0001, "longitude": 0.0001, "depth": 0.01, "time": 1, "observation": 0.001}
LAND = [
    [-120, 50, -95, 65],
    [-95, 50, -85, 55],
    [-100, 45, -70, 50],
    [-100, 40, -75, 45],
    [-100, 35, -80, 40],
    [-100, 30, -90, 35],
    [45, 60, 135, 65],
    [30, 50, 135, 60],
    [45, 45, 135, 50],
    [45, 40, 115, 45],
    [40, 30, 115, 40],
    [5, 45, 10, 50],
    [15, 45, 25, 50],
    [-5, 30, 10, 35],
    [-10, 20, 30, 30],
    [-15, 15, 30, 20],
    [-10, 10, 30, 15],
    [10, 0, 30, 10],
]


def _write(path: Path, columns: dict, steps: dict, lead_days: int, checksum: str = "same"):
    parts = [
        {"lead_day": lead_day + 1, "layer": "0-5m", "rows": 3, "checksum": checksum} for lead_day in range(lead_days)
    ]
    metadata = {b"oceanbench": json.dumps({"steps": steps, "parts": parts}).encode()}
    types = {str: pyarrow.string(), int: pyarrow.int32()}
    table = pyarrow.table({name: pyarrow.array(values, types[type(values[0])]) for name, values in columns.items()})
    path.parent.mkdir(parents=True)
    with pyarrow.parquet.ParquetWriter(path, table.schema.with_metadata(metadata)) as writer:
        for _ in range(lead_days):
            writer.write_table(table.replace_schema_metadata(metadata))


def _matchups(directory: Path, checksum_of_second_model: str = "same") -> str:
    errors = {"glonet": ([100, 300, -200], 2), "langya": ([200, None, 400], 1)}
    for start in STARTS:
        _write(
            directory / "observations" / start / f"{VARIABLE}.parquet",
            OBSERVATIONS,
            OBSERVATION_STEPS,
            2,
        )
        for model, (values, lead_days) in errors.items():
            checksum = checksum_of_second_model if model == "langya" else "same"
            path = directory / "errors" / model / start / f"{VARIABLE}.parquet"
            _write(path, {"error": values}, {"error": 0.001}, lead_days, checksum)
    index = {"region": "global", "start_dates": STARTS, "variables": [VARIABLE], "source": {"version": "test"}}
    (directory / "observations" / "index.json").write_text(json.dumps(index))
    for model, (_, lead_days) in errors.items():
        (directory / "errors" / model / "index.json").write_text(json.dumps({"lead_days": lead_days}))
    return str(directory)


def _read(path: Path) -> numpy.ndarray:
    byte_table = numpy.frombuffer(gzip.decompress(path.read_bytes()), "u1").reshape(4, -1).T
    return numpy.ascontiguousarray(byte_table).view("<f4").reshape(CELL_COUNT, -1)


def _built(tmp_path: Path) -> Path:
    with ThreadPoolExecutor(1) as executor:
        build_yearly_errors(_matchups(tmp_path / "matchups"), tmp_path / "yearly", executor)
    return tmp_path / "yearly"


def test_cells_start_at_the_south_west_corner_and_wrap_at_180_degrees():
    numbers = cell_numbers(numpy.array([-90, -87.6, 90, 0]), numpy.array([-180, -174.9, 179.9, 180]))
    assert numbers.tolist() == [0, 1, CELL_COUNT - 1, 18 * 72]


def test_every_cell_is_in_one_area_or_on_land():
    in_areas = sum(cells_in(area["boxes"]) for area in AREAS.values())
    on_land = cells_in(LAND) > 0
    assert numpy.array_equal(in_areas, numpy.where(on_land, 0, 1))


def test_seas_are_in_the_expected_areas():
    places = {
        "baltic": (57, 18),
        "black-sea": (43, 34),
        "mediterranean": (43, 15),
        "north-atlantic": (56, 3),
        "indian-ocean": (20, 38),
        "north-pacific": (24, -108),
        "south-pacific": (-3, 110),
        "arctic": (65.2, 36),
    }
    found = {
        name: [area for area in AREAS if cells_in(AREAS[area]["boxes"])[cell_numbers(*numpy.array([place]).T)[0]]]
        for name, place in places.items()
    }
    assert found == {name: [name] for name in places}


def test_rounded_values_stay_within_0_4_percent():
    values = numpy.array([0, 1.2345, -98.765, 3e-7])
    assert rounded(values) == pytest.approx(values, rel=4e-3)


def test_packed_numbers_are_read_back(tmp_path):
    values = numpy.arange(CELL_COUNT * 2, dtype=float).reshape(CELL_COUNT, 2)
    (tmp_path / "numbers.bin").write_bytes(packed(values))
    assert numpy.array_equal(_read(tmp_path / "numbers.bin"), values)


def test_only_observations_of_every_model_with_this_lead_day_are_summed(tmp_path):
    directory = _built(tmp_path) / VARIABLE / "0-5m"
    first_cell, second_cell = cell_numbers(numpy.array([2.5, 52.5]), numpy.array([-177.5, 12.5]))
    assert _read(directory / "1" / "count.bin")[[first_cell, second_cell]].tolist() == [[1, 1], [1, 1]]
    assert _read(directory / "2" / "count.bin")[[first_cell, second_cell]].tolist() == [[2, 2], [1, 1]]
    assert _read(directory / "1" / "error.glonet.bin")[first_cell] == pytest.approx([0.1, 0.1], rel=4e-3)
    assert _read(directory / "2" / "squared.glonet.bin")[first_cell] == pytest.approx([0.1, 0.1], rel=4e-3)
    assert not (directory / "2" / "error.langya.bin").exists()


def test_yearly_file_has_one_number_per_lead_day(tmp_path):
    directory = _built(tmp_path) / VARIABLE / "0-5m" / "year"
    cell = cell_numbers(numpy.array([52.5]), numpy.array([12.5]))[0]
    assert _read(directory / "count.bin")[cell].tolist() == [2, 2]
    assert _read(directory / "error.glonet.bin")[cell] == pytest.approx([-0.4, -0.4], rel=4e-3)
    assert _read(directory / "error.langya.bin")[cell] == pytest.approx([0.8, 0], rel=4e-3)


def test_largest_errors_have_one_line_for_each_platform_and_start_date(tmp_path):
    path = _built(tmp_path) / VARIABLE / "0-5m" / "2" / "largest.json.gz"
    largest = json.loads(gzip.decompress(path.read_bytes()))["glonet"]
    assert [(line["platform"], line["start"], line["area"], line["error"]) for line in largest] == [
        ("float 1", "2024-01-03", "north-pacific", 0.3),
        ("float 1", "2024-01-10", "north-pacific", 0.3),
        ("float 2", "2024-01-03", "baltic", -0.2),
        ("float 2", "2024-01-10", "baltic", -0.2),
    ]
    assert largest[0] == {
        "latitude": 2.5,
        "longitude": -177.5,
        "depth": 2.0,
        "time": 60,
        "observation": 35.1,
        "platform": "float 1",
        "instrument": "argo",
        "area": "north-pacific",
        "start": "2024-01-03",
        "error": 0.3,
    }


def test_largest_errors_leave_out_observations_that_a_model_does_not_have(tmp_path):
    path = _built(tmp_path) / VARIABLE / "0-5m" / "1" / "largest.json.gz"
    largest = json.loads(gzip.decompress(path.read_bytes()))["glonet"]
    assert [line["error"] for line in largest] == [-0.2, -0.2, 0.1, 0.1]


def test_catalog_keeps_the_score_of_each_model_on_its_own_observations(tmp_path):
    catalog = json.loads((_built(tmp_path) / "catalog.json").read_text())
    layer = catalog["layers"][VARIABLE]["0-5m"]
    assert catalog["models"] == [
        {"name": "glonet", "label": "GLONET", "last_lead_day": 2},
        {"name": "langya", "label": "LangYa", "last_lead_day": 1},
    ]
    assert layer["lead_days"] == [1, 2]
    assert [score["count"] for score in layer["published"]["glonet"]] == [6, 6]
    assert layer["published"]["glonet"][0]["error"] == pytest.approx((0.14 / 3) ** 0.5, abs=1e-6)
    assert [score["count"] for score in layer["published"]["langya"]] == [4]


def test_errors_of_other_observations_are_refused(tmp_path):
    with ThreadPoolExecutor(1) as executor, pytest.raises(ValueError, match="not computed with these observations"):
        build_yearly_errors(_matchups(tmp_path / "matchups", "other"), tmp_path / "yearly", executor)
