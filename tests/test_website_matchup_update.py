# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
import pandas
import pyarrow
import pyarrow.parquet
import pytest
import xarray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))

from helpers.matchup_files import open_matchups  # noqa: E402
from helpers.matchup_update import LAYER_DEPTHS, layers_of, new_values, update_matchups  # noqa: E402
from helpers.score_check import compared_scores, is_equal, with_published_errors  # noqa: E402

from oceanbench.core.dataset_utils import DEPTH_BINS_DEFAULT

VARIABLE = "sea_water_salinity"
START = "2024-01-03"
STEPS = {"latitude": 0.0001, "longitude": 0.0001, "depth": 0.01, "time": 1, "observation": 0.001}


def _write(path: Path, columns: dict, steps: dict) -> None:
    parts = [{"lead_day": 1, "layer": "0-5m", "rows": 3, "checksum": "old"}]
    metadata = {b"oceanbench": json.dumps({"steps": steps, "parts": parts}).encode()}
    table = pyarrow.table(columns)
    path.parent.mkdir(parents=True)
    pyarrow.parquet.write_table(table.replace_schema_metadata(metadata), path)


def _matchups(directory: Path) -> str:
    numbers = {"latitude": [100000] * 3, "longitude": [200000] * 3, "depth": [100, 200, 300], "time": [60] * 3}
    columns = {name: pyarrow.array(values, pyarrow.int32()) for name, values in numbers.items()}
    observation = pyarrow.array([35000, 35100, 35200], pyarrow.int32())
    platform = pyarrow.array(["a", "a", "b"])
    observations = columns | {"observation": observation, "platform": platform}
    _write(directory / "observations" / START / f"{VARIABLE}.parquet", observations, STEPS)
    errors = {"error": pyarrow.array([100, None, 300], pyarrow.int32())}
    _write(directory / "errors" / "glonet" / START / f"{VARIABLE}.parquet", errors, {"error": 0.001})
    index = {"start_dates": [START], "variables": [VARIABLE], "source": {"version": "old"}}
    (directory / "observations" / "index.json").write_text(json.dumps(index))
    (directory / "errors" / "glonet" / "index.json").write_text(json.dumps({"lead_days": 1}))
    return str(directory)


def _store(directory: Path, depths: list[float]) -> str:
    values = {"latitude": [10.0] * 3, "longitude": [20.0] * 3, "depth": depths, VARIABLE: [35.02, 35.1, numpy.nan]}
    columns = {name: ("observation", numpy.array(column)) for name, column in values.items()}
    time = ("observation", numpy.array([f"{START}T00:01:00"] * 3))
    dataset = xarray.Dataset(columns | {"time": time}, attrs={"obs_basis_version": "new"})
    dataset.to_zarr(directory / "20240103.zarr")
    return str(directory)


def test_errors_follow_the_new_observations_and_rejected_ones_are_left_out(tmp_path):
    matchups, store = _matchups(tmp_path / "old"), _store(tmp_path / "store", [1.0, 2.0, 3.0])
    with ThreadPoolExecutor(2) as executor:
        update_matchups(matchups, tmp_path / "new", store, executor)
    observations, parts, _ = open_matchups(tmp_path / "new" / "observations" / START / f"{VARIABLE}.parquet")
    errors, error_parts, _ = open_matchups(tmp_path / "new" / "errors" / "glonet" / START / f"{VARIABLE}.parquet")
    assert observations.read()["observation"].to_pylist() == [35020, 35100]
    assert observations.read()["platform"].to_pylist() == ["a", "a"]
    assert errors.read()["error"].to_pylist() == [80, None]
    assert parts == error_parts and parts[(1, "0-5m")][1] != "old"
    for name in ("observations", "errors/glonet"):
        assert json.loads((tmp_path / "new" / name / "index.json").read_text())["source"]["version"] == "new"


def test_an_observation_that_is_not_in_the_store_is_refused(tmp_path):
    matchups, store = _matchups(tmp_path / "old"), _store(tmp_path / "store", [1.0, 2.0, 9.0])
    with ThreadPoolExecutor(2) as executor, pytest.raises(ValueError, match="1 of 3 observations"):
        update_matchups(matchups, tmp_path / "new", store, executor)


def test_an_observation_without_time_is_the_average_at_its_place():
    place = {"latitude": 1.0, "longitude": 2.0}
    stored = pandas.DataFrame([place | {"depth": 0.0, "time": 5.0, "value": value} for value in (10.0, 31.0)])
    rows = pandas.DataFrame([place | {"depth": numpy.nan, "time": numpy.nan, "observation": 20.0}])
    assert new_values(rows, stored).tolist() == [20.0]


def test_a_repeated_observation_is_kept_once():
    place = {"latitude": 1.0, "longitude": 2.0, "depth": 5.0, "time": 7.0}
    stored = pandas.DataFrame([place | {"value": value} for value in (numpy.nan, 20.0)])
    rows = pandas.DataFrame([place | {"observation": 20.0}] * 2)
    assert new_values(rows, stored).dropna().tolist() == [20.0]
    assert new_values(rows[:1], stored).tolist() == [20.0]


def test_each_stored_observation_belongs_to_the_layer_of_its_exact_depth():
    depths = numpy.array([0.5, 4.998, 5.002, 599.998, 600.002])
    float_layers = ["0-5m", "5-100m", "100-300m", "300-600m"]
    assert layers_of(depths, float_layers).tolist() == ["0-5m", "0-5m", "5-100m", "300-600m", ""]
    assert layers_of(depths, ["0-5m", "surface"]).tolist() == ["surface", "0-5m", "", "", ""]
    assert layers_of(depths, ["15m"]).tolist() == ["15m"] * 5


def test_the_layers_are_the_layers_of_the_scores():
    assert {layer: depths for layer, depths in LAYER_DEPTHS.items() if layer != "surface"} == DEPTH_BINS_DEFAULT


def test_scores_are_compared_with_the_scores_files(tmp_path):
    row = {"standard_name": VARIABLE, "depth": "0-5m", "reference": "observations", "metric": "rmsd_of_variables"}
    rows = [row | {"lead_day": day, "observations": 3, "value": 0.2} for day in (1, 2, 3)]
    (tmp_path / "glonet.global.scores.json").write_text(json.dumps({"rows": rows}))
    built = [{"count": 3, "error": 0.20001}, {"count": 2, "error": 0.2}, {"count": 2, "error": 0.21}]
    layers = {VARIABLE: {"0-5m": {"lead_days": [1, 2, 3], "published": {"glonet": built, "xihe": built}}}}
    catalog = {"region": "global", "models": [{"name": "glonet"}, {"name": "xihe"}], "layers": layers}
    scores = compared_scores(catalog, tmp_path)
    assert [is_equal(score) for score in scores] == [True, True, False]
    published = with_published_errors(catalog, scores)["layers"][VARIABLE]["0-5m"]["published"]
    assert [score["error"] for score in published["glonet"]] == [0.2, 0.2, 0.21]
    assert published["xihe"] == built
    assert not is_equal({"lead_day": 1, "built": (2, 0.2), "published": (3, 0.2)})
