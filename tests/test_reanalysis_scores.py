# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from pathlib import Path

import jsonschema
import numpy
import pandas
import pytest
import xarray

import oceanbench.core.metrics as core_metrics
from oceanbench.core import evaluate
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.reanalysis_scores import reanalysis_scores_document
from oceanbench.core.regions import resolve_region
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.start_date_selection import StartDateSelection, start_date_selection
from tests import synthetic_class4, synthetic_sharding
from tests.score_tables import class4_table

SAMPLE_SCORES_FILE = Path(__file__).parents[1] / "assets" / "reanalysis_sample.global.reanalysis-scores.json"

_REANALYSIS_CODE = """
from tests.test_reanalysis_scores import daily_dataset

challenger_dataset = daily_dataset()
"""


def daily_dataset() -> xarray.Dataset:
    forecast = synthetic_class4.challenger_dataset().isel({Dimension.FIRST_DAY_DATETIME.key(): 0}, drop=True)
    return (
        forecast.isel({Dimension.LEAD_DAY_INDEX.key(): [0, 1, 2, 0, 1, 2, 0]})
        .rename({Dimension.LEAD_DAY_INDEX.key(): Dimension.TIME.key()})
        .assign_coords({Dimension.TIME.key(): pandas.date_range("2024-01-03", periods=7)})
        .assign_attrs(assimilated_observations={"profiles": True})
    )


def _observations_by_day(challenger_dataset: xarray.Dataset, *_, **__):
    first_day_key = Dimension.FIRST_DAY_DATETIME.key()
    observations = synthetic_class4.observations_dataset()
    days = observations[Dimension.TIME.key()].values.astype("datetime64[D]").astype("datetime64[ns]")
    daily_observations = observations.assign({first_day_key: ("observation", days)})
    return (daily_observations.isel(observation=days == day) for day in challenger_dataset[first_day_key].values)


@pytest.fixture
def synthetic_observations(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core_metrics, "observations_by_start", _observations_by_day)
    monkeypatch.setattr(core_metrics, "_CLASS4_VARIABLES", synthetic_class4.VARIABLES)
    monkeypatch.setattr(core_metrics, "ocean_mask", synthetic_sharding.ocean_mask)
    (tmp_path / "my_reanalysis.py").write_text(_REANALYSIS_CODE)
    return tmp_path


def _document(selection: StartDateSelection = StartDateSelection(), table=None) -> dict:
    days = pandas.date_range("2024-01-03", periods=7)
    grid = {"latitude": numpy.arange(-10.0, 10.0), "longitude": numpy.arange(-10.0, 10.0)}
    return reanalysis_scores_document(
        "my_reanalysis",
        "code",
        xarray.Dataset(coords={"first_day_datetime": days, "lead_day_index": [0], **grid}),
        {"profiles": True, "drifter_currents": False},
        resolve_region("global"),
        class4_table()[["Lead day 1", "Observations", "Missing"]] if table is None else table,
        {"total": 1.0},
        selection,
    )


def test_the_document_has_one_row_per_variable_and_depth_and_no_lead_day():
    document = _document()
    assert len(document["rows"]) == len(class4_table())
    assert "lead_day" not in json.dumps(document)
    assert (document["first_day"], document["last_day"], document["days_count"]) == ("2024-01-03", "2024-01-09", 7)
    assert document["resolution"] == "one_degree"


def test_each_row_says_whether_its_observations_were_assimilated():
    assimilated = {(row["standard_name"], row["depth"]): row["assimilated"] for row in _document()["rows"]}
    assert assimilated == {
        ("sea_water_potential_temperature", "surface"): None,
        ("sea_water_salinity", "0-5m"): True,
        ("sea_surface_height_above_geoid", "surface"): None,
        ("eastward_sea_water_velocity", "15m"): False,
    }


def test_selected_days_are_listed_only_when_the_run_selects_days():
    assert "selected_days" not in _document()
    assert len(_document(start_date_selection("", "7"))["selected_days"]) == 7


def test_a_document_without_scores_is_refused():
    with pytest.raises(jsonschema.ValidationError):
        _document(table=pandas.DataFrame({"Message": ["Observations are not available"]}))


def test_evaluate_writes_the_scores_file_of_a_reanalysis(synthetic_observations, capsys):
    evaluate.evaluate_challenger("my_reanalysis.py")
    assert [path.name for path in synthetic_observations.glob("*.json")] == [
        "my_reanalysis.global.reanalysis-scores.json"
    ]
    document = json.loads((synthetic_observations / "my_reanalysis.global.reanalysis-scores.json").read_text())
    assert document["days_count"] == 7
    assert {row["assimilated"] for row in document["rows"]} == {True}
    printed = capsys.readouterr().out
    assert "RMSD" in printed and "Lead day" not in printed


def test_evaluate_scores_only_the_selected_days(synthetic_observations, monkeypatch):
    monkeypatch.setenv("OCEANBENCH_START_DATES", "2024-01-04")
    evaluate.evaluate_challenger("my_reanalysis.py")
    document = json.loads((synthetic_observations / "my_reanalysis.global.reanalysis-scores.json").read_text())
    assert document["selected_days"] == ["2024-01-04"]


def test_shards_and_staging_refuse_a_reanalysis(synthetic_observations):
    with pytest.raises(ValueError, match="only evaluated with"):
        evaluate.open_challenger_dataset(_REANALYSIS_CODE)


def test_the_sample_scores_match_the_schema():
    document = json.loads(SAMPLE_SCORES_FILE.read_text(encoding="utf-8"))
    validate_against_schema(document, "reanalysis-scores-v1")
    assert document["days_count"] == 7
