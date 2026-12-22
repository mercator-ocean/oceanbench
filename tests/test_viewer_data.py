# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json

import boto3
import numpy
import pandas
import pytest
import xarray

import oceanbench
import oceanbench.core.evaluate as evaluate
from oceanbench.core.classIV_matchups import Class4Matchups
from oceanbench.core.lead_day_utils import lead_day_labels
from oceanbench.core.regions import GLOBAL, IBI, region_to_dict
from oceanbench.core.scores import CLASS4_METRIC_FUNCTION_NAME, METRIC_FUNCTION_NAMES, score_rows
from oceanbench.core.viewer_parts import VIEWER_PARTS
from oceanbench.publish import viewer_build, viewer_data
from oceanbench.publish.viewer_artifacts import ViewerArtifacts, class4_rmsd_rows_by_start
from tests import synthetic_class4
from tests.test_classiv_matchups import _class4_table, _matchups
from tests.evaluated_metrics import evaluated_metrics  # noqa: F401
from tests.test_viewer_artifacts import _frame, _sea_surface_height_dataset

_START_DATES = [pandas.Timestamp(first_day) for first_day in synthetic_class4.FIRST_DAYS]


def _class4_summary_rows() -> tuple[list[dict], list[dict]]:
    matchups = _matchups()
    document_rows = score_rows(CLASS4_METRIC_FUNCTION_NAME, _class4_table())
    class4_by_start = viewer_data.class4_scores_by_start(class4_rmsd_rows_by_start(matchups), _START_DATES)
    return document_rows, viewer_data.scores_summary_rows(
        "your_model", GLOBAL, document_rows, _START_DATES, {}, class4_by_start
    )


def test_class4_summary_means_are_the_official_scores_and_the_starts_recombine_to_them() -> None:
    matchups = _matchups()
    class4_by_start = viewer_data.class4_scores_by_start(class4_rmsd_rows_by_start(matchups), _START_DATES)
    document_rows, summary_rows = _class4_summary_rows()

    assert len(summary_rows) == len(document_rows)
    for document_row, summary_row in zip(document_rows, summary_rows):
        assert summary_row["mean"] == document_row["value"]
        assert (summary_row["metric"], summary_row["reference"]) == ("class4_rmsd", "observations")
        if document_row["value"] is None:
            assert summary_row["ci_low"] is None and summary_row["n_starts"] == 0
            continue
        values, counts = class4_by_start[
            (
                "rmsd_of_variables",
                "observations",
                document_row["standard_name"],
                document_row["depth"],
                document_row["lead_day"],
            )
        ]
        present = counts > 0
        # The official Class IV score pools the match-ups, so the per-start scores recombine to it.
        recombined = numpy.sqrt((values[present] ** 2 * counts[present]).sum() / counts[present].sum())
        numpy.testing.assert_allclose(recombined, document_row["value"], rtol=1e-12)
        assert summary_row["n"] == counts.sum()
        assert summary_row["n_starts"] == present.sum()
        assert summary_row["ci_low"] <= summary_row["ci_high"]
    assert _class4_summary_rows()[1] == summary_rows


def test_gridded_scores_by_start_run_the_public_metrics_on_one_start_at_a_time(monkeypatch) -> None:
    calls = []

    def metric(challenger_dataset, region):
        calls.append(len(challenger_dataset["first_day_datetime"]))
        value = float(challenger_dataset["first_day_datetime"].dt.day.values[0])
        return pandas.DataFrame(
            [[value, 2 * value]],
            index=["Salinity (PSU) [sea_water_salinity]{surface}"],
            columns=lead_day_labels(1, 2),
        )

    for metric_function_name in viewer_data.GRIDDED_METRIC_FUNCTION_NAMES:
        monkeypatch.setattr(oceanbench.metrics, metric_function_name, metric)

    scores = viewer_data.gridded_scores_by_start(synthetic_class4.challenger_dataset(), GLOBAL)

    assert calls == [1] * 2 * len(viewer_data.GRIDDED_METRIC_FUNCTION_NAMES)
    assert CLASS4_METRIC_FUNCTION_NAME not in viewer_data.GRIDDED_METRIC_FUNCTION_NAMES
    numpy.testing.assert_array_equal(
        scores[("rmsd_of_variables", "glorys_reanalysis", "sea_water_salinity", "surface", 2)], [6.0, 20.0]
    )


def test_gridded_summary_rows_report_the_official_score_with_a_start_bootstrap_interval() -> None:
    document_rows = [
        {
            "metric": "rmsd_of_mixed_layer_depth",
            "reference": "glo12_analysis",
            "variable": "mixed layer depth",
            "standard_name": "ocean_mixed_layer_thickness",
            "depth": "surface",
            "unit": "m",
            "lead_day": 1,
            "value": 2.5,
        },
        {
            "metric": "deviation_of_lagrangian_trajectories",
            "reference": "glorys_reanalysis",
            "variable": "surface lagrangian trajectory deviation",
            "standard_name": None,
            "depth": "surface",
            "unit": "km",
            "lead_day": 1,
            "value": 10.0,
        },
    ]
    gridded_by_start = {
        ("rmsd_of_mixed_layer_depth", "glo12_analysis", "ocean_mixed_layer_thickness", "surface", 1): numpy.array(
            [2.0, 3.0]
        )
    }

    (row,) = viewer_data.scores_summary_rows("your_model", IBI, document_rows, _START_DATES, gridded_by_start, {})

    assert (row["metric"], row["reference"], row["variable"], row["depth"]) == (
        "rmsd",
        "glo12",
        "ocean_mixed_layer_thickness",
        None,
    )
    assert (row["region"], row["year"], row["mean"], row["n_starts"], row["n"]) == ("ibi", 2024, 2.5, 2, None)
    assert 2.0 <= row["ci_low"] <= row["ci_high"] <= 3.0


def _gridded_metric(challenger_dataset, region):
    return pandas.DataFrame(
        [[1.0, 2.0]], index=["Salinity (PSU) [sea_water_salinity]{surface}"], columns=lead_day_labels(1, 2)
    )


def test_global_viewer_data_holds_the_maps_the_insights_and_the_indexes(tmp_path, monkeypatch) -> None:
    for metric_function_name in viewer_data.GRIDDED_METRIC_FUNCTION_NAMES:
        monkeypatch.setattr(oceanbench.metrics, metric_function_name, _gridded_metric)
    start_dates = ["2024-01-03", "2024-01-10"]
    dataset = _sea_surface_height_dataset(tuple(start_dates))
    profile = xarray.DataArray([1.0, 0.9, 0.5], coords={"depth": [0.5, 10.0, 50.0]})
    surface = xarray.ones_like(dataset["sea_surface_height_above_geoid"])
    dataset["sea_water_potential_temperature"] = 15.0 * surface * profile
    dataset["sea_water_salinity"] = 35.0 * surface * profile
    matchups = _frame([("sea_surface_height_above_geoid", "surface")], start_dates, [0, 1], 20)
    document_rows = score_rows("rmsd_of_variables_compared_to_glorys_reanalysis", _gridded_metric(dataset, GLOBAL))

    viewer_parts = ("maps", "columns", "eddies", "matchups", "scores")
    viewer_build.build_viewer_data(
        str(tmp_path), "your_model", dataset, GLOBAL, matchups, document_rows, viewer_parts=viewer_parts
    )

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "datasets.json",
        "insights",
        "insights.json",
        "scores-summary.json",
        "your_model.columns.zarr",
        "your_model.viewer-manifest.json",
        "your_model.zarr",
    ]
    manifest = json.loads((tmp_path / "your_model.viewer-manifest.json").read_text())
    assert manifest["has_columns"] is True
    assert set(manifest["provenance"]) == {"oceanbench_version", "generated_at"}
    insights = json.loads((tmp_path / "insights.json").read_text())["datasets"]["your_model"]["global"]
    assert insights["rmsd_by_depth"] is None
    for path in [path for path in insights.values() if path is not None]:
        assert (tmp_path / path.removeprefix("./data/")).is_file()
    summary = json.loads((tmp_path / "scores-summary.json").read_text())
    assert [(row["lead_day"], row["mean"], row["n_starts"]) for row in summary] == [(1, 1.0, 2), (2, 2.0, 2)]
    by_start = json.loads((tmp_path / insights["scores_by_start"].removeprefix("./data/")).read_text())
    assert by_start["dates"] == start_dates
    assert by_start["gridded"]["available"] and by_start["class4"]["available"]
    salinity = [
        series
        for series in by_start["gridded"]["series"]
        if (series["function"], series["reference"]) == ("rmsd_of_variables", "glorys")
    ][0]
    assert salinity["rmsd"][:2] == [[1.0, 1.0], [2.0, 2.0]]
    ssh = by_start["class4"]["series"][0]
    assert ssh["variable"] == "sea_surface_height_above_geoid"
    assert len(ssh["rmsd"][0]) == len(ssh["bias"][0]) == len(ssh["n"][0]) == 2


def test_a_constant_challenger_stores_the_maps_of_one_lead_day(tmp_path) -> None:
    from oceanbench.core.dataset_source import with_constant_lead_days

    dataset = with_constant_lead_days(_sea_surface_height_dataset(("2024-01-03", "2024-01-10")))
    viewer_build.build_viewer_data(str(tmp_path), "your_model", dataset, GLOBAL, None, [], viewer_parts=("maps",))

    manifest = json.loads((tmp_path / "your_model.viewer-manifest.json").read_text())
    assert (manifest["lead_days"], manifest["constant_lead_days"]) == ([1], [1, 2])
    with xarray.open_zarr(tmp_path / "your_model.zarr", group="level/0") as maps:
        assert maps.sizes["lead_day"] == 1


def test_a_native_challenger_reads_the_column_store_of_its_one_degree_twin(tmp_path, monkeypatch) -> None:
    for metric_function_name in viewer_data.GRIDDED_METRIC_FUNCTION_NAMES:
        monkeypatch.setattr(oceanbench.metrics, metric_function_name, _gridded_metric)
    start_dates = ["2024-01-03", "2024-01-10"]
    dataset = _sea_surface_height_dataset(tuple(start_dates))
    profile = xarray.DataArray([1.0, 0.9, 0.5], coords={"depth": [0.5, 10.0, 50.0]})
    surface = xarray.ones_like(dataset["sea_surface_height_above_geoid"])
    dataset["sea_water_potential_temperature"] = 15.0 * surface * profile
    dataset["sea_water_salinity"] = 35.0 * surface * profile
    matchups = _frame([("sea_surface_height_above_geoid", "surface")], start_dates, [0, 1], 20)
    document_rows = score_rows("rmsd_of_variables_compared_to_glorys_reanalysis", _gridded_metric(dataset, GLOBAL))

    viewer_build.build_viewer_data(
        str(tmp_path), "glo12", dataset, GLOBAL, matchups, document_rows, viewer_parts=("maps", "columns", "scores")
    )

    assert not (tmp_path / "glo12.columns.zarr").exists()
    assert (tmp_path / "glo12.zarr").is_dir()
    (entry,) = json.loads((tmp_path / "datasets.json").read_text())["datasets"]
    assert entry["columns"] == "./data/glo12_1_degree.columns.zarr"
    assert json.loads((tmp_path / "glo12.viewer-manifest.json").read_text())["has_columns"] is True


def _summary_row(challenger: str, region: str) -> dict:
    return {
        "challenger": challenger,
        "year": 2024,
        "region": region,
        "metric": "rmsd",
        "reference": "glorys",
        "variable": "sea_water_salinity",
        "depth": "surface",
        "lead_day": 1,
    }


def test_indexes_merge_the_challenger_and_region_with_what_the_directory_holds(tmp_path) -> None:
    (tmp_path / "datasets.json").write_text(
        json.dumps({"datasets": [{"slug": "your_model", "label": "Your model"}, {"slug": "glo12", "label": "GLO12"}]})
    )
    (tmp_path / "scores-summary.json").write_text(
        json.dumps(
            [_summary_row("glo12", "global"), _summary_row("your_model", "ibi"), _summary_row("your_model", "global")]
        )
    )
    insights = {"class4_matchups": "./data/insights/your_model/global/class4-matchups.parquet"}

    viewer_data.update_viewer_indexes(
        tmp_path,
        "your_model",
        GLOBAL,
        ViewerArtifacts(insights, True, [_summary_row("your_model", "global") | {"lead_day": 2}]),
    )

    datasets = json.loads((tmp_path / "datasets.json").read_text())["datasets"]
    assert datasets == [
        {"slug": "glo12", "label": "GLO12"},
        {
            "slug": "your_model",
            "label": "Your model",
            "kind": "model",
            "store": "./data/your_model.zarr",
            "manifest": "./data/your_model.viewer-manifest.json",
            "columns": "./data/your_model.columns.zarr",
        },
    ]
    index = json.loads((tmp_path / "insights.json").read_text())
    assert index == {
        "datasets": {"your_model": {"global": insights}},
        "regions": {"global": None},
        "scores_summary": "./data/scores-summary.json",
    }
    summary = json.loads((tmp_path / "scores-summary.json").read_text())
    assert [(row["challenger"], row["region"], row["lead_day"]) for row in summary] == [
        ("glo12", "global", 1),
        ("your_model", "global", 2),
        ("your_model", "ibi", 1),
    ]


def _menu_after_building(directory, slugs: list[str]) -> list[str]:
    for slug in slugs:
        viewer_data.update_viewer_indexes(directory, slug, GLOBAL, ViewerArtifacts({}, True))
    return [entry["slug"] for entry in json.loads((directory / "datasets.json").read_text())["datasets"]]


@pytest.mark.parametrize(
    "slugs",
    [["glo12_1_degree", "glo12", "climatology_1_degree"], ["climatology_1_degree", "glo12", "glo12_1_degree"]],
)
def test_the_menu_leaves_out_a_one_degree_entry_whose_native_entry_is_built(tmp_path, slugs) -> None:
    assert _menu_after_building(tmp_path, slugs) == ["climatology_1_degree", "glo12"]
    (entry,) = [
        entry for entry in json.loads((tmp_path / "datasets.json").read_text())["datasets"] if entry["slug"] == "glo12"
    ]
    assert entry["columns"] == "./data/glo12_1_degree.columns.zarr"


def test_the_menu_lists_a_one_degree_entry_without_a_native_entry(tmp_path) -> None:
    assert _menu_after_building(tmp_path, ["xihe_1_degree", "glo12"]) == ["glo12", "xihe_1_degree"]


@pytest.mark.parametrize(
    "slug, cell_sizes, label",
    [
        ("glonet", [0.25, 0.5, 1.0], "GLONET (1/4°)"),
        ("glo12_persistence", [1 / 12, 1 / 6], "GLO12 PERSISTENCE (1/12°)"),
        ("glo12_persistence_1_degree", [1.0], "GLO12 PERSISTENCE (1°)"),
        ("glorys_twelfth_degree", [1 / 12, 1 / 6], "GLORYS (1/12°)"),
        ("xihe_1_degree", None, "XIHE (1°)"),
        ("your_model", None, "YOUR MODEL"),
    ],
)
def test_indexes_label_a_new_dataset_with_its_name_and_resolution(tmp_path, slug, cell_sizes, label) -> None:
    (tmp_path / "datasets.json").write_text(json.dumps({"datasets": [{"slug": slug, "label": slug}]}))
    if cell_sizes:
        levels = [{"level": level, "cell_size_deg": size} for level, size in enumerate(cell_sizes)]
        (tmp_path / f"{slug}.viewer-manifest.json").write_text(json.dumps({"levels": levels}))

    viewer_data.update_viewer_indexes(tmp_path, slug, GLOBAL, ViewerArtifacts({}, True))

    assert json.loads((tmp_path / "datasets.json").read_text())["datasets"][0]["label"] == label


def test_evaluate_builds_the_viewer_data_from_the_class4_matchups_of_the_scores(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    oceanbench.evaluate_challenger("challenger.py", region="ibi")
    scores_without_viewer_data = json.loads((tmp_path / "challenger.ibi.scores.json").read_text())
    matchups = Class4Matchups.on_disk()
    builds = []

    def class4_rmsd_and_matchups(challenger_dataset, region):
        return getattr(oceanbench.metrics, CLASS4_METRIC_FUNCTION_NAME)(challenger_dataset, region), matchups

    monkeypatch.setattr(
        evaluate.core_metrics, "class4_rmsd_and_matchups_compared_to_observations", class4_rmsd_and_matchups
    )
    monkeypatch.setattr(viewer_build, "build_viewer_data", lambda *arguments: builds.append(arguments))

    oceanbench.evaluate_challenger("challenger.py", region="ibi", viewer_artifacts_directory=str(tmp_path / "viewer"))

    scores = json.loads((tmp_path / "challenger.ibi.scores.json").read_text())
    assert scores["rows"] == scores_without_viewer_data["rows"]
    ((directory, challenger_name, _, region, built_matchups, document_rows, start_tables, parts),) = builds
    assert (directory, challenger_name, region.id) == (str(tmp_path / "viewer"), "challenger", "ibi")
    assert built_matchups is matchups
    assert document_rows == scores["rows"]
    assert parts == VIEWER_PARTS
    assert len(evaluated_metrics) == 2 * len(METRIC_FUNCTION_NAMES)
    assert sorted(start_tables) == sorted(viewer_data.GRIDDED_METRIC_FUNCTION_NAMES)
    numpy.testing.assert_array_equal(
        viewer_data.gridded_scores_from_start_tables(start_tables)[
            ("rmsd_of_variables", "glorys_reanalysis", "sea_water_salinity", "surface", 2)
        ],
        [0.25, 0.5],
    )


def test_evaluate_reads_the_viewer_data_directory_from_the_environment(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    monkeypatch.setenv("OCEANBENCH_VIEWER_ARTIFACTS_DIR", str(tmp_path / "viewer"))
    monkeypatch.setattr(
        evaluate.core_metrics,
        "class4_rmsd_and_matchups_compared_to_observations",
        lambda challenger_dataset, region: (
            getattr(oceanbench.metrics, CLASS4_METRIC_FUNCTION_NAME)(challenger_dataset, region),
            None,
        ),
    )
    builds = []
    monkeypatch.setattr(viewer_build, "build_viewer_data", lambda *arguments: builds.append(arguments))

    oceanbench.evaluate_challenger("challenger.py")

    assert [arguments[0] for arguments in builds] == [str(tmp_path / "viewer")]


@pytest.mark.parametrize("arguments, expected", [([], None), (["--viewer-artifacts-dir", "viewer"], "viewer")])
def test_the_evaluate_command_passes_the_viewer_data_directory(monkeypatch, arguments, expected) -> None:
    from oceanbench import cli

    calls = []
    monkeypatch.setattr(
        cli,
        "_evaluate_all",
        lambda challengers, *other_arguments: calls.append(other_arguments[-4])
        or [cli.EvaluationResult(challenger=challenger) for challenger in challengers],
    )
    args = cli._build_parser()[0].parse_args(["evaluate", "challenger.py", *arguments])

    assert cli._run_evaluate(args) == 0
    assert calls == [expected]


def _stub_viewer_build(monkeypatch) -> tuple[list, list, pandas.DataFrame]:
    matchups = pandas.DataFrame({"variable": ["sea_water_salinity"]})
    class4_calls = []
    builds = []

    def class4_rmsd_and_matchups(challenger_dataset, region):
        class4_calls.append(region.id)
        return None, matchups

    monkeypatch.setattr(
        evaluate.core_metrics, "class4_rmsd_and_matchups_compared_to_observations", class4_rmsd_and_matchups
    )
    monkeypatch.setattr(viewer_build, "build_viewer_data", lambda *arguments: builds.append(arguments))
    return class4_calls, builds, matchups


def test_viewer_only_takes_the_rows_of_the_scores_file_and_recomputes_only_the_class4_matchups(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    oceanbench.evaluate_challenger("challenger.py", region="ibi")
    scores_path = tmp_path / "challenger.ibi.scores.json"
    scores_text = scores_path.read_text()
    evaluated_metrics.clear()
    class4_calls, builds, matchups = _stub_viewer_build(monkeypatch)

    oceanbench.evaluate_challenger(
        "challenger.py", region="ibi", viewer_artifacts_directory=str(tmp_path / "viewer"), viewer_only=True
    )

    assert evaluated_metrics == []
    assert class4_calls == ["ibi"]
    ((directory, challenger_name, _, region, built_matchups, document_rows, start_tables, parts),) = builds
    assert start_tables is None
    assert parts == VIEWER_PARTS
    assert (directory, challenger_name, region.id) == (str(tmp_path / "viewer"), "challenger", "ibi")
    assert built_matchups is matchups
    assert document_rows == json.loads(scores_text)["rows"]
    assert scores_path.read_text() == scores_text


def test_viewer_only_maps_need_no_scores_file_and_no_scoring(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    class4_calls, builds, _ = _stub_viewer_build(monkeypatch)

    oceanbench.evaluate_challenger(
        "challenger.py", viewer_artifacts_directory=str(tmp_path / "viewer"), viewer_only=True, viewer_parts="maps"
    )

    assert (evaluated_metrics, class4_calls) == ([], [])
    assert builds[0][4:] == (None, [], None, ("maps",))
    assert not list(tmp_path.glob("*.scores.json"))


def test_viewer_only_reads_an_explicit_scores_file_and_writes_no_scores_file(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    oceanbench.evaluate_challenger("challenger.py", region="ibi")
    (tmp_path / "challenger.ibi.scores.json").rename(tmp_path / "previous.json")
    _, builds, _ = _stub_viewer_build(monkeypatch)

    oceanbench.evaluate_challenger(
        "challenger.py",
        region="ibi",
        viewer_artifacts_directory=str(tmp_path / "viewer"),
        viewer_only=True,
        scores_file=str(tmp_path / "previous.json"),
    )

    assert len(builds) == 1
    assert not list(tmp_path.glob("*.scores.json"))


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("challenger", "other", "challenger is 'other'"),
        ("oceanbench_version", "0.0.1", "oceanbench_version is '0.0.1'"),
        ("schema_version", 99, "not a valid scores file"),
    ],
)
def test_viewer_only_rejects_a_scores_file_of_another_evaluation(
    evaluated_metrics, tmp_path, monkeypatch, field, value, message  # noqa: F811
) -> None:
    oceanbench.evaluate_challenger("challenger.py", region="ibi")
    scores_path = tmp_path / "challenger.ibi.scores.json"
    document = json.loads(scores_path.read_text())
    scores_path.write_text(json.dumps(document | {field: value}))
    class4_calls, builds, _ = _stub_viewer_build(monkeypatch)

    with pytest.raises(ValueError, match=message):
        oceanbench.evaluate_challenger(
            "challenger.py", region="ibi", viewer_artifacts_directory=str(tmp_path / "viewer"), viewer_only=True
        )
    assert (class4_calls, builds) == ([], [])


def test_viewer_only_rejects_a_scores_file_of_another_region(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    oceanbench.evaluate_challenger("challenger.py", region="ibi")
    _stub_viewer_build(monkeypatch)

    with pytest.raises(ValueError, match="region is"):
        oceanbench.evaluate_challenger(
            "challenger.py",
            region="global",
            viewer_artifacts_directory=str(tmp_path / "viewer"),
            viewer_only=True,
            scores_file="challenger.ibi.scores.json",
        )


def test_viewer_only_needs_a_scores_file_and_a_viewer_directory(
    evaluated_metrics, tmp_path, monkeypatch  # noqa: F811
) -> None:
    _stub_viewer_build(monkeypatch)
    monkeypatch.delenv("OCEANBENCH_VIEWER_ARTIFACTS_DIR", raising=False)

    with pytest.raises(ValueError, match="No scores file at challenger.ibi.scores.json"):
        oceanbench.evaluate_challenger(
            "challenger.py", region="ibi", viewer_artifacts_directory=str(tmp_path / "viewer"), viewer_only=True
        )
    with pytest.raises(ValueError, match="viewer artifacts directory"):
        oceanbench.evaluate_challenger("challenger.py", region="ibi", viewer_only=True)
    assert evaluated_metrics == []


@pytest.mark.parametrize(
    "arguments, error",
    [
        (["--viewer-only"], "--viewer-only needs --viewer-artifacts-dir"),
        (["--scores-file", "a.json", "--viewer-artifacts-dir", "viewer"], "only used with --viewer-only"),
        (["other.py", "--viewer-only", "--viewer-artifacts-dir", "v", "--scores-file", "a.json"], "exactly one"),
        (["--viewer-parts", "maps"], "--viewer-parts needs --viewer-artifacts-dir"),
    ],
)
def test_the_evaluate_command_validates_the_viewer_only_options(monkeypatch, capsys, arguments, error) -> None:
    from oceanbench import cli

    monkeypatch.delenv("OCEANBENCH_VIEWER_ARTIFACTS_DIR", raising=False)
    monkeypatch.setattr(cli, "_evaluate_all", lambda *arguments: pytest.fail("evaluated"))
    args = cli._build_parser()[0].parse_args(["evaluate", "challenger.py", *arguments])

    assert cli._run_evaluate(args) == 1
    assert error in capsys.readouterr().err


def test_the_evaluate_command_passes_the_viewer_only_options(monkeypatch) -> None:
    from oceanbench import cli

    calls = []
    monkeypatch.setattr(
        cli,
        "_evaluate_all",
        lambda challengers, *other_arguments: calls.append(other_arguments[-4:])
        or [cli.EvaluationResult(challenger=challenger) for challenger in challengers],
    )
    args = cli._build_parser()[0].parse_args(
        ["evaluate", "challenger.py", "--viewer-only", "--viewer-artifacts-dir", "v", "--scores-file", "a.json"]
        + ["--viewer-parts", "columns"]
    )

    assert cli._run_evaluate(args) == 0
    assert calls == [("v", True, "a.json", "columns")]


def test_an_eddies_only_build_rewrites_only_the_eddy_entry_of_an_existing_build(tmp_path, monkeypatch) -> None:
    insights = {
        "datasets": {"your_model": {"global": {"eddies": None, "class4_matchups": "./data/insights/m.parquet"}}},
        "regions": {"global": region_to_dict(GLOBAL)["bounds"]},
        "scores_summary": "./data/scores-summary.json",
    }
    (tmp_path / "insights.json").write_text(json.dumps(insights), encoding="utf-8")
    monkeypatch.setattr(viewer_build, "write_region_eddy_census", lambda *arguments: "eddies.json")

    dataset = _sea_surface_height_dataset()
    viewer_build.build_viewer_data(str(tmp_path), "your_model", dataset, GLOBAL, None, [], viewer_parts=("eddies",))

    insights["datasets"]["your_model"]["global"]["eddies"] = "./data/insights/your_model/global/eddies.json"
    assert json.loads((tmp_path / "insights.json").read_text(encoding="utf-8")) == insights
    assert sorted(path.name for path in tmp_path.iterdir()) == ["insights", "insights.json"]


def test_the_scores_of_a_bucket_are_read_with_only_the_boto3_endpoint(monkeypatch) -> None:
    clients = []

    class _Client:
        def get_object(self, Bucket, Key):
            raise FileNotFoundError(Key)

    def _client(service, endpoint_url, config):
        clients.append(endpoint_url)
        return _Client()

    monkeypatch.delenv("AWS_S3_ENDPOINT", raising=False)
    monkeypatch.setenv("BOTO3_ENDPOINT_URL", "https://s3.example.org")
    monkeypatch.setattr(boto3, "client", _client)
    with pytest.raises(ValueError, match="No scores file"):
        evaluate.read_scores_document("challenger", GLOBAL, "bucket", "prefix", None)
    assert clients == ["https://s3.example.org"]


@pytest.mark.parametrize(
    ("own_reference", "dropped", "kept"),
    [("glorys_reanalysis", "glorys", "glo12"), ("glo12_analysis", "glo12", "glorys")],
)
def test_a_reference_challenger_has_no_summary_rows_against_itself(
    tmp_path, monkeypatch, own_reference, dropped, kept
) -> None:
    from oceanbench.core.dataset_source import with_challenger_kind, with_challenger_own_reference

    for metric_function_name in viewer_data.GRIDDED_METRIC_FUNCTION_NAMES:
        monkeypatch.setattr(oceanbench.metrics, metric_function_name, _gridded_metric)
    dataset = _sea_surface_height_dataset(("2024-01-03",))
    profile = xarray.DataArray([1.0, 0.9, 0.5], coords={"depth": [0.5, 10.0, 50.0]})
    surface = xarray.ones_like(dataset["sea_surface_height_above_geoid"])
    dataset["sea_water_potential_temperature"] = 15.0 * surface * profile
    dataset["sea_water_salinity"] = 35.0 * surface * profile
    dataset = with_challenger_own_reference(with_challenger_kind(dataset, "reference", "a reference"), own_reference)
    document_rows = score_rows(
        "rmsd_of_variables_compared_to_glorys_reanalysis", _gridded_metric(dataset, GLOBAL)
    ) + score_rows("rmsd_of_variables_compared_to_glo12_analysis", _gridded_metric(dataset, GLOBAL))

    viewer_build.build_viewer_data(str(tmp_path), "a_reference", dataset, GLOBAL, None, document_rows)

    summary = json.loads((tmp_path / "scores-summary.json").read_text())
    assert {row["reference"] for row in summary} == {kept}
    assert dropped not in {row["reference"] for row in summary}
    by_start = json.loads((tmp_path / "insights" / "a_reference" / "global" / "scores-by-start.json").read_text())
    assert {series["reference"] for series in by_start["gridded"]["series"]} == {kept}
    assert by_start["class4"]["available"] is False


def test_scores_by_start_recombine_to_the_year_class4_scores_and_bias() -> None:
    matchups = _matchups()
    class4_by_start = viewer_data.class4_scores_by_start(class4_rmsd_rows_by_start(matchups), _START_DATES)
    bias = viewer_data.class4_bias_arrays(viewer_data.class4_bias_by_start(matchups), _START_DATES)
    document = viewer_data.scores_by_start_document(
        "your_model", "global", _START_DATES, None, class4_by_start, bias, gridded_unavailable_reason="not kept"
    )
    json.dumps(document)
    assert document["gridded"] == {
        "available": False,
        "aggregation": "arithmetic mean over present starts of the per-start RMSD",
        "series": [],
        "reason": "not kept",
    }
    scored = matchups.dropna(subset=["observation_value", "model_value"])
    lead_days = document["lead_days"]
    for row in score_rows(CLASS4_METRIC_FUNCTION_NAME, _class4_table()):
        if row["value"] is None:
            continue
        series = [
            series
            for series in document["class4"]["series"]
            if (series["variable"], series["depth"]) == (row["standard_name"], row["depth"])
        ][0]
        lead_index = lead_days.index(row["lead_day"])
        rmsd = numpy.array([numpy.nan if v is None else v for v in series["rmsd"][lead_index]])
        bias_values = numpy.array([numpy.nan if v is None else v for v in series["bias"][lead_index]])
        counts = numpy.array(series["n"][lead_index], dtype=float)
        present = counts > 0
        pooled = numpy.sqrt((rmsd[present] ** 2 * counts[present]).sum() / counts[present].sum())
        numpy.testing.assert_allclose(pooled, row["value"], rtol=1e-12)
        group = scored[
            (scored["variable"] == row["standard_name"])
            & (scored["depth_bin"] == row["depth"])
            & (scored["lead_day"] == row["lead_day"] - 1)
        ]
        pooled_bias = (bias_values[present] * counts[present]).sum() / counts[present].sum()
        numpy.testing.assert_allclose(
            pooled_bias, (group["model_value"] - group["observation_value"]).mean(), rtol=1e-12
        )
