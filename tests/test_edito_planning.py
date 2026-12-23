# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from oceanbench.core import challenger_datasets

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import edito_job  # noqa: E402
import edito_client  # noqa: E402
import job_launch  # noqa: E402
import launch  # noqa: E402
import planning  # noqa: E402
import run_state  # noqa: E402
from edito_fakes import (  # noqa: E402
    StubEdito,
    StubS3,
    launch_arguments,
    merge_inputs_pass_the_job_runner,
    plan_of,
    run_launch,
    simulate,
)


def test_start_dates_are_those_of_the_challengers():
    assert len(planning.START_DATES) == 52
    assert list(planning.START_DATES) == [
        date.strftime("%Y-%m-%d") for date in challenger_datasets._default_first_day_datetimes()
    ]


def test_the_form_takes_any_challenger_file_of_the_branch_and_the_viewer_options():
    workflow = yaml.safe_load((REPOSITORY_DIRECTORY / ".github" / "workflows" / "evaluate-on-edito.yml").read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    options = ["main_scores", "viewer_parts", "viewer_only", "class4_only_from"]
    assert list(inputs) == ["challenger", "scope", "region", "action", "run", *options]
    assert inputs["challenger"]["type"] == "string" and inputs["challenger"]["default"] == "glonet"
    assert inputs["run"]["default"] == ""
    assert inputs["main_scores"]["type"] == "boolean" and inputs["main_scores"]["default"] is False


def test_several_challengers_are_taken_separated_by_commas():
    assert sorted(entry["challenger"] for entry in plan_of(challengers="glo12, glonet")) == ["glo12", "glonet"]
    with pytest.raises(SystemExit, match="Unknown challenger glonett: .*glonet_1_degree.*or all"):
        plan_of(challengers="glo12,glonett")


def test_the_main_scores_option_is_recorded_in_the_manifest():
    s3 = StubS3()
    for flag, expected in (("true", True), ("false", False)):
        entry = plan_of(challengers="glonet", main_scores=flag)[0]
        for job in entry["jobs"]:
            job.update(repository="r", branch="b")
        run_state.write_manifest(s3, entry)
        assert json.loads(s3.objects[f"{entry['prefix']}/_services.json"])["main_scores"] is expected


def test_an_unknown_challenger_is_refused_with_the_challengers_of_the_branch():
    with pytest.raises(SystemExit, match="glonet_1_degree.*or all") as refusal:
        plan_of(challengers="glonett")
    assert "Unknown challenger glonett" in str(refusal.value)


def test_all_leaves_out_the_reference_rows():
    names = [entry["challenger"] for entry in plan_of(challengers="all")]
    assert "glonet" in names


def test_a_twelfth_degree_year_runs_in_shards_that_merge_themselves():
    (entry,) = plan_of()
    shards = entry["jobs"]
    assert [job["starts"] for job in shards] == [8] * 5 + [6, 6]
    assert {job["inputs"]["MODE"] for job in shards} == {"shard"}
    assert ",".join(job["inputs"]["START_DATES"] for job in shards) == ",".join(planning.START_DATES)
    assert {job["inputs"]["LAGRANGIAN_SEEDING_START_DATE"] for job in shards} == {"2024-01-03"}
    assert {job["inputs"]["LAST_START_DATE"] for job in shards} == {"2024-12-25"}
    for job in shards:
        inputs = job["inputs"]
        assert inputs["SHARD_PREFIXES"].split(",") == [other["inputs"]["OUTPUT_PREFIX"] for other in shards]
        assert inputs["MERGE_OUTPUT_PREFIX"] == f"{entry['prefix']}/merged"
        assert "COMPARE_WITH_MAIN" not in inputs and "MERGE_START_COUNT" not in inputs
        assert "WAIT_FOR_SHARDS_HOURS" not in inputs and inputs["MAX_RUNTIME_HOURS"] == "12"


@pytest.mark.parametrize(
    "challenger, sizes",
    [
        ("glo12", [8] * 5 + [6, 6]),
        ("glo12_persistence", [4] * 13),
        ("wenhai", [4] * 13),
        ("xihe", [4] * 13),
        ("langya", [4] * 13),
        ("glonet", [18, 18, 16]),
        ("hclimrep", [26, 26]),
        ("glo12_1_degree", [12, 10, 10, 10, 10]),
        ("wenhai_1_degree", [6] * 8 + [4]),
        ("glonet_1_degree", [18, 18, 16]),
    ],
)
def test_auto_shards_last_about_an_hour(challenger, sizes):
    (entry,) = plan_of(challengers=challenger)
    assert [len(job["inputs"]["START_DATES"].split(",")) for job in entry["jobs"]] == sizes
    assert all(size % 2 == 0 for size in sizes[:-1])
    assert max(sizes) * planning._minutes_per_start(challenger) <= 75


def test_every_challenger_has_its_own_minutes_per_start_and_a_new_one_shards_of_about_an_hour():
    assert set(planning._available_challengers()) == set(planning.MINUTES_PER_START)
    assert planning.unmeasured_challengers(["glonet", "new_model"]) == ["new_model"]
    assert planning._minutes_per_start("new_model") == 15
    assert planning._auto_shard_count("new_model", 52) == 13


def _launches(*runs):
    return StubS3({f"{planning.LAUNCH_PREFIX_ROOT}/feature/{run}/_planned.json": b"[]" for run in runs})


@pytest.mark.parametrize(
    "run, prefix",
    [
        ("", "9-1"),
        ("8", "8-2"),
        ("#8", "8-2"),
        ("8-1", "8-1"),
        (" 10-1 ", "10-1"),
        ("dev/benchmark/other/3-1", None),
    ],
)
def test_the_run_of_the_form_names_a_launch_of_the_branch_by_default_the_latest(run, prefix):
    s3 = _launches("8-1", "8-2", "9-1", "10-1")
    expected = prefix and f"{planning.LAUNCH_PREFIX_ROOT}/feature/{prefix}"
    if run == "":
        expected = f"{planning.LAUNCH_PREFIX_ROOT}/feature/10-1"
    assert planning.run_prefix(s3, "feature", run) == (expected or run)


@pytest.mark.parametrize(
    "run, message",
    [
        ("<PREFIX>", "placeholder: leave the run empty"),
        ("dev/benchmark/edito-button/<branch>/<run>", "placeholder"),
        ("7", "No output of run 7 of branch feature"),
        ("public/evaluation-reports", "not a run number"),
    ],
)
def test_a_placeholder_or_a_missing_run_is_refused(run, message):
    with pytest.raises(SystemExit, match=message):
        planning.run_prefix(_launches("8-1"), "feature", run)


def test_a_branch_never_launched_is_refused():
    with pytest.raises(SystemExit, match="No output of any launch of branch feature"):
        planning.run_prefix(StubS3(), "feature", "")


def test_a_run_url_is_looked_up_in_the_bucket_like_its_number(monkeypatch):
    calls = []

    def github_run(repository, run_id):
        calls.append((repository, run_id))
        return "feature", 8

    monkeypatch.setattr(planning, "_github_run", github_run)
    url = "https://github.com/mercator-ocean/oceanbench/actions/runs/47295601056"
    s3 = _launches("8-1", "9-1")
    assert planning.run_prefix(s3, "other", url) == f"{planning.LAUNCH_PREFIX_ROOT}/feature/8-1"
    assert planning.run_prefix(s3, "other", url + "/attempts/1/") == f"{planning.LAUNCH_PREFIX_ROOT}/feature/8-1"
    with pytest.raises(SystemExit, match="No output of run 8-2 of branch feature"):
        planning.run_prefix(s3, "other", url + "/attempts/2")
    assert calls == [("mercator-ocean/oceanbench", "47295601056")] * 3


def test_a_run_url_of_another_repository_or_unreadable_is_refused_cleanly(monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "mercator-ocean/oceanbench")
    with pytest.raises(SystemExit, match="is of someone/fork, not of mercator-ocean/oceanbench"):
        planning.run_prefix(StubS3(), "feature", "https://github.com/someone/fork/actions/runs/1")

    def not_found(*_args, **_kwargs):
        raise planning.urllib.error.HTTPError("https://api.github.com", 404, "Not Found", {}, None)

    monkeypatch.setattr(planning.urllib.request, "urlopen", not_found)
    with pytest.raises(SystemExit, match="Could not read run 1 of mercator-ocean/oceanbench on GitHub: HTTP Error 404"):
        planning.run_prefix(StubS3(), "feature", "https://github.com/mercator-ocean/oceanbench/actions/runs/1")


def test_the_launches_of_a_branch_are_listed_by_folder_not_object(monkeypatch):
    s3 = _launches("8-1", "10-2")
    s3.objects[f"{planning.LAUNCH_PREFIX_ROOT}/feature/8-1/shard-1/_heartbeat"] = b"{}"
    s3.objects[f"{planning.LAUNCH_PREFIX_ROOT}/feature/notes.txt"] = b""
    delimiters = []
    listing = s3.list_objects_v2
    monkeypatch.setattr(
        s3,
        "list_objects_v2",
        lambda *arguments, **keywords: delimiters.append(keywords.get("Delimiter")) or listing(*arguments, **keywords),
    )
    assert planning._launch_runs(s3, "feature") == [(8, 1), (10, 2)]
    assert delimiters == ["/"]


def test_a_launch_writes_under_its_branch_and_run():
    assert planning.launch_prefix("feature/x", "12-1") == f"{planning.LAUNCH_PREFIX_ROOT}/feature/x/12-1"


def test_the_runtime_guard_counts_setup_and_merge():
    with pytest.raises(SystemExit, match="max_runtime_hours=2.6:"):
        plan_of(challengers="glonet", shards="1", max_runtime_hours="2.6")
    (entry,) = plan_of(challengers="glonet", shards="1", max_runtime_hours="2.7")
    assert len(entry["jobs"]) == 1


def test_an_explicit_shard_count_overrides_auto():
    (entry,) = plan_of(challengers="glonet", shards="2")
    assert [job["starts"] for job in entry["jobs"]] == [26, 26]


def test_a_quick_test_is_one_job_with_auto_shards():
    for challenger in ("glo12", "glonet", "glo12_1_degree", "wenhai"):
        (entry,) = plan_of(challengers=challenger, scope="quick")
        assert [job["inputs"]["MODE"] for job in entry["jobs"]] == ["evaluate"]


def test_a_quick_test_takes_the_first_four_start_dates():
    (entry,) = plan_of(scope="quick", shards="2")
    assert [job["inputs"].get("START_DATES") for job in entry["jobs"][:2]] == [
        "2024-01-03,2024-01-10",
        "2024-01-17,2024-01-24",
    ]
    assert entry["jobs"][0]["inputs"]["LAST_START_DATE"] == "2024-01-24"
    assert len(entry["jobs"]) == 2 and entry["jobs"][-1]["inputs"]["MERGE_START_COUNT"] == "4"


def test_a_one_degree_challenger_runs_in_one_job():
    (entry,) = plan_of(challengers="glonet_1_degree", scope="quick")
    (job,) = entry["jobs"]
    assert (job["inputs"]["MODE"], job["inputs"]["START_COUNT"]) == ("evaluate", "4")


def test_every_job_builds_the_viewer_parts_of_the_launch():
    (entry,) = plan_of(shards="2", viewer_parts="maps,errors")
    assert {job["inputs"]["VIEWER_PARTS"] for job in entry["jobs"]} == {"maps,errors"}
    assert planning.merge_job_inputs(entry["jobs"][0]["inputs"])["VIEWER_PARTS"] == "maps,errors"
    assert "VIEWER_PARTS" not in plan_of()[0]["jobs"][0]["inputs"]


def test_the_viewer_data_are_brought_up_to_date_by_one_job_for_several_runs(monkeypatch):
    launched = []
    monkeypatch.setattr(launch, "s3_client", lambda: StubS3({"dev/benchmark/edito-button/b/9-1/glonet/x": b""}))
    monkeypatch.setattr(launch, "_launch_plan", lambda _arguments, entries: launched.extend(entries))
    launch.button(launch_arguments(action="update viewer data", run="9,dev/benchmark/other/3-1", commit="abc"))
    (job,) = launched[0]["jobs"]
    assert job["inputs"]["VIEWER_RUNS"] == "dev/benchmark/edito-button/b/9-1,dev/benchmark/other/3-1"
    assert job["inputs"]["OUTPUT_PREFIX"] == "dev/benchmark/test/viewer-data/merged"
    assert (job["inputs"]["VIEWER_ONLY"], job["inputs"]["COMMIT"], job["branch"]) == ("true", "abc", "b")


def test_a_viewer_only_launch_is_one_job_for_the_whole_year():
    options = {"challengers": "wenhai", "scope": "year", "viewer_only": "true"}
    (entry,) = plan_of(**options, viewer_parts="maps")
    (job,) = entry["jobs"]
    assert (job["inputs"]["MODE"], job["inputs"]["VIEWER_ONLY"]) == ("evaluate", "true")
    for incomplete in ({}, {"viewer_parts": "maps", "class4_only_from": "dev/benchmark/earlier"}):
        with pytest.raises(SystemExit, match="--viewer-only needs --viewer-parts"):
            plan_of(**options, **incomplete)


def test_class4_only_runs_use_shards_and_the_results_of_the_earlier_launch():
    (entry,) = plan_of(challengers="glonet_1_degree", scope="quick", class4_only_from="dev/benchmark/earlier")
    inputs = entry["jobs"][0]["inputs"]
    assert inputs["MODE"] == "shard"
    assert inputs["EARLIER_OUTPUT_PREFIX"] == "dev/benchmark/earlier/glonet_1_degree/merged"


@pytest.mark.parametrize("prefix", ["public/x", "dev/../public", ""])
def test_outputs_stay_under_dev(prefix):
    with pytest.raises(SystemExit):
        plan_of(output_prefix=prefix)


def test_a_long_challenger_name_keeps_the_run_id():
    first = planning.service_name("ob-", "x" * 80, "123-1", "s1")
    second = planning.service_name("ob-", "x" * 80, "123-2", "s1")
    assert first != second and first.endswith("-123-1-s1") and len(first) <= edito_job.MAX_SERVICE_NAME_LENGTH


def test_every_job_reads_the_mixed_layer_depth_store_and_runs_the_launched_commit():
    (entry,) = planning.plan(launch_arguments(challengers="glonet", scope="quick", commit="abc123"))
    inputs = entry["jobs"][0]["inputs"]
    assert inputs["OCEANBENCH_MIXED_LAYER_DEPTH_STORE"] == planning.DEFAULT_MIXED_LAYER_DEPTH_STORE
    assert inputs["COMMIT"] == "abc123" and entry["jobs"][0]["branch"] == "b"


def test_the_mixed_layer_depth_store_is_a_launch_setting():
    (entry,) = planning.plan(
        launch_arguments(challengers="glonet", scope="quick", mixed_layer_depth_store="s3://b/other")
    )
    assert entry["jobs"][0]["inputs"]["OCEANBENCH_MIXED_LAYER_DEPTH_STORE"] == "s3://b/other"
    (entry,) = planning.plan(launch_arguments(challengers="glonet", scope="quick", mixed_layer_depth_store=""))
    assert "OCEANBENCH_MIXED_LAYER_DEPTH_STORE" not in entry["jobs"][0]["inputs"]
    button = ["button", "--challengers", "glonet", "--output-prefix", "dev/benchmark/test", "--run-id", "1-1"]
    assert launch._parser().parse_args(button).mixed_layer_depth_store == planning.DEFAULT_MIXED_LAYER_DEPTH_STORE
    makefile = (REPOSITORY_DIRECTORY / "Makefile").read_text()
    assert '$${MIXED_LAYER_DEPTH_STORE+--mixed-layer-depth-store "$$MIXED_LAYER_DEPTH_STORE"}' in makefile


def test_a_relaunch_takes_a_new_name_within_the_length_limit():
    parts = ["ob-", "x" * 80, "12", "merge"]
    first = planning._retry_name({"name": planning.service_name(*parts), "name_parts": parts}, 1)
    retried = planning._retry_name({"name": first, "name_parts": parts}, 2)
    assert retried.endswith("-r2") and "-r1" not in retried and len(retried) <= edito_job.MAX_SERVICE_NAME_LENGTH


def test_all_launches_every_job_beyond_the_free_quota_and_succeeds(monkeypatch):
    s3 = StubS3()
    launched = run_launch(monkeypatch, StubEdito(quota=(64.0, 512.0)), s3)
    planned = planning.plan(launch_arguments())
    assert launched == [job["name"] for entry in planned for job in entry["jobs"]]
    assert len(launched) * edito_client.JOB_CPU_COUNT > 64
    assert all(key.endswith(("_LAUNCH_CLAIM", "_services.json", "_planned.json")) for key in s3.objects)


def test_a_twelfth_degree_year_in_one_job_is_refused():
    with pytest.raises(SystemExit, match="choose more shards"):
        plan_of(challengers="langya", shards="1")


def test_a_heartbeat_older_than_the_launch_is_not_this_attempt():
    s3 = StubS3({"p/_SHARD_HEARTBEAT": b"{}"}, {"p/_SHARD_HEARTBEAT": 100.0})
    assert edito_job.dead_shard_reason(s3, planning.BUCKET, "p", now=200.0, launched_at=150.0) == ""


def test_the_merge_job_inputs_match_the_merge_of_the_last_shard():
    import job_runner

    (entry,) = plan_of(challengers="glo12", shards="2", scope="quick")
    shard_inputs = entry["jobs"][0]["inputs"]
    environment = {**shard_inputs, "AWS_S3_ENDPOINT": "s3.example.org", "AWS_ACCESS_KEY_ID": "key"}
    from_shard = job_runner._merge_settings(job_runner._settings_from_environment(environment))
    resumed = merge_inputs_pass_the_job_runner(planning.merge_job_inputs(shard_inputs))
    assert resumed.start_count == from_shard.start_count and resumed.start_dates == from_shard.start_dates
    assert (resumed.output_prefix, resumed.shard_prefixes) == (from_shard.output_prefix, from_shard.shard_prefixes)


def test_retries_of_long_names_do_not_collide():
    names = {
        planning._retry_name({"name": "x", "name_parts": ["ob-", "y" * 80, run_id, "s1"]}, 1)
        for run_id in ("123-1", "123-2")
    }
    assert len(names) == 2 and all(name.endswith("-s1-r1") for name in names)
    assert all(len(name) <= edito_job.MAX_SERVICE_NAME_LENGTH for name in names)


def test_friendly_name_names_the_launcher():
    assert planning._friendly_name("ob-glonet-3-1-s2", "some-user") == "ob-glonet-3-1-s2 by some-user"
    assert planning._friendly_name("ob-glonet-3-1-s2", "a b<script>") == "ob-glonet-3-1-s2 by abscript"
    assert planning._friendly_name("ob-glonet-3-1-s2", "") == "ob-glonet-3-1-s2"


def test_a_region_reaches_every_job_and_gets_its_own_prefix():
    for region, folder in (("global", "dev/benchmark/test/glonet"), ("ibi", "dev/benchmark/test/ibi/glonet")):
        planned = planning.plan(launch_arguments(challengers="glonet", evaluation_region=region))
        assert planned[0]["prefix"] == folder
        jobs = planned[0]["jobs"]
        assert len(jobs) > 1 and all(job["inputs"]["REGION"] == region for job in jobs)
        assert all(job["inputs"]["OUTPUT_PREFIX"].startswith(folder + "/shards/") for job in jobs)
        assert jobs[0]["inputs"]["MERGE_OUTPUT_PREFIX"] == folder + "/merged"


def test_every_job_is_told_its_own_name(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT", "COPERNICUSMARINE_SERVICE_USERNAME"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "x")
    body = planning.launch_body("ob-a-r1", {"MODE": "shard"}, "https://x/repo.git", "b")
    inputs = {item["name"]: item["value"] for item in body["options"]["processInputs"]}
    assert inputs == {"MODE": "shard", "JOB_NAME": "ob-a-r1"}
    assert body["options"]["catalogType"] == "Process"


def test_kubernetes_starts_a_new_pod_for_a_job_whose_pod_failed(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_S3_ENDPOINT", "COPERNICUSMARINE_SERVICE_USERNAME"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("COPERNICUSMARINE_SERVICE_PASSWORD", "x")
    body = planning.launch_body("ob-a", {"MODE": "shard"}, "https://x/repo.git", "b")
    assert (body["packageName"], body["packageVersion"]) == ("generic", "1.4.2")
    assert body["options"]["target"]["edito"]["backoffLimit"] == planning.JOB_BACKOFF_LIMIT == 2


def test_a_failed_launch_prints_the_answer_of_edito_without_its_secrets(monkeypatch, capsys):
    edito = SimpleNamespace(call=lambda *_arguments: (500, {"detail": "refused, token=abc123"}))
    monkeypatch.setattr(job_launch, "launch_body", lambda *_arguments: {})
    job = {"name": "ob-glonet-1", "inputs": {}, "branch": "feature", "repository": "https://github.com/x/y.git"}
    job_launch.put_job(edito, job)
    printed = capsys.readouterr().out
    assert "ob-glonet-1" in printed and "abc123" not in printed


def test_a_relaunched_job_is_told_the_names_of_its_earlier_attempts(monkeypatch):
    monkeypatch.setattr(job_launch, "put_job", lambda _edito, job: job.pop("state"))
    parts = ["ob-", "glo12_persistence_1_degree", "20260101123456-7", "s3"]
    first = planning.service_name(*parts)
    job = {"name": first, "name_parts": parts, "inputs": {"MODE": "shard", "MERGE_OUTPUT_PREFIX": "dev/x/merged"}}
    job_launch.relaunch_job(None, job)
    retry = job["name"]
    assert len(retry) == edito_job.MAX_SERVICE_NAME_LENGTH and first[:-3] != retry[:-6]
    assert job["inputs"]["EARLIER_JOBS"] == first
    job_launch.relaunch_job(None, job)
    assert job["inputs"]["EARLIER_JOBS"] == f"{first},{retry}"
    assert "EARLIER_JOBS" not in planning.merge_job_inputs(job["inputs"])


def test_the_launch_start_dates_are_those_of_the_challengers():
    from oceanbench.core.challenger_datasets import _default_first_day_datetimes

    assert planning.START_DATES == tuple(date.strftime("%Y-%m-%d") for date in _default_first_day_datetimes())


def test_two_runs_of_every_challenger_share_the_quota_and_end_within_the_deadline():
    jobs = sum(len(entry["jobs"]) for entry in planning.plan(launch_arguments()))
    ended, history = simulate({"first": (jobs, 0), "second": (jobs, 3)})
    assert set(ended) == {"first", "second"} and max(ended.values()) < 48 * 6
    both = range(12, min(ended.values()) - 6)
    assert all(min(history["first"][step], history["second"][step]) >= 17 // 3 for step in both)
    for name in ("first", "second"):
        idle = [step for step in range(3, ended[name]) if history[name][step] == 0]
        assert len(idle) <= 6
