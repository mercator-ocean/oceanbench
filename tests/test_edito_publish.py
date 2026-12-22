# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_DIRECTORY / "edito" / "process"))

import publish  # noqa: E402
import run_state  # noqa: E402
from edito_fakes import StubS3, plan_of  # noqa: E402

LONG = "feature-branch-with-a-long-name"


@pytest.fixture(autouse=True)
def _a_new_watch(monkeypatch):
    monkeypatch.setattr(publish, "_PUT_BY_THIS_WATCH", set())


BRANCHES = [
    "feature/AI-12_new.Thing",
    "feature-publish",
    "x" * 60,
    "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q",
    f"{LONG}-one",
    f"{LONG}-two",
    "x" * 29,
    "x" * 30,
]


def _shell_site_name(branch: str) -> str:
    script = (REPOSITORY_DIRECTORY / "edito" / "deploy-website.sh").read_text()
    function = script[script.index("branch_service_name() {") : script.index("default_service_name()")]
    variables = 'MAIN_SERVICE_NAME=oceanbench SERVICE_NAME_MAXIMUM_LENGTH=40 NAME_HASH_LENGTH=6 SERVICE_BRANCH="$1"'
    command = f"{variables}\n{function}\nbranch_service_name"
    return subprocess.run(
        ["bash", "-c", command, "bash", branch], capture_output=True, text=True, check=True
    ).stdout.strip()


def _shell_deploy_decision(call: str, branch: str, reports_prefix: str, service_name: str = "") -> int:
    script = (REPOSITORY_DIRECTORY / "edito" / "deploy-website.sh").read_text()
    functions = script[script.index("is_main_site() {") : script.index("delete_service() {")]
    name = service_name or ("oceanbench" if branch == "main" else f"oceanbench-{branch}")
    variables = (
        "MAIN_BRANCH=main MAIN_SERVICE_NAME=oceanbench DEFAULT_REPORTS_PREFIX=public/evaluation-reports "
        'BRANCH="$1" SERVICE_BRANCH="$1" REPORTS_PREFIX="$2" SERVICE_NAME="$3"'
    )
    command = f"{variables}\n{functions}\n{call}"
    return subprocess.run(["bash", "-c", command, "bash", branch, reports_prefix, name], capture_output=True).returncode


@pytest.mark.parametrize(
    "exit_code, curl_error, status, timeout_reported, warned",
    [
        (28, "curl: (28) Operation timed out after 30001 milliseconds with 0 bytes received", 0, True, ""),
        (7, "curl: (7) Failed to connect to x port 443", 1, False, "curl: (7) Failed to connect to x port 443\n"),
        (0, "", 0, False, ""),
    ],
)
def test_the_usual_timeout_of_a_site_update_is_said_as_usual_not_as_a_curl_error(
    tmp_path, exit_code, curl_error, status, timeout_reported, warned
):
    (tmp_path / "curl").write_text(f"#!/bin/sh\necho '{curl_error}' >&2\nexit {exit_code}\n")
    (tmp_path / "curl").chmod(0o755)
    script = (REPOSITORY_DIRECTORY / "edito" / "deploy-website.sh").read_text()
    function = script[script.index("update_service() {") : script.index("create_or_update_service() {")]
    variables = "UPDATE_TIMEOUT_SECONDS=30 CURL_TIMEOUT_EXIT_CODE=28 SERVICE_URL=https://site"
    process = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{variables}\n{function}\nupdate_service"],
        capture_output=True,
        text=True,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
    )
    usual = "https://site/update gave no answer within 30 s, as usual while the site rebuilds\n"
    assert (process.returncode, process.stdout, process.stderr) == (status, usual if timeout_reported else "", warned)


def _shell_deploy_steps(stubs: str, call: str, path: str = "/usr/bin:/bin") -> subprocess.CompletedProcess:
    script = (REPOSITORY_DIRECTORY / "edito" / "deploy-website.sh").read_text()
    functions = script[script.index("served_build() {") : script.rindex("\nrefuse_a_reports_prefix_on_the_main_site\n")]
    variables = "SERVICE_NAME=site SERVICE_URL=https://site BRANCH=feature EXPECTED_CONTENT=OceanBench previous_build="
    command = f"set -euo pipefail\n{variables}\n{functions}\n{stubs}\n{call}"
    return subprocess.run(["bash", "-c", command], capture_output=True, text=True, env={"PATH": path})


@pytest.mark.parametrize(
    "exists, update_status, created, warned",
    [(True, 1, False, True), (True, 0, False, False), (False, 0, True, False)],
)
def test_a_failed_rebuild_call_never_creates_a_site_that_exists(exists, update_status, created, warned):
    stubs = (
        "serves_expected_content() { return 1; }\n"
        f"service_exists() {{ return {0 if exists else 1}; }}\n"
        "served_build() { echo build-1; }\n"
        f"update_service() {{ return {update_status}; }}\n"
        "create_service() { echo created; }"
    )
    process = _shell_deploy_steps(stubs, 'create_or_update_service\necho "previous: ${previous_build}"')
    assert process.returncode == 0
    assert ("created" in process.stdout) is created
    assert ("previous: build-1" in process.stdout) is exists
    assert ("The rebuild call of site failed" in process.stderr) is warned


@pytest.mark.parametrize("main_site, created", [(False, True), (True, False)])
def test_a_branch_site_that_never_served_a_build_is_installed_again(main_site, created):
    stubs = (
        "serves_expected_content() { return 1; }\n"
        "service_exists() { return 0; }\n"
        "served_build() { :; }\n"
        "update_service() { return 1; }\n"
        f"is_main_site() {{ return {0 if main_site else 1}; }}\n"
        "create_service() { echo created; }"
    )
    process = _shell_deploy_steps(stubs, "create_or_update_service")
    assert process.returncode == 0
    assert ("created" in process.stdout) is created


@pytest.mark.parametrize(
    "previous, served, healthy", [("b1", "b1", False), ("b1", "b2", True), ("", "", False), ("", "b1", True)]
)
def test_only_a_new_build_proves_the_site_healthy(tmp_path, previous, served, healthy):
    answer = f'case "$last" in *built-at.txt) echo "{served}" ;; *) echo OceanBench ;; esac'
    (tmp_path / "curl").write_text(f"#!/bin/sh\nfor last; do :; done\n{answer}\n")
    (tmp_path / "curl").chmod(0o755)
    stubs = f"HEALTH_CHECK_ATTEMPTS=2 HEALTH_CHECK_INTERVAL_SECONDS=0 previous_build={previous}"
    process = _shell_deploy_steps(stubs, "wait_until_healthy", f"{tmp_path}:/usr/bin:/bin")
    assert (process.returncode == 0) is healthy


@pytest.mark.parametrize(
    "branch, service_name", [("main", ""), ("feature", "oceanbench"), ("main", "oceanbench-other")]
)
def test_the_deploy_script_refuses_a_reports_prefix_on_the_main_site_and_never_recreates_it(branch, service_name):
    assert _shell_deploy_decision("refuse_a_reports_prefix_on_the_main_site", branch, "dev/x", service_name) == 1
    assert _shell_deploy_decision("refuse_a_reports_prefix_on_the_main_site", branch, "", service_name) == 0
    for served in ("", "dev/x", "public/evaluation-reports"):
        for wanted in ("", "dev/x", "dev/y"):
            assert _shell_deploy_decision(f'site_must_be_recreated "{served}"', branch, wanted, service_name) == 1


@pytest.mark.parametrize(
    "served, wanted, recreated",
    [
        ("dev/x", "dev/x", False),
        ("dev/x", "dev/y", True),
        ("dev/x", "", True),
        ("public/evaluation-reports", "", False),
        ("public/evaluation-reports", "dev/x", True),
        ("", "dev/x", True),
        ("", "", False),
    ],
)
def test_a_dev_site_is_recreated_when_it_serves_another_prefix_than_the_wanted_or_default_one(
    served, wanted, recreated
):
    returncode = _shell_deploy_decision(f'site_must_be_recreated "{served}"', "feature", wanted)
    assert returncode == (0 if recreated else 1)


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_site_name_is_the_one_of_the_deploy_script(branch):
    assert publish._site_name(branch) == _shell_site_name(branch)
    assert len(publish._site_name(branch)) <= publish._SITE_NAME_LENGTH


def test_long_branches_sharing_their_start_get_their_own_site():
    assert publish._site_name("x" * 29) == f"oceanbench-{'x' * 29}"
    names = {publish._site_name(branch) for branch in (f"{LONG}-one", f"{LONG}-two", "x" * 30, "x" * 31)}
    assert len(names) == 4


def test_the_reports_prefix_follows_the_site_name_and_skips_main_and_reserved_folders():
    assert (
        publish.reports_prefix("feature/AI-12_new.Thing") == "dev/benchmark/feature-ai-12-new-thing/evaluation-reports"
    )
    digest = publish._site_name("x" * 60)[-6:]
    assert publish.reports_prefix("x" * 60) == f"dev/benchmark/{'x' * 22}-{digest}/evaluation-reports"
    assert publish.site_url("main") == "https://oceanbench.lab.dive.edito.eu"
    assert publish._RESERVED_FOLDERS == ("edito-button", "edito-waiting", "rebuild-preview")
    for branch in ("main", "edito-button", "Edito_Waiting", "rebuild_preview", "---"):
        assert publish.reports_prefix(branch) == ""
    assert publish.reports_prefix("AI-200") == "dev/benchmark/ai-200/evaluation-reports"


def test_the_index_lists_each_version_with_its_challengers():
    prefix = "dev/benchmark/b/evaluation-reports"
    listing = [
        f"{prefix}/index.json",
        f"{prefix}/0.7.0/glonet.global.scores.json",
        f"{prefix}/0.7.0/glonet.mediterranean.scores.json",
        f"{prefix}/0.7.0/xihe.global.scores.json",
        f"{prefix}/0.10.0/glo12.global.scores.json",
        f"{prefix}/0.10.0/notes/glo12.global.scores.json",
        f"{prefix}/0.10.0/readme.md",
    ]
    assert publish._index_from_listing(prefix, listing) == {
        "default": "0.10.0",
        "versions": {"0.10.0": {"challengers": ["glo12"]}, "0.7.0": {"challengers": ["glonet", "xihe"]}},
    }


def test_the_index_lists_the_reanalyses_apart_from_the_challengers():
    prefix = "dev/benchmark/b/evaluation-reports"
    listing = [
        f"{prefix}/0.7.0/glorys12.global.reanalysis-scores.json",
        f"{prefix}/0.7.0/glo12_analysis.global.reanalysis-scores.json",
        f"{prefix}/0.7.0/glonet.global.scores.json",
    ]
    assert publish._index_from_listing(prefix, listing)["versions"] == {
        "0.7.0": {"challengers": ["glonet"], "reanalyses": ["glo12_analysis", "glorys12"]}
    }


class _RacingS3(StubS3):

    def __init__(self, late_key, **kwargs):
        super().__init__(**kwargs)
        self.late_key = late_key

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **kwargs):
        result = super().put_object(Bucket, Key, Body, IfNoneMatch, **kwargs)
        if Key.endswith("/index.json") and self.late_key:
            self.objects[self.late_key], self.late_key = b"{}", ""
        return result


def test_the_last_index_written_keeps_the_challengers_of_a_concurrent_run(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    prefix = "dev/benchmark/b/evaluation-reports"
    s3 = _RacingS3(
        f"{prefix}/0.7.0/xihe.global.scores.json", objects={f"{prefix}/0.7.0/glonet.global.scores.json": b"{}"}
    )
    index = publish._write_index(s3, prefix)
    assert index["versions"]["0.7.0"]["challengers"] == ["glonet", "xihe"]
    assert json.loads(s3.objects[f"{prefix}/index.json"]) == index


def _merged_run(s3, challenger, version, scope="year"):
    entry = plan_of(challengers=challenger, scope=scope)[0]
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="feature-publish")
    run_state.write_manifest(s3, entry)
    if version:
        key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
        s3.objects[key] = json.dumps({"oceanbench_version": version, "run": entry["prefix"]}).encode()
    return entry


def test_a_run_overwrites_its_challengers_keeps_the_others_and_names_the_unmerged(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    prefix = "dev/benchmark/feature-publish/evaluation-reports"
    s3 = StubS3({f"{prefix}/0.7.0/glonet.global.scores.json": b"old", f"{prefix}/0.7.0/xihe.global.scores.json": b"x"})
    _merged_run(s3, "glonet", "0.7.0")
    _merged_run(s3, "glo12", "")
    result = publish._publish_scores(s3, "dev/benchmark/test")
    assert result["published"] == [f"{prefix}/0.7.0/glonet.global.scores.json"]
    assert json.loads(s3.objects[f"{prefix}/0.7.0/glonet.global.scores.json"])["oceanbench_version"] == "0.7.0"
    assert s3.objects[f"{prefix}/0.7.0/xihe.global.scores.json"] == b"x"
    assert result["index"]["versions"]["0.7.0"]["challengers"] == ["glonet", "xihe"]
    assert result["unmerged"] == ["glo12"]
    lines = "\n".join(publish._publish_lines(result, (True, "Healthy")))
    assert "**Not published**" in lines and "`glo12`" in lines
    assert lines.endswith("https://oceanbench-feature-publish.lab.dive.edito.eu")
    assert not any(key.startswith("public/") for key in s3.objects)


def test_the_summary_says_replacing_only_for_a_file_the_branch_had_before(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    prefix = "dev/benchmark/feature-publish/evaluation-reports"
    s3 = StubS3({f"{prefix}/0.7.0/glonet.global.scores.json": b"old"})
    _merged_run(s3, "glonet", "0.7.0")
    _merged_run(s3, "xihe", "0.7.0")
    monkeypatch.setattr(publish, "_update_site", lambda branch, prefix: (True, "ok"))
    first = publish.publish(s3, "dev/benchmark/test")
    assert "- `0.7.0/glonet.global.scores.json`, replacing the earlier scores" in first
    assert "- `0.7.0/xihe.global.scores.json`, first scores for this branch" in first
    assert publish.publish(s3, "dev/benchmark/test") == first


def test_after_a_resume_the_summary_tells_the_files_published_earlier_from_the_new_ones(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3 = StubS3()
    monkeypatch.setattr(publish, "_update_site", lambda branch, prefix: (True, "ok"))
    _merged_run(s3, "glonet", "0.7.0")
    publish.publish(s3, "dev/benchmark/test")
    monkeypatch.setattr(publish, "_PUT_BY_THIS_WATCH", set())
    _merged_run(s3, "xihe", "0.7.0")
    for lines in (publish.publish(s3, "dev/benchmark/test"), publish.publish(s3, "dev/benchmark/test")):
        assert "- `0.7.0/glonet.global.scores.json`, unchanged: published earlier from this output prefix" in lines
        assert "- `0.7.0/xihe.global.scores.json`, first scores for this branch" in lines


def test_a_failed_site_update_says_how_to_update_it_by_hand():
    result = {"branch": "b", "prefix": "dev/benchmark/b/evaluation-reports", "published": ["k"], "unmerged": []}
    result["quick"] = ""
    lines = "\n".join(publish._publish_lines(result, (False, "Unhealthy")))
    assert "**The dev website was not updated** (Unhealthy)" in lines
    assert "reportsPrefix `dev/benchmark/b/evaluation-reports`" in lines


def test_main_is_never_published(monkeypatch):
    s3 = StubS3()
    entry = plan_of(challengers="glonet")[0]
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="main")
    run_state.write_manifest(s3, entry)
    key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
    s3.objects[key] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
    before = dict(s3.objects)
    monkeypatch.setattr(publish, "_update_site", lambda *_: pytest.fail("no site for main"))
    lines = publish.publish(s3, "dev/benchmark/test")
    assert s3.objects == before and "main publishes its scores with a release" in "\n".join(lines)


def test_a_later_part_of_the_watch_does_not_publish_again(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3, sites = StubS3(), []
    _merged_run(s3, "glonet", "0.7.0")
    monkeypatch.setattr(publish, "_update_site", lambda branch, prefix: sites.append(branch) or (True, "ok"))
    first = publish.publish(s3, "dev/benchmark/test")
    second = publish.publish(s3, "dev/benchmark/test")
    assert sites == ["feature-publish"] and first == second
    assert second[-1].endswith("https://oceanbench-feature-publish.lab.dive.edito.eu")


def test_a_quick_test_is_not_published_and_says_where_its_scores_are(monkeypatch):
    s3 = StubS3()
    entry = _merged_run(s3, "glonet", "0.7.0", scope="quick")
    before = dict(s3.objects)
    monkeypatch.setattr(publish, "_update_site", lambda *_: pytest.fail("a quick test updates no site"))
    lines = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert s3.objects == before
    assert "this quick test scores only the first 4 start dates" in lines
    assert f"s3://{publish.BUCKET}/{run_state.merged_key(entry['prefix'] + '/_services.json', entry)}" in lines


def test_each_challenger_is_published_once_as_it_merges(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3, sites = StubS3(), []
    _merged_run(s3, "glonet", "0.7.0")
    stuck = _merged_run(s3, "xihe", "")
    monkeypatch.setattr(publish, "_update_site", lambda branch, prefix: sites.append(branch) or (True, "ok"))
    first = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert sites == ["feature-publish"] and "glonet.global.scores.json" in first and "`xihe`" in first
    publish.publish(s3, "dev/benchmark/test")
    assert sites == ["feature-publish"]
    key = run_state.merged_key(f"{stuck['prefix']}/_services.json", stuck)
    s3.objects[key] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
    last = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert sites == ["feature-publish"] * 2
    assert "glonet.global.scores.json" in last and "xihe.global.scores.json" in last


MAIN = publish._MAIN_REPORTS_PREFIX
PREFIX = "dev/benchmark/feature-publish/evaluation-reports"


def _bucket_with_main(**objects):
    index = {"default": "0.6.0", "versions": {"0.6.0": {"challengers": ["glo12", "glonet", "xihe"]}}}
    return StubS3(
        {
            f"{MAIN}/index.json": json.dumps(index).encode(),
            f"{MAIN}/0.5.0/glo12.global.scores.json": b"old main",
            f"{MAIN}/0.6.0/glo12.global.scores.json": b"main glo12",
            f"{MAIN}/0.6.0/glonet.global.scores.json": b"main glonet",
            f"{MAIN}/0.6.0/xihe.global.scores.json": b"main xihe",
            f"{MAIN}/0.6.0/xihe.ibi.scores.json": b"main xihe ibi",
            **objects,
        }
    )


def _publish_with_main_scores(s3, challenger, version, flag):
    entry = _merged_run(s3, challenger, "")
    entry["main_scores"] = flag
    run_state.write_manifest(s3, entry)
    key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
    s3.objects[key] = json.dumps({"oceanbench_version": version}).encode()
    return publish._publish_scores(s3, "dev/benchmark/test")


def test_main_scores_fill_the_challengers_the_branch_did_not_score_and_are_tagged(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3 = _bucket_with_main()
    public = {key: value for key, value in s3.objects.items() if key.startswith("public/")}
    result = _publish_with_main_scores(s3, "glonet", "0.7.0", True)
    assert sorted(result["from_main"]) == [
        f"{PREFIX}/0.7.0/glo12.global.scores.json",
        f"{PREFIX}/0.7.0/xihe.global.scores.json",
        f"{PREFIX}/0.7.0/xihe.ibi.scores.json",
    ]
    assert json.loads(s3.objects[f"{PREFIX}/0.7.0/glonet.global.scores.json"]) == {"oceanbench_version": "0.7.0"}
    assert s3.objects[f"{PREFIX}/0.7.0/xihe.ibi.scores.json"] == b"main xihe ibi"
    assert result["index"]["versions"]["0.7.0"] == {
        "challengers": ["glo12", "glonet", "xihe"],
        "sources": {"glo12": "from main", "glonet": "this branch", "xihe": "from main"},
    }
    assert {key: value for key, value in s3.objects.items() if key.startswith("public/")} == public
    lines = "\n".join(publish._publish_lines(result, (True, "ok")))
    assert "Also shown, from the latest scores of main: `glo12`, `xihe`" in lines


def test_a_later_branch_run_replaces_the_copy_of_main_and_never_a_branch_file_is_overwritten(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3 = _bucket_with_main(**{f"{PREFIX}/0.7.0/glo12.global.scores.json": b"branch glo12"})
    _publish_with_main_scores(s3, "glonet", "0.7.0", True)
    assert s3.objects[f"{PREFIX}/0.7.0/glo12.global.scores.json"] == b"branch glo12"
    assert s3.objects[f"{PREFIX}/0.7.0/xihe.ibi.scores.json"] == b"main xihe ibi"
    s3.objects = {key: value for key, value in s3.objects.items() if not key.startswith("dev/benchmark/test/")}
    entry = plan_of(challengers="xihe", evaluation_region="global")[0]
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="feature-publish")
    entry["main_scores"] = True
    run_state.write_manifest(s3, entry)
    key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
    s3.objects[key] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
    result = publish._publish_scores(s3, "dev/benchmark/test")
    assert result["from_main"] == []
    assert f"{PREFIX}/0.7.0/xihe.ibi.scores.json" not in s3.objects
    assert json.loads(s3.objects[f"{PREFIX}/0.7.0/xihe.global.scores.json"]) == {"oceanbench_version": "0.7.0"}
    assert result["index"]["versions"]["0.7.0"] == {"challengers": ["glo12", "glonet", "xihe"]}
    assert result["replaced"] == []


def test_without_the_option_the_page_shows_only_the_branch_scores(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3 = _bucket_with_main()
    _publish_with_main_scores(s3, "glonet", "0.7.0", True)
    s3.objects = {key: value for key, value in s3.objects.items() if not key.startswith("dev/benchmark/test/")}
    result = _publish_with_main_scores(s3, "glonet", "0.7.0", False)
    assert result["index"]["versions"]["0.7.0"] == {"challengers": ["glonet"]}
    assert sorted(key for key in s3.objects if key.startswith(f"{PREFIX}/0.7.0/")) == [
        f"{PREFIX}/0.7.0/glonet.global.scores.json"
    ]


class _FailingCopyS3(StubS3):

    def __init__(self, fail_at, **kwargs):
        super().__init__(**kwargs)
        self.fail_at, self.copies = fail_at, 0

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **kwargs):
        if kwargs.get("Metadata"):
            self.copies += 1
            if self.copies == self.fail_at:
                raise RuntimeError("An error occurred (SlowDown)")
        return super().put_object(Bucket, Key, Body, IfNoneMatch, **kwargs)


def test_copies_of_main_put_before_an_error_stay_from_main_after_the_retry(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(publish, "_update_site", lambda *_: (True, "ok"))
    s3 = _FailingCopyS3(3, objects=_bucket_with_main().objects)
    entry = _merged_run(s3, "glonet", "0.7.0")
    entry["main_scores"] = True
    run_state.write_manifest(s3, entry)
    assert "**Not published**: RuntimeError" in "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert s3.objects[f"{PREFIX}/0.7.0/glo12.global.scores.json"] == b"main glo12"
    lines = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    index = json.loads(s3.objects[f"{PREFIX}/index.json"])
    assert index["versions"]["0.7.0"]["sources"] == {"glo12": "from main", "glonet": "this branch", "xihe": "from main"}
    assert "Also shown, from the latest scores of main: `glo12`, `xihe`" in lines
    s3.objects = {key: value for key, value in s3.objects.items() if not key.startswith("dev/benchmark/test/")}
    _publish_with_main_scores(s3, "glonet", "0.7.0", False)
    assert sorted(key for key in s3.objects if key.startswith(f"{PREFIX}/0.7.0/")) == [
        f"{PREFIX}/0.7.0/glonet.global.scores.json"
    ]


class _ConcurrentS3(StubS3):

    def __init__(self, other_run, **kwargs):
        super().__init__(**kwargs)
        self.other_run = other_run

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **kwargs):
        result = super().put_object(Bucket, Key, Body, IfNoneMatch, **kwargs)
        if kwargs.get("Metadata") and self.other_run:
            other_run, self.other_run = self.other_run, None
            other_run()
        return result


def test_two_runs_of_a_branch_publishing_together_keep_main_s_copies_from_main(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    def other_run():
        entry = plan_of(challengers="xihe", output_prefix="dev/benchmark/other")[0]
        for job in entry["jobs"]:
            job.update(repository="https://x/repo.git", branch="feature-publish")
        entry["main_scores"] = True
        run_state.write_manifest(s3, entry)
        key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
        s3.objects[key] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
        publish._publish_scores(s3, "dev/benchmark/other")

    s3 = _ConcurrentS3(other_run, objects=_bucket_with_main().objects)
    result = _publish_with_main_scores(s3, "glonet", "0.7.0", True)
    assert result["index"]["versions"]["0.7.0"]["sources"] == {
        "glo12": "from main",
        "glonet": "this branch",
        "xihe": "this branch",
    }
    assert s3.objects[f"{PREFIX}/0.7.0/glo12.global.scores.json"] == b"main glo12"
    assert json.loads(s3.objects[f"{PREFIX}/0.7.0/xihe.global.scores.json"]) == {"oceanbench_version": "0.7.0"}


def test_a_later_publish_still_lists_every_challenger_shown_from_main(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3 = _bucket_with_main()
    _publish_with_main_scores(s3, "glonet", "0.7.0", True)
    s3.objects = {key: value for key, value in s3.objects.items() if not key.startswith("dev/benchmark/test/")}
    result = _publish_with_main_scores(s3, "glonet", "0.7.0", True)
    assert sorted(result["from_main"]) == [
        f"{PREFIX}/0.7.0/glo12.global.scores.json",
        f"{PREFIX}/0.7.0/xihe.global.scores.json",
        f"{PREFIX}/0.7.0/xihe.ibi.scores.json",
    ]
    lines = "\n".join(publish._publish_lines(result, (True, "ok")))
    assert "Also shown, from the latest scores of main: `glo12`, `xihe`" in lines


@pytest.mark.parametrize("had_scores, wording", [(False, "first scores for this branch"), (True, "replacing")])
def test_replacing_is_decided_once_and_said_the_same_after_a_failed_deploy(monkeypatch, had_scores, wording):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3 = StubS3({f"{PREFIX}/0.7.0/glonet.global.scores.json": b"old"} if had_scores else {})
    _merged_run(s3, "glonet", "0.7.0")
    deploys = iter([(False, "timeout"), (True, "ok")])
    monkeypatch.setattr(publish, "_update_site", lambda *_: next(deploys))
    failed = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    retried = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    later = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    for lines in (failed, retried, later):
        assert f"`0.7.0/glonet.global.scores.json`, {wording}" in lines


def test_the_deploy_output_hides_secrets_and_passes_the_mask_on(monkeypatch, capsys):
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *_arguments, **_keywords: subprocess.CompletedProcess(
            [], 0, "::add-mask::abc\nBearer abc\nHealthy\n", ""
        ),
    )
    assert publish._update_site("b", "dev/benchmark/b/evaluation-reports") == (True, "Healthy")
    output = capsys.readouterr().out
    assert output.startswith("::add-mask::abc\n") and "Bearer" not in output


def test_the_deploy_script_gets_the_edito_tokens_and_none_of_the_bucket_credentials(monkeypatch):
    for name, value in {"EDITO_OFFLINE_TOKEN": "offline", "AWS_SECRET_ACCESS_KEY": "s3", "GITHUB_TOKEN": "gh"}.items():
        monkeypatch.setenv(name, value)
    runs = []
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *_arguments, env, **_keywords: runs.append(env) or subprocess.CompletedProcess([], 0, "Healthy\n", ""),
    )
    publish._update_site("b", "dev/benchmark/b/evaluation-reports")
    assert runs[0]["EDITO_OFFLINE_TOKEN"] == "offline" and runs[0]["BRANCH"] == "b"
    assert runs[0]["REPORTS_PREFIX"] == "dev/benchmark/b/evaluation-reports" and "PATH" in runs[0]
    assert not {"AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN"} & set(runs[0])


@pytest.mark.parametrize("code", ["404", "NoSuchKey", "AccessDenied"])
def test_a_scores_file_deleted_after_the_listing_is_no_copy_of_main(code):
    class _GoneClient:
        def head_object(self, **_):
            raise publish.botocore.exceptions.ClientError({"Error": {"Code": code}}, "HeadObject")

    if code == "AccessDenied":
        with pytest.raises(publish.botocore.exceptions.ClientError):
            publish._main_version_of(_GoneClient(), "key")
    else:
        assert publish._main_version_of(_GoneClient(), "key") == ""
