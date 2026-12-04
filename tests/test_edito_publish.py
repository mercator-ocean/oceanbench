# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Tests of publishing the merged scores of a run to the dev website of its branch."""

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

LONG = "ai-200-smoothing-controlled-runs"
BRANCHES = [
    "feature/AI-12_new.Thing",
    "julien-test-publish",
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


@pytest.mark.parametrize("branch", BRANCHES)
def test_the_site_name_is_the_one_of_the_deploy_script(branch):
    assert publish.site_name(branch) == _shell_site_name(branch)
    assert len(publish.site_name(branch)) <= publish.SITE_NAME_LENGTH


def test_long_branches_sharing_their_start_get_their_own_site():
    assert publish.site_name("x" * 29) == f"oceanbench-{'x' * 29}"
    names = {publish.site_name(branch) for branch in (f"{LONG}-one", f"{LONG}-two", "x" * 30, "x" * 31)}
    assert len(names) == 4


def test_the_reports_prefix_follows_the_site_name_and_skips_main_and_reserved_folders():
    assert (
        publish.reports_prefix("feature/AI-12_new.Thing") == "dev/benchmark/feature-ai-12-new-thing/evaluation-reports"
    )
    digest = publish.site_name("x" * 60)[-6:]
    assert publish.reports_prefix("x" * 60) == f"dev/benchmark/{'x' * 22}-{digest}/evaluation-reports"
    assert publish.site_url("main") == "https://oceanbench.lab.dive.edito.eu"
    for branch in ("main", "AI-200", "rebuild_preview", "---"):
        assert publish.reports_prefix(branch) == ""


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
    assert publish.index_from_listing(prefix, listing) == {
        "default": "0.10.0",
        "versions": {"0.10.0": {"challengers": ["glo12"]}, "0.7.0": {"challengers": ["glonet", "xihe"]}},
    }


class _RacingS3(StubS3):
    """A second run of the branch publishes its scores while the first writes the index."""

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
    index = publish.write_index(s3, prefix)
    assert index["versions"]["0.7.0"]["challengers"] == ["glonet", "xihe"]
    assert json.loads(s3.objects[f"{prefix}/index.json"]) == index


def _merged_run(s3, challenger, version, scope="year"):
    entry = plan_of(challengers=challenger, scope=scope)[0]
    for job in entry["jobs"]:
        job.update(repository="https://x/repo.git", branch="julien-test-publish")
    run_state.write_manifest(s3, entry)
    if version:
        key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
        s3.objects[key] = json.dumps({"oceanbench_version": version, "run": entry["prefix"]}).encode()
    return entry


def test_a_run_overwrites_its_challengers_keeps_the_others_and_names_the_unmerged(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    prefix = "dev/benchmark/julien-test-publish/evaluation-reports"
    s3 = StubS3({f"{prefix}/0.7.0/glonet.global.scores.json": b"old", f"{prefix}/0.7.0/xihe.global.scores.json": b"x"})
    _merged_run(s3, "glonet", "0.7.0")
    _merged_run(s3, "glo12", "")
    result = publish.publish_scores(s3, "dev/benchmark/test")
    assert result["published"] == [f"{prefix}/0.7.0/glonet.global.scores.json"]
    assert json.loads(s3.objects[f"{prefix}/0.7.0/glonet.global.scores.json"])["oceanbench_version"] == "0.7.0"
    assert s3.objects[f"{prefix}/0.7.0/xihe.global.scores.json"] == b"x"
    assert result["index"]["versions"]["0.7.0"]["challengers"] == ["glonet", "xihe"]
    assert result["unmerged"] == ["glo12"]
    lines = "\n".join(publish.publish_lines(result, (True, "Healthy")))
    assert "**Not published**" in lines and "`glo12`" in lines
    assert lines.endswith("https://oceanbench-julien-test-publish.lab.dive.edito.eu")
    assert not any(key.startswith("public/") for key in s3.objects)


def test_a_failed_site_update_says_how_to_update_it_by_hand():
    result = {"branch": "b", "prefix": "dev/benchmark/b/evaluation-reports", "published": ["k"], "unmerged": []}
    result["quick"] = ""
    lines = "\n".join(publish.publish_lines(result, (False, "Unhealthy")))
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
    monkeypatch.setattr(publish, "update_site", lambda *_: pytest.fail("no site for main"))
    lines = publish.publish(s3, "dev/benchmark/test")
    assert s3.objects == before and "main publishes its scores with a release" in "\n".join(lines)


def test_a_later_part_of_the_watch_does_not_publish_again(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3, sites = StubS3(), []
    _merged_run(s3, "glonet", "0.7.0")
    monkeypatch.setattr(publish, "update_site", lambda branch, prefix: sites.append(branch) or (True, "ok"))
    first = publish.publish(s3, "dev/benchmark/test")
    second = publish.publish(s3, "dev/benchmark/test")
    assert sites == ["julien-test-publish"] and first == second
    assert second[-1].endswith("https://oceanbench-julien-test-publish.lab.dive.edito.eu")


def test_a_quick_test_is_not_published_and_says_where_its_scores_are(monkeypatch):
    s3 = StubS3()
    entry = _merged_run(s3, "glonet", "0.7.0", scope="quick")
    before = dict(s3.objects)
    monkeypatch.setattr(publish, "update_site", lambda *_: pytest.fail("a quick test updates no site"))
    lines = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert s3.objects == before
    assert "this quick test scores only the first 4 start dates" in lines
    assert f"s3://{publish.BUCKET}/{run_state.merged_key(entry['prefix'] + '/_services.json', entry)}" in lines


def test_each_challenger_is_published_once_as_it_merges(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    s3, sites = StubS3(), []
    _merged_run(s3, "glonet", "0.7.0")
    stuck = _merged_run(s3, "xihe", "")
    monkeypatch.setattr(publish, "update_site", lambda branch, prefix: sites.append(branch) or (True, "ok"))
    first = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert sites == ["julien-test-publish"] and "glonet.global.scores.json" in first and "`xihe`" in first
    publish.publish(s3, "dev/benchmark/test")
    assert sites == ["julien-test-publish"]
    key = run_state.merged_key(f"{stuck['prefix']}/_services.json", stuck)
    s3.objects[key] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
    last = "\n".join(publish.publish(s3, "dev/benchmark/test"))
    assert sites == ["julien-test-publish"] * 2
    assert "glonet.global.scores.json" in last and "xihe.global.scores.json" in last


MAIN = publish.MAIN_REPORTS_PREFIX
PREFIX = "dev/benchmark/julien-test-publish/evaluation-reports"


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
    return publish.publish_scores(s3, "dev/benchmark/test")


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
    lines = "\n".join(publish.publish_lines(result, (True, "ok")))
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
        job.update(repository="https://x/repo.git", branch="julien-test-publish")
    entry["main_scores"] = True
    run_state.write_manifest(s3, entry)
    key = run_state.merged_key(f"{entry['prefix']}/_services.json", entry)
    s3.objects[key] = json.dumps({"oceanbench_version": "0.7.0"}).encode()
    result = publish.publish_scores(s3, "dev/benchmark/test")
    assert result["from_main"] == []
    assert f"{PREFIX}/0.7.0/xihe.ibi.scores.json" not in s3.objects
    assert json.loads(s3.objects[f"{PREFIX}/0.7.0/xihe.global.scores.json"]) == {"oceanbench_version": "0.7.0"}
    assert result["index"]["versions"]["0.7.0"] == {"challengers": ["glo12", "glonet", "xihe"]}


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


def test_the_deploy_output_hides_secrets_and_passes_the_mask_on(monkeypatch, capsys):
    monkeypatch.setattr(
        publish.subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess([], 0, "::add-mask::abc\nBearer abc\nHealthy\n", ""),
    )
    assert publish.update_site("b", "dev/benchmark/b/evaluation-reports") == (True, "Healthy")
    output = capsys.readouterr().out
    assert output.startswith("::add-mask::abc\n") and "Bearer" not in output
