# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import os
import shutil
import subprocess
from pathlib import Path

import pytest

DEPLOY_SCRIPT = Path(__file__).resolve().parents[1] / "edito" / "deploy-website.sh"
OLD_COMMIT = "1" * 40
NEW_COMMIT = "2" * 40

# Answers like the website and the EDITO API. The website serves the new commit from the second check on.
FAKE_CURL = """#!/usr/bin/env bash
echo "$@" >> "{calls}"
case "$*" in
*/health*) printf '%s' "{health_status}" ;;
*/my-lab/app*) echo created ;;
*/commit.txt*)
  if [ "$(grep -c commit.txt "{calls}")" -gt 1 ]; then echo "{later_commit}"; else echo "{old_commit}"; fi
  ;;
*) echo "OceanBench" ;;
esac
"""
FAKE_GIT = """#!/usr/bin/env bash
printf '%s\\trefs/heads/main\\n' "{new_commit}"
"""

pytestmark = pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")


def _deploy(
    tmp_path: Path, health_status: str = "200", later_commit: str = NEW_COMMIT, expected_content: str = "OceanBench"
) -> tuple[subprocess.CompletedProcess, str]:
    calls = tmp_path / "calls.txt"
    commands = {
        "curl": FAKE_CURL.format(
            calls=calls, health_status=health_status, later_commit=later_commit, old_commit=OLD_COMMIT
        ),
        "git": FAKE_GIT.format(new_commit=NEW_COMMIT),
    }
    for name, content in commands.items():
        command = tmp_path / name
        command.write_text(content, encoding="utf-8")
        command.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(DEPLOY_SCRIPT)],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "BRANCH": "main",
            "EDITO_ACCESS_TOKEN": "test-token",
            "EXPECTED_CONTENT": expected_content,
            "HEALTH_CHECK_ATTEMPTS": "3",
            "HEALTH_CHECK_INTERVAL_SECONDS": "0",
        },
        capture_output=True,
        text=True,
    )
    return completed, calls.read_text(encoding="utf-8")


def test_an_existing_site_is_left_to_refresh_itself_until_it_serves_the_new_commit(tmp_path):
    completed, calls = _deploy(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert calls.count("commit.txt") == 2
    assert "/update" not in calls
    assert "/my-lab/app" not in calls


def test_a_site_that_keeps_serving_the_old_commit_fails_the_deployment(tmp_path):
    completed, _ = _deploy(tmp_path, later_commit=OLD_COMMIT)

    assert completed.returncode == 1
    assert "never served the latest commit" in completed.stderr


def test_a_new_commit_without_the_expected_content_fails_the_deployment(tmp_path):
    completed, _ = _deploy(tmp_path, expected_content="missing text")

    assert completed.returncode == 1


@pytest.mark.parametrize(("health_status", "creations"), [("404", 1), ("503", 0), ("000", 0)])
def test_only_a_missing_site_is_created(tmp_path, health_status, creations):
    _, calls = _deploy(tmp_path, health_status=health_status)

    assert calls.count("/my-lab/app") == creations
