# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2


from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _endpoint(monkeypatch):
    monkeypatch.setenv("BOTO3_ENDPOINT_URL", "https://s3.example.org")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


def test_the_scores_upload_uses_the_shared_client(monkeypatch, tmp_path) -> None:
    from oceanbench.core import evaluate

    built = []

    class Uploader:
        def upload_file(self, *arguments, **keyword_arguments):
            pass

    monkeypatch.setattr(evaluate, "s3_client", lambda: built.append(True) or Uploader())
    evaluate._upload_scores_file(str(tmp_path / "scores.json"), "bucket", "key")

    assert built == [True]


def test_no_s3_client_is_built_outside_the_shared_module() -> None:
    root = Path(__file__).resolve().parents[1]
    sources = [*root.glob("oceanbench/**/*.py"), *root.glob("edito/**/*.py")]
    offenders = [
        str(path) for path in sources if 'boto3.client("s3"' in path.read_text() and path.name != "s3_client.py"
    ]
    assert offenders == []
