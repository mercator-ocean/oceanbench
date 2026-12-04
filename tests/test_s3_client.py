# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2


import sys
from pathlib import Path

import pytest

from oceanbench.core import mixed_layer_depth_store, s3_client

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edito" / "process"))
import edito_job  # noqa: E402


@pytest.fixture(autouse=True)
def _endpoint(monkeypatch):
    monkeypatch.setenv("BOTO3_ENDPOINT_URL", "https://s3.example.org")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


def _assert_shared_retry_config(client, pool_connections: int) -> None:
    config = client.meta.config
    assert config.retries == {"mode": "standard", "total_max_attempts": 8}
    assert config.connect_timeout == s3_client.S3_CONNECT_TIMEOUT_SECONDS
    assert config.read_timeout == s3_client.S3_READ_TIMEOUT_SECONDS
    assert config.max_pool_connections == pool_connections
    assert client.meta.endpoint_url == "https://s3.example.org"


def test_the_mixed_layer_depth_store_client_retries_with_the_shared_config() -> None:
    _assert_shared_retry_config(
        mixed_layer_depth_store._client(), s3_client.S3_DEFAULT_POOL_CONNECTIONS
    )


def test_the_edito_job_client_retries_with_the_shared_config() -> None:
    _assert_shared_retry_config(edito_job._s3_client(), edito_job.UPLOAD_THREADS)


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
        str(path)
        for path in sources
        if 'boto3.client("s3"' in path.read_text() and path.name != "s3_client.py"
    ]
    assert offenders == []
