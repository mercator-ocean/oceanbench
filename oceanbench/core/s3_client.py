# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2


"""The one place where OceanBench and the EDITO scripts build their S3 clients, so every one retries the same way.

It imports only boto3 and botocore: ``edito/process/edito_job.py`` loads this file by path, because the GitHub
workflow that runs ``edito/process/launch.py`` installs boto3 only, not OceanBench and its dependencies. Importing
``oceanbench`` there would need the whole library and its scientific stack for a few S3 calls.
"""

import os

_S3_MAXIMUM_ATTEMPTS = 8  # requests in all, the first one included
_S3_RETRY_MODE = "standard"
_S3_CONNECT_TIMEOUT_SECONDS = 10
_S3_READ_TIMEOUT_SECONDS = 120
_S3_DEFAULT_POOL_CONNECTIONS = 10


def _s3_endpoint_url() -> str:
    endpoint = os.environ.get("BOTO3_ENDPOINT_URL") or os.environ["AWS_S3_ENDPOINT"]
    return endpoint if endpoint.startswith(("http://", "https://")) else f"https://{endpoint}"


def _s3_client_config(max_pool_connections: int = _S3_DEFAULT_POOL_CONNECTIONS):
    from botocore.config import Config

    return Config(
        retries={"mode": _S3_RETRY_MODE, "total_max_attempts": _S3_MAXIMUM_ATTEMPTS},
        connect_timeout=_S3_CONNECT_TIMEOUT_SECONDS,
        read_timeout=_S3_READ_TIMEOUT_SECONDS,
        max_pool_connections=max_pool_connections,
    )


def s3_client(endpoint_url: str | None = None, max_pool_connections: int = _S3_DEFAULT_POOL_CONNECTIONS):
    import boto3

    return boto3.client(
        "s3", endpoint_url=endpoint_url or _s3_endpoint_url(), config=_s3_client_config(max_pool_connections)
    )
