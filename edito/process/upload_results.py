# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Upload the results and the log of a job to an empty development folder of the OceanBench bucket.

The lines of the log that may hold a secret are hidden first.
"""

import argparse
import os
import re
from pathlib import Path

import boto3
from edito_client import without_secrets

_BUCKET = "oceanbench-bucket"
_ALLOWED_PREFIX = r"dev/benchmark/julien-test-ensembles/[a-z0-9-]+"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--results-directory", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--check-only", action="store_true")
    arguments = parser.parse_args()
    if not re.fullmatch(_ALLOWED_PREFIX, arguments.prefix):
        raise ValueError(f"The output prefix must look like {_ALLOWED_PREFIX}")
    endpoint = os.environ["AWS_S3_ENDPOINT"]
    client = boto3.client("s3", endpoint_url=endpoint if "://" in endpoint else f"https://{endpoint}")
    if client.list_objects_v2(Bucket=_BUCKET, Prefix=f"{arguments.prefix}/", MaxKeys=1).get("Contents"):
        raise FileExistsError(f"{arguments.prefix} already has files, choose another output prefix")
    if arguments.check_only:
        return
    for path in sorted(arguments.results_directory.iterdir()):
        client.upload_file(str(path), _BUCKET, f"{arguments.prefix}/{path.name}")
        print(f"uploaded {arguments.prefix}/{path.name}")
    log = "\n".join(without_secrets(arguments.log.read_text(encoding="utf-8", errors="replace").splitlines()))
    client.put_object(Bucket=_BUCKET, Key=f"{arguments.prefix}/job.log", Body=log.encode())


if __name__ == "__main__":
    main()
