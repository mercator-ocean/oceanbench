# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Copy files to the test prefix of the bucket: python upload.py RUN FILE [FILE ...]"""

from pathlib import Path
import sys

from oceanbench.core.s3_client import s3_client

BUCKET = "oceanbench-bucket"
PREFIX = "dev/benchmark/julien-test-gpu"


def main():
    run, *files = sys.argv[1:]
    client = s3_client()
    for file in map(Path, files):
        key = f"{PREFIX}/{run}/{file.name}"
        client.upload_file(str(file), BUCKET, key)
        print("UPLOADED", key, flush=True)


if __name__ == "__main__":
    main()
