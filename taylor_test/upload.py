# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Copy files or whole folders to the test prefix of the bucket: python upload.py RUN PATH [PATH ...]"""

from pathlib import Path
import sys

from oceanbench.core.s3_client import s3_client

BUCKET = "oceanbench-bucket"
PREFIX = "dev/benchmark/julien-test-taylor-next"


def main():
    run, *paths = sys.argv[1:]
    client = s3_client()
    for path in map(Path, paths):
        files = [file for file in path.rglob("*") if file.is_file()] if path.is_dir() else [path]
        for file in files:
            key = "/".join(filter(None, [PREFIX, run, str(file.relative_to(path.parent))]))
            client.upload_file(str(file), BUCKET, key)
        print("UPLOADED", len(files), "files of", path.name, flush=True)


if __name__ == "__main__":
    main()
