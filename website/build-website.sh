#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

set -euo pipefail

SCRIPT_DIR=$( dirname $(readlink -f "${BASH_SOURCE[0]}") )
pushd "$SCRIPT_DIR" > /dev/null

if ! command -v quarto > /dev/null; then
    curl -L https://github.com/quarto-dev/quarto-cli/releases/download/v1.7.23/quarto-1.7.23-linux-amd64.deb --output /tmp/quarto.deb
    dpkg -i /tmp/quarto.deb
fi

rm -rf downloaded-scores scores api documentation/api _site

pip install -r requirements.txt
python download_scores.py
python generate_pages.py
quarto render --to html

# The viewer always asks for its optional viewer-config.json side-car. Ship an empty one
# when the deployment brings none, so the page does not log a 404 on every load.
if [ -d _site/viewer ] && [ ! -f _site/viewer/viewer-config.json ]; then
    echo '{}' > _site/viewer/viewer-config.json
fi

mkdir -p /app/repository
rm -rf /app/repository/reports
cp -r _site/* /app/repository
echo "${OCEANBENCH_REPORTS_PREFIX:-public/evaluation-reports}" > /app/repository/reports-prefix.txt
date -u +%Y-%m-%dT%H:%M:%S.%NZ > /app/repository/built-at.txt

popd > /dev/null
