#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The whole CPU change on a whole year, to see whether the memory still grows with the start dates.

source "$TESTS/cpu_steps/run.sh"

run glonet-global-52 load+rows+processes
echo "== end, $(date -u +%H:%M:%S)"
