#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# Each change of the CPU evaluation alone, then together.

source "$TESTS/cpu_steps/run.sh"

run glonet-global-1 main
run glonet-global-1 load
run glonet-global-1 processes
run glonet-global-1 load+processes
run glonet-global-1 load+rows+processes
run glonet-global-1 rows
run glonet-global-1 fields
run glonet-global-1 main $fast
run glonet-global-1 main $nostore
run glo12-global-1 main
run glo12-global-1 load+rows+processes
run glo12-global-1 processes
run glo12-global-1 rows
run glo12-global-1 rows+levels
run glo12-global-1 load
run glo12-global-1 fields
run glo12-global-1 main $nostore
run glo12-global-1 load+rows+levels+processes
run glonet-global-4 main
run glonet-global-4 load
run glonet-global-4 processes
run glonet-global-4 load+rows+processes
run glonet-ibi-1 main
run glonet-ibi-1 slices
run glonet-global-1 load+rows+processes
run glonet-global-1 load+processes
run glonet-global-1 processes
run glonet-global-1 load
run glonet-global-1 main
run glo12-global-4 load+rows+processes
run glo12-global-1 rows
run glo12-global-1 processes
run glo12-global-1 load+rows+processes
run glo12-global-1 main
echo "== end, $(date -u +%H:%M:%S)"
