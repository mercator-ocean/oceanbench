#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The whole CPU change with its final memory rule.

source "$TESTS/cpu_steps/run.sh"

run glonet-global-1 load+rows+processes
run glonet-global-1 load+rows+processes
run glonet-global-1 load+rows+processes $nostore
run glonet-global-4 load+rows+processes
run glonet-global-4 load+rows+processes
run glonet-global-4 load+rows+processes $nostore
run glonet-global-16 load+rows+processes
run glonet-global-16 load+rows+processes $nostore
run glonet-ibi-1 load+rows+processes
run glo12_1_degree-global-1 load+rows+processes
run langya-global-1 load+rows+processes
run glo12-ibi-1 load+rows+processes
run glo12-global-1 load+rows+processes $nostore
echo "== end, $(date -u +%H:%M:%S)"
