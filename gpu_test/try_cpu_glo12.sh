#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# GLO12 with the whole CPU change, second pass and without the store.

source "$TESTS/cpu_steps/run.sh"

run glo12-global-1 load+rows+processes $nostore
run glo12-global-1 load+processes
run glo12-global-1 load
run glo12-global-1 main $nostore
run glo12-global-4 load+rows+processes
run glo12-global-4 main
run glo12-global-4 load+rows+processes $nostore
echo "== end, $(date -u +%H:%M:%S)"
