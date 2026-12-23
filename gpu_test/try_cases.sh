#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

run glonet-global-16-four glonet-global-16 _LARGEST_NUMBER_OF_PROCESSES=4
run glonet-global-16 glonet-global-16
MALLOC_MMAP_THRESHOLD_=1048576 run glonet-global-16-given-back glonet-global-16
run glo12-global-1 glo12-global-1
run glonet-global-1 glonet-global-1
run glonet-global-4 glonet-global-4
run glo12-global-4 glo12-global-4
run glo12-global-1-again glo12-global-1
run glonet-global-1-again glonet-global-1
run glonet-global-4-again glonet-global-4
