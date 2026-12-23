#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The smaller cards, the number of reading threads in turns, and 4 starts.

run glo12-global-1-fine-grid-card-24 glo12-global-1 fine-grid card=24
run glo12-global-1-card-24 glo12-global-1 card=24
run glo12-global-1-card-12 glo12-global-1 card=12
for turn in 1 2 3; do
    for threads in 5 8 16; do
        run "glo12-global-1-toolbox-$threads-$turn" glo12-global-1 "_TOOLBOX_THREADS=$threads"
    done
done
for case in glo12-global-4 glonet-global-4; do run "$case" "$case"; done
