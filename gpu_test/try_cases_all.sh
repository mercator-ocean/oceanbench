#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# A 1/36 degree grid, all the published cases with one start, smaller cards, and whole years.

run glo12-global-1-fine-grid glo12-global-1 fine-grid
for memory in 24 21; do
    run "glo12-global-1-fine-grid-card-$memory" glo12-global-1 fine-grid "card=$memory"
done
run glonet-global-52 glonet-global-52
for model in glonet glo12 hclimrep njord xihe wenhai langya glo12_persistence; do
    for case in "$model-global-1" "$model-ibi-1" "${model}_1_degree-global-1"; do run "$case" "$case"; done
done
for memory in 24 12; do run "glo12-global-1-card-$memory" glo12-global-1 "card=$memory"; done
run glonet-global-1-card-12 glonet-global-1 card=12
for case in glo12_1_degree-global-1 glo12-ibi-1; do run_without_gpu "$case"; done
run glo12-global-52 glo12-global-52
