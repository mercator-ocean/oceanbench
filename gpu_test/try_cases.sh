#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# A 1/36 degree grid, the memory of smaller cards, then the same code without and with the card.

run glo12-global-1-fine-grid glo12-global-1 fine-grid
run glo12-global-1-fine-grid-card-24 glo12-global-1 fine-grid card=24
run glo12-global-4 glo12-global-4
for memory in 24 16 12 8; do run "glo12-global-4-card-$memory" glo12-global-4 "card=$memory"; done
run_without_gpu glonet-global-4
run glonet-global-4 glonet-global-4
run_without_gpu glo12-global-4
