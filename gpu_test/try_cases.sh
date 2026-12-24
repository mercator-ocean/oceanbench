#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# A 1/36 degree grid with several sizes of card, then the final code on the two usual cases.

run glo12-global-1-fine-grid glo12-global-1 fine-grid
for memory in 40 32 24; do run "glo12-global-1-fine-grid-card-$memory" glo12-global-1 fine-grid "card=$memory"; done
run glo12-global-4 glo12-global-4
run glonet-global-4 glonet-global-4
