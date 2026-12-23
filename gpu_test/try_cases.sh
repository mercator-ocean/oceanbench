#!/bin/bash

# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# The same code without and with the card, on the same computer.

run_without_gpu glonet-global-1
run glonet-global-1 glonet-global-1
run glonet-global-1-again glonet-global-1
run_without_gpu glonet-global-4
run glonet-global-4 glonet-global-4
run glonet-global-4-again glonet-global-4
run_without_gpu glo12-global-1
run glo12-global-1 glo12-global-1
run glo12-global-1-again glo12-global-1
run_without_gpu glo12-global-4
run glo12-global-4 glo12-global-4
run glo12-global-4-again glo12-global-4
run_without_gpu glonet-global-16
run glonet-global-16 glonet-global-16
run glonet-global-16-again glonet-global-16
