# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import logging


def print_mixed_layer_depth_progress() -> None:
    """Show the progress of the mixed layer depth store and cache on the console."""
    for name in ("oceanbench.core.mixed_layer_depth_store", "oceanbench.core.mixed_layer_depth_cache"):
        named_logger = logging.getLogger(name)
        if not named_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("[%(asctime)s] %(name)s: %(message)s", "%H:%M:%S"))
            named_logger.addHandler(handler)
            named_logger.setLevel(logging.INFO)
            named_logger.propagate = False
