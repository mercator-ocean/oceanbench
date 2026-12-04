# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
This module exposes the package python API to evaluate a challenger.
"""

from .core import (  # noqa: F401
    remote_http,
)  # noqa: F401  (makes every http(s) read retry transient errors)
from . import metrics
from . import datasets
from . import regions
from .core.evaluate import evaluate_challenger
from .core.version import __version__

__all__ = [
    "metrics",
    "datasets",
    "regions",
    "evaluate_challenger",
    "__version__",
]
