# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
The kinds of files of the viewer data, each of which can be left out of a build.

``maps`` are the zoomable maps, ``columns`` the water columns, ``eddies`` the eddy census, ``matchups`` the table
of every Class IV match-up and the files computed from it, and ``scores`` the scores of each start date.
``observations`` and ``errors`` are the match-ups in two parts: the observations, the same for every challenger, and
the errors of this one. ``oceanbench.publish.viewer_build`` has one step for each. The viewer computes the spectra
from the maps.
"""

VIEWER_PARTS = ("maps", "columns", "eddies", "matchups", "observations", "errors", "scores")

# The files that depend on the observations.
CLASS4_VIEWER_PARTS = ("matchups", "observations", "errors", "scores")


def parse_viewer_parts(text: str | None) -> tuple[str, ...]:
    """The parts named in a comma separated list, in the order of ``VIEWER_PARTS``, or all for ``all``."""
    names = [name.strip() for name in (text or "").split(",") if name.strip() not in ("", "all")]
    unknown_names = [name for name in names if name not in VIEWER_PARTS]
    if unknown_names:
        raise ValueError(f"Unknown viewer parts {unknown_names}, expected some of {list(VIEWER_PARTS)}")
    return tuple(part for part in VIEWER_PARTS if part in names) if names else VIEWER_PARTS
