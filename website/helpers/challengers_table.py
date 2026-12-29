# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from itertools import groupby

from helpers.challenger_metadata import CHALLENGERS, challenger_forecasts_run_by
from helpers.s3_discovery import DOWNLOADED_SCORES_DIRECTORY, default_version, discover_downloaded_scores_files

HEADER = (
    "| System | Organisation | Method | Forecast type | Initial conditions | Resolution | Run by |\n"
    "|--------|--------------|--------|---------------|--------------------|------------|--------|\n"
)
UNKNOWN_CHALLENGER_ROW = "| {challenger_name} |  |  |  |  |  |  |"
ONE_DEGREE_SUFFIX = "_1_degree"


def _organisation_link(organisation: dict) -> str:
    return f"[{organisation['name']}]({organisation['url']})"


def _known_challenger_row(challenger_names: list[str]) -> str:
    challenger_metadata = CHALLENGERS[challenger_names[0]]
    other_anchors = "".join(f"[]{{#{challenger_name}}}" for challenger_name in challenger_names[1:])
    system = f"[{challenger_metadata['label']}]({challenger_metadata['url']}){{#{challenger_names[0]}}}{other_anchors}"
    organisations = ", ".join(map(_organisation_link, challenger_metadata["organisations"]))
    resolutions = " and ".join(CHALLENGERS[challenger_name]["resolution"] for challenger_name in challenger_names)
    return (
        f"| {system} | {organisations} | {challenger_metadata['method']} | "
        f"{challenger_metadata['forecast_type']} | {challenger_metadata['initial_conditions']} | "
        f"{resolutions} | {challenger_forecasts_run_by(challenger_names[0])} |"
    )


def _row(challenger_names: list[str]) -> str:
    """The row of a system, with the names of its scores at each resolution."""
    if challenger_names[0] in CHALLENGERS:
        return _known_challenger_row(challenger_names)
    return UNKNOWN_CHALLENGER_ROW.format(challenger_name=challenger_names[0])


def _system_name(challenger_name: str) -> str:
    return challenger_name.removesuffix(ONE_DEGREE_SUFFIX) if challenger_name in CHALLENGERS else challenger_name


def challengers_table() -> str:
    """The Markdown table of the challengers that have downloaded scores in the default version."""
    published_scores_files = discover_downloaded_scores_files(DOWNLOADED_SCORES_DIRECTORY, default_version())
    challenger_names = sorted(
        {
            challenger_name
            for region_challengers in published_scores_files.values()
            for challenger_name in region_challengers
        }
    )
    rows = "\n".join(
        _row(list(names)) for _, names in groupby(sorted(challenger_names, key=_system_name), _system_name)
    )
    return f'<div class="challengers-table-wrap">\n\n{HEADER}{rows}\n\n</div>\n'
