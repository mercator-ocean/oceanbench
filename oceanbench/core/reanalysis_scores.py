# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
The scores file of a reanalysis: one row per variable and depth, over all scored days, with no lead day.
"""

from datetime import datetime, timezone

import pandas
import xarray

from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.reanalysis import observation_type
from oceanbench.core.regions import RegionSpec, region_to_dict
from oceanbench.core.resolution import get_dataset_resolution
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.scores import CLASS4_METRIC_FUNCTION_NAME, score_rows
from oceanbench.core.start_date_selection import StartDateSelection
from oceanbench.core.version import __version__

REANALYSIS_SCORES_SCHEMA_VERSION = 1
REANALYSIS_SCORES_FILE_SUFFIX = ".reanalysis-scores.json"


def reanalysis_scores_file_name(reanalysis_name: str, region: RegionSpec) -> str:
    return f"{reanalysis_name}.{region.id}{REANALYSIS_SCORES_FILE_SUFFIX}"


def _reanalysis_row(forecast_row: dict, assimilated_observations: dict[str, bool]) -> dict:
    row = {field: value for field, value in forecast_row.items() if field != "lead_day"}
    return row | {"assimilated": assimilated_observations.get(observation_type(row["standard_name"], row["depth"]))}


def reanalysis_scores_document(
    reanalysis_name: str,
    reanalysis_python_code: str,
    scored_dataset: xarray.Dataset,
    assimilated_observations: dict[str, bool],
    region: RegionSpec,
    table: pandas.DataFrame,
    timings: dict[str, float],
    selection: StartDateSelection = StartDateSelection(),
) -> dict:
    days = [str(day) for day in scored_dataset[Dimension.FIRST_DAY_DATETIME.key()].values.astype("datetime64[D]")]
    document = {
        "schema_version": REANALYSIS_SCORES_SCHEMA_VERSION,
        "oceanbench_version": __version__,
        "challenger": reanalysis_name,
        "region": region_to_dict(region),
        "resolution": get_dataset_resolution(scored_dataset),
        "first_day": days[0],
        "last_day": days[-1],
        "days_count": len(days),
        **({} if selection == StartDateSelection() else {"selected_days": days}),
        "assimilated_observations": assimilated_observations,
        "challenger_code": reanalysis_python_code,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings": timings,
        "rows": [
            _reanalysis_row(row, assimilated_observations) for row in score_rows(CLASS4_METRIC_FUNCTION_NAME, table)
        ],
    }
    validate_against_schema(document, f"reanalysis-scores-v{REANALYSIS_SCORES_SCHEMA_VERSION}")
    return document
