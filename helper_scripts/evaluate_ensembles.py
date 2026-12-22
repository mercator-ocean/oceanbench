# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Score ensemble forecasts and single forecasts together against observations, one scores file per challenger.

Every challenger file opens a ``challenger_dataset``, like the ones of ``oceanbench evaluate``. The sums of each start
date are written to ``ensemble_sums.csv``. To split the work, run parts with ``OCEANBENCH_START_DATES`` and the same
``--last-start-date``, then give the sums of all the parts with ``--sums``.
"""

import argparse
from datetime import date
from pathlib import Path, PurePosixPath

import numpy
import pandas
import xarray

from oceanbench.core.ensemble import ENSEMBLE_SCORE_FUNCTION_NAME, ensemble_tables_from_sums
from oceanbench.core.evaluate import (
    format_evaluation_timings,
    open_challenger_dataset,
    read_challenger_python_code,
    resolve_evaluation_region,
    start_date_selection_from_environment,
    timed_step,
)
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.metrics import ensemble_sums_compared_to_observations
from oceanbench.core.runtime_configuration import runtime_configuration_from_environment, set_runtime_configuration
from oceanbench.core.scores import ensemble_scores_file_name, scores_document, write_scores_file

SUMS_FILE_NAME = "ensemble_sums.csv"
_SUM_KEY_COLUMNS = ["challenger", "variable", "first_day", "depth_bin", "lead_day"]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challengers", nargs="+", help="Python files that open the challenger datasets")
    parser.add_argument("--region", default=None)
    parser.add_argument("--output-directory", type=Path, default=Path("."))
    parser.add_argument("--last-start-date", type=date.fromisoformat, default=None)
    parser.add_argument("--sums", nargs="+", type=Path, default=[], help="Sums already computed, added together")
    return parser.parse_args()


def added_parts(sums_paths: list[Path], start_dates: numpy.ndarray) -> pandas.DataFrame:
    sums = pandas.concat(
        [pandas.read_csv(path, float_precision="round_trip") for path in sums_paths], ignore_index=True
    )
    if sums.duplicated(_SUM_KEY_COLUMNS).any():
        raise ValueError("The same start date is in several parts")
    different = pandas.DatetimeIndex(start_dates).symmetric_difference(pandas.DatetimeIndex(sums["first_day"].unique()))
    if len(different) > 0:
        raise ValueError(f"The parts and the challengers do not both have {', '.join(different.strftime('%Y-%m-%d'))}")
    return sums


def _member_count(challenger_dataset: xarray.Dataset) -> int:
    return challenger_dataset.sizes.get(Dimension.ENSEMBLE_MEMBER.key(), 1)


def main() -> None:
    arguments = _arguments()
    set_runtime_configuration(runtime_configuration_from_environment())
    region = resolve_evaluation_region(arguments.region)
    selection = start_date_selection_from_environment()
    timings: dict[str, float] = {}
    codes = {PurePosixPath(path).stem: read_challenger_python_code(path) for path in arguments.challengers}
    datasets = timed_step(
        timings,
        "open_challenger_datasets",
        lambda: {name: open_challenger_dataset(code, selection) for name, code in codes.items()},
    )
    sums = (
        added_parts(arguments.sums, next(iter(datasets.values()))[Dimension.FIRST_DAY_DATETIME.key()].values)
        if arguments.sums
        else timed_step(
            timings,
            ENSEMBLE_SCORE_FUNCTION_NAME,
            lambda: ensemble_sums_compared_to_observations(datasets, region, arguments.last_start_date),
        )
    )
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    sums.to_csv(arguments.output_directory / SUMS_FILE_NAME, index=False)
    lead_days_count = next(iter(datasets.values())).sizes[Dimension.LEAD_DAY_INDEX.key()]
    for name, tables in ensemble_tables_from_sums(sums, lead_days_count).items():
        document = scores_document(
            name, codes[name], datasets[name], region, tables, timings, selection, _member_count(datasets[name])
        )
        write_scores_file(document, str(arguments.output_directory / ensemble_scores_file_name(name, region)))
    print(format_evaluation_timings(timings, str(arguments.output_directory)))


if __name__ == "__main__":
    main()
