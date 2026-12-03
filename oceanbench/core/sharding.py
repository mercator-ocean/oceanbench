# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Evaluate a challenger as several evaluations, each on some of its start dates (a shard), then merge them into the
scores and viewer data of one evaluation of all the start dates.

``evaluate_shard`` scores the start dates of one shard and writes, next to its scores file, what the merge needs:
the gridded score tables of each start date, the Lagrangian deviations of each start date and the Class IV
match-ups. It writes no viewer data, except the eddy census when asked.

``merge`` writes the scores file of all the start dates, as one evaluation would:

- gridded RMSD: the mean over the start dates of the RMSD of each start date, and the missing fraction over all the
  start dates and lead days, computed from the values of each start date as one evaluation computes them (same
  dtype, same dask chunks, so the same sums in the same order). The geostrophic currents are computed by pairs of
  start dates, so every shard but the last must hold an even number of start dates;
- Lagrangian deviation: the mean over the start dates of the deviation of each start date. One evaluation seeds the
  particles on the first start date of all the start dates, so every shard is given that start date
  (``seeding_start_date``) and seeds the same particles; the merge checks the seeding start date and the particles;
- Class IV: pooled again from the match-ups of all the start dates, read from the files of the shards. One
  evaluation reads the observations up to the forecast of its last start date, so every shard is given that start
  date (``last_start_date``) and its start dates get the observations they get in one evaluation; the merge checks
  it.

With a viewer directory, ``merge`` also writes the viewer data, maps included, and copies the eddy census of the
shards with the start index of each start date among all of them instead of detecting the eddies again.
"""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import dask.array
import numpy
import pandas
import xarray

from oceanbench.core import evaluate, lagrangian_trajectory, rmsd
from oceanbench.core.classIV import _rmsd_table_from_parts
from oceanbench.core.classIV_matchups import Class4Matchups
from oceanbench.core.classIV_support import format_class4_results
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.geostrophic_currents import START_DATES_PER_CHUNK
from oceanbench.core.lagrangian_support import LAGRANGIAN_ROW_LABEL, mean_weekly_lagrangian_deviations
from oceanbench.core.lead_day_utils import lead_day_labels
from oceanbench.core.metrics import CLASS4_VARIABLES, MESSAGE_COLUMN
from oceanbench.core.regions import RegionSpec
from oceanbench.core.rmsd import MISSING_FRACTION_COLUMN
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    GRIDDED_METRIC_FUNCTION_NAMES,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
    SCORES_SCHEMA_VERSION,
    SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME,
    score_rows,
    scores_document,
    scores_file_name,
    write_scores_file,
)
from oceanbench.core.smoothing_controlled_rmsd import (
    SUFFICIENT_STATISTICS_ATTRIBUTE,
    class4_validation_table_from_statistics,
    merged_sufficient_statistics,
    read_sufficient_statistics,
    write_sufficient_statistics,
)
from oceanbench.core.start_date_selection import StartDateSelection

MERGE_INPUTS_DIRECTORY = "merge-inputs"
START_DATES_FILE = "start-dates.json"
GRIDDED_DIRECTORY = "gridded-start-scores"
LAGRANGIAN_FILE = "lagrangian-deviations.json"
CLASS4_LAST_START_DATE_FILE = "class4-last-start-date.json"
SMOOTHING_STATISTICS_FILE = "smoothing-controlled-statistics.npz"
MATCHUPS_DIRECTORY = "class4-matchups"
MATCHUPS_INDEX_FILE = "index.json"
EDDY_CENSUS_FILENAME = "eddies.json"


def start_dates(dataset: xarray.Dataset) -> list[str]:
    return [pandas.Timestamp(value).date().isoformat() for value in dataset[Dimension.FIRST_DAY_DATETIME.key()].values]


def _write_json(document, path: Path) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _insights_directory(viewer_artifacts_directory: Path, challenger_name: str, region: RegionSpec) -> Path:
    return Path(viewer_artifacts_directory) / "insights" / challenger_name / region.id


# ---------------------------------------------------------------- step markers


class StepMarkers(logging.Handler):
    """
    Appends "epoch begin|end step tasks computes" lines to a file at each step of ``evaluate_metrics``, so memory
    samples can be matched to the metric running; tasks is the sum of the dask graph sizes computed in the step.
    """

    def __init__(self, markers_file: Path) -> None:
        from dask.callbacks import Callback

        super().__init__()
        self.markers_file = Path(markers_file)
        self.counts = {"tasks": 0, "computes": 0}
        self.callback = Callback(start=self._count_tasks)

    def _count_tasks(self, graph) -> None:
        self.counts["tasks"] += len(graph)
        self.counts["computes"] += 1

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "event", None)
        if event not in ("begin", "end"):
            return
        if event == "begin":
            self.counts.update(tasks=0, computes=0)
        line = f"{time.time():.1f} {event} {record.step} {self.counts['tasks']} {self.counts['computes']}"
        with self.markers_file.open("a") as file:
            file.write(line + "\n")
        print(f"[step marker] {line}", flush=True)

    def __enter__(self) -> "StepMarkers":
        self.callback.register()
        evaluate.STEP_LOGGER.addHandler(self)
        evaluate.STEP_LOGGER.setLevel(logging.INFO)
        return self

    def __exit__(self, *exception) -> None:
        # Never raise here: the markers are diagnostics, and a shard that finished must not fail on its way out.
        # Dask computes run from several threads at once (the eddy census) swap and restore ``Callback.active``
        # in ``local_callbacks``, so the callback may no longer be in the set: discard, not remove.
        try:
            from dask.callbacks import Callback

            evaluate.STEP_LOGGER.removeHandler(self)
            Callback.active.discard(self.callback._callback)
        except Exception as error:  # noqa: BLE001
            logging.getLogger(__name__).warning("Step markers not cleaned up: %s", error)


# ---------------------------------------------------------------- shard


def write_gridded_start_scores(scores: rmsd.GriddedStartScores, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for number, table in enumerate(scores.tables):
        table.reset_index().to_feather(directory / f"{number}.arrow")
    scores.missing_fraction_by_forecast.to_netcdf(directory / "missing-fraction-by-forecast.nc")
    _write_json(
        {
            "table_count": len(scores.tables),
            "index_names": list(scores.tables[0].index.names) if scores.tables else [],
            "index_columns": (
                list(scores.tables[0].reset_index().columns[: scores.tables[0].index.nlevels]) if scores.tables else []
            ),
            "missing_fraction_chunks": scores.missing_fraction_chunks,
            "start_date_chunks": scores.start_date_chunks,
            "missing_fraction_cells": scores.missing_fraction_cells,
        },
        directory / "layout.json",
    )


def read_gridded_start_scores(directory: Path) -> rmsd.GriddedStartScores:
    layout = _read_json(directory / "layout.json")
    return rmsd.GriddedStartScores(
        tables=tuple(
            pandas.read_feather(directory / f"{number}.arrow")
            .set_index(layout["index_columns"])
            .rename_axis(layout["index_names"])
            for number in range(layout["table_count"])
        ),
        missing_fraction_by_forecast=xarray.load_dataset(directory / "missing-fraction-by-forecast.nc"),
        missing_fraction_chunks={
            variable: {dimension: tuple(chunk) for dimension, chunk in chunks.items()}
            for variable, chunks in layout["missing_fraction_chunks"].items()
        },
        start_date_chunks={variable: tuple(chunks) for variable, chunks in layout["start_date_chunks"].items()},
        missing_fraction_cells=tuple(tuple(cell) for cell in layout["missing_fraction_cells"]),
    )


def _matchup_parts(matchups: Class4Matchups) -> list[tuple[str, pandas.Timestamp, int, pandas.DataFrame]]:
    return [
        (variable, first_day, int(lead_day), part)
        for variable in matchups.variables()
        for first_day in matchups.first_days()
        for lead_day in matchups.lead_days(variable)
        for part in [matchups.part(variable, lead_day, first_day)]
        if len(part)
    ]


def write_matchups(matchups: Class4Matchups | None, directory: Path) -> None:
    import pyarrow.feather

    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for variable, first_day, lead_day, part in _matchup_parts(matchups) if matchups is not None else []:
        file_name = f"{variable}.{first_day.date().isoformat()}.{lead_day}.arrow"
        pyarrow.feather.write_feather(part.reset_index(drop=True), directory / file_name, compression="zstd")
        parts.append({"variable": variable, "first_day": first_day.date().isoformat(), "lead_day": lead_day})
        parts[-1]["file"] = file_name
    _write_json({"has_matchups": matchups is not None, "parts": parts}, directory / MATCHUPS_INDEX_FILE)


def _particles_sha256(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> str:
    digest = hashlib.sha256(numpy.ascontiguousarray(latitudes).tobytes())
    digest.update(numpy.ascontiguousarray(longitudes).tobytes())
    return digest.hexdigest()


def _lagrangian_seeding_mask(challenger_python_code: str, seeding_start_date: date) -> xarray.DataArray:
    seeding_dataset = evaluate.open_challenger_dataset(
        challenger_python_code, StartDateSelection(dates=(seeding_start_date,))
    )
    return lagrangian_trajectory.seeding_surface_ocean_mask(seeding_dataset)


def _lagrangian_record(
    deviations: lagrangian_trajectory.LagrangianStartDeviations, seeding_start_date: date | None
) -> dict:
    return {
        "seeding_start_date": seeding_start_date.isoformat() if seeding_start_date else None,
        "particles_sha256": deviations.particles_sha256,
        "by_start": [numpy.asarray(values).tolist() for values in deviations.by_start],
        "dtypes": [str(numpy.asarray(values).dtype) for values in deviations.by_start],
    }


def write_merge_inputs(
    challenger_dataset: xarray.Dataset,
    results: evaluate.MetricResults,
    merge_inputs_directory: Path,
    seeding_start_date: date | None = None,
    last_start_date: date | None = None,
) -> None:
    merge_inputs_directory = Path(merge_inputs_directory)
    merge_inputs_directory.mkdir(parents=True, exist_ok=True)
    _write_json(start_dates(challenger_dataset), merge_inputs_directory / START_DATES_FILE)
    _write_json(
        (last_start_date or date.fromisoformat(start_dates(challenger_dataset)[-1])).isoformat(),
        merge_inputs_directory / CLASS4_LAST_START_DATE_FILE,
    )
    for name, scores in results.gridded_start_scores.items():
        write_gridded_start_scores(scores, merge_inputs_directory / GRIDDED_DIRECTORY / name)
    write_matchups(results.matchups, merge_inputs_directory / MATCHUPS_DIRECTORY)
    _write_json(
        {
            name: _lagrangian_record(deviations, seeding_start_date)
            for name, deviations in results.lagrangian_start_deviations.items()
        },
        merge_inputs_directory / LAGRANGIAN_FILE,
    )
    smoothing_table = results.tables.get(SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME)
    if smoothing_table is not None and SUFFICIENT_STATISTICS_ATTRIBUTE in smoothing_table.attrs:
        write_sufficient_statistics(
            smoothing_table.attrs[SUFFICIENT_STATISTICS_ATTRIBUTE], merge_inputs_directory / SMOOTHING_STATISTICS_FILE
        )


def write_eddy_census(
    challenger_dataset: xarray.Dataset, challenger_name: str, region: RegionSpec, viewer_artifacts_directory: Path
) -> Path | None:
    """The eddy census of the start dates of the challenger, in the insights directory of the viewer data."""
    from oceanbench.publish.viewer_artifacts import write_region_eddy_census

    insights_directory = _insights_directory(viewer_artifacts_directory, challenger_name, region)
    insights_directory.mkdir(parents=True, exist_ok=True)
    if write_region_eddy_census(insights_directory, challenger_name, challenger_dataset, region) is None:
        return None
    return insights_directory


def evaluate_shard(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    output_directory: Path,
    selection: StartDateSelection | None = None,
    eddy_census_viewer_directory: Path | None = None,
    seeding_start_date: date | None = None,
    last_start_date: date | None = None,
) -> Path:
    """
    Score the selected start dates (by default the ones of the environment) and write the scores file into
    ``output_directory`` with the merge inputs in its ``merge-inputs`` directory; with
    ``eddy_census_viewer_directory``, also the eddy census of these start dates. The Lagrangian particles are seeded on
    ``seeding_start_date``, the first start date of all the start dates to merge, by default the first selected one.
    The Class IV observations stop after the forecast of ``last_start_date``, the last start date of all the start
    dates to merge, by default the last selected one. Returns the scores file.
    """
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    challenger_dataset = evaluate._timed_step(
        timings,
        "open_challenger_dataset",
        lambda: evaluate.open_challenger_dataset(challenger_python_code, selection),
    )
    seeding_start_date = (
        seeding_start_date or pandas.Timestamp(challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values[0]).date()
    )
    seeding_mask = evaluate._timed_step(
        timings,
        "lagrangian_seeding_mask",
        lambda: _lagrangian_seeding_mask(challenger_python_code, seeding_start_date),
    )
    results = evaluate.evaluate_metrics(
        challenger_dataset,
        region,
        timings,
        keep_start_scores=True,
        keep_lagrangian_start_deviations=True,
        lagrangian_seeding_mask=seeding_mask,
        class4_last_start_date=last_start_date,
    )
    document = scores_document(
        challenger_name, challenger_python_code, challenger_dataset, region, results.tables, timings
    )
    scores_file = output_directory / scores_file_name(challenger_name, region)
    write_scores_file(document, str(scores_file))
    write_merge_inputs(
        challenger_dataset, results, output_directory / MERGE_INPUTS_DIRECTORY, seeding_start_date, last_start_date
    )
    if eddy_census_viewer_directory is not None:
        evaluate._timed_step(
            timings,
            "eddy_census",
            lambda: write_eddy_census(challenger_dataset, challenger_name, region, eddy_census_viewer_directory),
        )
    return scores_file


# ---------------------------------------------------------------- merge


@dataclass(frozen=True)
class _Shard:
    directory: Path
    start_dates: list[str]
    document: dict
    start_tables: dict[str, rmsd.GriddedStartScores]
    lagrangian: dict
    class4_last_start_date: str
    matchups_index: dict
    insights: Path
    smoothing_statistics: dict[str, pandas.DataFrame] | None

    @property
    def merge_inputs(self) -> Path:
        return self.directory / MERGE_INPUTS_DIRECTORY


def _read_shard(directory: Path, challenger_name: str, region: RegionSpec) -> _Shard:
    merge_inputs = directory / MERGE_INPUTS_DIRECTORY
    gridded = merge_inputs / GRIDDED_DIRECTORY
    return _Shard(
        directory=directory,
        start_dates=_read_json(merge_inputs / START_DATES_FILE),
        document=_read_json(directory / scores_file_name(challenger_name, region)),
        start_tables=(
            {path.name: read_gridded_start_scores(path) for path in sorted(gridded.iterdir())}
            if gridded.exists()
            else {}
        ),
        lagrangian=_read_json(merge_inputs / LAGRANGIAN_FILE),
        class4_last_start_date=_read_json(merge_inputs / CLASS4_LAST_START_DATE_FILE),
        matchups_index=_read_json(merge_inputs / MATCHUPS_DIRECTORY / MATCHUPS_INDEX_FILE),
        insights=_insights_directory(directory / "viewer", challenger_name, region),
        smoothing_statistics=(
            read_sufficient_statistics(merge_inputs / SMOOTHING_STATISTICS_FILE)
            if (merge_inputs / SMOOTHING_STATISTICS_FILE).exists()
            else None
        ),
    )


def check_start_dates(shard_start_dates: list[list[str]], all_start_dates: list[str]) -> None:
    flattened = [start_date for dates in shard_start_dates for start_date in dates]
    if flattened != all_start_dates:
        raise ValueError(
            f"The shards hold the start dates {flattened}, in this order, "
            f"but the challenger has {all_start_dates}: give the shards in start date order, without gap or overlap"
        )


def check_shard_sizes(shard_start_dates: list[list[str]]) -> None:
    sizes = [len(dates) for dates in shard_start_dates]
    if any(size % START_DATES_PER_CHUNK for size in sizes[:-1]):
        raise ValueError(
            f"The shards hold {sizes} start dates: every shard but the last must hold a multiple of "
            f"{START_DATES_PER_CHUNK} start dates, the start dates computed together, for the merged scores to be "
            "the ones of one evaluation"
        )


def _merged_start_tables(shards: list[_Shard]) -> dict[str, list[rmsd.GriddedStartScores]]:
    names = [name for name in GRIDDED_METRIC_FUNCTION_NAMES if any(name in shard.start_tables for shard in shards)]
    for name in names:
        if not all(name in shard.start_tables for shard in shards):
            raise ValueError(f"{name} has start tables in some shards only")
    return {name: [shard.start_tables[name] for shard in shards] for name in names}


def _start_date_chunks(metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]) -> tuple:
    chunks: list = []
    for scores in shard_start_scores:
        shard_chunks = set(scores.start_date_chunks.values())
        if len(shard_chunks) != 1:
            raise ValueError(f"{metric_function_name}: the variables of a shard have different start date chunks")
        chunks += shard_chunks.pop()
    return tuple(chunks)


def _mean_over_start_dates(values: numpy.ndarray, start_date_chunks: tuple) -> numpy.ndarray:
    """``rmsd._mean_over_starts`` on these values of each start date (one row per start date), in their dtype."""
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    lazy_values = dask.array.from_array(values, chunks=(start_date_chunks, -1))
    return xarray.DataArray(lazy_values, dims=[start_date_dimension, "row"]).mean(dim=start_date_dimension).values


def _without_start_dates(chunks: dict) -> dict:
    return {dimension: chunk for dimension, chunk in chunks.items() if dimension != Dimension.FIRST_DAY_DATETIME.key()}


def _missing_fraction_column(metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]) -> list:
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    by_forecast = xarray.concat(
        [scores.missing_fraction_by_forecast for scores in shard_start_scores], dim=start_date_dimension
    )
    first = shard_start_scores[0]
    for variable_name, chunks in first.missing_fraction_chunks.items():
        if any(
            _without_start_dates(scores.missing_fraction_chunks[variable_name]) != _without_start_dates(chunks)
            for scores in shard_start_scores[1:]
        ):
            raise ValueError(f"{metric_function_name}: the shards chunk the missing fraction differently")
    chunked = {
        variable_name: by_forecast[variable_name].chunk(
            {
                **chunks,
                start_date_dimension: tuple(
                    chunk
                    for scores in shard_start_scores
                    for chunk in scores.missing_fraction_chunks[variable_name][start_date_dimension]
                ),
            }
        )
        for variable_name, chunks in first.missing_fraction_chunks.items()
    }
    missing_fractions = rmsd.missing_fractions_over_forecasts(xarray.Dataset(chunked)).compute()
    return [
        rmsd._missing_fraction_at_depth(missing_fractions, variable_name, depth_level)
        for variable_name, depth_level in first.missing_fraction_cells
    ]


def _gridded_rows(metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]) -> list[dict]:
    """The rows of the scores of all the start dates, from the start tables of each shard, in start date order. The
    Missing fraction column of the start tables becomes the one of all the start dates, as in one evaluation."""
    start_tables = [table for scores in shard_start_scores for table in scores.tables]
    first = start_tables[0]
    if any(not table.index.equals(first.index) or not table.columns.equals(first.columns) for table in start_tables):
        raise ValueError(f"{metric_function_name}: the start tables do not have the same rows")
    if MESSAGE_COLUMN in first.columns:
        return []
    start_date_chunks = _start_date_chunks(metric_function_name, shard_start_scores)
    mean_table = first.copy()
    for column in first.columns:
        if column != MISSING_FRACTION_COLUMN:
            values = numpy.stack([table[column].to_numpy() for table in start_tables])
            mean_table[column] = _mean_over_start_dates(values, start_date_chunks)
    if MISSING_FRACTION_COLUMN in first.columns:
        column = _missing_fraction_column(metric_function_name, shard_start_scores)
        mean_table[MISSING_FRACTION_COLUMN] = column
        for table in start_tables:
            table[MISSING_FRACTION_COLUMN] = column
    return score_rows(metric_function_name, mean_table)


def _lagrangian_rows(metric_function_name: str, shards: list[_Shard], lead_days_count: int) -> list[dict]:
    records = [shard.lagrangian.get(metric_function_name) for shard in shards]
    if all(record is None for record in records):
        return []
    if any(record is None for record in records):
        raise ValueError(f"{metric_function_name} was computed in some shards only")
    first_start_date = shards[0].start_dates[0]
    seeding_start_dates = {record.get("seeding_start_date") for record in records}
    if seeding_start_dates != {first_start_date}:
        raise ValueError(
            f"{metric_function_name}: the shards seeded the particles on {sorted(map(str, seeding_start_dates))}, "
            f"not on the first start date {first_start_date}"
        )
    if len({record["particles_sha256"] for record in records}) > 1:
        raise ValueError(f"{metric_function_name}: the shards seeded different particles")
    by_start = [
        numpy.array(deviations, dtype=dtype)
        for record in records
        for deviations, dtype in zip(record["by_start"], record["dtypes"])
    ]
    deviations = mean_weekly_lagrangian_deviations(by_start)
    start = lagrangian_trajectory.LEAD_DAY_START
    table = pandas.DataFrame({LAGRANGIAN_ROW_LABEL: deviations[start - 1 : lead_days_count]})
    table.index = lead_day_labels(start, lead_days_count)
    return score_rows(metric_function_name, table.T)


def merged_matchups(shards: list[_Shard]) -> Class4Matchups | None:
    """The match-ups of all the shards, read from their files."""
    if not any(shard.matchups_index["has_matchups"] for shard in shards):
        return None
    last_start_date = shards[-1].start_dates[-1]
    observation_last_start_dates = {shard.class4_last_start_date for shard in shards}
    if observation_last_start_dates != {last_start_date}:
        raise ValueError(
            f"The shards read the Class IV observations up to the start dates {sorted(observation_last_start_dates)}, "
            f"not up to the last start date {last_start_date}"
        )
    files: dict[tuple[str, int, pandas.Timestamp], Path] = {}
    for shard in shards:
        for part in shard.matchups_index["parts"]:
            key = (part["variable"], int(part["lead_day"]), pandas.Timestamp(part["first_day"]))
            if key in files:
                raise ValueError(f"Two shards hold the match-ups of {key}")
            files[key] = shard.merge_inputs / MATCHUPS_DIRECTORY / part["file"]
    return Class4Matchups.from_files(files, [variable.key() for variable in CLASS4_VARIABLES])


def _class4_rows(matchups: Class4Matchups | None, shards: list[_Shard], lead_days_count: int) -> list[dict]:
    if matchups is None or not len(matchups):
        return [row for row in shards[0].document["rows"] if row["reference"] == "observations"]
    tables = [_rmsd_table_from_parts(matchups, variable) for variable in matchups.variables()]
    tables = [table for table in tables if not table.empty]
    if not tables:
        return []
    return score_rows(
        CLASS4_METRIC_FUNCTION_NAME, format_class4_results(pandas.concat(tables, ignore_index=True), lead_days_count)
    )


def _smoothing_controlled_rows(shards: list[_Shard], lead_days_count: int) -> list[dict]:
    if any(shard.smoothing_statistics is None for shard in shards):
        raise ValueError(
            f"{SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME}: a shard has no {SMOOTHING_STATISTICS_FILE} to merge"
        )
    table = class4_validation_table_from_statistics(
        merged_sufficient_statistics(
            [shard.smoothing_statistics for shard in shards],
            [variable.key() for variable in CLASS4_VARIABLES],
        ),
        lead_days_count,
    )
    return [] if table.empty else score_rows(SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME, table)


def _merged_timings(shards: list[_Shard]) -> dict[str, float]:
    timings: dict[str, float] = {}
    for shard in shards:
        for step, duration in shard.document.get("timings", {}).items():
            timings[step] = timings.get(step, 0.0) + duration
    return timings


def _merged_rows(shards: list[_Shard], start_tables: dict, matchups, lead_days_count: int) -> list[dict]:
    rows: list[dict] = []
    for name in METRIC_FUNCTION_NAMES:
        if name in start_tables:
            rows += _gridded_rows(name, start_tables[name])
        elif name == CLASS4_METRIC_FUNCTION_NAME:
            rows += _class4_rows(matchups, shards, lead_days_count)
        elif name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
            rows += _lagrangian_rows(name, shards, lead_days_count)
        elif name == SMOOTHING_CONTROLLED_RMSD_METRIC_FUNCTION_NAME and any(
            f"{row['metric']}_compared_to_{row['reference']}" == name for row in shards[0].document["rows"]
        ):
            rows += _smoothing_controlled_rows(shards, lead_days_count)
        elif any(f"{row['metric']}_compared_to_{row['reference']}" == name for row in shards[0].document["rows"]):
            raise ValueError(f"{name}: the shards hold scores of this metric, but the merge does not know it")
    return rows


def eddy_census_copier(shard_insights: list[Path], all_start_dates: list[str]):
    """
    A ``write_region_eddy_census`` that copies the eddy census files of the shards with the start index of each
    start date among ``all_start_dates``.
    """

    def copy_eddy_census(insights_directory, dataset_slug, challenger_dataset, region):
        indexes = [insights / EDDY_CENSUS_FILENAME for insights in shard_insights]
        present = [index.exists() for index in indexes]
        if not any(present):
            return None
        if not all(present):
            raise ValueError("The eddy census is in some shards only")
        positions = {start_date: position for position, start_date in enumerate(all_start_dates)}
        metadata = None
        start_entries = []
        for insights, index_path in zip(shard_insights, indexes):
            index = _read_json(index_path)
            shard_metadata = {key: value for key, value in index.items() if key not in ("starts", "leads")}
            if metadata is None:
                metadata = shard_metadata
            elif shard_metadata != metadata:
                raise ValueError(f"The eddy census of {insights} has other parameters")
            for entry in index["starts"]:
                start_index = positions[entry["start_date"]]
                for lead in entry["leads"]:
                    payload = {**_read_json(insights / lead["file"]), "start_index": start_index}
                    (Path(insights_directory) / lead["file"]).write_text(
                        json.dumps(payload, sort_keys=True, separators=(",", ":")), encoding="utf-8"
                    )
                start_entries.append({**entry, "start_index": start_index})
        index = {**metadata, "starts": start_entries, "leads": start_entries[0]["leads"] if start_entries else []}
        (Path(insights_directory) / EDDY_CENSUS_FILENAME).write_text(
            json.dumps(index, sort_keys=True, indent=2), encoding="utf-8"
        )
        return EDDY_CENSUS_FILENAME

    return copy_eddy_census


def merge(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    shard_directories: list[Path],
    output_directory: Path,
    viewer_artifacts_directory: Path | None = None,
    selection: StartDateSelection | None = None,
) -> Path:
    """
    Merge the shards, given in start date order, into the scores file of all their start dates in
    ``output_directory``, and the viewer data when ``viewer_artifacts_directory`` is given. The challenger is opened
    on the selected start dates (by default the ones of the environment), which must be the ones of the shards.
    Returns the scores file.
    """
    challenger_dataset = evaluate.open_challenger_dataset(challenger_python_code, selection)
    all_start_dates = start_dates(challenger_dataset)
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    shards = [_read_shard(Path(directory), challenger_name, region) for directory in shard_directories]
    check_start_dates([shard.start_dates for shard in shards], all_start_dates)
    check_shard_sizes([shard.start_dates for shard in shards])

    start_tables = _merged_start_tables(shards)
    matchups = merged_matchups(shards)
    document = {
        **shards[0].document,
        "challenger_code": challenger_python_code,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings": _merged_timings(shards),
        "rows": _merged_rows(shards, start_tables, matchups, lead_days_count),
    }
    validate_against_schema(document, f"scores-v{SCORES_SCHEMA_VERSION}")
    Path(output_directory).mkdir(parents=True, exist_ok=True)
    output_file = Path(output_directory) / scores_file_name(challenger_name, region)
    write_scores_file(document, str(output_file))

    if viewer_artifacts_directory is not None:
        from oceanbench.core.challenger_datasets import field_chunked_challenger_open
        from oceanbench.publish.viewer_data import build_viewer_data

        def open_map_dataset() -> xarray.Dataset:
            with field_chunked_challenger_open():
                return evaluate.open_challenger_dataset(challenger_python_code, selection)

        build_viewer_data(
            str(viewer_artifacts_directory),
            challenger_name,
            challenger_dataset,
            region,
            matchups,
            document["rows"],
            {
                name: [table for scores in shard_scores for table in scores.tables]
                for name, shard_scores in start_tables.items()
            }
            or None,
            open_map_dataset=open_map_dataset,
            eddy_census_writer=eddy_census_copier([shard.insights for shard in shards], all_start_dates),
        )
    return output_file


def eddy_merge(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    shard_directories: list[Path],
    viewer_artifacts_directory: Path,
    selection: StartDateSelection | None = None,
) -> Path:
    """Copy the eddy census of the shards into the viewer data, with the start index of each start date."""
    challenger_dataset = evaluate.open_challenger_dataset(challenger_python_code, selection)
    all_start_dates = start_dates(challenger_dataset)
    shard_insights = [
        _insights_directory(Path(directory) / "viewer", challenger_name, region) for directory in shard_directories
    ]
    check_start_dates(
        [
            [entry["start_date"] for entry in _read_json(insights / EDDY_CENSUS_FILENAME)["starts"]]
            for insights in shard_insights
        ],
        all_start_dates,
    )
    insights_directory = _insights_directory(viewer_artifacts_directory, challenger_name, region)
    insights_directory.mkdir(parents=True, exist_ok=True)
    eddy_census_copier(shard_insights, all_start_dates)(insights_directory, challenger_name, challenger_dataset, region)
    return insights_directory
