# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Evaluate a challenger as several evaluations, each on some of its start dates (a shard), then merge them into the
scores of one evaluation of all the start dates.

``evaluate_shard`` scores the start dates of one shard and writes, next to its scores file, what the merge needs:
the gridded score tables of each start date, the Lagrangian deviations of each start date and the Class IV
sums of each start date.

``merge`` writes the scores file of all the start dates, as one evaluation would:

- gridded RMSD: the mean over the start dates of the RMSD of each start date, and the missing fraction over all the
  start dates and lead days, computed from the values of each start date as one evaluation computes them (same
  dtype, same dask chunks, so the same sums in the same order). The geostrophic currents are computed by pairs of
  start dates, so every shard but the last must hold an even number of start dates;
- Lagrangian deviation: the mean over the start dates of the deviation of each start date. One evaluation seeds the
  particles on the first start date of all the start dates, so every shard is given that start date
  (``seeding_start_date``) and seeds the same particles; the merge checks the seeding start date and the particles;
- Class IV: the root of the mean of the sums of squared differences of all the start dates, read from the shards. One
  evaluation reads the observations up to the forecast of its last start date, so every shard is given that start
  date (``last_start_date``) and its start dates get the observations they get in one evaluation; the merge checks
  it.
"""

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
from oceanbench.core.classIV import CLASS4_SUM_COLUMNS, class4_table_from_sums
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.geostrophic_currents import START_DATES_PER_CHUNK
from oceanbench.core.lagrangian_support import (
    LAGRANGIAN_ROW_LABEL,
    mean_weekly_lagrangian_deviations,
)
from oceanbench.core.lead_day_utils import lead_day_labels
from oceanbench.core.metrics import MESSAGE_COLUMN, _swot_score_label
from oceanbench.core.regions import RegionSpec
from oceanbench.core.rmsd import MISSING_FRACTION_COLUMN
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    GRIDDED_METRIC_FUNCTION_NAMES,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
    SCORES_SCHEMA_VERSION,
    score_rows,
    scores_document,
    scores_file_name,
    write_scores_file,
)
from oceanbench.core.start_date_selection import StartDateSelection

MERGE_INPUTS_DIRECTORY = "merge-inputs"
START_DATES_FILE = "start-dates.json"
GRIDDED_DIRECTORY = "gridded-start-scores"
LAGRANGIAN_FILE = "lagrangian-deviations.json"
CLASS4_LAST_START_DATE_FILE = "class4-last-start-date.json"
CLASS4_SUMS_FILE = "class4-sums.json"
CLASS4_SWOT_SUMS_FILE = "class4-swot-sums.json"


def start_dates(dataset: xarray.Dataset) -> list[str]:
    return [
        pandas.Timestamp(value).date().isoformat()
        for value in dataset[Dimension.FIRST_DAY_DATETIME.key()].values
    ]


def _write_json(document, path: Path) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- step markers


class StepMarkers(logging.Handler):
    """
    Appends "epoch begin|end step tasks computes" lines (and "epoch sub step seconds" for timed sub-steps)
    to a file at each step of ``evaluate_metrics``, so memory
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
        if event == "sub":
            # A timed part of the running step (the Lagrangian sub-steps): its duration, the step counts unchanged.
            line = f"{time.time():.1f} sub {record.step} {record.seconds:.2f}s"
            with self.markers_file.open("a") as file:
                file.write(line + "\n")
            print(f"[step marker] {line}", flush=True)
            return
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
        # Dask computes run from several threads at once swap and restore ``Callback.active``
        # in ``local_callbacks``, so the callback may no longer be in the set: discard, not remove.
        try:
            from dask.callbacks import Callback

            evaluate.STEP_LOGGER.removeHandler(self)
            Callback.active.discard(self.callback._callback)
        except Exception as error:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "Step markers not cleaned up: %s", error
            )


# ---------------------------------------------------------------- shard


def _table_document(table: pandas.DataFrame) -> dict:
    """A score table as JSON, its values exact: a float is written with the digits that read it back unchanged."""
    flat = table.reset_index()
    return {
        "columns": [str(column) for column in flat.columns],
        "dtypes": [str(dtype) for dtype in flat.dtypes],
        "values": [flat[column].tolist() for column in flat.columns],
    }


def _table_from_document(document: dict, index_names: list) -> pandas.DataFrame:
    table = pandas.DataFrame(
        {
            column: pandas.Series(values, dtype=dtype)
            for column, dtype, values in zip(
                document["columns"], document["dtypes"], document["values"]
            )
        }
    )
    return table.set_index(list(table.columns[: len(index_names)])).rename_axis(
        index_names
    )


def write_gridded_start_scores(
    scores: rmsd.GriddedStartScores, directory: Path
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for number, table in enumerate(scores.tables):
        _write_json(_table_document(table), directory / f"{number}.json")
    scores.missing_fraction_by_forecast.to_netcdf(
        directory / "missing-fraction-by-forecast.nc"
    )
    _write_json(
        {
            "table_count": len(scores.tables),
            "index_names": list(scores.tables[0].index.names) if scores.tables else [],
            "index_columns": (
                list(
                    scores.tables[0]
                    .reset_index()
                    .columns[: scores.tables[0].index.nlevels]
                )
                if scores.tables
                else []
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
            _table_from_document(
                _read_json(directory / f"{number}.json"), layout["index_names"]
            )
            for number in range(layout["table_count"])
        ),
        missing_fraction_by_forecast=xarray.load_dataset(
            directory / "missing-fraction-by-forecast.nc"
        ),
        missing_fraction_chunks={
            variable: {dimension: tuple(chunk) for dimension, chunk in chunks.items()}
            for variable, chunks in layout["missing_fraction_chunks"].items()
        },
        start_date_chunks={
            variable: tuple(chunks)
            for variable, chunks in layout["start_date_chunks"].items()
        },
        missing_fraction_cells=tuple(
            tuple(cell) for cell in layout["missing_fraction_cells"]
        ),
    )


def write_class4_sums(sums: pandas.DataFrame | None, path: Path) -> None:
    _write_json(
        (
            None
            if sums is None
            else {
                "columns": CLASS4_SUM_COLUMNS,
                "rows": [
                    [*row[:1], pandas.Timestamp(row[1]).date().isoformat(), *row[2:]]
                    for row in sums[CLASS4_SUM_COLUMNS].itertuples(
                        index=False, name=None
                    )
                ],
            }
        ),
        path,
    )


def read_class4_sums(path: Path) -> pandas.DataFrame | None:
    document = _read_json(path)
    if document is None:
        return None
    sums = pandas.DataFrame(document["rows"], columns=document["columns"])
    sums["first_day"] = pandas.to_datetime(sums["first_day"])
    return sums.astype(
        {"sum_of_squares": float, "scored": int, "count": int, "missing": int}
    )


def _lagrangian_seeding_mask(
    challenger_python_code: str, seeding_start_date: date
) -> xarray.DataArray:
    seeding_dataset = evaluate.open_challenger_dataset(
        challenger_python_code, StartDateSelection(dates=(seeding_start_date,))
    )
    return lagrangian_trajectory.seeding_surface_ocean_mask(seeding_dataset)


def _lagrangian_record(
    deviations: lagrangian_trajectory.LagrangianStartDeviations,
    seeding_start_date: date | None,
) -> dict:
    return {
        "seeding_start_date": (
            seeding_start_date.isoformat() if seeding_start_date else None
        ),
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
    _write_json(
        start_dates(challenger_dataset), merge_inputs_directory / START_DATES_FILE
    )
    _write_json(
        (
            last_start_date or date.fromisoformat(start_dates(challenger_dataset)[-1])
        ).isoformat(),
        merge_inputs_directory / CLASS4_LAST_START_DATE_FILE,
    )
    for name, scores in results.gridded_start_scores.items():
        write_gridded_start_scores(
            scores, merge_inputs_directory / GRIDDED_DIRECTORY / name
        )
    write_class4_sums(results.class4_sums, merge_inputs_directory / CLASS4_SUMS_FILE)
    write_class4_sums(
        results.class4_swot_sums, merge_inputs_directory / CLASS4_SWOT_SUMS_FILE
    )
    _write_json(
        {
            name: _lagrangian_record(deviations, seeding_start_date)
            for name, deviations in results.lagrangian_start_deviations.items()
        },
        merge_inputs_directory / LAGRANGIAN_FILE,
    )


def evaluate_shard(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    output_directory: Path,
    selection: StartDateSelection | None = None,
    seeding_start_date: date | None = None,
    last_start_date: date | None = None,
) -> Path:
    """
    Score the selected start dates (by default the ones of the environment) and write the scores file into
    ``output_directory`` with the merge inputs in its ``merge-inputs`` directory. The Lagrangian particles are seeded on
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
        seeding_start_date
        or pandas.Timestamp(
            challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values[0]
        ).date()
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
        challenger_name,
        challenger_python_code,
        challenger_dataset,
        region,
        results.tables,
        timings,
    )
    scores_file = output_directory / scores_file_name(challenger_name, region)
    write_scores_file(document, str(scores_file))
    write_merge_inputs(
        challenger_dataset,
        results,
        output_directory / MERGE_INPUTS_DIRECTORY,
        seeding_start_date,
        last_start_date,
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
    class4_sums: pandas.DataFrame | None
    class4_swot_sums: pandas.DataFrame | None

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
            {
                path.name: read_gridded_start_scores(path)
                for path in sorted(gridded.iterdir())
            }
            if gridded.exists()
            else {}
        ),
        lagrangian=_read_json(merge_inputs / LAGRANGIAN_FILE),
        class4_last_start_date=_read_json(merge_inputs / CLASS4_LAST_START_DATE_FILE),
        class4_sums=read_class4_sums(merge_inputs / CLASS4_SUMS_FILE),
        class4_swot_sums=(
            read_class4_sums(merge_inputs / CLASS4_SWOT_SUMS_FILE)
            if (merge_inputs / CLASS4_SWOT_SUMS_FILE).exists()
            else None
        ),
    )


def check_start_dates(
    shard_start_dates: list[list[str]], all_start_dates: list[str]
) -> None:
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


def _merged_start_tables(
    shards: list[_Shard],
) -> dict[str, list[rmsd.GriddedStartScores]]:
    names = [
        name
        for name in GRIDDED_METRIC_FUNCTION_NAMES
        if any(name in shard.start_tables for shard in shards)
    ]
    for name in names:
        if not all(name in shard.start_tables for shard in shards):
            raise ValueError(f"{name} has start tables in some shards only")
    return {name: [shard.start_tables[name] for shard in shards] for name in names}


def _start_date_chunks(
    metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]
) -> tuple:
    chunks: list = []
    for scores in shard_start_scores:
        shard_chunks = set(scores.start_date_chunks.values())
        if len(shard_chunks) != 1:
            raise ValueError(
                f"{metric_function_name}: the variables of a shard have different start date chunks"
            )
        chunks += shard_chunks.pop()
    return tuple(chunks)


def _mean_over_start_dates(
    values: numpy.ndarray, start_date_chunks: tuple
) -> numpy.ndarray:
    """``rmsd._mean_over_starts`` on these values of each start date (one row per start date), in their dtype."""
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    lazy_values = dask.array.from_array(values, chunks=(start_date_chunks, -1))
    return (
        xarray.DataArray(lazy_values, dims=[start_date_dimension, "row"])
        .mean(dim=start_date_dimension)
        .values
    )


def _without_start_dates(chunks: dict) -> dict:
    return {
        dimension: chunk
        for dimension, chunk in chunks.items()
        if dimension != Dimension.FIRST_DAY_DATETIME.key()
    }


def _missing_fraction_column(
    metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]
) -> list:
    start_date_dimension = Dimension.FIRST_DAY_DATETIME.key()
    by_forecast = xarray.concat(
        [scores.missing_fraction_by_forecast for scores in shard_start_scores],
        dim=start_date_dimension,
    )
    first = shard_start_scores[0]
    for variable_name, chunks in first.missing_fraction_chunks.items():
        if any(
            _without_start_dates(scores.missing_fraction_chunks[variable_name])
            != _without_start_dates(chunks)
            for scores in shard_start_scores[1:]
        ):
            raise ValueError(
                f"{metric_function_name}: the shards chunk the missing fraction differently"
            )
    chunked = {
        variable_name: by_forecast[variable_name].chunk(
            {
                **chunks,
                start_date_dimension: tuple(
                    chunk
                    for scores in shard_start_scores
                    for chunk in scores.missing_fraction_chunks[variable_name][
                        start_date_dimension
                    ]
                ),
            }
        )
        for variable_name, chunks in first.missing_fraction_chunks.items()
    }
    missing_fractions = rmsd.missing_fractions_over_forecasts(
        xarray.Dataset(chunked)
    ).compute()
    return [
        rmsd._missing_fraction_at_depth(missing_fractions, variable_name, depth_level)
        for variable_name, depth_level in first.missing_fraction_cells
    ]


def _gridded_rows(
    metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]
) -> list[dict]:
    """The rows of the scores of all the start dates, from the start tables of each shard, in start date order. The
    Missing fraction column of the start tables becomes the one of all the start dates, as in one evaluation.
    """
    start_tables = [table for scores in shard_start_scores for table in scores.tables]
    first = start_tables[0]
    if any(
        not table.index.equals(first.index) or not table.columns.equals(first.columns)
        for table in start_tables
    ):
        raise ValueError(
            f"{metric_function_name}: the start tables do not have the same rows"
        )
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
    return score_rows(metric_function_name, mean_table)


def _lagrangian_rows(
    metric_function_name: str, shards: list[_Shard], lead_days_count: int
) -> list[dict]:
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
        raise ValueError(
            f"{metric_function_name}: the shards seeded different particles"
        )
    by_start = [
        numpy.array(deviations, dtype=dtype)
        for record in records
        for deviations, dtype in zip(record["by_start"], record["dtypes"])
    ]
    deviations = mean_weekly_lagrangian_deviations(by_start)
    start = lagrangian_trajectory.LEAD_DAY_START
    table = pandas.DataFrame(
        {LAGRANGIAN_ROW_LABEL: deviations[start - 1 : lead_days_count]}
    )
    table.index = lead_day_labels(start, lead_days_count)
    return score_rows(metric_function_name, table.T)


def merged_class4_sums(shards: list[_Shard]) -> pandas.DataFrame | None:
    """The Class IV sums by start date of all the shards, in start date order."""
    if all(shard.class4_sums is None for shard in shards):
        return None
    last_start_date = shards[-1].start_dates[-1]
    observation_last_start_dates = {shard.class4_last_start_date for shard in shards}
    if observation_last_start_dates != {last_start_date}:
        raise ValueError(
            f"The shards read the Class IV observations up to the start dates {sorted(observation_last_start_dates)}, "
            f"not up to the last start date {last_start_date}"
        )
    if any(shard.class4_sums is None for shard in shards):
        raise ValueError("Some shards hold no Class IV sums")
    sums = pandas.concat([shard.class4_sums for shard in shards], ignore_index=True)
    if sums.duplicated(["variable", "first_day", "depth_bin", "lead_day"]).any():
        raise ValueError("Two shards hold the Class IV sums of the same start date")
    return sums


def merged_class4_swot_sums(shards: list[_Shard]) -> pandas.DataFrame | None:
    """The SWOT Class IV sums by start date of all the shards, in start date order; None when no shard computed any."""
    if all(shard.class4_swot_sums is None for shard in shards):
        return None
    if any(shard.class4_swot_sums is None for shard in shards):
        raise ValueError(
            "Some shards hold no SWOT Class IV sums while others do: they cannot be merged"
        )
    sums = pandas.concat(
        [shard.class4_swot_sums for shard in shards], ignore_index=True
    )
    if sums.duplicated(["variable", "first_day", "depth_bin", "lead_day"]).any():
        raise ValueError(
            "Two shards hold the SWOT Class IV sums of the same start date"
        )
    return sums


def _class4_rows(
    sums: pandas.DataFrame | None,
    swot_sums: pandas.DataFrame | None,
    shards: list[_Shard],
    lead_days_count: int,
) -> list[dict]:
    if sums is None or sums.empty:
        rows = [
            row
            for row in shards[0].document["rows"]
            if row["reference"] == "observations"
        ]
        if any(isinstance(row.get("value"), (int, float)) for row in rows):
            raise ValueError(
                "The shards hold Class IV scores but no Class IV sums: they cannot be merged"
            )
        return rows
    table = class4_table_from_sums(sums, lead_days_count)
    rows = [] if table.empty else score_rows(CLASS4_METRIC_FUNCTION_NAME, table)
    if swot_sums is not None and not swot_sums.empty:
        swot_table = class4_table_from_sums(swot_sums, lead_days_count).rename(
            index=_swot_score_label
        )
        rows += (
            []
            if swot_table.empty
            else score_rows(CLASS4_METRIC_FUNCTION_NAME, swot_table)
        )
    return rows


def _merged_timings(shards: list[_Shard]) -> dict[str, float]:
    timings: dict[str, float] = {}
    for shard in shards:
        for step, duration in shard.document.get("timings", {}).items():
            timings[step] = timings.get(step, 0.0) + duration
    return timings


def _merged_rows(
    shards: list[_Shard],
    start_tables: dict,
    class4_sums,
    class4_swot_sums,
    lead_days_count: int,
) -> list[dict]:
    rows: list[dict] = []
    for name in METRIC_FUNCTION_NAMES:
        if name in start_tables:
            rows += _gridded_rows(name, start_tables[name])
        elif name == CLASS4_METRIC_FUNCTION_NAME:
            rows += _class4_rows(class4_sums, class4_swot_sums, shards, lead_days_count)
        elif name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
            rows += _lagrangian_rows(name, shards, lead_days_count)
        elif any(
            f"{row['metric']}_compared_to_{row['reference']}" == name
            for row in shards[0].document["rows"]
        ):
            raise ValueError(
                f"{name}: the shards hold scores of this metric, but the merge does not know it"
            )
    return rows


def merge(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    shard_directories: list[Path],
    output_directory: Path,
    selection: StartDateSelection | None = None,
) -> Path:
    """
    Merge the shards, given in start date order, into the scores file of all their start dates in
    ``output_directory``. The challenger is opened
    on the selected start dates (by default the ones of the environment), which must be the ones of the shards.
    Returns the scores file.
    """
    challenger_dataset = evaluate.open_challenger_dataset(
        challenger_python_code, selection
    )
    all_start_dates = start_dates(challenger_dataset)
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    shards = [
        _read_shard(Path(directory), challenger_name, region)
        for directory in shard_directories
    ]
    check_start_dates([shard.start_dates for shard in shards], all_start_dates)
    check_shard_sizes([shard.start_dates for shard in shards])

    start_tables = _merged_start_tables(shards)
    class4_sums = merged_class4_sums(shards)
    class4_swot_sums = merged_class4_swot_sums(shards)
    document = {
        **shards[0].document,
        "challenger_code": challenger_python_code,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings": _merged_timings(shards),
        "rows": _merged_rows(
            shards, start_tables, class4_sums, class4_swot_sums, lead_days_count
        ),
    }
    validate_against_schema(document, f"scores-v{SCORES_SCHEMA_VERSION}")
    Path(output_directory).mkdir(parents=True, exist_ok=True)
    output_file = Path(output_directory) / scores_file_name(challenger_name, region)
    write_scores_file(document, str(output_file))

    return output_file
