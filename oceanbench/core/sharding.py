# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Evaluate a challenger as several evaluations, each on some of its start dates (a shard), then merge them into the
scores of one evaluation of all the start dates.

``evaluate_shard`` scores the start dates of one shard and writes, next to its scores file, what the merge needs:
the gridded score tables of each start date, the Lagrangian deviations of each start date and the Class IV
sums of each start date. The merge inputs directory holds a ``format.json`` file with the version of its layout,
``_MERGE_INPUTS_FORMAT_VERSION``. The merge reads only the merge inputs of that version and stops with an error on
any other version, so shards written by an OceanBench version with another layout must be evaluated again.
Change the version whenever the layout of the merge inputs changes.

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

With ``viewer_parts``, a shard also writes the viewer data of its start dates to its ``viewer`` directory, one
directory per kind of file, and ``merge`` joins them into ``viewer_directory``.

With ``class4_only``, a shard computes only the Class IV scores, to update them after a change of observations.
``merge`` then takes the other scores from ``earlier_scores_file`` and updates the viewer data already in
``viewer_directory``.
"""

import json
from collections.abc import Sequence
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
from oceanbench.core.lagrangian_support import mean_weekly_lagrangian_deviations
from oceanbench.core.metrics import MESSAGE_COLUMN, Class4StartSums
from oceanbench.core.regions import RegionDoesNotOverlapError, RegionSpec, region_to_dict
from oceanbench.core.rmsd import MISSING_FRACTION_COLUMN
from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.core.scores import (
    CLASS4_METRIC_FUNCTION_NAME,
    GRIDDED_METRIC_FUNCTION_NAMES,
    LAGRANGIAN_METRIC_FUNCTION_NAMES,
    METRIC_FUNCTION_NAMES,
    SCORES_SCHEMA_VERSION,
    SELECTED_START_DATES_FIELD,
    metric_and_reference,
    score_rows,
    scores_document,
    scores_file_name,
    selected_start_dates_field,
    write_scores_file,
)
from oceanbench.core.start_date_selection import StartDateSelection
from oceanbench.core.version import __version__
from oceanbench.core.viewer_parts import CLASS4_VIEWER_PARTS

MERGE_INPUTS_DIRECTORY = "merge-inputs"
VIEWER_DIRECTORY = "viewer"
_VIEWER_PARTS_FILE = "parts.json"
_MERGE_INPUTS_FORMAT_VERSION = 1
_MERGE_INPUTS_FORMAT_FILE = "format.json"
_START_DATES_FILE = "start-dates.json"
_GRIDDED_DIRECTORY = "gridded-start-scores"
_LAGRANGIAN_FILE = "lagrangian-deviations.json"
_CLASS4_LAST_START_DATE_FILE = "class4-last-start-date.json"
_CLASS4_SUMS_FILE = "class4-sums.json"


def _start_dates(dataset: xarray.Dataset) -> list[str]:
    return [pandas.Timestamp(value).date().isoformat() for value in dataset[Dimension.FIRST_DAY_DATETIME.key()].values]


def _write_json(document, path: Path) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _table_document(table: pandas.DataFrame) -> dict:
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
            for column, dtype, values in zip(document["columns"], document["dtypes"], document["values"])
        }
    )
    return table.set_index(list(table.columns[: len(index_names)])).rename_axis(index_names)


def _write_gridded_start_scores(scores: rmsd.GriddedStartScores, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for number, table in enumerate(scores.tables):
        _write_json(_table_document(table), directory / f"{number}.json")
    scores.missing_fraction_by_forecast.to_netcdf(directory / "missing-fraction-by-forecast.nc")
    _write_json(
        {
            "table_count": len(scores.tables),
            "index_names": list(scores.tables[0].index.names) if scores.tables else [],
            "missing_fraction_chunks": scores.missing_fraction_chunks,
            "start_date_chunks": scores.start_date_chunks,
            "missing_fraction_cells": scores.missing_fraction_cells,
        },
        directory / "layout.json",
    )


def _read_gridded_start_scores(directory: Path) -> rmsd.GriddedStartScores:
    layout = _read_json(directory / "layout.json")
    return rmsd.GriddedStartScores(
        tables=tuple(
            _table_from_document(_read_json(directory / f"{number}.json"), layout["index_names"])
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


def _write_class4_sums(class4_sums: Class4StartSums | None, path: Path) -> None:
    _write_json(
        (
            None
            if class4_sums is None
            else {
                "columns": CLASS4_SUM_COLUMNS,
                "rows": [
                    [*row[:1], pandas.Timestamp(row[1]).date().isoformat(), *row[2:]]
                    for row in class4_sums.sums[CLASS4_SUM_COLUMNS].itertuples(index=False, name=None)
                ],
                "overlaps_region": class4_sums.overlaps_region,
                "region_overlap_error": class4_sums.region_overlap_error,
            }
        ),
        path,
    )


def _read_class4_sums(path: Path) -> Class4StartSums | None:
    document = _read_json(path)
    if document is None:
        return None
    sums = pandas.DataFrame(document["rows"], columns=document["columns"])
    return Class4StartSums(
        sums=sums.assign(first_day=pandas.to_datetime(sums["first_day"])).astype(
            {"sum_of_squares": float, "scored": int, "count": int, "missing": int}
        ),
        overlaps_region=document["overlaps_region"],
        region_overlap_error=document["region_overlap_error"],
    )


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


def _write_merge_inputs(
    challenger_dataset: xarray.Dataset,
    results: evaluate.MetricResults,
    merge_inputs_directory: Path,
    seeding_start_date: date | None = None,
    last_start_date: date | None = None,
) -> None:
    merge_inputs_directory = Path(merge_inputs_directory)
    merge_inputs_directory.mkdir(parents=True, exist_ok=True)
    _write_json({"format_version": _MERGE_INPUTS_FORMAT_VERSION}, merge_inputs_directory / _MERGE_INPUTS_FORMAT_FILE)
    _write_json(_start_dates(challenger_dataset), merge_inputs_directory / _START_DATES_FILE)
    _write_json(
        (last_start_date or date.fromisoformat(_start_dates(challenger_dataset)[-1])).isoformat(),
        merge_inputs_directory / _CLASS4_LAST_START_DATE_FILE,
    )
    for name, scores in results.gridded_start_scores.items():
        _write_gridded_start_scores(scores, merge_inputs_directory / _GRIDDED_DIRECTORY / name)
    _write_class4_sums(results.class4_sums, merge_inputs_directory / _CLASS4_SUMS_FILE)
    _write_json(
        {
            name: _lagrangian_record(deviations, seeding_start_date)
            for name, deviations in results.lagrangian_start_deviations.items()
        },
        merge_inputs_directory / _LAGRANGIAN_FILE,
    )


def evaluate_shard(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    output_directory: Path,
    selection: StartDateSelection | None = None,
    seeding_start_date: date | None = None,
    last_start_date: date | None = None,
    viewer_parts: Sequence[str] | None = None,
    class4_only: bool = False,
) -> Path:
    if viewer_parts:
        evaluate.require_viewer_extra()
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    selection = evaluate.start_date_selection_from_environment() if selection is None else selection
    challenger_dataset = evaluate.timed_step(
        timings,
        "open_challenger_dataset",
        lambda: evaluate.open_challenger_dataset(challenger_python_code, selection),
    )
    seeding_start_date = (
        seeding_start_date or pandas.Timestamp(challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values[0]).date()
    )
    seeding_mask = (
        None
        if class4_only
        else evaluate.timed_step(
            timings,
            "lagrangian_seeding_mask",
            lambda: _lagrangian_seeding_mask(challenger_python_code, seeding_start_date),
        )
    )
    results = evaluate.evaluate_metrics(
        challenger_dataset,
        region,
        timings,
        keep_start_scores=True,
        keep_lagrangian_start_deviations=True,
        lagrangian_seeding_mask=seeding_mask,
        class4_last_start_date=last_start_date,
        keep_class4_sums=True,
        keep_class4_matchups=bool(set(viewer_parts or ()) & set(CLASS4_VIEWER_PARTS)),
        metric_function_names=[CLASS4_METRIC_FUNCTION_NAME] if class4_only else None,
    )
    document = scores_document(
        challenger_name, challenger_python_code, challenger_dataset, region, results.tables, timings, selection
    )
    scores_file = output_directory / scores_file_name(challenger_name, region)
    write_scores_file(document, str(scores_file))
    _write_merge_inputs(
        challenger_dataset, results, output_directory / MERGE_INPUTS_DIRECTORY, seeding_start_date, last_start_date
    )
    if viewer_parts:
        # Imported here so that scoring alone never loads the viewer builder and its optional dependencies.
        from oceanbench.publish.viewer_build import write_shard_viewer_data

        write_shard_viewer_data(
            output_directory / VIEWER_DIRECTORY,
            challenger_name,
            challenger_dataset,
            region,
            results.class4_matchups,
            viewer_parts,
        )
        _write_json(list(viewer_parts), output_directory / VIEWER_DIRECTORY / _VIEWER_PARTS_FILE)
    return scores_file


@dataclass(frozen=True)
class _Shard:
    directory: Path
    start_dates: list[str]
    document: dict
    start_tables: dict[str, rmsd.GriddedStartScores]
    lagrangian: dict
    class4_last_start_date: str
    class4_sums: Class4StartSums | None


def _check_merge_inputs_format(merge_inputs: Path) -> None:
    format_file = merge_inputs / _MERGE_INPUTS_FORMAT_FILE
    format_version = _read_json(format_file).get("format_version") if format_file.exists() else None
    if format_version != _MERGE_INPUTS_FORMAT_VERSION:
        raise ValueError(
            f"The merge inputs in {merge_inputs} have format version {format_version}, but OceanBench {__version__} "
            f"merges format version {_MERGE_INPUTS_FORMAT_VERSION} only: evaluate this shard again with "
            f"OceanBench {__version__}"
        )


def _read_shard(directory: Path, challenger_name: str, region: RegionSpec) -> _Shard:
    merge_inputs = directory / MERGE_INPUTS_DIRECTORY
    _check_merge_inputs_format(merge_inputs)
    gridded = merge_inputs / _GRIDDED_DIRECTORY
    return _Shard(
        directory=directory,
        start_dates=_read_json(merge_inputs / _START_DATES_FILE),
        document=_read_json(directory / scores_file_name(challenger_name, region)),
        start_tables=(
            {path.name: _read_gridded_start_scores(path) for path in sorted(gridded.iterdir())}
            if gridded.exists()
            else {}
        ),
        lagrangian=_read_json(merge_inputs / _LAGRANGIAN_FILE),
        class4_last_start_date=_read_json(merge_inputs / _CLASS4_LAST_START_DATE_FILE),
        class4_sums=_read_class4_sums(merge_inputs / _CLASS4_SUMS_FILE),
    )


def _check_start_dates(shard_start_dates: list[list[str]], all_start_dates: list[str]) -> None:
    if not all(shard_start_dates):
        raise ValueError("A shard holds no start date: every shard must hold at least one")
    flattened = [start_date for dates in shard_start_dates for start_date in dates]
    if flattened != all_start_dates:
        raise ValueError(
            f"The shards hold the start dates {flattened}, in this order, "
            f"but the challenger has {all_start_dates}: give the shards in start date order, without gap or overlap"
        )


def _check_shard_sizes(shard_start_dates: list[list[str]]) -> None:
    sizes = [len(dates) for dates in shard_start_dates]
    if any(size % START_DATES_PER_CHUNK for size in sizes[:-1]):
        raise ValueError(
            f"The shards hold {sizes} start dates: every shard but the last must hold a multiple of "
            f"{START_DATES_PER_CHUNK} start dates, the start dates computed together, for the merged scores to be "
            "the ones of one evaluation"
        )


def _check_shard_documents(shards: list[_Shard], expected: dict) -> None:
    for shard in shards:
        differences = {
            field: shard.document.get(field) for field, value in expected.items() if shard.document.get(field) != value
        }
        if differences:
            raise ValueError(
                f"The shard in {shard.directory} has {differences}, not {expected}: it is from another run"
            )


def _merged_start_tables(shards: list[_Shard]) -> dict[str, list[rmsd.GriddedStartScores]]:
    names = [name for name in GRIDDED_METRIC_FUNCTION_NAMES if any(name in shard.start_tables for shard in shards)]
    for name in names:
        if not all(name in shard.start_tables for shard in shards):
            raise ValueError(f"{name} has start tables in some shards only")
    return {name: [shard.start_tables[name] for shard in shards] for name in names}


def _start_date_chunks(metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]) -> tuple:
    chunks_by_shard = [set(scores.start_date_chunks.values()) for scores in shard_start_scores]
    if any(len(shard_chunks) != 1 for shard_chunks in chunks_by_shard):
        raise ValueError(f"{metric_function_name}: the variables of a shard have different start date chunks")
    return tuple(chunk for shard_chunks in chunks_by_shard for chunk in next(iter(shard_chunks)))


def _mean_over_start_dates_in_evaluation_chunk_order(values: numpy.ndarray, start_date_chunks: tuple) -> numpy.ndarray:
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
        rmsd.missing_fraction_at_depth(missing_fractions, variable_name, depth_level)
        for variable_name, depth_level in first.missing_fraction_cells
    ]


def _gridded_rows(metric_function_name: str, shard_start_scores: list[rmsd.GriddedStartScores]) -> list[dict]:
    start_tables = [table for scores in shard_start_scores for table in scores.tables]
    first = start_tables[0]
    if any(not table.index.equals(first.index) or not table.columns.equals(first.columns) for table in start_tables):
        raise ValueError(f"{metric_function_name}: the start tables do not have the same rows")
    if MESSAGE_COLUMN in first.columns:
        return []
    start_date_chunks = _start_date_chunks(metric_function_name, shard_start_scores)
    mean_columns = {
        column: (
            _missing_fraction_column(metric_function_name, shard_start_scores)
            if column == MISSING_FRACTION_COLUMN
            else _mean_over_start_dates_in_evaluation_chunk_order(
                numpy.stack([table[column].to_numpy() for table in start_tables]), start_date_chunks
            )
        )
        for column in first.columns
    }
    return score_rows(metric_function_name, first.assign(**mean_columns))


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
    table = lagrangian_trajectory.lagrangian_score_table(mean_weekly_lagrangian_deviations(by_start), lead_days_count)
    return score_rows(metric_function_name, table)


def _merged_class4_sums(shards: list[_Shard]) -> pandas.DataFrame | None:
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
    region_overlap_errors = [shard.class4_sums.region_overlap_error for shard in shards]
    if not any(shard.class4_sums.overlaps_region for shard in shards) and any(region_overlap_errors):
        raise RegionDoesNotOverlapError(next(error for error in region_overlap_errors if error))
    sums = pandas.concat([shard.class4_sums.sums for shard in shards], ignore_index=True)
    if sums.duplicated(["variable", "first_day", "depth_bin", "lead_day"]).any():
        raise ValueError("Two shards hold the Class IV sums of the same start date")
    return sums


def _class4_rows(sums: pandas.DataFrame | None, shards: list[_Shard], lead_days_count: int) -> list[dict]:
    if sums is None or sums.empty:
        rows_by_shard = [
            [row for row in shard.document["rows"] if row["reference"] == "observations"] for shard in shards
        ]
        if any(isinstance(row.get("value"), (int, float)) for rows in rows_by_shard for row in rows):
            raise ValueError("The shards hold Class IV scores but no Class IV sums: they cannot be merged")
        return rows_by_shard[0]
    table = class4_table_from_sums(sums, lead_days_count)
    return [] if table.empty else score_rows(CLASS4_METRIC_FUNCTION_NAME, table)


def _merged_timings(shards: list[_Shard]) -> dict[str, float]:
    shard_timings = [shard.document.get("timings", {}) for shard in shards]
    steps = dict.fromkeys(step for timings in shard_timings for step in timings)
    return {step: sum((timings[step] for timings in shard_timings if step in timings), 0.0) for step in steps}


def _metric_rows(name: str, shards: list[_Shard], start_tables: dict, class4_sums, lead_days_count: int) -> list[dict]:
    if name in start_tables:
        return _gridded_rows(name, start_tables[name])
    if name == CLASS4_METRIC_FUNCTION_NAME:
        return _class4_rows(class4_sums, shards, lead_days_count)
    if name in LAGRANGIAN_METRIC_FUNCTION_NAMES:
        return _lagrangian_rows(name, shards, lead_days_count)
    if metric_and_reference(name) in {(row["metric"], row["reference"]) for row in shards[0].document["rows"]}:
        raise ValueError(f"{name}: the shards hold scores of this metric, but the merge does not know it")
    return []


def _merged_rows(shards: list[_Shard], start_tables: dict, class4_sums, lead_days_count: int) -> list[dict]:
    return [
        row
        for name in METRIC_FUNCTION_NAMES
        for row in _metric_rows(name, shards, start_tables, class4_sums, lead_days_count)
    ]


def _check_earlier_document(earlier_document: dict, expected: dict, start_tables: dict) -> None:
    if start_tables:
        raise ValueError("Earlier scores are only merged with shards of the Class IV scores")
    differences = {field: earlier_document.get(field) for field, value in expected.items()}
    if differences != expected:
        raise ValueError(f"The earlier scores file has {differences}, not {expected}")


def _with_earlier_rows(rows: list[dict], earlier_rows: list[dict]) -> list[dict]:
    """The rows of the scores file, those of Class IV from ``rows`` and the others from ``earlier_rows``."""
    return [
        row
        for name in METRIC_FUNCTION_NAMES
        for row in (rows if name == CLASS4_METRIC_FUNCTION_NAME else earlier_rows)
        if (row["metric"], row["reference"]) == metric_and_reference(name)
    ]


def _shard_viewer_parts(shards: list[_Shard]) -> list[str]:
    files = [shard.directory / VIEWER_DIRECTORY / _VIEWER_PARTS_FILE for shard in shards]
    parts = [_read_json(file) if file.is_file() else [] for file in files]
    if not parts[0] or any(shard_parts != parts[0] for shard_parts in parts):
        raise ValueError(f"The shards do not hold the same kinds of viewer files: {parts}")
    return parts[0]


def _merge_viewer_data(
    viewer_directory: Path,
    shards: list[_Shard],
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    document: dict,
    start_tables: dict[str, list[rmsd.GriddedStartScores]],
    has_earlier_scores: bool,
) -> None:
    from oceanbench.publish import viewer_build, viewer_data

    viewer_parts = _shard_viewer_parts(shards)
    gridded_by_start = (
        viewer_data.read_gridded_scores_by_start(
            viewer_directory, challenger_name, region, _start_dates(challenger_dataset), document["rows"]
        )
        if has_earlier_scores and "scores" in viewer_parts
        else viewer_data.gridded_scores_from_start_tables(
            {name: [table for scores in tables for table in scores.tables] for name, tables in start_tables.items()}
        )
    )
    viewer_build.merge_viewer_data(
        viewer_directory,
        [shard.directory / VIEWER_DIRECTORY for shard in shards],
        challenger_name,
        challenger_dataset,
        region,
        document["rows"],
        gridded_by_start,
        viewer_parts,
    )


def merge(
    challenger_python_code: str,
    challenger_name: str,
    region: RegionSpec,
    shard_directories: list[Path],
    output_directory: Path,
    selection: StartDateSelection | None = None,
    viewer_directory: Path | None = None,
    earlier_scores_file: Path | None = None,
) -> Path:
    if viewer_directory:
        evaluate.require_viewer_extra()
    earlier_document = (
        evaluate.read_scores_document(challenger_name, region, None, None, str(earlier_scores_file))
        if earlier_scores_file
        else None
    )
    selection = evaluate.start_date_selection_from_environment() if selection is None else selection
    challenger_dataset = evaluate.open_challenger_dataset(challenger_python_code, selection)
    all_start_dates = _start_dates(challenger_dataset)
    lead_days_count = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    shards = [_read_shard(Path(directory), challenger_name, region) for directory in shard_directories]
    _check_start_dates([shard.start_dates for shard in shards], all_start_dates)
    _check_shard_sizes([shard.start_dates for shard in shards])
    _check_shard_documents(
        shards,
        {
            "schema_version": SCORES_SCHEMA_VERSION,
            "oceanbench_version": __version__,
            "challenger": challenger_name,
            "region": region_to_dict(region),
            "lead_days_count": lead_days_count,
        },
    )

    selected_start_dates = selected_start_dates_field(challenger_dataset, selection)
    start_tables = _merged_start_tables(shards)
    if earlier_document:
        _check_earlier_document(
            earlier_document,
            {
                "lead_days_count": lead_days_count,
                SELECTED_START_DATES_FIELD: selected_start_dates.get(SELECTED_START_DATES_FIELD),
            },
            start_tables,
        )
    elif not start_tables:
        raise ValueError("The shards hold only the Class IV scores, the merge needs the earlier scores file")
    class4_sums = _merged_class4_sums(shards)
    rows = _merged_rows(shards, start_tables, class4_sums, lead_days_count)
    document = {
        **{field: value for field, value in shards[0].document.items() if field != SELECTED_START_DATES_FIELD},
        "challenger_code": challenger_python_code,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings": {**(earlier_document or {}).get("timings", {}), **_merged_timings(shards)},
        "rows": _with_earlier_rows(rows, earlier_document["rows"]) if earlier_document else rows,
    } | selected_start_dates
    validate_against_schema(document, f"scores-v{SCORES_SCHEMA_VERSION}")
    Path(output_directory).mkdir(parents=True, exist_ok=True)
    output_file = Path(output_directory) / scores_file_name(challenger_name, region)
    write_scores_file(document, str(output_file))
    if viewer_directory:
        _merge_viewer_data(
            Path(viewer_directory),
            shards,
            challenger_name,
            challenger_dataset,
            region,
            document,
            start_tables,
            has_earlier_scores=earlier_document is not None,
        )
    return output_file
