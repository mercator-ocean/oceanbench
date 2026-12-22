# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""
Build the viewer data of one evaluated challenger and region, in one evaluation or in shards of start dates.

Each kind of file is one independent ``ViewerStep`` of ``VIEWER_STEPS``, named as in ``oceanbench.core.viewer_parts``:

- ``write`` writes the files of the start dates it is given
- ``write_shard`` writes what the merge needs from one shard, into a directory of its own
- ``merge`` turns these directories, in start date order, into the files ``write`` gives over every start date

A kind of file is changed by changing its step, and dropped by removing it from ``VIEWER_STEPS`` and
``VIEWER_PARTS``. Nothing here or in the sharding depends on what the files look like.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from time import perf_counter

import numpy
import pandas
import xarray

from oceanbench.core import metrics as core_metrics
from oceanbench.core.classIV_matchups import (
    Class4Matchups,
    class4_matchups,
    read_matchups_by_start,
    write_matchups_by_start,
)
from oceanbench.core.dataset_source import get_challenger_description, get_challenger_kind, has_constant_lead_days
from oceanbench.core.dataset_utils import Dimension
from oceanbench.core.regions import GLOBAL_REGION_NAME, RegionSpec
from oceanbench.core.viewer_parts import VIEWER_PARTS
from oceanbench.publish import viewer_data, viewer_matchups
from oceanbench.publish.column_store import COLUMN_STORE_SUFFIX, build_column_store, column_store_slug
from oceanbench.publish.viewer_artifacts import (
    PYRAMID_SUFFIX,
    ViewerArtifacts,
    class4_rmsd_rows_by_start,
    join_eddy_censuses,
    write_matchup_insights,
    write_region_eddy_census,
)
from oceanbench.pyramids import build_pyramid, viewer_layers
from oceanbench.pyramids.builder import LEAD_DAY_DIMENSION
from oceanbench.pyramids.joining import join_pyramids, join_stores

_CLASS4_ROWS_FILENAME = "class4-rows-by-start.parquet"
_CLASS4_BIAS_FILENAME = "class4-bias-by-start.parquet"


@dataclass(frozen=True)
class ViewerInputs:
    """What the steps read. ``score_file_rows`` and ``gridded_by_start`` are only known over every start date."""

    challenger_name: str
    challenger_dataset: xarray.Dataset
    region: RegionSpec
    viewer_parts: Sequence[str]
    matchups: pandas.DataFrame | Class4Matchups | None = None
    score_file_rows: Sequence[dict] = ()
    gridded_by_start: dict[tuple, numpy.ndarray] | None = None

    @property
    def is_global(self) -> bool:
        return self.region.id == GLOBAL_REGION_NAME

    @property
    def year(self) -> int:
        return pandas.Timestamp(self.challenger_dataset[Dimension.FIRST_DAY_DATETIME.key()].values[0]).year

    @cached_property
    def class4_rows_by_start(self) -> pandas.DataFrame | None:
        has_matchups = self.matchups is not None and len(self.matchups) > 0
        return class4_rmsd_rows_by_start(self.matchups) if has_matchups else None

    @cached_property
    def class4_bias_by_start(self) -> pandas.Series | None:
        return None if self.class4_rows_by_start is None else viewer_data.class4_bias_by_start(self.matchups)

    def insights_directory(self, directory: Path) -> Path:
        insights_directory = directory / "insights" / self.challenger_name / self.region.id
        insights_directory.mkdir(parents=True, exist_ok=True)
        return insights_directory

    def insight_links(self, file_names: dict[str, str | None]) -> dict[str, str | None]:
        return {
            key: None if name is None else f"./data/insights/{self.challenger_name}/{self.region.id}/{name}"
            for key, name in file_names.items()
        }


@dataclass(frozen=True)
class ViewerStep:
    write: Callable[[ViewerInputs, Path], ViewerArtifacts]
    write_shard: Callable[[ViewerInputs, Path], object]
    merge: Callable[[ViewerInputs, list[Path], Path], ViewerArtifacts]


def _write_maps(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    if inputs.is_global:
        layers, specs = viewer_layers(inputs.challenger_dataset)
        is_constant = has_constant_lead_days(inputs.challenger_dataset)
        build_pyramid(
            layers.isel({LEAD_DAY_DIMENSION: [0]}) if is_constant else layers,
            specs,
            output_path=str(directory / f"{inputs.challenger_name}{PYRAMID_SUFFIX}"),
            dataset_slug=inputs.challenger_name,
            year=inputs.year,
            has_columns="columns" in inputs.viewer_parts,
            kind=get_challenger_kind(inputs.challenger_dataset),
            description=get_challenger_description(inputs.challenger_dataset),
            constant_lead_days=layers[LEAD_DAY_DIMENSION].values.tolist() if is_constant else None,
        )
    return ViewerArtifacts(has_maps=inputs.is_global)


def _merge_maps(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    if inputs.is_global:
        name = f"{inputs.challenger_name}{PYRAMID_SUFFIX}"
        join_pyramids([shard_directory / name for shard_directory in shard_directories], directory / name)
    return ViewerArtifacts(has_maps=inputs.is_global)


def _has_columns(inputs: ViewerInputs) -> bool:
    # A challenger with a one-degree twin reads the water columns of its twin.
    return inputs.is_global and column_store_slug(inputs.challenger_name) == inputs.challenger_name


def _write_columns(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    if _has_columns(inputs):
        build_column_store(
            inputs.challenger_dataset,
            output_path=str(directory / f"{inputs.challenger_name}{COLUMN_STORE_SUFFIX}"),
            dataset_slug=inputs.challenger_name,
            year=inputs.year,
        )
    return ViewerArtifacts()


def _merge_columns(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    if _has_columns(inputs):
        name = f"{inputs.challenger_name}{COLUMN_STORE_SUFFIX}"
        join_stores([shard_directory / name for shard_directory in shard_directories], directory / name)
    return ViewerArtifacts()


def _write_eddies(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    file_name = write_region_eddy_census(
        inputs.insights_directory(directory), inputs.challenger_name, inputs.challenger_dataset, inputs.region
    )
    return ViewerArtifacts(inputs.insight_links({"eddies": file_name}))


def _merge_eddies(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    file_name = join_eddy_censuses(
        [inputs.insights_directory(shard_directory) for shard_directory in shard_directories],
        inputs.insights_directory(directory),
    )
    return ViewerArtifacts(inputs.insight_links({"eddies": file_name}))


def _write_matchups(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    file_names = write_matchup_insights(
        inputs.insights_directory(directory),
        inputs.challenger_name,
        inputs.region,
        inputs.matchups,
        inputs.class4_rows_by_start,
        inputs.challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()],
    )
    return ViewerArtifacts(inputs.insight_links(file_names))


def _write_shard_matchups(inputs: ViewerInputs, directory: Path) -> None:
    if inputs.matchups is not None:
        write_matchups_by_start(class4_matchups(inputs.matchups), directory)


def _merge_matchups(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    matchups = read_matchups_by_start(shard_directories, core_metrics.class4_variable_names())
    return _write_matchups(replace(inputs, matchups=matchups), directory)


def _lead_days_count(inputs: ViewerInputs) -> int:
    return inputs.challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]


def _write_observations(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    if inputs.matchups is not None and len(inputs.matchups) > 0:
        viewer_matchups.write_observations(
            class4_matchups(inputs.matchups),
            viewer_matchups.observations_directory(directory, inputs.region.id),
            inputs.region.id,
            _lead_days_count(inputs),
        )
    return ViewerArtifacts()


def _merge_observations(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    viewer_matchups.merge_shards(
        [viewer_matchups.observations_directory(shard, inputs.region.id) for shard in shard_directories],
        viewer_matchups.observations_directory(directory, inputs.region.id),
        inputs.region.id,
        _lead_days_count(inputs),
    )
    return ViewerArtifacts()


def _write_errors(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    if inputs.matchups is not None and len(inputs.matchups) > 0:
        viewer_matchups.write_errors(
            class4_matchups(inputs.matchups),
            viewer_matchups.errors_directory(directory, inputs.region.id, inputs.challenger_name),
            inputs.region.id,
            _lead_days_count(inputs),
            dataset=inputs.challenger_name,
        )
    return ViewerArtifacts()


def _merge_errors(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    viewer_matchups.merge_shards(
        [
            viewer_matchups.errors_directory(shard, inputs.region.id, inputs.challenger_name)
            for shard in shard_directories
        ],
        viewer_matchups.errors_directory(directory, inputs.region.id, inputs.challenger_name),
        inputs.region.id,
        _lead_days_count(inputs),
        dataset=inputs.challenger_name,
    )
    return ViewerArtifacts()


def _write_scores(inputs: ViewerInputs, directory: Path) -> ViewerArtifacts:
    return _write_scores_of(inputs, directory, inputs.class4_rows_by_start, inputs.class4_bias_by_start)


def _write_scores_of(
    inputs: ViewerInputs, directory: Path, class4_rows: pandas.DataFrame | None, class4_bias: pandas.Series | None
) -> ViewerArtifacts:
    link, summary_rows = viewer_data.write_scores(
        directory,
        inputs.challenger_name,
        inputs.challenger_dataset,
        inputs.region,
        inputs.score_file_rows,
        inputs.gridded_by_start,
        class4_rows,
        class4_bias,
    )
    return ViewerArtifacts({"scores_by_start": link}, summary_rows=summary_rows)


def _write_shard_scores(inputs: ViewerInputs, directory: Path) -> None:
    if inputs.class4_rows_by_start is not None:
        inputs.class4_rows_by_start.to_parquet(directory / _CLASS4_ROWS_FILENAME)
        inputs.class4_bias_by_start.to_frame("bias").to_parquet(directory / _CLASS4_BIAS_FILENAME)


def _read_shard_tables(shard_directories: list[Path], file_name: str) -> pandas.DataFrame | None:
    paths = [directory / file_name for directory in shard_directories if (directory / file_name).is_file()]
    return pandas.concat([pandas.read_parquet(path) for path in paths]) if paths else None


def _merge_scores(inputs: ViewerInputs, shard_directories: list[Path], directory: Path) -> ViewerArtifacts:
    rows = _read_shard_tables(shard_directories, _CLASS4_ROWS_FILENAME)
    bias = _read_shard_tables(shard_directories, _CLASS4_BIAS_FILENAME)
    return _write_scores_of(inputs, directory, rows, None if bias is None else bias["bias"])


VIEWER_STEPS = {
    "columns": ViewerStep(_write_columns, _write_columns, _merge_columns),
    "maps": ViewerStep(_write_maps, _write_maps, _merge_maps),
    "eddies": ViewerStep(_write_eddies, _write_eddies, _merge_eddies),
    "matchups": ViewerStep(_write_matchups, _write_shard_matchups, _merge_matchups),
    "observations": ViewerStep(_write_observations, _write_observations, _merge_observations),
    "errors": ViewerStep(_write_errors, _write_errors, _merge_errors),
    "scores": ViewerStep(_write_scores, _write_shard_scores, _merge_scores),
}


def _each_step(viewer_parts: Sequence[str], run: Callable[[str, ViewerStep], ViewerArtifacts | None]) -> list:
    results = []
    for name, step in VIEWER_STEPS.items():
        if name in viewer_parts:
            step_start = perf_counter()
            results.append(run(name, step))
            print(f"Viewer {name} in {perf_counter() - step_start:.1f} s", flush=True)
    return results


def _update_indexes(inputs: ViewerInputs, directory: Path, artifacts: list[ViewerArtifacts]) -> None:
    summary_rows = [
        step_artifacts.summary_rows for step_artifacts in artifacts if step_artifacts.summary_rows is not None
    ]
    viewer_data.update_viewer_indexes(
        directory,
        inputs.challenger_name,
        inputs.region,
        ViewerArtifacts(
            {key: link for step_artifacts in artifacts for key, link in step_artifacts.insights.items()},
            any(step_artifacts.has_maps for step_artifacts in artifacts),
            summary_rows[0] if summary_rows else None,
        ),
        get_challenger_kind(inputs.challenger_dataset),
    )


def build_viewer_data(
    directory: str,
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    matchups: pandas.DataFrame | Class4Matchups | None,
    document_rows: list[dict],
    start_tables: dict[str, list[pandas.DataFrame]] | None = None,
    viewer_parts: Sequence[str] = VIEWER_PARTS,
) -> None:
    """
    Write the viewer data of one evaluated challenger and region into ``directory``.

    ``matchups`` are the Class IV match-ups the scores were computed from, ``None`` when the
    observations are unavailable, and ``document_rows`` the rows of the scores file.
    ``start_tables`` are the gridded score tables of each start date kept by the scoring run, by metric
    function name. Without them, the gridded metrics are computed again one start date at a time.
    ``viewer_parts`` are the kinds of files to write. The others are left as they are.
    """
    output_directory = Path(directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    if "scores" not in viewer_parts:
        gridded_by_start = None
    elif start_tables:
        gridded_by_start = viewer_data.gridded_scores_from_start_tables(start_tables)
    else:
        gridded_by_start = viewer_data.gridded_scores_by_start(challenger_dataset, region)
    inputs = ViewerInputs(
        challenger_name, challenger_dataset, region, viewer_parts, matchups, document_rows, gridded_by_start
    )
    _update_indexes(
        inputs,
        output_directory,
        _each_step(viewer_parts, lambda _, step: step.write(inputs, output_directory)),
    )


def write_shard_viewer_data(
    directory: Path,
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    matchups: Class4Matchups | None,
    viewer_parts: Sequence[str],
) -> None:
    """Write what ``merge_viewer_data`` needs from the start dates of one shard, one directory per kind of file."""
    inputs = ViewerInputs(challenger_name, challenger_dataset, region, viewer_parts, matchups)

    def write_shard(name: str, step: ViewerStep) -> None:
        step_directory = directory / name
        step_directory.mkdir(parents=True, exist_ok=True)
        step.write_shard(inputs, step_directory)

    _each_step(viewer_parts, write_shard)


def merge_viewer_data(
    directory: Path,
    shard_directories: list[Path],
    challenger_name: str,
    challenger_dataset: xarray.Dataset,
    region: RegionSpec,
    document_rows: list[dict],
    gridded_by_start: dict[tuple, numpy.ndarray],
    viewer_parts: Sequence[str],
) -> None:
    """
    Join the viewer data of shards, in start date order, into ``directory``, as ``build_viewer_data`` writes it.

    ``challenger_dataset`` holds every start date, ``document_rows`` are the rows of the merged scores file and
    ``gridded_by_start`` the gridded scores of every start date. The other kinds of files are left as they are.
    """
    directory.mkdir(parents=True, exist_ok=True)
    inputs = ViewerInputs(
        challenger_name,
        challenger_dataset,
        region,
        viewer_parts,
        score_file_rows=document_rows,
        gridded_by_start=gridded_by_start,
    )
    _update_indexes(
        inputs,
        directory,
        _each_step(
            viewer_parts,
            lambda name, step: step.merge(
                inputs, [shard_directory / name for shard_directory in shard_directories], directory
            ),
        ),
    )
