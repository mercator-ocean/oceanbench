# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from pathlib import Path

import numpy
import pandas
import pytest
import xarray

from oceanbench.core import sharding
from oceanbench.core.metrics import Class4StartSums
from oceanbench.core.regions import RegionDoesNotOverlapError
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.lead_day_utils import lead_day_labels
from oceanbench.core.ocean_mask import OCEAN_MASK_DEPTHS, OCEAN_MASK_STANDARD_DEPTHS
from oceanbench.core.rmsd import MISSING_FRACTION_COLUMN, rmsd_with_start_scores
from oceanbench.core.scores import score_rows

_METRIC = "rmsd_of_variables_compared_to_glorys_reanalysis"
_LABELS = ["Salinity (PSU) [sea_water_salinity]{surface}", "Temperature (°C) [sea_water_potential_temperature]{50m}"]


def _start_table(values) -> pandas.DataFrame:
    return pandas.DataFrame(values, index=_LABELS, columns=lead_day_labels(1, 2))


class _FakeShard:
    def __init__(self, start_dates, start_tables) -> None:
        self.start_dates = start_dates
        self.start_tables = start_tables


def test_a_metric_held_by_some_shards_only_is_refused() -> None:
    with pytest.raises(ValueError, match="some shards only"):
        sharding._merged_start_tables(
            [_FakeShard([], {_METRIC: [_start_table([[1.0, 2.0], [3.0, 4.0]])]}), _FakeShard([], {})]
        )


@pytest.mark.parametrize(
    "shard_start_dates",
    [
        [["2024-01-10"], ["2024-01-03"]],
        [["2024-01-03"], ["2024-01-17"]],
        [["2024-01-03", "2024-01-10"], ["2024-01-10", "2024-01-17"]],
    ],
)
def test_shards_out_of_order_with_a_gap_or_an_overlap_are_refused(shard_start_dates) -> None:
    with pytest.raises(ValueError, match="start date order"):
        sharding._check_start_dates(shard_start_dates, ["2024-01-03", "2024-01-10", "2024-01-17"])


def _random_temperature_dataset(start_count: int, start_dates_per_chunk: int) -> xarray.Dataset:
    generator = numpy.random.default_rng(0)
    latitudes = numpy.linspace(-70.0, 70.0, 24, dtype="float32")
    longitudes = numpy.linspace(-180.0, 170.0, 36, dtype="float32")
    shape = (start_count, 3, len(OCEAN_MASK_STANDARD_DEPTHS), len(latitudes), len(longitudes))
    values = generator.normal(10.0, 5.0, shape).astype("float32")
    values[generator.random(shape) < 0.1] = numpy.nan
    dimensions = [
        Dimension.FIRST_DAY_DATETIME.key(),
        Dimension.LEAD_DAY_INDEX.key(),
        Dimension.DEPTH.key(),
        Dimension.LATITUDE.key(),
        Dimension.LONGITUDE.key(),
    ]
    start_dates = numpy.datetime64("2023-01-04") + 7 * numpy.arange(start_count).astype("timedelta64[D]")
    return xarray.Dataset(
        {Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(): (dimensions, values)},
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): start_dates.astype("datetime64[ns]"),
            Dimension.LEAD_DAY_INDEX.key(): [0, 1, 2],
            Dimension.DEPTH.key(): OCEAN_MASK_STANDARD_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    ).chunk({Dimension.FIRST_DAY_DATETIME.key(): start_dates_per_chunk, Dimension.LEAD_DAY_INDEX.key(): 1})


def _random_ocean_mask(dataset: xarray.Dataset) -> xarray.DataArray:
    latitudes = dataset[Dimension.LATITUDE.key()].values
    longitudes = dataset[Dimension.LONGITUDE.key()].values
    values = numpy.random.default_rng(1).random((len(OCEAN_MASK_DEPTHS), len(latitudes), len(longitudes))) < 0.8
    return xarray.DataArray(
        values,
        dims=[Dimension.DEPTH.key(), Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()],
        coords={
            Dimension.DEPTH.key(): OCEAN_MASK_DEPTHS,
            Dimension.LATITUDE.key(): latitudes,
            Dimension.LONGITUDE.key(): longitudes,
        },
    )


@pytest.mark.parametrize(("start_dates_per_chunk", "shard_sizes"), [(1, [5, 4, 3]), (2, [4, 6, 2]), (2, [6, 5])])
def test_merged_gridded_rows_are_bit_for_bit_the_ones_of_one_evaluation(
    start_dates_per_chunk, shard_sizes, tmp_path
) -> None:
    challenger_dataset = _random_temperature_dataset(sum(shard_sizes), start_dates_per_chunk)
    reference_dataset = _random_temperature_dataset(sum(shard_sizes), start_dates_per_chunk) * 0.5 + 4.0
    arguments = {
        "variables": [Variable.SEA_WATER_POTENTIAL_TEMPERATURE],
        "ocean_mask": _random_ocean_mask(challenger_dataset),
    }
    table, _ = rmsd_with_start_scores(
        challenger_dataset=challenger_dataset, reference_dataset=reference_dataset, **arguments
    )
    shard_start_tables = []
    first_start = 0
    for size in shard_sizes:
        starts = {Dimension.FIRST_DAY_DATETIME.key(): slice(first_start, first_start + size)}
        _, start_scores = rmsd_with_start_scores(
            challenger_dataset=challenger_dataset.isel(starts),
            reference_dataset=reference_dataset.isel(starts),
            **arguments,
        )
        sharding._write_gridded_start_scores(start_scores, tmp_path / str(first_start))
        shard_start_tables.append(sharding._read_gridded_start_scores(tmp_path / str(first_start)))
        first_start += size

    rows = sharding._gridded_rows(_METRIC, shard_start_tables)

    assert rows == score_rows(_METRIC, table)
    for start_table in [start_table for scores in shard_start_tables for start_table in scores.tables]:
        assert start_table[MISSING_FRACTION_COLUMN].tolist() == table[MISSING_FRACTION_COLUMN].tolist()


@pytest.mark.parametrize("shard_sizes", [[13, 13, 13, 13], [14, 13, 12, 13]])
def test_shards_with_an_odd_number_of_start_dates_before_the_last_are_refused(shard_sizes) -> None:
    with pytest.raises(ValueError, match="every shard but the last"):
        sharding._check_shard_sizes([[None] * size for size in shard_sizes])


def test_shards_with_an_even_number_of_start_dates_before_the_last_are_accepted() -> None:
    sharding._check_shard_sizes([[None] * size for size in [14, 14, 12, 11]])


def test_a_shard_without_start_dates_is_refused() -> None:
    with pytest.raises(ValueError, match="holds no start date"):
        sharding._check_start_dates([["2024-01-03", "2024-01-10"], []], ["2024-01-03", "2024-01-10"])


class _FakeDocumentShard:
    def __init__(self, directory, document) -> None:
        self.directory = directory
        self.document = document


@pytest.mark.parametrize("field", ["schema_version", "oceanbench_version", "challenger", "region", "lead_days_count"])
def test_a_shard_of_another_run_is_refused(field) -> None:
    expected = {
        "schema_version": 1,
        "oceanbench_version": "1.0.0",
        "challenger": "glonet",
        "region": {"id": "global"},
        "lead_days_count": 10,
    }
    shards = [_FakeDocumentShard(Path("a"), expected), _FakeDocumentShard(Path("b"), {**expected, field: "other"})]
    with pytest.raises(ValueError, match="from another run"):
        sharding._check_shard_documents(shards, expected)
    sharding._check_shard_documents(shards[:1], expected)


class _FakeClass4Shard:
    def __init__(self, start_dates, class4_sums) -> None:
        self.start_dates = start_dates
        self.class4_last_start_date = "2024-01-10"
        self.class4_sums = class4_sums


def test_shards_whose_observations_are_all_outside_the_region_are_refused_as_one_evaluation() -> None:
    no_sums = pandas.DataFrame(columns=sharding.CLASS4_SUM_COLUMNS)
    error = "Region r does not overlap dataset observations coordinates."
    shards = [
        _FakeClass4Shard(["2024-01-03"], Class4StartSums(no_sums, False, error)),
        _FakeClass4Shard(["2024-01-10"], Class4StartSums(no_sums, False, None)),
    ]
    with pytest.raises(RegionDoesNotOverlapError, match="does not overlap"):
        sharding._merged_class4_sums(shards)


def test_shards_with_observations_in_the_region_in_one_shard_only_are_merged() -> None:
    no_sums = pandas.DataFrame(columns=sharding.CLASS4_SUM_COLUMNS)
    error = "Region r does not overlap dataset observations coordinates."
    shards = [
        _FakeClass4Shard(["2024-01-03"], Class4StartSums(no_sums, False, error)),
        _FakeClass4Shard(["2024-01-10"], Class4StartSums(no_sums, True, None)),
    ]
    assert sharding._merged_class4_sums(shards).empty
