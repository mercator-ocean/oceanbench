# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pandas
import pytest

from oceanbench.core import classIV
from oceanbench.core.classIV import (
    class4_rmsd_and_sums,
    class4_rmsd_and_sums_by_start,
)
from oceanbench.core.classIV_matchups import Class4Matchups
from oceanbench.core.dataset_utils import Dimension, Variable
from tests import synthetic_class4
from tests.test_classiv_matchups import table_of

_SEA_SURFACE_HEIGHT_KEY = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
_TEMPERATURE_KEY = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
_SALINITY_KEY = Variable.SEA_WATER_SALINITY.key()

_BLOCKS = [
    (_SEA_SURFACE_HEIGHT_KEY, "surface"),
    (_TEMPERATURE_KEY, "surface"),
    (_TEMPERATURE_KEY, "5-100m"),
    (_SALINITY_KEY, "0-5m"),
    (_SALINITY_KEY, "100-300m"),
]
_START_DATES = ["2024-01-03", "2024-01-10", "2024-01-17"]
_LEAD_DAYS = [0, 1, 2]
_ROWS_PER_BLOCK = 40


def _table(sorted_by_start: bool) -> pandas.DataFrame:
    """A match-up table as Class IV writes it: one variable after the other, the rows of each shuffled."""
    generator = numpy.random.default_rng(11)
    frame = pandas.DataFrame(
        [
            (variable, depth_bin, lead_day, pandas.Timestamp(start_date))
            for start_date in _START_DATES
            for lead_day in _LEAD_DAYS
            for variable, depth_bin in _BLOCKS
            for _ in range(_ROWS_PER_BLOCK)
        ],
        columns=["variable", "depth_bin", "lead_day", "first_day"],
    )
    frame["observation_value"] = generator.normal(0.0, 1.0, len(frame))
    frame["model_value"] = frame["observation_value"] + generator.normal(0.1, 0.2, len(frame))
    frame = frame.sample(frac=1.0, random_state=11).reset_index(drop=True)
    frame.loc[frame.sample(frac=0.1, random_state=2).index, "model_value"] = numpy.nan
    variables = [_SEA_SURFACE_HEIGHT_KEY, _TEMPERATURE_KEY, _SALINITY_KEY]
    parts = [frame[frame["variable"] == variable] for variable in variables]
    if sorted_by_start:
        parts = [part.sort_values("first_day", kind="stable") for part in parts]
    return pandas.concat(parts, ignore_index=True)


def _on_disk(table: pandas.DataFrame) -> Class4Matchups:
    matchups = Class4Matchups.on_disk()
    for variable, rows in table.groupby("variable", sort=False):
        matchups.add(variable, rows)
    return matchups


@pytest.mark.parametrize("sorted_by_start", [True, False])
def test_matchups_on_disk_read_back_the_parts_of_the_table(sorted_by_start) -> None:
    table = _table(sorted_by_start)
    in_memory, on_disk = Class4Matchups.in_memory(table), _on_disk(table)

    assert len(on_disk) == len(table)
    assert on_disk.variables() == in_memory.variables()
    assert on_disk.first_days() == in_memory.first_days()
    for variable in in_memory.variables():
        assert on_disk.lead_days(variable) == in_memory.lead_days(variable)
        for lead_day in in_memory.lead_days(variable):
            for first_day in [None, *in_memory.first_days()]:
                pandas.testing.assert_frame_equal(
                    on_disk.part(variable, lead_day, first_day),
                    in_memory.part(variable, lead_day, first_day).reset_index(drop=True),
                    check_exact=True,
                )


def test_matchups_on_disk_are_removed_with_their_object() -> None:
    on_disk = _on_disk(_table(True))
    directory = on_disk._directory
    assert any(directory.iterdir())

    del on_disk

    assert not directory.exists()


def _class4_arguments_sorted_by_start() -> tuple:
    observations = synthetic_class4.observations_dataset()
    order = numpy.argsort(observations[Dimension.FIRST_DAY_DATETIME.key()].values, kind="stable")
    return (
        synthetic_class4.challenger_dataset(),
        observations.isel({observations[Dimension.TIME.key()].dims[0]: order}),
        synthetic_class4.ocean_mask(),
        synthetic_class4.VARIABLES,
    )


def _matchups_on_disk() -> Class4Matchups:
    return Class4Matchups.on_disk([variable.key() for variable in synthetic_class4.VARIABLES])


def test_class4_one_start_at_a_time_gives_the_table_and_matchups_of_all_starts_at_once(monkeypatch) -> None:
    arguments = _class4_arguments_sorted_by_start()
    matchups_by_start, matchups_by_variable = _matchups_on_disk(), _matchups_on_disk()
    table_by_start, _ = class4_rmsd_and_sums(*arguments, keep_sums=False, matchups=matchups_by_start)
    monkeypatch.setattr(classIV, "_start_observation_slices", lambda observations: None)
    class4_rmsd_and_sums(*arguments, keep_sums=False, matchups=matchups_by_variable)

    assert len(matchups_by_start._files) > 0 and not matchups_by_start._in_memory
    table = class4_rmsd_and_sums(*arguments, keep_sums=False)[0]
    pandas.testing.assert_frame_equal(table_by_start, table, check_exact=False, rtol=1e-12)
    pandas.testing.assert_frame_equal(table_of(matchups_by_start), table_of(matchups_by_variable), check_exact=True)


def test_class4_given_the_observations_one_start_at_a_time_gives_the_table_and_matchups_of_all_starts() -> None:
    challenger, observations, mask, variables = _class4_arguments_sorted_by_start()
    start_observations = (
        observations.isel({observations[Dimension.TIME.key()].dims[0]: start_slice})
        for start_slice in classIV._start_observation_slices(observations)
    )
    matchups, matchups_by_start = _matchups_on_disk(), _matchups_on_disk()
    table, _ = class4_rmsd_and_sums(challenger, observations, mask, variables, keep_sums=False, matchups=matchups)
    table_by_start, _ = class4_rmsd_and_sums_by_start(
        challenger, start_observations, mask, variables, keep_sums=False, matchups=matchups_by_start
    )

    pandas.testing.assert_frame_equal(table_by_start, table, check_exact=True)
    pandas.testing.assert_frame_equal(table_of(matchups_by_start), table_of(matchups), check_exact=True)


def test_matchups_added_out_of_start_date_order_after_parts_on_disk_are_refused() -> None:
    table = _table(True)
    first_days = sorted(table["first_day"].unique())
    on_disk = Class4Matchups.on_disk()
    on_disk.add(_SEA_SURFACE_HEIGHT_KEY, table[table["first_day"] == first_days[1]])

    with pytest.raises(ValueError):
        on_disk.add(_SEA_SURFACE_HEIGHT_KEY, table[table["first_day"] == first_days[0]])
