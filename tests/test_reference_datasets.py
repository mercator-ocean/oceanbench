# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import numpy
import pytest
import xarray

import oceanbench
from oceanbench.core import metrics as core_metrics
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.references import glo12, glorys

FIRST_DAYS = [numpy.datetime64("2023-01-04", "ns"), numpy.datetime64("2023-01-11", "ns")]
TWELFTH_DEGREE_COORDINATES = {
    Dimension.DEPTH.key(): [0.494025],
    Dimension.LATITUDE.key(): 10 + numpy.arange(3) / 12,
    Dimension.LONGITUDE.key(): 10 + numpy.arange(3) / 12,
}

comparisons_to_a_reference = pytest.mark.parametrize(
    "rmsd_compared_to_the_reference",
    [
        oceanbench.metrics.rmsd_of_variables_compared_to_glorys_reanalysis,
        oceanbench.metrics.rmsd_of_variables_compared_to_glo12_analysis,
    ],
)


def _ocean_equal_to_the_day_of_the_month(day: numpy.datetime64, time_coordinates: dict) -> xarray.Dataset:
    coordinates = time_coordinates | TWELFTH_DEGREE_COORDINATES
    day_of_the_month = float(day.astype("datetime64[D]").item().day)
    field = xarray.DataArray(day_of_the_month, coords=coordinates, dims=list(coordinates))
    return xarray.Dataset({variable.key(): field for variable in Variable})


def _challenger_equal_to_its_reference(first_day: numpy.datetime64) -> xarray.Dataset:
    return _ocean_equal_to_the_day_of_the_month(
        first_day, {Dimension.FIRST_DAY_DATETIME.key(): [first_day], Dimension.LEAD_DAY_INDEX.key(): [0]}
    )


def _temperature_difference(challenger_dataset: xarray.Dataset, reference_dataset: xarray.Dataset, **_options) -> float:
    temperature = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
    return float(challenger_dataset[temperature].mean() - reference_dataset[temperature].mean())


@pytest.fixture
def opened_days(monkeypatch) -> list[str]:
    opened_days = []

    def fake_open_dataset(*, variables, start_datetime, **_options) -> xarray.Dataset:
        opened_days.append(start_datetime)
        day = numpy.datetime64(start_datetime, "ns")
        return _ocean_equal_to_the_day_of_the_month(day, {Dimension.TIME.key(): [day]})[variables]

    monkeypatch.setattr("copernicusmarine.open_dataset", fake_open_dataset)
    monkeypatch.setattr(core_metrics, "rmsd", _temperature_difference)
    return opened_days


@comparisons_to_a_reference
def test_each_challenger_of_a_session_is_compared_with_its_own_reference(
    opened_days, monkeypatch, rmsd_compared_to_the_reference
) -> None:
    # Python can give a new challenger the identity of a freed one, at random. Here it always does.
    for reference_module in (glorys, glo12):
        monkeypatch.setattr(reference_module, "id", lambda _dataset: 0, raising=False)

    differences = [
        rmsd_compared_to_the_reference(_challenger_equal_to_its_reference(first_day)) for first_day in FIRST_DAYS
    ]

    assert differences == [0.0, 0.0]


@comparisons_to_a_reference
def test_the_metrics_of_one_challenger_open_its_reference_once(opened_days, rmsd_compared_to_the_reference) -> None:
    challenger = _challenger_equal_to_its_reference(FIRST_DAYS[0])

    rmsd_compared_to_the_reference(challenger)
    opened_days_count = len(opened_days)
    rmsd_compared_to_the_reference(challenger)

    assert opened_days_count > 0
    assert len(opened_days) == opened_days_count
