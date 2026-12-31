# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import importlib.util
from pathlib import Path

import numpy
import pandas
import pytest
import xarray

from oceanbench.core import classIV_support
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.references.observations import OBSERVED_VARIABLES, climatology_variable_key

BUILDER_PATH = Path(__file__).parents[1] / "helper_scripts" / "observations2024_v2" / "build_climatology.py"
SEA_LEVEL_KEY = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
STANDARD_NAMES = {
    "zos": SEA_LEVEL_KEY,
    "thetao": Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key(),
    "so": Variable.SEA_WATER_SALINITY.key(),
    "uo": Variable.EASTWARD_SEA_WATER_VELOCITY.key(),
    "vo": Variable.NORTHWARD_SEA_WATER_VELOCITY.key(),
}
LATITUDES = numpy.arange(-10, 10.01, 0.25)
LONGITUDES = numpy.arange(20, 40.01, 0.25)
DEPTHS = numpy.array([0.5, 100.0, 700.0])


def _builder():
    specification = importlib.util.spec_from_file_location("build_climatology", BUILDER_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _monthly_climatology() -> xarray.Dataset:
    months = xarray.DataArray(pandas.date_range("1993-01-01", periods=12, freq="MS"), dims="time")
    coordinates = {"time": months, "depth": DEPTHS, "latitude": LATITUDES, "longitude": LONGITUDES}
    fields = xarray.Dataset(coords=coordinates)
    field = (fields.time.dt.month + 0.01 * fields.depth + 0.1 * fields.latitude + 0.2 * fields.longitude).transpose(
        "time", "depth", "latitude", "longitude"
    )
    return fields.assign(
        {
            name: (field.isel(depth=0, drop=True) if name == "zos" else field).assign_attrs(standard_name=standard_name)
            for name, standard_name in STANDARD_NAMES.items()
        }
    )


def _observations(times: list[str]) -> pandas.DataFrame:
    return pandas.DataFrame(
        {
            Dimension.TIME.key(): times,
            Dimension.DEPTH.key(): 50.0,
            Dimension.LATITUDE.key(): 3.1,
            Dimension.LONGITUDE.key(): 30.3,
            **{variable.key(): 1.0 for variable in OBSERVED_VARIABLES},
        }
    )


def test_the_climatology_is_interpolated_to_the_time_and_place_of_each_observation(monkeypatch) -> None:
    mean_dynamic_topography = xarray.DataArray(
        numpy.full((len(LATITUDES), len(LONGITUDES)), 0.5),
        coords={Dimension.LATITUDE.key(): LATITUDES, Dimension.LONGITUDE.key(): LONGITUDES},
    )
    monkeypatch.setattr(classIV_support, "load_mean_dynamic_topography", lambda _resolution: mean_dynamic_topography)
    monkeypatch.setattr(classIV_support, "REANALYSIS_MEAN_SEA_SURFACE_HEIGHT_SHIFT", 0.0)
    middle_of_march, day = pandas.Timestamp("2024-03-16T12:00"), pandas.Timestamp("2024-01-01")
    observations = _observations([str(middle_of_march), "2024-01-01T00:00:00", "2024-04-01T00:00:00"])
    observations.loc[1, Variable.SEA_WATER_SALINITY.key()] = numpy.nan
    deep_observations = _observations(["2024-03-16T12:00:00"]).assign(**{Dimension.DEPTH.key(): 900.0})

    climatology = _builder().climatology_of_days(
        _monthly_climatology(), {day: observations, day + pandas.Timedelta(days=1): deep_observations}
    )

    at_position = 0.1 * 3.1 + 0.2 * 30.3
    in_time = numpy.array([3, 12 + 15.5 / 31 * (1 - 12), 3 + 15.5 / 30.5])
    temperature = climatology[day][climatology_variable_key(Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key())]
    salinity = climatology[day][climatology_variable_key(Variable.SEA_WATER_SALINITY.key())]
    sea_level = climatology[day][climatology_variable_key(SEA_LEVEL_KEY)]
    assert temperature.values == pytest.approx(in_time + 0.01 * 50 + at_position, rel=1e-6)
    assert numpy.isnan(salinity.values).tolist() == [False, True, False]
    assert sea_level.values == pytest.approx(in_time + 0.01 * DEPTHS[0] + at_position - 0.5, rel=1e-6)
    deep_climatology = climatology[day + pandas.Timedelta(days=1)]
    assert numpy.isnan(deep_climatology[temperature.name].values).all()
