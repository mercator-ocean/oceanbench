# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Build the monthly GLORYS climatology at the observations, one zarr per day in the row order of the observations.

Contributor housekeeping, run again each time the observation store changes:

    python build_climatology.py --start 2024-01-01 --end 2025-01-04 --output-directory <directory>

It only writes to the output directory and skips the days already there. It needs a Copernicus Marine login.
"""

import argparse
from pathlib import Path

import copernicusmarine
import numcodecs
import numpy
import pandas
import xarray

from oceanbench.core.classIV_support import interpolate_class4_model_to_observations, prepare_class4_model_variable
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import Dimension, Variable
from oceanbench.core.references.observations import (
    EXPECTED_OBSERVATIONS_BASIS_VERSION,
    OBSERVATIONS_BASIS_VERSION_ATTRIBUTE,
    OBSERVED_VARIABLES,
    climatology_variable_key,
    observation_path,
)
from oceanbench.core.remote_http import open_remote_multizarr

CLIMATOLOGY_DATASET = "cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m"
MAXIMUM_DEPTH_METERS = 700
COMPRESSOR = numcodecs.Blosc("zstd", 5, numcodecs.Blosc.SHUFFLE)
ONLY_FIRST_DAY = pandas.Timestamp("2024-01-01")


def open_monthly_climatology() -> xarray.Dataset:
    return copernicusmarine.open_dataset(
        dataset_id=CLIMATOLOGY_DATASET,
        variables=["thetao", "so", "uo", "vo", "zos"],
        maximum_depth=MAXIMUM_DEPTH_METERS,
    )


def _as_forecast_of_twelve_months(monthly_climatology: xarray.Dataset) -> xarray.Dataset:
    monthly_climatology = rename_dataset_with_standard_names(monthly_climatology)
    months = monthly_climatology[Dimension.TIME.key()].dt.month.values
    return (
        monthly_climatology.rename({Dimension.TIME.key(): Dimension.LEAD_DAY_INDEX.key()})
        .assign_coords({Dimension.LEAD_DAY_INDEX.key(): months})
        .expand_dims({Dimension.FIRST_DAY_DATETIME.key(): [ONLY_FIRST_DAY.to_datetime64()]})
    )


def _middle(months: pandas.PeriodIndex) -> pandas.DatetimeIndex:
    return months.start_time + ((months + 1).start_time - months.start_time) / 2


def climatology_at_observations(
    climatology_variable: xarray.DataArray, observations: pandas.DataFrame
) -> numpy.ndarray:
    """Interpolate monthly fields to the observations: linear in time between mid-months, then as a Class IV model."""
    times = pandas.DatetimeIndex(observations[Dimension.TIME.key()])
    months = times.to_period("M")
    months_before = months - (times < _middle(months)).astype(int)
    months_after = months_before + 1
    weight_after = (times - _middle(months_before)) / (_middle(months_after) - _middle(months_before))

    def values_in(value_months: pandas.PeriodIndex) -> numpy.ndarray:
        return interpolate_class4_model_to_observations(
            climatology_variable,
            observations.assign(first_day=ONLY_FIRST_DAY, lead_day=value_months.month),
        )

    return values_in(months_before) * (1 - weight_after) + values_in(months_after) * weight_after


def _observations_of(day: pandas.Timestamp) -> pandas.DataFrame:
    observations = open_remote_multizarr([observation_path(day.to_datetime64())], decode_cf=False)
    if observations.attrs[OBSERVATIONS_BASIS_VERSION_ATTRIBUTE] != EXPECTED_OBSERVATIONS_BASIS_VERSION:
        raise ValueError(f"The observations of {day:%Y-%m-%d} have another version")
    coordinates = [Dimension.TIME, Dimension.DEPTH, Dimension.LATITUDE, Dimension.LONGITUDE]
    return observations[[name.key() for name in coordinates + OBSERVED_VARIABLES]].load().to_dataframe()


def climatology_of_days(
    monthly_climatology: xarray.Dataset, observations_by_day: dict[pandas.Timestamp, pandas.DataFrame]
) -> dict[pandas.Timestamp, xarray.Dataset]:
    observations = pandas.concat(observations_by_day, names=["day"]).reset_index("day").reset_index(drop=True)
    is_deeper = observations[Dimension.DEPTH.key()] > MAXIMUM_DEPTH_METERS
    values = pandas.DataFrame(index=observations.index)
    climatology = _as_forecast_of_twelve_months(monthly_climatology)
    for key in map(Variable.key, OBSERVED_VARIABLES):
        measured = observations[observations[key].notna() & ~is_deeper]
        prepared_climatology = prepare_class4_model_variable(climatology[key], key)
        values.loc[measured.index, climatology_variable_key(key)] = climatology_at_observations(
            prepared_climatology, measured
        )
    return {
        day: xarray.Dataset(
            {name: ("obs", day_values[name].to_numpy(dtype=numpy.float32)) for name in values},
            attrs={OBSERVATIONS_BASIS_VERSION_ATTRIBUTE: EXPECTED_OBSERVATIONS_BASIS_VERSION},
        )
        for day, day_values in values.groupby(observations["day"])
    }


def _write(day_climatology: xarray.Dataset, output_path: Path) -> None:
    partial_path = output_path.with_suffix(".zarr.partial")
    encoding = {
        name: {"compressor": COMPRESSOR, "chunks": variable.shape}
        for name, variable in day_climatology.data_vars.items()
    }
    day_climatology.to_zarr(partial_path, mode="w", encoding=encoding, consolidated=True, zarr_format=2)
    partial_path.rename(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, help="first observation day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last observation day, YYYY-MM-DD, included")
    parser.add_argument("--output-directory", required=True, type=Path)
    arguments = parser.parse_args()

    output_paths = {
        day: arguments.output_directory / f"{day:%Y%m%d}.zarr"
        for day in pandas.date_range(arguments.start, arguments.end)
    }
    missing_days = pandas.DatetimeIndex([day for day, path in output_paths.items() if not path.exists()])
    monthly_climatology = open_monthly_climatology()
    for _, days in missing_days.groupby(missing_days.to_period("M")).items():
        for day, day_climatology in climatology_of_days(
            monthly_climatology, {day: _observations_of(day) for day in days}
        ).items():
            _write(day_climatology, output_paths[day])
            print(f"{day:%Y-%m-%d}", flush=True)


if __name__ == "__main__":
    main()
