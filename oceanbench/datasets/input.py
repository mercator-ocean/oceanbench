# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# flake8: noqa

"""
This module exposes the input datasets for OceanBench challengers to produce forecast datasets
to evaluate in the benchmark.
"""

from collections.abc import Collection
from datetime import datetime

import pandas
import xarray
from oceanbench.core import input_datasets, input_observations


def glo12_nowcasts() -> xarray.Dataset:
    """
    Open weekly GLO12 nowcasts from 2023 to 2025.

    Returns
    -------
    Dataset
        The Dataset containing GLO12 nowcasts.

    Examples
    --------
    >>> glo12_nowcasts() # doctest: +SKIP
    <xarray.Dataset> Size: 8TB
    Dimensions:    (time: 1099, latitude: 2041, longitude: 4320, depth: 50)
    Coordinates:
      * latitude   (latitude) float32 8kB -80.0 -79.92 -79.83 ... 89.83 89.92 90.0
      * longitude  (longitude) float32 17kB -180.0 -179.9 -179.8 ... 179.8 179.9
      * time       (time) datetime64[ns] 9kB 2022-12-28T12:00:00 ... 2025-12-30T1...
      * depth      (depth) float32 200B 0.494 1.541 2.646 ... 5.275e+03 5.728e+03
    Data variables:
        siconc     (time, latitude, longitude) float32 39GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sithick    (time, latitude, longitude) float32 39GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        so         (time, depth, latitude, longitude) float32 2TB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        thetao     (time, depth, latitude, longitude) float32 2TB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        uo         (time, depth, latitude, longitude) float32 2TB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        usi        (time, latitude, longitude) float32 39GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        vo         (time, depth, latitude, longitude) float32 2TB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        vsi        (time, latitude, longitude) float32 39GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        zos        (time, latitude, longitude) float32 39GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
    """

    return input_datasets.glo12_nowcasts()


def ifs_forcings() -> xarray.Dataset:
    """
    Open weekly IFS forcings from 2023 to 2025.

    Returns
    -------
    Dataset
        The Dataset containing IFS forcings.

    Examples
    --------
    >>> ifs_forcings() # doctest: +SKIP
    <xarray.Dataset> Size: 1TB
    Dimensions:             (first_day_datetime: 157, lead_day_index: 10,
                             lat: 2560, lon: 5120)
    Coordinates:
      * first_day_datetime  (first_day_datetime) datetime64[ns] 1kB 2023-01-03 .....
      * lat                 (lat) float64 20kB 89.95 89.88 89.81 ... -89.88 -89.95
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * lon                 (lon) float64 41kB 0.0 0.07031 0.1406 ... 359.9 359.9
    Data variables: (12/17)
        cp                  (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        ewss                (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        nsss                (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        skt                 (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        sohumspe            (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        somslpre            (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        ...                  ...
        sowaprec            (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        sowinu10            (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        sowinv10            (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        sp                  (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        ssr                 (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
        strd                (first_day_datetime, lead_day_index, lat, lon) float32 82GB dask.array<chunksize=(1, 1, 640, 1280), meta=np.ndarray>
    """

    return input_datasets.ifs_forcings()


def ifs_nowcasts() -> xarray.Dataset:
    """
    Open weekly IFS atmospheric nowcasts from 2024.

    There is one store per Tuesday, from January 2 to December 24, 2024.
    Each store contains the 00, 06, 12 and 18 UTC nowcasts for that Tuesday.

    Returns
    -------
    Dataset
        The Dataset containing IFS nowcasts.

    >>> ifs_nowcasts() # doctest: +SKIP
    <xarray.Dataset> Size: 164GB
    Dimensions:             (time: 208, lat: 2560, lon: 5120)
    Coordinates:
      * time                (time) datetime64[ns] 2kB 2024-01-02 ... 2024-12-24T18:00:00
      * lat                 (lat) float32 10kB 89.95 89.88 89.81 ... -89.81 -89.88 -89.95
      * lon                 (lon) float64 41kB 0.0 0.07031 0.1406 ... 359.8 359.9 359.9
    Data variables:
        cp                  (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        ewss                (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        nsss                (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        skt                 (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sohumspe            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        somslpre            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sosnowfa            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sosudolw            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sosudosw            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sotemair            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sotemhum            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sowaprec            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sowinu10            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sowinv10            (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
        sp                  (time, lat, lon) float32 11GB dask.array<chunksize=(1, 640, 1280), meta=np.ndarray>
    """

    return input_datasets.ifs_nowcasts()


def end_to_end_inputs(
    start_datetime: datetime,
    names: Collection[str] | None = None,
    history_days: int = 21,
    columns: Collection[str] | None = None,
    latest_arrival: datetime | None = None,
    archive: str = input_observations.INPUT_ARCHIVE_URL,
) -> dict[str, pandas.DataFrame | xarray.Dataset]:
    """
    Open everything that an end-to-end model may use for a forecast.

    An observation or a daily map is given when it was measured before `start_datetime` and had arrived at
    `latest_arrival`. When several versions had arrived, the last one is given.

    Parameters
    ----------
    start_datetime : datetime
        The start of the forecast, in UTC. The official starts are the 52 Wednesdays of 2024 at 00:00 UTC.
    names : Collection[str], optional
        The inputs to open, among the names below. All by default.
    history_days : int, optional
        The number of days of observations and daily maps before `start_datetime`, at least 1.
    columns : Collection[str], optional
        The columns of the tables to read. All by default. `obs_time`, `available_from`, `availability_label` and
        `source` are always returned.
    latest_arrival : datetime, optional
        The latest arrival time of an observation or a daily map, in UTC. Leave it empty for the official starts: the
        limit of the week is used. Another start needs its own limit, and has no `sea_ice` and no `weather`.
    archive : str, optional
        The folder or the https address of the input archive.

    Returns
    -------
    dict[str, DataFrame | Dataset]
        The tables, with one row per measured level or point, times in UTC and the flags of the data centre. Bad rows
        are not removed:

        - `argo`: Argo profiles
        - `other_profiles`: profiles of the other platforms
        - `drifters`: drifter temperatures
        - `sea_level`: sea level along the satellite tracks

        The lazy datasets:

        - `sea_level_maps`: gridded sea level and geostrophic currents, one map per day
        - `surface_temperature_maps`: OSTIA surface temperature and sea ice, one map per day
        - `satellite_surface_temperature_maps`: ODYSSEA surface temperature where a satellite measured, one map per day
        - `sea_ice`: the last OSI SAF sea ice map of each hemisphere, and earlier maps for the first three starts of 2024
        - `weather`: daily IFS forcings for the ten forecast days, from the Tuesday before `start_datetime`, and for at
          most six days before
        - `static_fields`: mean sea level, bathymetry and ocean masks

    Examples
    --------
    >>> inputs = end_to_end_inputs(datetime(2024, 7, 10)) # doctest: +SKIP
    >>> inputs["argo"] # doctest: +SKIP
    """

    return input_observations.end_to_end_inputs(start_datetime, names, history_days, columns, latest_arrival, archive)
