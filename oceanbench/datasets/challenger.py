# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

# flake8: noqa

"""
This module exposes the challenger datasets evaluated in the benchmark.
"""

from datetime import datetime

import xarray

from oceanbench.core import challenger_datasets


def glo12(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLO12 challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLO12 forecasts.

    Examples
    --------
    >>> glo12() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 4TB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 50,
                             latitude: 2041, longitude: 4320)
    Coordinates:
      * depth               (depth) float32 200B 0.494 1.541 ... 5.275e+03 5.728e+03
      * latitude            (latitude) float32 8kB -80.0 -79.92 ... 89.92 90.0
      * longitude           (longitude) float32 17kB -180.0 -179.9 ... 179.8 179.9
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 2041, 4320), meta=np.ndarray>
    """

    return challenger_datasets.glo12(first_day_datetimes)


def glo12_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLO12 challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLO12 forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> glo12_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 26GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 50,
                                          latitude: 170, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 200B 0.494 ... 5.728e+03
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               (first_day_datetime) datetime64[...] 416B ...
      * latitude                         (latitude) float64 1kB -79.5 -78.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 127MB dask.array<chunksize=(1, 1, 170, 360), meta=np.ndarray>
    """

    return challenger_datasets.glo12_1_degree(first_day_datetimes)


def glo36v1(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLO36V1 challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLO36V1 forecasts.

    Examples
    --------
    >>> glo36v1() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 3TB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 7, depth: 50,
                             latitude: 2041, longitude: 4320)
    Coordinates:
      * depth               (depth) float32 200B 0.494 1.541 ... 5.275e+03 5.728e+03
      * latitude            (latitude) float32 8kB -80.0 -79.92 ... 89.92 90.0
      * lead_day_index      (lead_day_index) int64 56B 0 1 2 3 4 5 6
      * longitude           (longitude) float32 17kB -180.0 -179.9 ... 179.8 179.9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2023-01-04 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 642GB dask.array<chunksize=(1, 1, 7, 256, 540), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 642GB dask.array<chunksize=(1, 1, 7, 256, 540), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 642GB dask.array<chunksize=(1, 1, 7, 256, 540), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 642GB dask.array<chunksize=(1, 1, 7, 256, 540), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 13GB dask.array<chunksize=(1, 1, 256, 1080), meta=np.ndarray>
    """

    return challenger_datasets.glo36v1(first_day_datetimes)


def glonet(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLONET challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLONET forecasts.

    Examples
    --------
    >>> glonet() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 342GB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 21,
                             latitude: 672, longitude: 1440)
    Coordinates:
      * depth               (depth) float32 84B 0.494 47.37 ... 4.833e+03 5.275e+03
      * latitude            (latitude) float64 5kB -78.0 -77.75 -77.5 ... 89.5 89.75
      * longitude           (longitude) float64 12kB -180.0 -179.8 ... 179.5 179.8
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 85GB dask.array<chunksize=(1, 2, 3, 168, 360), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 85GB dask.array<chunksize=(1, 2, 3, 168, 360), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 85GB dask.array<chunksize=(1, 2, 3, 168, 360), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 85GB dask.array<chunksize=(1, 2, 3, 168, 360), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float64 4GB dask.array<chunksize=(1, 2, 168, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        area:                     Global
        challenger:               glonet
        contact:                  glonet@mercator-ocean.eu
        forecast_reference_time:  2024-01-02
        institution:              Mercator Ocean International
        references:               www.edito.eu
        source:                   MOI GLONET
        title:                    Daily mean fields from GLONET 1/4 degree resolu...
    """

    return challenger_datasets.glonet(first_day_datetimes)


def glonet_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLONET challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLONET forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> glonet_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 21GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 21,
                                          latitude: 168, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 84B 0.494 ... 5.275e+03
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               (first_day_datetime) datetime64[...] 416B ...
      * latitude                         (latitude) float64 1kB -77.5 -76.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 5GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 5GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 5GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 5GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float64 252MB dask.array<chunksize=(1, 2, 168, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        area:                     Global
        challenger:               glonet
        contact:                  glonet@mercator-ocean.eu
        forecast_reference_time:  2024-01-02
        institution:              Mercator Ocean International
        references:               www.edito.eu
        source:                   MOI GLONET
        title:                    Daily mean fields from GLONET 1/4 degree resolu...
    """

    return challenger_datasets.glonet_1_degree(first_day_datetimes)


def xihe(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the XiHe challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing XiHe forecasts.

    Examples
    --------
    >>> xihe() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 2TB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 23,
                             latitude: 2041, longitude: 4320)
    Coordinates:
      * depth               (depth) float32 92B 0.494 2.646 5.078 ... 541.1 643.6
      * latitude            (latitude) float32 8kB -80.0 -79.92 ... 89.92 90.0
      * longitude           (longitude) float32 17kB -180.0 -179.9 ... 179.8 179.9
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 2041, 4320), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        challenger:               xihe
        forecast_reference_time:  2024-01-02
    """

    return challenger_datasets.xihe(first_day_datetimes)


def xihe_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the XiHe challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing XiHe forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> xihe_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 12GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 23,
                                          latitude: 170, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 92B 0.494 2.646 ... 643.6
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               (first_day_datetime) datetime64[...] 416B ...
      * latitude                         (latitude) float64 1kB -79.5 -78.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 127MB dask.array<chunksize=(1, 1, 170, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        challenger:               xihe
        forecast_reference_time:  2024-01-02
    """

    return challenger_datasets.xihe_1_degree(first_day_datetimes)


def wenhai(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the WenHai challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing WenHai forecasts.

    Examples
    --------
    >>> wenhai() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 2TB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 23,
                             latitude: 2041, longitude: 4320)
    Coordinates:
      * depth               (depth) float32 92B 0.494 2.646 5.078 ... 541.1 643.6
      * latitude            (latitude) float32 8kB -80.0 -79.92 ... 89.92 90.0
      * longitude           (longitude) float32 17kB -180.0 -179.9 ... 179.8 179.9
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 422GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 2041, 4320), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        challenger:               wenhai
        forecast_reference_time:  2024-01-02
    """

    return challenger_datasets.wenhai(first_day_datetimes)


def wenhai_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the WenHai challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing WenHai forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> wenhai_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 12GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 23,
                                          latitude: 170, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 92B 0.494 2.646 ... 643.6
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               (first_day_datetime) datetime64[...] 416B ...
      * latitude                         (latitude) float64 1kB -79.5 -78.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 127MB dask.array<chunksize=(1, 1, 170, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        challenger:               wenhai
        forecast_reference_time:  2024-01-02
    """

    return challenger_datasets.wenhai_1_degree(first_day_datetimes)


def langya(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the LangYa challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing LangYa forecasts.

    Examples
    --------
    >>> langya() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 2TB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 7, depth: 32,
                             latitude: 2041, longitude: 4320)
    Coordinates:
      * depth               (depth) float32 128B 0.494 1.541 2.646 ... 453.9 541.1
      * latitude            (latitude) float64 16kB -80.0 -79.92 ... 89.92 90.0
      * longitude           (longitude) float64 35kB -180.0 -179.9 ... 179.8 179.9
      * lead_day_index      (lead_day_index) int64 56B 0 1 2 3 4 5 6
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 411GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 411GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 411GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 411GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 13GB dask.array<chunksize=(1, 1, 2041, 4320), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        challenger:               langya
        forecast_reference_time:  2024-01-02
    """

    return challenger_datasets.langya(first_day_datetimes)


def langya_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the LangYa challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing LangYa forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> langya_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 11GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 7, depth: 32,
                                          latitude: 170, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 128B 0.494 1.541 ... 541.1
      * lead_day_index                   (lead_day_index) int64 56B 0 1 2 3 4 5 6
      * first_day_datetime               (first_day_datetime) datetime64[...] 416B ...
      * latitude                         (latitude) float64 1kB -79.5 -78.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 89MB dask.array<chunksize=(1, 1, 170, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        challenger:               langya
        forecast_reference_time:  2024-01-02
    """

    return challenger_datasets.langya_1_degree(first_day_datetimes)


def glo12_persistence(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLO12 persistence baseline challenger dataset.

    Repeats the GLO12 nowcast for every lead day. Any useful forecast should beat it.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLO12 persistence baseline forecasts.

    Examples
    --------
    >>> glo12_persistence() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 4TB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 50,
                             latitude: 2041, longitude: 4320)
    Coordinates:
      * depth               (depth) float32 200B 0.494 1.541 ... 5.275e+03 5.728e+03
      * latitude            (latitude) float32 8kB -80.0 -79.92 ... 89.92 90.0
      * longitude           (longitude) float32 17kB -180.0 -179.9 ... 179.8 179.9
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 917GB dask.array<chunksize=(1, 1, 1, 2041, 4320), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 2041, 4320), meta=np.ndarray>
    Attributes: (12/13)
        Conventions:                CF-1.8
        NCO:                        netCDF Operators version 4.9.7 (Homepage = ht...
        area:                       Global
        contact:                    https://marine.copernicus.eu/contact
        credit:                     E.U. Copernicus Marine Service Information (C...
        history:                    Mon Mar 31 11:20:47 2025: ncks -A /data/rd_ex...
        ...                         ...
        institution:                Mercator Ocean International
        licence:                    http://marine.copernicus.eu/services-portfoli...
        producer:                   CMEMS - Global Monitoring and Forecasting Centre
        references:                 http://marine.copernicus.eu
        source:                     MOI GLO12
        title:                      daily mean fields from Global Ocean Physics A...
    """

    return challenger_datasets.glo12_persistence(first_day_datetimes)


def glo12_persistence_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLO12 persistence baseline challenger dataset interpolated to 1 degree.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLO12 persistence baseline forecasts interpolated to 1
        degree resolution.

    Examples
    --------
    >>> glo12_persistence_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 26GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 50,
                                          latitude: 170, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 200B 0.494 ... 5.728e+03
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               (first_day_datetime) datetime64[...] 416B ...
      * latitude                         (latitude) float64 1kB -79.5 -78.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 6GB dask.array<chunksize=(1, 1, 1, 170, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 127MB dask.array<chunksize=(1, 1, 170, 360), meta=np.ndarray>
    Attributes: (12/13)
        Conventions:                CF-1.8
        NCO:                        netCDF Operators version 4.9.7 (Homepage = ht...
        area:                       Global
        contact:                    https://marine.copernicus.eu/contact
        credit:                     E.U. Copernicus Marine Service Information (C...
        history:                    Mon Mar 31 11:20:47 2025: ncks -A /data/rd_ex...
        ...                         ...
        institution:                Mercator Ocean International
        licence:                    http://marine.copernicus.eu/services-portfoli...
        producer:                   CMEMS - Global Monitoring and Forecasting Centre
        references:                 http://marine.copernicus.eu
        source:                     MOI GLO12
        title:                      daily mean fields from Global Ocean Physics A...
    """

    return challenger_datasets.glo12_persistence_1_degree(first_day_datetimes)


def hclimrep(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the HClimRep challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing HClimRep forecasts.

    Examples
    --------
    >>> hclimrep() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 74GB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 9,
                             latitude: 672, longitude: 1440)
    Coordinates:
      * depth               (depth) float64 72B 0.494 47.37 92.33 ... 453.9 541.1
      * latitude            (latitude) float64 5kB -78.0 -77.75 -77.5 ... 89.5 89.75
      * longitude           (longitude) float64 12kB -180.0 -179.8 ... 179.5 179.8
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  ...
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 18GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 2GB dask.array<chunksize=(1, 1, 672, 1440), meta=np.ndarray>
    Attributes:
        oceanbench_reference_depth_grid_rounding_decimals:  3
        oceanbench_reference_target_depths_m:               [0.494, 47.374, 92.32...
        source:                                             WeatherGenerator infe...
        title:                                              WeatherGenerator GLOR...
    """

    return challenger_datasets.hclimrep(first_day_datetimes)


def hclimrep_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the HClimRep challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing HClimRep forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> hclimrep_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 5GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 9,
                                          latitude: 168, longitude: 360)
    Coordinates:
      * depth                            (depth) float64 72B 0.494 47.37 ... 541.1
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               ...
      * latitude                         (latitude) float64 1kB -77.5 -76.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 1GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 1GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 1GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 1GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 126MB dask.array<chunksize=(1, 1, 168, 360), meta=np.ndarray>
    Attributes:
        oceanbench_reference_depth_grid_rounding_decimals:  3
        oceanbench_reference_target_depths_m:               [0.494, 47.374, 92.32...
        source:                                             WeatherGenerator infe...
        title:                                              WeatherGenerator GLOR...
    """

    return challenger_datasets.hclimrep_1_degree(first_day_datetimes)


def njord(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the Njord challenger dataset (ensemble mean of 20 members).

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing Njord ensemble-mean forecasts.

    Examples
    --------
    >>> njord() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 101GB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 6,
                             latitude: 672, longitude: 1440)
    Coordinates:
      * depth               (depth) float64 48B 0.494 47.37 92.33 222.5 318.1 541.1
      * latitude            (latitude) float64 5kB -78.0 -77.75 -77.5 ... 89.5 89.75
      * longitude           (longitude) float64 12kB -180.0 -179.8 ... 179.5 179.8
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  (first_day_datetime) datetime64[...] 416B 2024-01-03 ....
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 24GB dask.array<chunksize=(1, 2, 3, 160, 360), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 24GB dask.array<chunksize=(1, 2, 3, 160, 360), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 24GB dask.array<chunksize=(1, 2, 3, 160, 360), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 24GB dask.array<chunksize=(1, 2, 3, 160, 360), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float64 4GB dask.array<chunksize=(1, 2, 160, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        area:                     Global
        challenger:               njord
        forecast_reference_time:  2024-01-02
        references:               https://huggingface.co/datasets/deinal/njord-fo...
        source:                   Njord ensemble mean of 20 members, GLO12 nowcas...
        title:                    Daily mean fields from Njord 1/4 degree resolut...
    """

    return challenger_datasets.njord(first_day_datetimes)


def njord_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the Njord challenger dataset (ensemble mean of 20 members) interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing Njord ensemble-mean forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> njord_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 6GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 6,
                                          latitude: 168, longitude: 360)
    Coordinates:
      * depth                            (depth) float64 48B 0.494 47.37 ... 541.1
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               ...
      * latitude                         (latitude) float64 1kB -77.5 -76.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 2GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 2GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 2GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float64 2GB dask.array<chunksize=(1, 2, 1, 168, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float64 252MB dask.array<chunksize=(1, 2, 168, 360), meta=np.ndarray>
    Attributes:
        Conventions:              CF-1.8
        area:                     Global
        challenger:               njord
        forecast_reference_time:  2024-01-02
        references:               https://huggingface.co/datasets/deinal/njord-fo...
        source:                   Njord ensemble mean of 20 members, GLO12 nowcas...
        title:                    Daily mean fields from Njord 1/4 degree resolut...
    """

    return challenger_datasets.njord_1_degree(first_day_datetimes)


def nextgen_y23_r10(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the Y23 challenger dataset, r10 (test branch only), 10 lead days per start.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing the Y23 forecasts.
    """

    return challenger_datasets.nextgen_y23_r10(first_day_datetimes)


def glonet3(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLONET 3 challenger dataset.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLONET 3 forecasts.

    Examples
    --------
    >>> glonet3() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 171GB
    Dimensions:             (first_day_datetime: 52, lead_day_index: 10, depth: 21,
                             latitude: 672, longitude: 1440)
    Coordinates:
      * depth               (depth) float32 84B 0.494 9.57 15.81 ... 643.6 763.3
      * latitude            (latitude) float64 5kB -78.0 -77.75 -77.5 ... 89.5 89.75
      * longitude           (longitude) float64 12kB -180.0 -179.8 ... 179.5 179.8
      * lead_day_index      (lead_day_index) int64 80B 0 1 2 3 4 5 6 7 8 9
      * first_day_datetime  ...
    Data variables:
        so                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 42GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        thetao              (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 42GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        uo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 42GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        vo                  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 42GB dask.array<chunksize=(1, 1, 1, 672, 1440), meta=np.ndarray>
        zos                 (first_day_datetime, lead_day_index, latitude, longitude) float32 2GB dask.array<chunksize=(1, 1, 672, 1440), meta=np.ndarray>
    Attributes:
        ...
    """

    return challenger_datasets.glonet3(first_day_datetimes)


def glonet3_1_degree(first_day_datetimes: list[datetime] | None = None) -> xarray.Dataset:
    """
    Open the GLONET 3 challenger dataset interpolated to the 1 degree resolution.

    Parameters
    ----------
    first_day_datetimes : list[datetime], optional
        Forecast start dates to open, all benchmark start dates by default.

    Returns
    -------
    Dataset
        The Dataset containing GLONET 3 forecasts interpolated to 1 degree resolution.

    Examples
    --------
    >>> glonet3_1_degree() # doctest: +ELLIPSIS
    <xarray.Dataset> Size: 11GB
    Dimensions:                          (first_day_datetime: 52,
                                          lead_day_index: 10, depth: 21,
                                          latitude: 168, longitude: 360)
    Coordinates:
      * depth                            (depth) float32 84B 0.494 9.57 ... 763.3
      * lead_day_index                   (lead_day_index) int64 80B 0 1 2 ... 7 8 9
      * first_day_datetime               ...
      * latitude                         (latitude) float64 1kB -77.5 -76.5 ... 89.5
      * longitude                        (longitude) float64 3kB -179.5 ... 179.5
    Data variables:
        sea_water_salinity               (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        sea_water_potential_temperature  (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        eastward_sea_water_velocity      (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        northward_sea_water_velocity     (first_day_datetime, lead_day_index, depth, latitude, longitude) float32 3GB dask.array<chunksize=(1, 1, 1, 168, 360), meta=np.ndarray>
        sea_surface_height_above_geoid   (first_day_datetime, lead_day_index, latitude, longitude) float32 126MB dask.array<chunksize=(1, 1, 168, 360), meta=np.ndarray>
    Attributes:
        ...
    """

    return challenger_datasets.glonet3_1_degree(first_day_datetimes)
