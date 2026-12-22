# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from datetime import datetime

import numpy
import xarray

from oceanbench.core import challenger_datasets


def test_njord_starts_at_the_first_row_with_data(monkeypatch):
    latitude = numpy.arange(-80.0, 90.0, 0.25)
    stored_forecasts = xarray.Dataset(coords={"latitude": latitude})
    monkeypatch.setattr(
        challenger_datasets,
        "_open_multizarr_forecasts_as_challenger_dataset",
        lambda *_args, **_kwargs: stored_forecasts,
    )

    njord = challenger_datasets.njord()

    assert njord.sizes["latitude"] == 672
    assert float(njord.latitude[0]) == -78.0
    assert float(njord.latitude[-1]) == 89.75


def test_njord_reads_the_public_stores():
    path = challenger_datasets._njord_dataset_path(datetime(2024, 1, 3))

    assert path.endswith("/public/ml-forecast-outputs/njord/v1/20240103.zarr")
