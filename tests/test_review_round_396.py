# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import datetime

import pytest

from oceanbench.core import metrics
from oceanbench.core.references import observations
from oceanbench.core.regions import RegionDoesNotOverlapError


def _outside(*_):
    raise RegionDoesNotOverlapError("outside")


def test_a_shard_without_observations_in_the_region_adds_no_sums(monkeypatch):
    monkeypatch.setattr(metrics, "subset_dataset_to_region", _outside)
    assert list(metrics._start_observations_in_region(iter([1, 2]), "r", raise_if_none_overlaps=False)) == []
    with pytest.raises(RegionDoesNotOverlapError):
        list(metrics._start_observations_in_region(iter([1, 2]), "r"))


def test_a_shard_accepts_start_dates_at_noon_on_the_last_start_date(monkeypatch):
    import numpy
    import xarray

    from oceanbench.core.dataset_utils import Dimension

    first_days = numpy.array(["2023-01-04T12:00", "2023-01-11T12:00"], dtype="datetime64[ns]")
    challenger = xarray.Dataset(
        coords={Dimension.FIRST_DAY_DATETIME.key(): first_days, Dimension.LEAD_DAY_INDEX.key(): numpy.arange(3)}
    )
    monkeypatch.setattr(observations, "_require_available_observations", lambda _: None)
    monkeypatch.setattr(observations, "_observations", lambda *arguments: arguments)
    starts = list(observations.observations_by_start(challenger, datetime.date(2023, 1, 11)))
    assert len(starts) == 2
    with pytest.raises(ValueError):
        list(observations.observations_by_start(challenger, datetime.date(2023, 1, 10)))


def test_challenger_https_reads_retry_like_the_reference_reads():
    import fsspec

    import oceanbench.core.evaluate  # noqa: F401
    from oceanbench.core.remote_http import RetryingHTTPFileSystem

    assert isinstance(fsspec.filesystem("https"), RetryingHTTPFileSystem)
