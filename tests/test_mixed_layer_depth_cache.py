# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import tempfile

import dask.array
import numpy
import pytest
import xarray

from oceanbench.core import mixed_layer_depth_cache
from oceanbench.core.dataset_utils import Dimension, Variable

MLD = Variable.MIXED_LAYER_DEPTH.key()


def _mixed_layer_depth_dataset(values: numpy.ndarray, chunks=(1, 1, -1, -1)) -> xarray.Dataset:
    first_days = numpy.array(["2023-01-04", "2023-01-11"], dtype="datetime64[ns]")
    return xarray.Dataset(
        {
            MLD: (
                (Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key(), "latitude", "longitude"),
                dask.array.from_array(values, chunks=chunks),
            )
        },
        coords={
            Dimension.FIRST_DAY_DATETIME.key(): first_days,
            Dimension.LEAD_DAY_INDEX.key(): numpy.arange(10),
            "latitude": numpy.arange(3.0),
            "longitude": numpy.arange(4.0),
        },
    )


def _reference_values() -> numpy.ndarray:
    random = numpy.random.default_rng(0)
    by_date = random.random((17, 3, 4)).astype("float32")
    by_date[0, 0, 0] = numpy.nan
    return numpy.stack([by_date[0:10], by_date[7:17]])


@pytest.fixture
def spill_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "spill"))
    monkeypatch.delenv("OCEANBENCH_MIXED_LAYER_DEPTH_REUSE", raising=False)
    monkeypatch.setattr(mixed_layer_depth_cache, "_file_system_type", lambda path: "ext4")
    return tmp_path / "spill"


def test_reference_from_the_cache_is_identical_and_computed_once_per_valid_date(spill_directory):
    values = _reference_values()
    calls = []

    def compute(dataset):
        calls.append(1)
        return _mixed_layer_depth_dataset(values)

    with mixed_layer_depth_cache.evaluation_cache():
        first = mixed_layer_depth_cache.reference_mixed_layer_depth(("global", "glorys"), None, compute)
        again = mixed_layer_depth_cache.reference_mixed_layer_depth(("global", "glorys"), None, compute)
        assert again is first
        assert first[MLD].chunks == _mixed_layer_depth_dataset(values)[MLD].chunks
        numpy.testing.assert_array_equal(first[MLD].values, values)
    assert calls == [1]
    assert list(spill_directory.iterdir()) == []


def test_challenger_and_reference_outside_an_evaluation_are_computed_directly(spill_directory):
    dataset = _mixed_layer_depth_dataset(_reference_values())
    assert mixed_layer_depth_cache.challenger_mixed_layer_depth(("global",), None, lambda _: dataset) is dataset
    assert mixed_layer_depth_cache.reference_mixed_layer_depth(("global",), None, lambda _: dataset) is dataset
    assert not spill_directory.exists()


def test_reuse_turned_off_computes_every_field_directly(monkeypatch, spill_directory):
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_REUSE", "0")
    with mixed_layer_depth_cache.evaluation_cache() as cache:
        assert cache is None
    assert not spill_directory.exists()


def test_cache_is_removed_when_the_evaluation_fails(spill_directory):
    dataset = _mixed_layer_depth_dataset(_reference_values())
    with pytest.raises(ValueError):
        with mixed_layer_depth_cache.evaluation_cache():
            mixed_layer_depth_cache.challenger_mixed_layer_depth(("global",), None, lambda _: dataset)
            raise ValueError("evaluation failed")
    assert list(spill_directory.iterdir()) == []


def test_reference_with_all_lead_days_in_one_chunk_goes_through_the_cache(spill_directory):
    """The GLORYS reference arrives with the 10 lead days in one chunk: split per date, same values and chunks."""
    values = _reference_values()
    chunks = (1, -1, -1, -1)
    with mixed_layer_depth_cache.evaluation_cache():
        first = mixed_layer_depth_cache.reference_mixed_layer_depth(
            ("global", "glorys"), None, lambda dataset: _mixed_layer_depth_dataset(values, chunks)
        )
        again = mixed_layer_depth_cache.reference_mixed_layer_depth(("global", "glorys"), None, None)
        assert again is first
        assert first[MLD].chunks == _mixed_layer_depth_dataset(values, chunks)[MLD].chunks
        numpy.testing.assert_array_equal(first[MLD].values, values)


def test_spill_directory_stays_off_on_a_memory_file_system(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(mixed_layer_depth_cache, "_file_system_type", lambda path: "tmpfs")
    with mixed_layer_depth_cache.evaluation_cache() as cache:
        assert cache.spill_directory() is None
        assert cache.spill_directory() is None
    assert list(tmp_path.iterdir()) == []
