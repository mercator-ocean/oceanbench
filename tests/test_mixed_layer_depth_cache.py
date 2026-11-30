# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import dask.array
import numpy
import pytest
import xarray

from oceanbench.core import mixed_layer_depth, mixed_layer_depth_cache, mixed_layer_depth_store
from oceanbench.core.dataset_utils import Dimension, Variable

MLD = Variable.MIXED_LAYER_DEPTH.key()


def _mld_dataset(values: numpy.ndarray) -> xarray.Dataset:
    first_days = numpy.array(["2023-01-04", "2023-01-11"], dtype="datetime64[ns]")
    return xarray.Dataset(
        {
            MLD: (
                (Dimension.FIRST_DAY_DATETIME.key(), Dimension.LEAD_DAY_INDEX.key(), "latitude", "longitude"),
                dask.array.from_array(values, chunks=(1, 1, -1, -1)),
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
    monkeypatch.setenv("OCEANBENCH_MLD_SPILL_DIR", str(tmp_path / "spill"))
    monkeypatch.delenv("OCEANBENCH_MLD_STORE", raising=False)
    monkeypatch.delenv("OCEANBENCH_MLD_REUSE", raising=False)
    monkeypatch.setattr(mixed_layer_depth_cache, "_file_system_type", lambda path: "ext4")
    return tmp_path / "spill"


def test_reference_from_the_cache_is_identical_and_computed_once_per_valid_date(spill_directory):
    values = _reference_values()
    calls = []

    def compute(dataset):
        calls.append(1)
        return _mld_dataset(values)

    with mixed_layer_depth_cache.evaluation_cache():
        first = mixed_layer_depth_cache.reference_mixed_layer_depth(("global", "glorys"), None, compute)
        again = mixed_layer_depth_cache.reference_mixed_layer_depth(("global", "glorys"), None, compute)
        assert again is first
        assert first[MLD].chunks == _mld_dataset(values)[MLD].chunks
        numpy.testing.assert_array_equal(first[MLD].values, values)
    assert calls == [1]
    assert list(spill_directory.iterdir()) == []


def test_challenger_and_reference_outside_an_evaluation_are_computed_directly(spill_directory):
    dataset = _mld_dataset(_reference_values())
    assert mixed_layer_depth_cache.challenger_mixed_layer_depth(("global",), None, lambda _: dataset) is dataset
    assert mixed_layer_depth_cache.reference_mixed_layer_depth(("global",), None, lambda _: dataset) is dataset
    assert not spill_directory.exists()


def test_cache_is_removed_when_the_evaluation_fails(spill_directory):
    dataset = _mld_dataset(_reference_values())
    with pytest.raises(ValueError):
        with mixed_layer_depth_cache.evaluation_cache():
            mixed_layer_depth_cache.challenger_mixed_layer_depth(("global",), None, lambda _: dataset)
            raise ValueError("evaluation failed")
    assert list(spill_directory.iterdir()) == []


def test_store_hits_are_served_from_their_local_zarr_without_a_second_write(monkeypatch, spill_directory):
    values = _reference_values()
    monkeypatch.setenv("OCEANBENCH_MLD_STORE", "s3://bucket/prefix")
    monkeypatch.setenv("OCEANBENCH_MLD_STORE_VERIFY", "1")
    monkeypatch.setattr(mixed_layer_depth_store, "levels", lambda dataset: numpy.array([0.5, 1.5]))
    by_date = numpy.concatenate([values[0], values[1][3:]])

    def fetch(entries, local_directory, template):
        found = {}
        for index, date in enumerate(entries):
            if index % 2 == 0:
                local = f"{local_directory}/{date}.zarr"
                xarray.Dataset({mixed_layer_depth_store.VARIABLE: template.copy(data=by_date[index])}).to_zarr(local)
                found[date] = local
        return found

    monkeypatch.setattr(mixed_layer_depth_store, "fetch", fetch)
    with mixed_layer_depth_cache.evaluation_cache(store_write=False) as cache:
        result = cache.reference_mixed_layer_depth(("global", "glorys"), None, lambda _: _mld_dataset(values))
        numpy.testing.assert_array_equal(result[MLD].values, values)
        written = list(spill_directory.glob("*/*reference-by-date.zarr"))
        assert len(written) == 1
        assert dask.array.from_zarr(str(written[0])).shape[0] == 8


def test_store_guard_uses_the_algorithm_version_not_the_file_bytes():
    guard = mixed_layer_depth_store.guard()
    assert guard["mld_store_version"] == 2
    assert guard["mld_algorithm_version"] == mixed_layer_depth.ALGORITHM_VERSION
    assert {"numpy_version", "xarray_version", "gsw_version", "dask_version"} <= set(guard)
    assert "mld_code_hash" not in guard


def test_store_url_must_be_s3():
    with pytest.raises(ValueError):
        mixed_layer_depth_store._split("https://bucket/prefix")
