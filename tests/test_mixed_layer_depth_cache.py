# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import logging
import shutil
import tempfile
from importlib import metadata

import dask.array
import numpy
import pytest
import xarray

from oceanbench.core import mixed_layer_depth_cache, mixed_layer_depth_store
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
    monkeypatch.delenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", raising=False)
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


def test_store_hits_are_served_from_their_local_zarr_without_a_second_write(monkeypatch, spill_directory):
    values = _reference_values()
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket/prefix")
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE_VERIFY", "1")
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
        result = cache.reference_mixed_layer_depth(
            ("global", "glorys"), None, lambda _: _mixed_layer_depth_dataset(values)
        )
        numpy.testing.assert_array_equal(result[MLD].values, values)
        written = list(spill_directory.glob("*/*reference-by-date.zarr"))
        assert len(written) == 1
        assert dask.array.from_zarr(str(written[0])).shape[0] == 8


class _LocalBucket:
    """A boto3 client stand-in on a local directory: list, download."""

    def __init__(self, root):
        self.root = root

    def get_paginator(self, name):
        root = self.root

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = [path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()]
                yield {"Contents": [{"Key": key} for key in sorted(keys) if key.startswith(Prefix)]}

        return Paginator()

    def download_file(self, bucket, key, target):
        shutil.copyfile(self.root / key, target)


def _entry_as_built_on_2026_11_25(root, key_prefix, values, **guard_changes):
    """An entry with the attributes of the store built by 140f93b (v1, code hash 913fae0b209e)."""
    attributes = {
        "mld_store_version": 1,
        "mld_code_hash": "913fae0b209e",
        "gsw_version": metadata.version("gsw"),
        "dask_version": "2026.11.0",
        "sha256": mixed_layer_depth_store._data_checksum(values),
        "date": "2024-06-01",
    } | guard_changes
    field = xarray.DataArray(values, dims=("latitude", "longitude")).assign_attrs(**attributes)
    xarray.Dataset({mixed_layer_depth_store.VARIABLE: field}).to_zarr(
        root / key_prefix, consolidated=False, zarr_format=2
    )


@pytest.mark.parametrize(
    "guard_changes, expected",
    [
        ({}, "hit"),
        ({"dask_version": "2099.1.0"}, "hit"),
        ({"gsw_version": "0.0.1"}, "miss"),
        ({"mld_code_hash": "x"}, "miss"),
    ],
)
def test_store_reads_entries_of_the_v1_store_and_computes_on_a_guard_mismatch(
    monkeypatch, tmp_path, guard_changes, expected
):
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket/ref-mld")
    values = _reference_values()[0, 0]
    key = mixed_layer_depth_store.entry_key("glorys/grid-a/levels-2-b/v1", "2024-06-01")
    assert key == "ref-mld/glorys/grid-a/levels-2-b/v1/2024-06-01.zarr"
    _entry_as_built_on_2026_11_25(tmp_path / "bucket", key, values, **guard_changes)
    monkeypatch.setattr(mixed_layer_depth_store, "_client", lambda: _LocalBucket(tmp_path / "bucket"))
    template = xarray.DataArray(numpy.zeros_like(values), dims=("latitude", "longitude"))
    found = mixed_layer_depth_store.fetch({"2024-06-01": key}, str(tmp_path / "local"), template)
    assert (found != {}) == (expected == "hit")


def test_store_mismatch_on_the_recompute_check_computes_every_date(monkeypatch, spill_directory, caplog):
    values = _reference_values()
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket/prefix")
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE_VERIFY", "1")
    monkeypatch.setattr(mixed_layer_depth_store, "levels", lambda dataset: numpy.array([0.5, 1.5]))

    def fetch(entries, local_directory, template):
        found = {}
        for date in entries:
            local = f"{local_directory}/{date}.zarr"
            wrong = template.copy(data=numpy.full(template.shape, 7.0, dtype=template.dtype))
            xarray.Dataset({mixed_layer_depth_store.VARIABLE: wrong}).to_zarr(local)
            found[date] = local
        return found

    monkeypatch.setattr(mixed_layer_depth_store, "fetch", fetch)
    with mixed_layer_depth_cache.evaluation_cache(store_write=False) as cache:
        result = cache.reference_mixed_layer_depth(
            ("global", "glorys"), None, lambda _: _mixed_layer_depth_dataset(values)
        )
        numpy.testing.assert_array_equal(result[MLD].values, values)
    assert "STORE MISMATCH" in caplog.text


def test_store_url_must_be_s3():
    with pytest.raises(ValueError):
        mixed_layer_depth_store._split("https://bucket/prefix")


def test_reference_with_all_lead_days_in_one_chunk_goes_through_the_cache(spill_directory):
    """The GLORYS reference arrives with the 10 lead days in one chunk: split per date, same values and chunks."""
    values = _reference_values()
    chunks = (1, -1, -1, -1)
    with mixed_layer_depth_cache.evaluation_cache():
        first = mixed_layer_depth_cache.reference_mixed_layer_depth(
            ("global", "glorys"), None, lambda dataset: _mixed_layer_depth_dataset(values, chunks)
        )
        assert mixed_layer_depth_cache._active_cache.get().has("reference", ("global", "glorys"))
        assert first[MLD].chunks == _mixed_layer_depth_dataset(values, chunks)[MLD].chunks
        numpy.testing.assert_array_equal(first[MLD].values, values)


def test_the_stored_code_hash_matches_the_mixed_layer_depth_code():
    """The hash the store writes is that of mixed_layer_depth.py when the store was filled, before the version lines
    were added. A change to the algorithm must bump ALGORITHM_VERSION and record the new hash."""
    import hashlib
    from pathlib import Path

    from oceanbench.core import mixed_layer_depth

    version_lines = (
        "# Increment when the mixed layer depth values change, so that the stored reference fields are recomputed.\n"
        f"ALGORITHM_VERSION = {mixed_layer_depth.ALGORITHM_VERSION}\n"
    )
    source = Path(mixed_layer_depth.__file__).read_text()
    assert version_lines in source
    hashed = source.replace(version_lines, "").encode()
    hashed += f"MAXIMUM_MIXED_LAYER_DEPTH={mixed_layer_depth.MAXIMUM_MIXED_LAYER_DEPTH}".encode()
    code_hash = hashlib.sha256(hashed).hexdigest()[:12]
    expected = mixed_layer_depth_store._ALGORITHM_CODE_HASHES[mixed_layer_depth.ALGORITHM_VERSION]
    assert code_hash == expected, (
        "oceanbench/core/mixed_layer_depth.py changed: if the values change, increment ALGORITHM_VERSION, recompute"
        " the reference store and add its hash to _ALGORITHM_CODE_HASHES. Otherwise update the hash of this version"
    )


def test_spill_directory_stays_off_on_a_memory_file_system(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(mixed_layer_depth_cache, "_file_system_type", lambda path: "tmpfs")
    with mixed_layer_depth_cache.evaluation_cache() as cache:
        assert cache.spill_directory() is None
        assert cache.spill_directory() is None
    assert list(tmp_path.iterdir()) == []


def test_mixed_layer_depth_store_key_has_no_leading_slash_on_a_bucket_only_store(monkeypatch):
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket")
    assert mixed_layer_depth_store.entry_key("glorys/v1", "2024-01-03") == "glorys/v1/2024-01-03.zarr"
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket/store/")
    assert mixed_layer_depth_store.entry_key("glorys/v1", "2024-01-03") == "store/glorys/v1/2024-01-03.zarr"


def test_mixed_layer_depth_store_verify_count_refuses_negative_values(monkeypatch):
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE_VERIFY", "-1")
    with pytest.raises(ValueError):
        mixed_layer_depth_store.verify_count()


def test_mixed_layer_depth_store_local_directory_depends_on_the_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(mixed_layer_depth_cache, "_file_system_type", lambda path: "ext4")
    with mixed_layer_depth_cache.evaluation_cache() as cache:
        assert cache._store_directory("glorys/grid-a") != cache._store_directory("glo12/grid-a")
    assert list(tmp_path.iterdir()) == []


def test_mixed_layer_depth_store_fetch_removes_stale_files_before_download(monkeypatch, tmp_path):
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket")
    monkeypatch.setattr(mixed_layer_depth_store, "_client", lambda: None)
    stale_file = tmp_path / "2024-01-03.zarr" / "stale"
    stale_file.parent.mkdir()
    stale_file.write_text("stale")
    seen_stale = []

    def download(client, bucket, key_prefix, local):
        seen_stale.append(stale_file.exists())
        return False

    monkeypatch.setattr(mixed_layer_depth_store, "_download", download)
    mixed_layer_depth_store.fetch(
        {"2024-01-03": "glorys/2024-01-03.zarr"}, str(tmp_path), xarray.DataArray(numpy.zeros(2))
    )
    assert seen_stale == [False]


def test_store_use_logs_at_info_and_warns_only_when_the_store_could_not_be_used(caplog):
    with caplog.at_level(logging.INFO, logger=mixed_layer_depth_cache.logger.name):
        mixed_layer_depth_cache._log_store_use(3, 1)
        mixed_layer_depth_cache._log_store_use(0, 4, "store unreadable")
    levels = [record.levelno for record in caplog.records if record.name == mixed_layer_depth_cache.logger.name]
    assert levels == [logging.INFO, logging.WARNING]


def test_failed_store_upload_only_warns(monkeypatch, spill_directory, caplog):
    values = _reference_values()
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "s3://bucket/prefix")
    monkeypatch.setattr(mixed_layer_depth_store, "levels", lambda dataset: numpy.array([0.5, 1.5]))
    monkeypatch.setattr(mixed_layer_depth_store, "fetch", lambda entries, local_directory, template: {})

    def upload(fields, depth_levels, local_directory):
        raise OSError("bucket unreachable")

    monkeypatch.setattr(mixed_layer_depth_store, "upload", upload)
    with mixed_layer_depth_cache.evaluation_cache(store_write=True) as cache:
        result = cache.reference_mixed_layer_depth(
            ("global", "glorys"), None, lambda _: _mixed_layer_depth_dataset(values)
        )
        numpy.testing.assert_array_equal(result[MLD].values, values)
    assert "store upload failed" in caplog.text


def test_unusable_store_url_computes_every_date(monkeypatch, spill_directory, caplog):
    values = _reference_values()
    monkeypatch.setenv("OCEANBENCH_MIXED_LAYER_DEPTH_STORE", "https://bucket/prefix")
    monkeypatch.setattr(mixed_layer_depth_store, "levels", lambda dataset: numpy.array([0.5, 1.5]))
    with mixed_layer_depth_cache.evaluation_cache(store_write=True) as cache:
        result = cache.reference_mixed_layer_depth(
            ("global", "glorys"), None, lambda _: _mixed_layer_depth_dataset(values)
        )
        numpy.testing.assert_array_equal(result[MLD].values, values)
    assert "store unusable" in caplog.text
