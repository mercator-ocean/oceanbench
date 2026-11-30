# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

import argparse
import importlib.util
from pathlib import Path, PurePosixPath

import dask
import numpy
import pytest
import xarray

from oceanbench.core import mixed_layer_depth_cache as mld_cache
from oceanbench.core import mixed_layer_depth_store as mld_store
from oceanbench.core import eddy_census, eddy_census_worker, rmsd
from oceanbench.publish import viewer_artifacts

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]


def _edito_job():
    specification = importlib.util.spec_from_file_location(
        "edito_job", REPOSITORY_DIRECTORY / "edito" / "process" / "edito_job.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_spill_directory_stays_off_on_a_memory_file_system(monkeypatch, tmp_path):
    monkeypatch.setenv("OCEANBENCH_MLD_SPILL_DIR", str(tmp_path))
    monkeypatch.setattr(mld_cache, "_file_system_type", lambda path: "tmpfs")
    with mld_cache.evaluation_cache() as cache:
        assert cache.spill_directory() is None
        assert cache.spill_directory() is None
    assert list(tmp_path.iterdir()) == []


def test_mld_store_endpoint_keeps_a_given_scheme(monkeypatch):
    monkeypatch.delenv("BOTO3_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("AWS_S3_ENDPOINT", "https://s3.example.org")
    assert mld_store._endpoint_url() == "https://s3.example.org"
    monkeypatch.setenv("AWS_S3_ENDPOINT", "s3.example.org")
    assert mld_store._endpoint_url() == "https://s3.example.org"


def test_mld_store_key_has_no_leading_slash_on_a_bucket_only_store(monkeypatch):
    monkeypatch.setenv("OCEANBENCH_MLD_STORE", "s3://bucket")
    assert mld_store.entry_key("glorys/v1", "2024-01-03") == "glorys/v1/2024-01-03.zarr"
    monkeypatch.setenv("OCEANBENCH_MLD_STORE", "s3://bucket/store/")
    assert mld_store.entry_key("glorys/v1", "2024-01-03") == "store/glorys/v1/2024-01-03.zarr"


def test_mld_store_verify_count_refuses_negative_values(monkeypatch):
    monkeypatch.setenv("OCEANBENCH_MLD_STORE_VERIFY", "-1")
    with pytest.raises(ValueError):
        mld_store.verify_count()


def test_mld_store_local_directory_depends_on_the_reference(monkeypatch, tmp_path):
    monkeypatch.setenv("OCEANBENCH_MLD_SPILL_DIR", str(tmp_path))
    monkeypatch.setattr(mld_cache, "_file_system_type", lambda path: "ext4")
    with mld_cache.evaluation_cache() as cache:
        assert cache.store_directory("glorys/grid-a") != cache.store_directory("glo12/grid-a")
    assert list(tmp_path.iterdir()) == []


def test_mld_store_fetch_removes_stale_files_before_download(monkeypatch, tmp_path):
    monkeypatch.setenv("OCEANBENCH_MLD_STORE", "s3://bucket")
    monkeypatch.setattr(mld_store, "_client", lambda: None)
    stale_file = tmp_path / "2024-01-03.zarr" / "stale"
    stale_file.parent.mkdir()
    stale_file.write_text("stale")
    seen_stale = []

    def download(client, bucket, key_prefix, local):
        seen_stale.append(stale_file.exists())
        return False

    monkeypatch.setattr(mld_store, "_download", download)
    mld_store.fetch({"2024-01-03": "glorys/2024-01-03.zarr"}, str(tmp_path), xarray.DataArray(numpy.zeros(2)))
    assert seen_stale == [False]


def test_gridded_dask_workers_cover_the_depth_resolved_missing_fractions(monkeypatch):
    monkeypatch.setenv("OCEANBENCH_GRIDDED_DASK_WORKERS", "3")
    seen_workers = []

    def lazy_rmsd(**arguments):
        seen_workers.append(dask.config.get("num_workers", None))
        return (), lambda computed: None

    monkeypatch.setattr(rmsd, "_lazy_rmsd", lazy_rmsd)
    rmsd.rmsd_together([{}])
    assert seen_workers == [3]


def test_gridded_dask_workers_must_be_positive(monkeypatch):
    monkeypatch.setenv("OCEANBENCH_GRIDDED_DASK_WORKERS", "0")
    with pytest.raises(ValueError):
        rmsd.gridded_dask_configuration()


def test_malloc_trim_is_resolved_once():
    calls = []
    original = eddy_census_worker._MALLOC_TRIM
    try:
        eddy_census_worker._MALLOC_TRIM = lambda pad: calls.append(pad)
        eddy_census_worker.release_memory()
    finally:
        eddy_census_worker._MALLOC_TRIM = original
    assert calls == [0]


def test_single_worker_eddy_detection_releases_memory(monkeypatch):
    releases = []
    monkeypatch.setattr(eddy_census_worker, "release_memory", lambda: releases.append(1))
    monkeypatch.setattr(eddy_census, "detect_eddies_in_field", lambda field, date: date)
    assert list(eddy_census.detect_eddies_in_fields([(None, "a"), (None, "b")], max_workers=1)) == ["a", "b"]
    assert len(releases) == 2


@pytest.mark.parametrize("value, printed", [("0", False), ("false", False), ("", False), ("1", True), ("true", True)])
def test_stage_markers_follow_the_variable_value(monkeypatch, capsys, value, printed):
    monkeypatch.setenv("OCEANBENCH_STAGE_MARKERS", value)
    viewer_artifacts._stage_marker("stage")
    assert ("[viewer stage]" in capsys.readouterr().err) == printed


@pytest.mark.parametrize("prefix", ["/dev/benchmark/run", "dev/benchmark/run/", "/dev/benchmark/run/"])
def test_check_destination_lists_the_prefix_upload_writes_to(prefix):
    edito_job = _edito_job()
    listed_prefixes = []

    class Client:
        def list_objects_v2(self, Bucket, Prefix, MaxKeys):
            listed_prefixes.append(Prefix)
            return {}

    edito_job._existing_keys(Client(), "bucket", prefix)
    assert listed_prefixes == ["dev/benchmark/run/"]


def test_destination_prefix_never_is_the_bucket_root():
    with pytest.raises(ValueError):
        _edito_job()._normalized_prefix("/")


def test_upload_refuses_missing_sources(monkeypatch, tmp_path):
    edito_job = _edito_job()
    monkeypatch.setattr(edito_job, "_s3_client", lambda: None)
    arguments = argparse.Namespace(bucket="bucket", prefix="dev/run", sources=[str(tmp_path / "missing.json")])
    with pytest.raises(FileNotFoundError):
        edito_job.upload(arguments)


def test_eddy_census_index_is_uploaded_with_the_indexes():
    edito_job = _edito_job()
    lead_rank = edito_job._upload_rank(PurePosixPath("insights/glonet/global/eddies-start-0.json"))
    index_rank = edito_job._upload_rank(PurePosixPath("insights/glonet/global/eddies.json"))
    assert index_rank > lead_rank
