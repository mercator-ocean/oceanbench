# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Sequence
import itertools
import json
import os
from pathlib import Path
import shutil

import zarr

from oceanbench.core.schema_validation import validate_against_schema
from oceanbench.pyramids.builder import START_DATE_DIMENSION, manifest_path_of, manifest_provenance, robust_ranges

_ARRAY_METADATA = ".zarray"
_ATTRIBUTES = ".zattrs"
_CONSOLIDATED_METADATA = ".zmetadata"
_DIMENSION_NAMES_ATTRIBUTE = "_ARRAY_DIMENSIONS"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _array_metadata_except_start_count(array_path: Path) -> dict:
    metadata = _read_json(array_path / _ARRAY_METADATA)
    return metadata | {"shape": metadata["shape"][1:]}


def _is_metadata(path: Path) -> bool:
    return path.name.startswith(".")


def _join_start_arrays(array_paths: Sequence[Path], output_path: Path) -> None:
    metadatas = [_read_json(path / _ARRAY_METADATA) for path in array_paths]
    if any(metadata["chunks"][0] != 1 for metadata in metadatas):
        raise ValueError(f"{array_paths[0]} does not hold one start per chunk")
    start_counts = [metadata["shape"][0] for metadata in metadatas]
    first_start_indexes = itertools.accumulate(start_counts[:-1], initial=0)
    separator = metadatas[0].get("dimension_separator", ".")
    for array_path, first_start_index in zip(array_paths, first_start_indexes, strict=True):
        for chunk_path in array_path.iterdir():
            if _is_metadata(chunk_path):
                continue
            start_index, *other_indexes = chunk_path.name.split(separator)
            chunk_name = separator.join([str(first_start_index + int(start_index)), *other_indexes])
            _link_or_copy(chunk_path, output_path / chunk_name)
    joined_metadata = metadatas[0] | {"shape": [sum(start_counts), *metadatas[0]["shape"][1:]]}
    (output_path / _ARRAY_METADATA).write_text(json.dumps(joined_metadata, indent=4), encoding="utf-8")
    shutil.copyfile(array_paths[0] / _ATTRIBUTES, output_path / _ATTRIBUTES)


def _join_arrays(array_paths: Sequence[Path], output_path: Path) -> None:
    attributes = [_read_json(path / _ATTRIBUTES) for path in array_paths]
    metadatas = [_array_metadata_except_start_count(path) for path in array_paths]
    if any(other != attributes[0] for other in attributes) or any(other != metadatas[0] for other in metadatas):
        raise ValueError(f"The arrays {[str(path) for path in array_paths]} are not encoded the same way")
    output_path.mkdir(parents=True, exist_ok=True)
    if attributes[0][_DIMENSION_NAMES_ATTRIBUTE][0] == START_DATE_DIMENSION:
        _join_start_arrays(array_paths, output_path)
        return
    for path in array_paths[0].iterdir():
        contents = {(array_path / path.name).read_bytes() for array_path in array_paths}
        if len(contents) > 1:
            raise ValueError(f"The arrays {[str(array_path) for array_path in array_paths]} differ")
        _link_or_copy(path, output_path / path.name)


def join_stores(store_paths: Sequence[Path], output_path: Path) -> None:
    """
    Join zarr stores that hold consecutive forecast starts into one, without decoding any chunk.

    The stores hold one start per chunk and share their encoding, so the chunks only need their start index moved.
    """
    first_store_path = store_paths[0]
    for path in sorted(first_store_path.rglob("*")):
        relative_path = path.relative_to(first_store_path)
        if path.name == _ARRAY_METADATA:
            _join_arrays(
                [store_path / relative_path.parent for store_path in store_paths], output_path / relative_path.parent
            )
        elif (
            _is_metadata(path) and path.name != _CONSOLIDATED_METADATA and not (path.parent / _ARRAY_METADATA).exists()
        ):
            _link_or_copy(path, output_path / relative_path)
    zarr.consolidate_metadata(str(output_path))


def _widest_data_range(entries: Sequence[dict]) -> list[float]:
    return [
        min(entry["data_range"][0] for entry in entries),
        max(entry["data_range"][1] for entry in entries),
    ]


def join_pyramids(store_paths: Sequence[Path], output_path: Path) -> None:
    """Join pyramids of consecutive forecast starts, with their manifests, into the pyramid of all the starts."""
    join_stores(store_paths, output_path)
    manifests = [_read_json(manifest_path_of(store_path)) for store_path in store_paths]
    data_ranges = {
        name: _widest_data_range([manifest["variables"][name] for manifest in manifests])
        for name in manifests[0]["variables"]
    }
    display_ranges = robust_ranges(output_path, manifests[0]["levels"][-1]["level"], data_ranges)
    joined_manifest = manifests[0] | {
        "start_dates": [start_date for manifest in manifests for start_date in manifest["start_dates"]],
        "variables": {
            name: entry | {"data_range": data_ranges[name], "default_range": list(display_ranges[name])}
            for name, entry in manifests[0]["variables"].items()
        },
        "provenance": manifest_provenance(),
    }
    validate_against_schema(joined_manifest, "viewer-manifest")
    manifest_path_of(output_path).write_text(json.dumps(joined_manifest, sort_keys=True, indent=2), encoding="utf-8")
