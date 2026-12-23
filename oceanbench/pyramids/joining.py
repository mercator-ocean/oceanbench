# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from collections.abc import Sequence
import json
import os
from pathlib import Path
import shutil

import zarr

from oceanbench.pyramids.builder import START_DATE_DIMENSION, manifest_path_of, write_manifest


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy(source: str | Path, target: str | Path) -> None:
    """A link when the disk allows it. Metadata files are written again later, so they are always copied."""
    if Path(source).name.startswith("."):
        shutil.copyfile(source, target)
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _chunks(array_path: Path) -> dict[str, Path]:
    return {path.name: path for path in array_path.iterdir() if not path.name.startswith(".")}


def _add_starts(array_paths: Sequence[Path], output_path: Path) -> None:
    metadatas = [_read_json(path / ".zarray") for path in array_paths]
    attributes = [_read_json(path / ".zattrs") for path in array_paths]
    encodings = [metadata | {"shape": metadata["shape"][1:]} for metadata in metadatas]
    if any(other != attributes[0] for other in attributes) or any(other != encodings[0] for other in encodings):
        raise ValueError(f"The arrays {[str(path) for path in array_paths]} are not encoded the same way")
    if attributes[0]["_ARRAY_DIMENSIONS"][0] != START_DATE_DIMENSION:
        contents = [{name: chunk.read_bytes() for name, chunk in _chunks(path).items()} for path in array_paths]
        if any(other != contents[0] for other in contents):
            raise ValueError(f"The arrays {[str(path) for path in array_paths]} differ")
        return
    start_count = metadatas[0]["shape"][0]
    for array_path, metadata in zip(array_paths[1:], metadatas[1:], strict=True):
        for name, chunk in _chunks(array_path).items():
            start_index, *other_indexes = name.split(".")
            _copy(chunk, output_path / ".".join([str(start_count + int(start_index)), *other_indexes]))
        start_count += metadata["shape"][0]
    joined_metadata = metadatas[0] | {"shape": [start_count, *metadatas[0]["shape"][1:]]}
    (output_path / ".zarray").write_text(json.dumps(joined_metadata, indent=4), encoding="utf-8")


def join_pyramids(store_paths: Sequence[Path], output_path: Path) -> None:
    """
    Join the maps of consecutive starts, with their manifests, into the maps of all the starts.

    Each chunk holds one start, so no chunk is decoded, only the start in its name changes.
    """
    shutil.copytree(store_paths[0], output_path, copy_function=_copy)
    for metadata_path in store_paths[0].rglob(".zarray"):
        array = metadata_path.parent.relative_to(store_paths[0])
        _add_starts([store_path / array for store_path in store_paths], output_path / array)
    zarr.consolidate_metadata(str(output_path))
    manifests = [_read_json(manifest_path_of(store_path)) for store_path in store_paths]
    start_dates = [start_date for manifest in manifests for start_date in manifest["start_dates"]]
    write_manifest(output_path, manifests[0] | {"start_dates": start_dates})
