# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Match-ups for another version of the observations, without a new evaluation of the models.

The forecasts at the places of the observations stay the same. The observations get their value in the
other version, each error changes by the same amount, and rejected observations are left out.
"""

import hashlib
import json
from concurrent.futures import Executor
from pathlib import Path

import numpy
import pandas
import pyarrow.parquet
import xarray

from helpers.matchup_files import open_matchups, read_errors, read_indexes

PLACE = ["latitude", "longitude", "depth", "time"]
# Depths in metres, the deepest not included. A depth of two layers belongs to the first.
LAYER_DEPTHS = {"surface": (-1, 1), "0-5m": (0, 5), "5-100m": (5, 100), "100-300m": (100, 300), "300-600m": (300, 600)}
MISSING = -(2**31)


def update_matchups(matchups: str, output: Path, store: str, executor: Executor) -> None:
    """Write the match-ups with the observations of a folder of daily stores."""
    index, models = read_indexes(matchups)
    starts = index["start_dates"]
    copies = [[value] * len(starts) for value in (matchups, output, store, index["variables"], list(models))]
    versions = set().union(*executor.map(_update_start, starts, *copies))
    if len(versions) != 1:
        raise ValueError(f"The daily stores have several versions: {sorted(versions)}")
    source = {"source": {"address": store, "version": versions.pop()}}
    _write_json(output / "observations" / "index.json", index | source)
    for model, details in models.items():
        _write_json(output / "errors" / model / "index.json", details | source)


def new_values(rows: pandas.DataFrame, stored: pandas.DataFrame) -> pandas.Series:
    """The value in the store of each observation, empty for a rejected one.

    A value of the store is given once, so that a repeated observation is not kept twice.
    A row without a time is the average of the observations of one moment at its place.
    """
    has_time = rows["time"].notna()
    places = (
        stored if has_time.all() else stored.merge(rows.loc[~has_time, ["latitude", "longitude"]].drop_duplicates())
    )
    averages = places.groupby(["latitude", "longitude", "time"], as_index=False)["value"].mean().round()
    numbered = rows.rename_axis("row").reset_index()
    single = numbered[has_time.to_numpy()].merge(stored.rename_axis("stored").reset_index(), on=PLACE)
    averaged = numbered[~has_time.to_numpy()].drop(columns="time").merge(averages, on=["latitude", "longitude"])
    nearest = pandas.concat(
        [_paired(_nearest_first(single)), _nearest_first(averaged).drop_duplicates("row")[["row", "value"]]]
    ).set_index("row")["value"]
    if len(nearest) != len(rows):
        raise ValueError(f"{len(rows) - len(nearest)} of {len(rows)} observations are not in the store.")
    return nearest.reindex(rows.index)


def _nearest_first(candidates: pandas.DataFrame) -> pandas.DataFrame:
    gap = (candidates["value"] - candidates["observation"]).abs()
    return candidates.assign(gap=gap).sort_values("gap", kind="stable")


def _paired(candidates: pandas.DataFrame) -> pandas.DataFrame:
    pairs = candidates.drop_duplicates("row").drop_duplicates("stored")
    others = candidates[~candidates["row"].isin(pairs["row"]) & ~candidates["stored"].isin(pairs["stored"])]
    return pandas.concat([pairs[["row", "value"]], *([] if others.empty else [_paired(others)])])


def layers_of(depths: numpy.ndarray, layers: list[str]) -> numpy.ndarray:
    """The layer of each depth in metres. A variable with a single layer has all its observations in it."""
    if len(layers) == 1:
        return numpy.full(len(depths), layers[0], dtype=object)
    limits = {layer: limit for layer, limit in LAYER_DEPTHS.items() if layer in layers}
    is_inside = [(depths >= low) & (depths < high) for low, high in limits.values()]
    return numpy.select(is_inside, list(limits), default="").astype(object)


def _update_start(start: str, matchups: str, output: Path, store: str, variables: list[str], models: list[str]) -> set:
    files = {
        variable: open_matchups(Path(matchups) / "observations" / start / f"{variable}.parquet")
        for variable in variables
    }
    lead_days = sorted({lead_day for _, parts, _ in files.values() for lead_day, _ in parts})
    days = [_update_day(store, start, lead_day, files) for lead_day in lead_days]
    for variable, (file, parts, steps) in files.items():
        name = f"{start}/{variable}.parquet"
        updated = {part: day[variable][part] for part in parts for day, _ in days if part in day[variable]}
        checksums = {part: _checksum(table, steps) for part, (table, _, _) in updated.items()}
        tables = {part: table for part, (table, _, _) in updated.items()}
        _write_parts(output / "observations" / name, file, tables, checksums)
        for model in models:
            _update_errors(Path("errors") / model / name, Path(matchups), output, parts, updated, checksums)
    return {version for _, version in days}


def _update_day(store: str, start: str, lead_day: int, files: dict) -> tuple[dict, str]:
    """The new table, the kept rows and their change for each variable and layer, and the version of the store."""
    day, version = _read_day(store, start, lead_day, list(files), next(iter(files.values()))[2])
    updated = {
        variable: {
            part: _update_part(file.read_row_group(row_group), day[day_layers == part[1]], variable)
            for day_layers in [layers_of(day["exact_depth"].to_numpy(), list({layer for _, layer in parts}))]
            for part, (row_group, _) in parts.items()
            if part[0] == lead_day
        }
        for variable, (file, parts, _) in files.items()
    }
    return updated, version


def _update_part(
    table: pyarrow.Table, day: pandas.DataFrame, variable: str
) -> tuple[pyarrow.Table, numpy.ndarray, numpy.ndarray]:
    rows = table.select([*PLACE, "observation"]).to_pandas().astype(float)
    values = new_values(rows, day[[*PLACE, variable]].rename(columns={variable: "value"}))
    kept = values.notna().to_numpy()
    numbers = pyarrow.array(values, pyarrow.int32(), from_pandas=True)
    updated = table.set_column(table.schema.get_field_index("observation"), "observation", numbers).filter(kept)
    return updated, kept, (rows["observation"] - values).to_numpy()[kept]


def _read_day(store: str, start: str, lead_day: int, variables: list[str], steps: dict) -> tuple[pandas.DataFrame, str]:
    """The observations of one day in the steps of the match-ups, and the version of their store."""
    day = pandas.Timestamp(start) + pandas.Timedelta(days=lead_day - 1)
    dataset = xarray.open_zarr(f"{store}/{day:%Y%m%d}.zarr", decode_cf=False)
    columns = {name: dataset[name].values.astype(float) for name in ["latitude", "longitude", "depth", *variables]}
    seconds = (pandas.to_datetime(dataset["time"].values) - pandas.Timestamp(start)).total_seconds()
    numbers = {name: numpy.rint(values / steps.get(name, steps["observation"])) for name, values in columns.items()}
    return (
        pandas.DataFrame(numbers | {"time": numpy.rint(seconds), "exact_depth": columns["depth"]}),
        dataset.attrs["obs_basis_version"],
    )


def _update_errors(name: Path, matchups: Path, output: Path, parts: dict, updated: dict, checksums: dict) -> None:
    file, error_parts, _ = open_matchups(matchups / name)
    tables = {}
    for part, error_part in error_parts.items():
        _, kept, change = updated[part]
        errors = read_errors(file, error_part, parts[part][1], 1)[kept] + change
        tables[part] = pyarrow.table({"error": pyarrow.array(errors, pyarrow.int32(), from_pandas=True)})
    _write_parts(output / name, file, tables, checksums)


def _checksum(table: pyarrow.Table, steps: dict[str, float]) -> str:
    columns = [table[name].fill_null(MISSING).to_numpy().astype("<i4").tobytes() for name in steps]
    return hashlib.sha256(b"".join(columns)).hexdigest()[:16]


def _write_parts(path: Path, like: pyarrow.parquet.ParquetFile, tables: dict, checksums: dict) -> None:
    """Write one row group per lead day and layer, with the description and the columns of the file `like`."""
    description = json.loads(like.schema_arrow.metadata[b"oceanbench"])
    for part in description["parts"]:
        key = (part["lead_day"], part["layer"])
        part |= {"rows": len(tables[key]), "checksum": checksums[key]}
    schema = like.schema_arrow.with_metadata({"oceanbench": json.dumps(description, separators=(",", ":"))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with pyarrow.parquet.ParquetWriter(
        path,
        schema,
        compression="zstd",
        compression_level=9,
        use_dictionary=[name for name in schema.names if name not in description["steps"]],
        column_encoding={name: "DELTA_BINARY_PACKED" for name in description["steps"]},
    ) as writer:
        for table in tables.values():
            writer.write_table(table.cast(schema), row_group_size=max(1, len(table)))


def _write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, indent=1) + "\n")
