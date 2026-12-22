# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Print how the 1/12 degree references are stored, and how fast one lead day of a field can be read."""

import time

import numpy
from fast.copernicus import open_copernicus_store
from fast.reader import ChunkReader, open_arrays

DATASETS = {
    "cmems_mod_glo_phy_my_0.083deg_P1D-m": ["sea_water_potential_temperature", "sea_surface_height_above_geoid"],
    "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": ["sea_water_potential_temperature"],
    "cmems_mod_glo_phy_anfc_0.083deg_P1D-m": ["sea_surface_height_above_geoid"],
}


def main() -> None:
    reader = ChunkReader(numpy)
    for dataset_id, variables in DATASETS.items():
        began = time.perf_counter()
        store = open_copernicus_store(dataset_id, variables, "2024-01-03", "2024-01-12")
        arrays = open_arrays(store)
        print(dataset_id, f"opened in {time.perf_counter() - began:.1f} s", flush=True)
        for name, array in arrays.items():
            compressor = array.metadata["compressor"] or {}
            print(" ", name, array.shape, array.chunks, array.stored_dtype, array.dimensions, end=" ")
            print(compressor.get("id"), compressor.get("cname"), compressor.get("shuffle"), array.fill_value, end=" ")
            print({key: array.attributes.get(key) for key in ("scale_factor", "add_offset", "units")}, flush=True)
        field = arrays["thetao" if "thetao" in arrays else "zos"]
        selection = [None] * len(field.shape)
        selection[0] = [field.shape[0] - 30]
        if len(field.shape) == 4:
            selection[1] = [0, 1]
        before = reader.received_bytes
        began = time.perf_counter()
        [batch.result() for batch in reader.request(field, *selection).batches]
        seconds = time.perf_counter() - began
        megabytes = (reader.received_bytes - before) / 1e6
        print(f"  read {megabytes:.0f} MB in {seconds:.1f} s, {megabytes / seconds:.0f} MB/s", flush=True)


if __name__ == "__main__":
    main()
