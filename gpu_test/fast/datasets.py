# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The model and reference files, seen as compressed arrays with a grid."""

import numpy
import pandas
import xarray
from fast.copernicus import open_copernicus_store
from fast.reader import ChunkReader, PendingRead, WebStore, open_arrays

from oceanbench.core import challenger_datasets
from oceanbench.core.climate_forecast_standard_names import StandardVariable
from oceanbench.core.dataset_utils import Variable
from oceanbench.core.references.glo12 import _glo12_1_4_path
from oceanbench.core.references.glorys import _glorys_1_4_path

HEIGHT = Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key()
TEMPERATURE = Variable.SEA_WATER_POTENTIAL_TEMPERATURE.key()
SALINITY = Variable.SEA_WATER_SALINITY.key()
NORTHWARD = Variable.NORTHWARD_SEA_WATER_VELOCITY.key()
EASTWARD = Variable.EASTWARD_SEA_WATER_VELOCITY.key()

STANDARD_NAMES = {
    StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value: HEIGHT,
    StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value: TEMPERATURE,
    StandardVariable.SEA_WATER_SALINITY.value: SALINITY,
    StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value: NORTHWARD,
    StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value: EASTWARD,
}
CURRENTS = [StandardVariable.NORTHWARD_SEA_WATER_VELOCITY.value, StandardVariable.EASTWARD_SEA_WATER_VELOCITY.value]

GLORYS = "glorys_reanalysis"
GLO12_ANALYSIS = "glo12_analysis"
COPERNICUS_DATASETS = {
    GLORYS: {"cmems_mod_glo_phy_my_0.083deg_P1D-m": list(STANDARD_NAMES)},
    GLO12_ANALYSIS: {
        "cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m": [StandardVariable.SEA_WATER_POTENTIAL_TEMPERATURE.value],
        "cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m": [StandardVariable.SEA_WATER_SALINITY.value],
        "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m": CURRENTS,
        "cmems_mod_glo_phy_anfc_0.083deg_P1D-m": [StandardVariable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.value],
    },
}
QUARTER_DEGREE_PATHS = {GLORYS: _glorys_1_4_path, GLO12_ANALYSIS: _glo12_1_4_path}


def _decoded_dtype(array) -> numpy.dtype:
    """The type xarray gives to the values once the missing values, scale and offset are applied."""
    stored = xarray.Variable(
        ("x",), numpy.zeros(1, array.stored_dtype), {**array.attributes, "_FillValue": array.fill_value}
    )
    stored.attrs.pop("units", None)
    return xarray.conventions.decode_cf_variable("x", stored).dtype


class FieldFiles:
    """The five fields of one dataset. Levels are counted from the surface."""

    def __init__(self, reader: ChunkReader, stores: list, first_day=None):
        self.reader = reader
        self.fields, self.arrays = {}, {}
        for store in stores:
            arrays = open_arrays(store)
            for path, array in arrays.items():
                key = STANDARD_NAMES.get(array.attributes.get("standard_name"))
                if key and len(array.shape) >= 3 and key not in self.fields:
                    array.dtype = _decoded_dtype(array)
                    self.fields[key], self.arrays[key] = array, arrays
        missing = set(STANDARD_NAMES.values()) - set(self.fields)
        if missing:
            raise ValueError(f"No field for {sorted(missing)}")
        _, depth, latitude, longitude = self.fields[TEMPERATURE].dimensions
        self.latitude = self._coordinate(TEMPERATURE, latitude)
        self.longitude = self._coordinate(TEMPERATURE, longitude)
        depths = numpy.abs(self._coordinate(TEMPERATURE, depth))
        self.stored_level = numpy.argsort(depths)
        self.depths = depths[self.stored_level]
        self.days = {}
        if first_day is None:
            self.days = {key: self._days(key) for key in self.fields}

    def _coordinate(self, key: str, name: str) -> numpy.ndarray:
        folder = self.fields[key].path.rpartition("/")[0]
        array = self.arrays[key][f"{folder}/{name}" if folder else name]
        values = self.reader.read(array, *[None] * len(array.shape))
        return values if isinstance(values, numpy.ndarray) else values.get()

    def _days(self, key: str) -> numpy.ndarray:
        name = self.fields[key].dimensions[0]
        attributes = self.arrays[key][name].attributes
        return xarray.coding.times.decode_cf_datetime(
            self._coordinate(key, name), attributes["units"], attributes.get("calendar", "standard")
        ).astype("datetime64[D]")

    def request(self, key: str, first_day, leads: numpy.ndarray, levels=(0,)) -> PendingRead:
        array = self.fields[key]
        first_index = 0
        if self.days:
            (first_index,) = numpy.flatnonzero(self.days[key] == numpy.datetime64(first_day, "D"))
        if len(array.shape) == 3:
            return self.reader.request(array, first_index + leads, None, None)
        stored = self.stored_level[list(levels)] if array.shape[1] == len(self.depths) else [0]
        return self.reader.request(array, first_index + leads, stored, None, None)


def nearest(values: numpy.ndarray, targets) -> numpy.ndarray:
    return pandas.Index(values).get_indexer(targets, method="nearest")


class ModelDataset:
    """One file for each start, in our bucket."""

    def __init__(self, reader: ChunkReader, name: str):
        self.reader = reader
        self.path = getattr(challenger_datasets, f"_{name}_dataset_path")

    def at(self, start) -> FieldFiles:
        return FieldFiles(self.reader, [WebStore(self.path(pandas.Timestamp(start).to_pydatetime()))], start)


class QuarterDegreeReference:
    def __init__(self, reader: ChunkReader, name: str):
        self.reader, self.path = reader, QUARTER_DEGREE_PATHS[name]

    def at(self, start) -> FieldFiles:
        return FieldFiles(self.reader, [WebStore(self.path(start))], start)


class TwelfthDegreeReference:
    """One long time series in the Copernicus Marine store, opened once for all starts."""

    def __init__(self, reader: ChunkReader, name: str, first_day, last_day):
        self.reader, self.files = reader, None
        self.stores = [
            open_copernicus_store(dataset_id, names, str(first_day)[:10], str(last_day)[:10])
            for dataset_id, names in COPERNICUS_DATASETS[name].items()
        ]

    def at(self, start) -> FieldFiles:
        if self.files is None:
            self.files = FieldFiles(self.reader, self.stores)
        return self.files
