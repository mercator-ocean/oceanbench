# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""All scores of one or several models, with reading and computing at the same time.

python fast/evaluate.py OUTPUT_FOLDER [--gpu] [--cache FOLDER] CHALLENGER_FILE...

The references and the observations are read and prepared once for all the models of the run. The start dates come from
OCEANBENCH_START_DATES, as in a normal evaluation. The same code runs with numpy or with cupy.
"""

import argparse
import hashlib
import json
import pickle
import resource
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy
import pandas
import xarray
from fast.datasets import (
    EASTWARD,
    GLO12_ANALYSIS,
    GLORYS,
    HEIGHT,
    NORTHWARD,
    SALINITY,
    TEMPERATURE,
    ModelDataset,
    QuarterDegreeReference,
    TwelfthDegreeReference,
    nearest,
)
from fast.drift import Drift, mean_distance
from fast.observation_days import ObservationDays
from fast.observations import ObservationScores, load_prepared, needed_levels, save_prepared
from fast.reader import ChunkReader
from fast.scores import (
    GeostrophicCurrents,
    GriddedScores,
    MixedLayerDepth,
    SalinityConversion,
    rmsd_and_missing_fraction,
)

from oceanbench.core.classIV import class4_table_from_sums
from oceanbench.core.classIV_support import (
    VELOCITY_TARGET_DEPTH_METERS,
    _convert_forecast_ssh_to_sla,
    class4_population_layers,
)
from oceanbench.core.climate_forecast_standard_names import rename_dataset_with_standard_names
from oceanbench.core.dataset_utils import (
    DEPTH_BINS_DEFAULT,
    DepthLevel,
    Dimension,
    Variable,
    is_global_longitude_grid,
)
from oceanbench.core.evaluate import (
    open_challenger_dataset,
    read_challenger_python_code,
    resolve_evaluation_region,
    start_date_selection_from_environment,
)
from oceanbench.core.lagrangian_support import mean_weekly_lagrangian_deviations
from oceanbench.core.lagrangian_trajectory import _get_random_ocean_points_from_file, lagrangian_score_table
from oceanbench.core.metrics import _lagrangian_particle_count
from oceanbench.core.ocean_mask import ocean_mask
from oceanbench.core.resolution import get_dataset_resolution
from oceanbench.core.rmsd import DEPTH_LABELS, _ocean_mask_on_challenger_grid, _to_pretty_dataframe
from oceanbench.core.runtime_configuration import runtime_configuration_from_environment, set_runtime_configuration
from oceanbench.core.scores import scores_document, write_scores_file

REFERENCES = (GLORYS, GLO12_ANALYSIS)
VARIABLES = [
    Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID,
    Variable.SEA_WATER_POTENTIAL_TEMPERATURE,
    Variable.SEA_WATER_SALINITY,
    Variable.NORTHWARD_SEA_WATER_VELOCITY,
    Variable.EASTWARD_SEA_WATER_VELOCITY,
]
VARIABLE_KEYS = [variable.key() for variable in VARIABLES]
GEOSTROPHIC_VARIABLES = [
    Variable.GEOSTROPHIC_NORTHWARD_SEA_WATER_VELOCITY,
    Variable.GEOSTROPHIC_EASTWARD_SEA_WATER_VELOCITY,
]
SCORED_DEPTHS = [level.value for level in DepthLevel]
MIXED_LAYER_DEPTH_LIMIT = 600.0
COORDINATE_TOLERANCE = 1e-4
PARTICLE_SEED = 123
STARTS_PREPARED_AHEAD = 2
# No observation is scored below these depths, so the levels to read are known before the observations are.
DEEPEST_OBSERVATION = {
    TEMPERATURE: max(bottom for _, bottom in DEPTH_BINS_DEFAULT.values()),
    SALINITY: max(bottom for _, bottom in DEPTH_BINS_DEFAULT.values()),
    NORTHWARD: VELOCITY_TARGET_DEPTH_METERS,
    EASTWARD: VELOCITY_TARGET_DEPTH_METERS,
}


def pick(values, wanted, read):
    """The wanted levels of an array [lead, level, latitude, longitude] that holds the levels `read`."""
    positions = numpy.searchsorted(read, wanted)
    if (numpy.diff(positions) == 1).all():
        return values[:, positions[0] : positions[-1] + 1]
    return values[:, positions]


def shared_depth_levels(depths: numpy.ndarray, levels: numpy.ndarray) -> numpy.ndarray:
    return levels[depths[levels] <= MIXED_LAYER_DEPTH_LIMIT]


class Model:
    """One challenger: its grid, its levels, its sums and its tables."""

    def __init__(self, xp, reader: ChunkReader, path: str, selection, mask):
        self.xp, self.name = xp, Path(path).stem
        self.code = read_challenger_python_code(path)
        self.challenger = open_challenger_dataset(self.code, selection)
        dataset = rename_dataset_with_standard_names(self.challenger)
        self.files = ModelDataset(reader, self.name)
        self.starts = dataset[Dimension.FIRST_DAY_DATETIME.key()].values
        self.leads = dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
        self.latitude = dataset[Dimension.LATITUDE.key()].values
        self.longitude = dataset[Dimension.LONGITUDE.key()].values
        self.depths = dataset[Dimension.DEPTH.key()].values
        self.is_global = bool(is_global_longitude_grid(self.longitude))
        self.resolution = get_dataset_resolution(dataset)
        self.grid = xarray.Dataset(
            coords={Dimension.LATITUDE.key(): self.latitude, Dimension.LONGITUDE.key(): self.longitude}
        )
        self.is_ocean = xp.asarray(_ocean_mask_on_challenger_grid(mask, self.grid).values.astype(bool))
        self.scores = GriddedScores(xp, self.latitude, reader.pool)
        self.scored_levels = nearest(self.depths, SCORED_DEPTHS)
        self.mixed_layer_levels = shared_depth_levels(self.depths, numpy.arange(len(self.depths)))
        zeros = xarray.DataArray(
            numpy.zeros((self.latitude.size, self.longitude.size)), coords=self.grid.coords, dims=list(self.grid.coords)
        )
        self.sea_level_anomaly_shift = xp.asarray(_convert_forecast_ssh_to_sla(zeros, HEIGHT).values)
        shape = (len(self.starts), self.leads)
        self.variable_sums = {name: numpy.full((*shape, 5, len(SCORED_DEPTHS), 3), numpy.nan) for name in REFERENCES}
        self.mixed_layer_sums = {name: numpy.full((*shape, 3), numpy.nan) for name in REFERENCES}
        self.geostrophic_sums = {name: numpy.full((*shape, 2, 3), numpy.nan) for name in REFERENCES}
        self.distances = {name: [] for name in REFERENCES}
        self.observation_sums = []
        self.seeds = None

    def match_reference(self, name: str, files) -> None:
        for own, other in ((self.latitude, files.latitude), (self.longitude, files.longitude)):
            if own.size != other.size or numpy.abs(own - other).max() > COORDINATE_TOLERANCE:
                raise ValueError(f"{self.name} and {name} are not on the same grid, the prototype does not cover this")
        same_depths = nearest(files.depths, self.depths)
        if self.resolution == "twelfth_degree":
            scored = same_depths[nearest(files.depths[same_depths], SCORED_DEPTHS)]
        else:
            scored = nearest(files.depths, SCORED_DEPTHS)
        self.reference_levels = getattr(self, "reference_levels", {})
        self.reference_levels[name] = {
            "scored": scored,
            "mixed_layer": shared_depth_levels(files.depths, same_depths),
            "surface": int(same_depths[0]),
        }

    def start_observations(self, prepared, leads: int) -> None:
        self.at_observations = {}
        for key, observations in prepared.items():
            depths = numpy.array([0.0]) if key == HEIGHT else self.depths
            self.at_observations[key] = ObservationScores(
                self.xp, self.latitude, self.longitude, depths, self.is_global, observations, leads
            )

    def observed_levels(self, key: str) -> int:
        return needed_levels(self.depths, numpy.array(DEEPEST_OBSERVATION[key]))

    def find_seeds(self, height) -> None:
        """Same random points as the normal evaluation, from the points with a height on the first day."""
        height = height if isinstance(height, numpy.ndarray) else height.get()
        dimensions = [
            Dimension.FIRST_DAY_DATETIME.key(),
            Dimension.LEAD_DAY_INDEX.key(),
            Dimension.LATITUDE.key(),
            Dimension.LONGITUDE.key(),
        ]
        dataset = xarray.Dataset({HEIGHT: (dimensions, height[None, None])}, coords=self.grid.coords)
        count = _lagrangian_particle_count(dataset, dataset, None)
        self.seeds = _get_random_ocean_points_from_file(dataset, variable_name=HEIGHT, n=count, seed=PARTICLE_SEED)

    def drift_one_more_day(self, lead: int, currents) -> None:
        """`currents` is the surface current of the model, then of each reference, for this lead day."""
        if lead == 0:
            self.drift = Drift(
                self.xp, self.latitude, self.longitude, self.is_global, *self.seeds, datasets_count=1 + len(REFERENCES)
            )
            y, x = self.drift.y, self.drift.x
            self.start_distances = []
        currents = self.drift.surface_current(*currents)
        if lead > 0:
            y, x = self.drift.advance_one_day(self.today, currents)
        self.today = currents
        self.start_distances.append(
            [float(mean_distance(self.xp, y[0], x[0], y[place], x[place])) for place in range(1, 1 + len(REFERENCES))]
        )
        if lead == self.leads - 1:
            for name, distances in zip(REFERENCES, numpy.array(self.start_distances).T):
                self.distances[name].append(distances)
            for key in VARIABLE_KEYS:
                if key in self.at_observations:
                    self.observation_sums.append(self.at_observations[key].table(key))
            self.today = self.drift = self.at_observations = None

    def tables(self, with_observations: bool = True) -> dict:
        tables = {}
        for name in REFERENCES:
            tables[f"rmsd_of_variables_compared_to_{name}"] = self._gridded_table(VARIABLES, self.variable_sums[name])
            tables[f"rmsd_of_mixed_layer_depth_compared_to_{name}"] = self._gridded_table(
                [Variable.MIXED_LAYER_DEPTH], self.mixed_layer_sums[name][:, :, None, None]
            )
            tables[f"rmsd_of_geostrophic_currents_compared_to_{name}"] = self._gridded_table(
                GEOSTROPHIC_VARIABLES, self.geostrophic_sums[name][:, :, :, None]
            )
            tables[f"deviation_of_lagrangian_trajectories_compared_to_{name}"] = lagrangian_score_table(
                mean_weekly_lagrangian_deviations(self.distances[name]), self.leads
            )
        if not with_observations:
            return tables
        tables["rmsd_of_variables_compared_to_observations"] = class4_table_from_sums(
            pandas.concat(self.observation_sums, ignore_index=True), self.leads
        )
        return tables

    def _gridded_table(self, variables, sums) -> pandas.DataFrame:
        """`sums` is [start, lead, variable, depth, 3]. The sea surface height has one depth only."""
        scores, missing = {}, {}
        lead_key, depth_key = Dimension.LEAD_DAY_INDEX.key(), Dimension.DEPTH.key()
        has_depths = sums.shape[3] > 1
        for place, variable in enumerate(variables):
            if not has_depths or variable.key() == HEIGHT:
                by_lead, missing_fraction = rmsd_and_missing_fraction(sums[:, :, place, 0])
                scores[variable.key()] = (lead_key, by_lead)
                missing[variable.key()] = ((), missing_fraction)
            else:
                by_depth = [rmsd_and_missing_fraction(sums[:, :, place, depth]) for depth in range(sums.shape[3])]
                scores[variable.key()] = ((lead_key, depth_key), numpy.stack([item[0] for item in by_depth], axis=1))
                missing[variable.key()] = (depth_key, numpy.array([item[1] for item in by_depth]))
        depths = {depth_key: list(DEPTH_LABELS.values())} if has_depths else {}
        return _to_pretty_dataframe(
            xarray.Dataset(scores, coords=depths), variables, xarray.Dataset(missing, coords=depths)
        )


class Evaluation:
    def __init__(self, xp, reader: ChunkReader, models: list[Model], mask, cache: Path | None, tasks_read_ahead: int):
        self.xp, self.reader, self.models, self.cache = xp, reader, models, cache
        self.tasks_read_ahead = tasks_read_ahead
        self.starts, self.leads = models[0].starts, models[0].leads
        for model in models:
            if model.resolution != models[0].resolution or list(model.starts) != list(self.starts):
                raise ValueError("The models of one run need the same grid spacing and the same start dates")
        self.is_twelfth = models[0].resolution == "twelfth_degree"
        self.leads_at_once = 1 if self.is_twelfth else self.leads
        self.observation_days = ObservationDays(
            VARIABLE_KEYS, self.leads, self.starts, class4_population_layers(mask)
        )
        self.helpers = {}
        self.seconds = {}
        self.observation_thread, self.conversion_thread = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        last_day = self.starts[-1] + numpy.timedelta64(self.leads - 1, "D")
        self.references = {
            name: TwelfthDegreeReference(reader, name, self.starts[0], last_day)
            if self.is_twelfth
            else QuarterDegreeReference(reader, name)
            for name in REFERENCES
        }
        if cache:
            cache.mkdir(parents=True, exist_ok=True)

    def prepared_observations(self, start_index: int) -> Future:
        """The observations of one start, prepared in the background or taken from the cache."""
        start = self.starts[start_index]
        path = self.cache / f"observations-{str(start)[:10]}-{self.leads}.npz" if self.cache else None
        if path and path.exists():
            return self.observation_thread.submit(load_prepared, path)
        prepared = self.observation_days.start(start)

        def save():
            save_prepared(path, prepared.result())
            return prepared.result()

        return self.observation_thread.submit(save) if path else prepared

    def run(self) -> None:
        observations, waiting = deque(), deque()
        for start_index in range(len(self.starts)):
            for coming in range(start_index + len(observations), min(len(self.starts), start_index + STARTS_PREPARED_AHEAD)):
                observations.append(self.prepared_observations(coming))
            prepared = observations.popleft()
            files = self._open(start_index)
            if start_index == 0:
                self._prepare_mixed_layers(files)
            for first_lead in range(0, self.leads, self.leads_at_once):
                leads = numpy.arange(first_lead, min(self.leads, first_lead + self.leads_at_once))
                waiting_tasks = (
                    lambda: self._heights(start_index, leads, files, prepared),
                    lambda: self._tracers(start_index, leads, files),
                    lambda: self._currents(start_index, leads, files),
                )
                for prepare in waiting_tasks:
                    waiting.append(prepare())
                    if len(waiting) > self.tasks_read_ahead:
                        self._finish(waiting.popleft())
        while waiting:
            self._finish(waiting.popleft())

    def _count(self, name: str, began: float) -> None:
        self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - began

    def _finish(self, task) -> None:
        name, compute = task
        began, waited, decoded = time.perf_counter(), self.reader.waiting_seconds, self.reader.decoding_seconds
        compute()
        if self.reader.is_gpu:
            self.xp.cuda.get_current_stream().synchronize()
        self._count(name, began)
        self.seconds[f"{name} waiting"] = (
            self.seconds.get(f"{name} waiting", 0.0) + self.reader.waiting_seconds - waited
        )
        self.seconds[f"{name} decoding"] = (
            self.seconds.get(f"{name} decoding", 0.0) + self.reader.decoding_seconds - decoded
        )

    def _open(self, start_index: int) -> dict:
        """The files of each reference, by name, and of each model, by place."""
        began = time.perf_counter()
        start = self.starts[start_index]
        files = {name: reference.at(start) for name, reference in self.references.items()}
        files.update({place: model.files.at(start) for place, model in enumerate(self.models)})
        for model in self.models:
            for name in REFERENCES:
                model.match_reference(name, files[name])
        self._count("open", began)
        return files

    def _request(self, start_index: int, leads, files, key: str, levels: dict) -> dict:
        start = self.starts[start_index]
        return {source: files[source].request(key, start, leads, levels[source]) for source in files}

    def _result(self, pending: dict, source):
        """Decoded values of one dataset. The compressed ones are forgotten."""
        return self.reader.result(pending.pop(source))

    def _to_host(self, values) -> numpy.ndarray:
        return values.get() if self.reader.is_gpu else values

    def _heights(self, start_index: int, leads, files, prepared):
        pending = self._request(start_index, leads, files, HEIGHT, dict.fromkeys(files, (0,)))

        def compute():
            references = {}
            for name in REFERENCES:
                height = self._result(pending, name)
                height = height.reshape(len(leads), *height.shape[-2:])
                references[name] = height, self._geostrophic(files[name], height)
            for place, model in enumerate(self.models):
                height = self._result(pending, place)
                height = height.reshape(len(leads), *height.shape[-2:])
                if leads[0] == 0:
                    began = time.perf_counter()
                    observations = prepared.result()
                    self._count("waiting for observations", began)
                    model.start_observations(observations, self.leads)
                if model.seeds is None:
                    model.find_seeds(height[0])
                currents = self._geostrophic(model, height)
                rows, scores = self._scored_rows(model)
                for name, (reference_height, reference_currents) in references.items():
                    sums = model.scores.sums(height, reference_height, model.is_ocean[0])
                    model.variable_sums[name][start_index, leads, 0, 0] = self._to_host(sums)
                    for component in range(2):
                        sums = scores.sums(
                            currents[component], reference_currents[component], model.is_ocean[0][rows, :]
                        )
                        model.geostrophic_sums[name][start_index, leads, component] = self._to_host(sums)
                if HEIGHT in model.at_observations:
                    for place_of_lead, lead in enumerate(leads):
                        anomaly = height[place_of_lead] + model.sea_level_anomaly_shift
                        model.at_observations[HEIGHT].add(int(lead), anomaly[None])

        return "heights", compute

    def _scored_rows(self, grid):
        key = ("rows", grid.latitude.tobytes())
        if key not in self.helpers:
            _, own = self._geostrophic_helper(grid)
            self.helpers[key] = own, GriddedScores(self.xp, grid.latitude[own], self.reader.pool)
        return self.helpers[key]

    def _geostrophic_helper(self, grid):
        key = ("geostrophic", grid.latitude.tobytes(), grid.longitude.tobytes())
        if key not in self.helpers:
            is_global = bool(is_global_longitude_grid(grid.longitude))
            currents = GeostrophicCurrents(self.xp, grid.latitude, grid.longitude, is_global)
            self.helpers[key] = currents, numpy.flatnonzero(currents.is_scored_row)
        return self.helpers[key]

    def _geostrophic(self, grid, height):
        """Northward then eastward currents, on the rows away from the equator."""
        currents, rows = self._geostrophic_helper(grid)
        rows = self.xp.asarray(rows)

        def of_lead(field):
            eastward, northward = currents(field)
            return northward[rows], eastward[rows]

        if self.reader.is_gpu:
            by_lead = [of_lead(field) for field in height]
        else:
            by_lead = list(self.reader.pool.map(of_lead, height))
        return [self.xp.stack([item[component] for item in by_lead]) for component in range(2)]

    def _salinity_conversion(self, grid, levels) -> tuple:
        """The conversion of a grid, computed once in the background. It takes long on a 1/12 degree grid."""
        depths = grid.depths[levels]
        key = ("salinity", depths.tobytes(), grid.latitude.tobytes(), grid.longitude.tobytes())
        if key not in self.helpers:
            self.helpers[key] = self.conversion_thread.submit(
                SalinityConversion, depths, grid.latitude, grid.longitude, self.reader.pool
            )
        return key, self.helpers[key]

    def _prepare_mixed_layers(self, files) -> None:
        for model in self.models:
            self._salinity_conversion(model, model.mixed_layer_levels)
            for name in REFERENCES:
                self._salinity_conversion(files[name], list(model.reference_levels[name]["mixed_layer"]))

    def _mixed_layer_helper(self, grid, levels) -> MixedLayerDepth:
        key, conversion = self._salinity_conversion(grid, levels)
        if not isinstance(conversion, MixedLayerDepth):
            began = time.perf_counter()
            self.helpers[key] = MixedLayerDepth(self.xp, grid.depths[levels], conversion.result(), self.reader.pool)
            self._count("waiting for salinity conversion", began)
        return self.helpers[key]

    def _mixed_layer_path(self, start_index: int, lead, name: str, levels) -> Path:
        day = str(self.starts[start_index] + numpy.timedelta64(int(lead), "D"))[:10]
        label = hashlib.sha256(numpy.asarray(levels).tobytes()).hexdigest()[:10]
        return self.cache / f"mixed-layer-{name}-{self.models[0].resolution}-{label}-{day}.npy"

    def _tracers(self, start_index: int, leads, files):
        levels, kept = {}, {}
        for name in REFERENCES:
            wanted = [model.reference_levels[name]["scored"] for model in self.models]
            for chosen in {tuple(model.reference_levels[name]["mixed_layer"].tolist()) for model in self.models}:
                paths = [self._mixed_layer_path(start_index, lead, name, chosen) for lead in leads] if self.cache else []
                if paths and all(path.exists() for path in paths):
                    kept[name, chosen] = self.reader.pool.submit(lambda paths=paths: [numpy.load(p) for p in paths])
                else:
                    wanted.append(chosen)
            levels[name] = numpy.unique(numpy.concatenate(wanted))
        for place, model in enumerate(self.models):
            observed = max(model.observed_levels(key) for key in (TEMPERATURE, SALINITY))
            levels[place] = numpy.unique(
                numpy.concatenate([model.scored_levels, model.mixed_layer_levels, numpy.arange(observed)])
            )
        pending = {key: self._request(start_index, leads, files, key, levels) for key in (TEMPERATURE, SALINITY)}

        def reference_mixed_layer(name: str, chosen: tuple, temperature, salinity):
            if (name, chosen) in kept:
                return self.xp.asarray(numpy.stack(kept[name, chosen].result()))
            depth = self._mixed_layer_helper(files[name], list(chosen))(
                pick(temperature, chosen, levels[name]), pick(salinity, chosen, levels[name])
            )
            if self.cache:
                for lead, values in zip(leads, self._to_host(depth)):
                    numpy.save(self._mixed_layer_path(start_index, lead, name, chosen), values)
            return depth

        def compute():
            references, mixed_layers = {}, {}
            for name in REFERENCES:
                fields = [self._result(pending[key], name) for key in (TEMPERATURE, SALINITY)]
                for model in self.models:
                    chosen = tuple(model.reference_levels[name]["mixed_layer"].tolist())
                    if (name, chosen) not in mixed_layers:
                        mixed_layers[name, chosen] = reference_mixed_layer(name, chosen, *fields)
                scored = numpy.unique(numpy.concatenate([m.reference_levels[name]["scored"] for m in self.models]))
                # A copy of the scored levels, so that the memory of the others is free before the next reference.
                references[name] = scored, [pick(field, scored, levels[name]) + 0 for field in fields]
                del fields
            for place, model in enumerate(self.models):
                fields = [self._result(pending[key], place) for key in (TEMPERATURE, SALINITY)]
                self._score_levels(start_index, leads, model, (1, 2), fields, levels[place], references)
                depth = self._mixed_layer_helper(model, model.mixed_layer_levels)(
                    *(pick(field, model.mixed_layer_levels, levels[place]) for field in fields)
                )
                for name in REFERENCES:
                    chosen = tuple(model.reference_levels[name]["mixed_layer"].tolist())
                    sums = model.scores.sums(depth, mixed_layers[name, chosen], model.is_ocean[0])
                    model.mixed_layer_sums[name][start_index, leads] = self._to_host(sums)
                self._score_observations(leads, model, (TEMPERATURE, SALINITY), fields)
                del fields

        return "tracers", compute

    def _currents(self, start_index: int, leads, files):
        levels = {}
        for name in REFERENCES:
            wanted = [model.reference_levels[name]["scored"] for model in self.models]
            levels[name] = numpy.unique(
                numpy.concatenate([*wanted, [model.reference_levels[name]["surface"] for model in self.models]])
            )
        for place, model in enumerate(self.models):
            observed = max(model.observed_levels(key) for key in (NORTHWARD, EASTWARD))
            levels[place] = numpy.unique(numpy.concatenate([model.scored_levels, numpy.arange(observed)]))
        keys = (NORTHWARD, EASTWARD)
        pending = {key: self._request(start_index, leads, files, key, levels) for key in keys}

        def compute():
            references = {
                name: (levels[name], [self._result(pending[key], name) for key in keys]) for name in REFERENCES
            }
            for place, model in enumerate(self.models):
                fields = [self._result(pending[key], place) for key in keys]
                self._score_levels(start_index, leads, model, (3, 4), fields, levels[place], references)
                self._score_observations(leads, model, keys, fields)
                for place_of_lead, lead in enumerate(leads):
                    surface = [
                        [field[place_of_lead, 0] for field in fields],
                        *(
                            [
                                field[
                                    place_of_lead,
                                    int(numpy.searchsorted(levels[name], model.reference_levels[name]["surface"])),
                                ]
                                for field in references[name][1]
                            ]
                            for name in REFERENCES
                        ),
                    ]
                    # The drift takes the eastward component first.
                    components = [self.xp.stack([item[component] for item in surface]) for component in (1, 0)]
                    model.drift_one_more_day(int(lead), components)

        return "currents", compute

    def _score_levels(self, start_index, leads, model, places, fields, read, references) -> None:
        for place, field, component in zip(places, fields, range(2)):
            values = pick(field, model.scored_levels, read)
            for name, (reference_read, reference_fields) in references.items():
                reference = pick(reference_fields[component], model.reference_levels[name]["scored"], reference_read)
                sums = model.scores.sums(values, reference, model.is_ocean)
                model.variable_sums[name][start_index, leads, place] = self._to_host(sums)

    def _score_observations(self, leads, model, keys, fields) -> None:
        for key, field in zip(keys, fields):
            if key in model.at_observations:
                scores = model.at_observations[key]
                for place_of_lead, lead in enumerate(leads):
                    scores.add(int(lead), field[place_of_lead, : scores.levels])


def _pod_number(name: str, key: str | None = None) -> float:
    """A number the system keeps for all processes of the pod since its start. Zero if it is not there."""
    path = Path("/sys/fs/cgroup") / name
    if not path.exists():
        return 0
    words = path.read_text().split()
    return float(words[words.index(key) + 1 if key else 0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("challengers", nargs="+")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--requests", type=int, default=96)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--ahead", type=int, default=4, help="Number of tasks read ahead. Fewer take less memory.")
    arguments = parser.parse_args()
    if arguments.gpu:
        import cupy as xp
    else:
        xp = numpy

    began = time.perf_counter()
    set_runtime_configuration(runtime_configuration_from_environment())
    selection = start_date_selection_from_environment()
    region = resolve_evaluation_region(None)
    reader = ChunkReader(xp, requests_at_once=arguments.requests, threads=arguments.threads)
    mask = ocean_mask()
    models = [Model(xp, reader, path, selection, mask) for path in arguments.challengers]
    evaluation = Evaluation(xp, reader, models, mask, arguments.cache, arguments.ahead)
    evaluation._count("prepare", began)
    began_starts = time.perf_counter()
    evaluation.run()
    evaluation._count("all starts", began_starts)
    began_tables = time.perf_counter()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for model in models:
        sums = {
            name: getattr(model, name)
            for name in ("variable_sums", "mixed_layer_sums", "geostrophic_sums", "distances", "observation_sums")
        }
        (arguments.output / f"{model.name}-sums.pkl").write_bytes(pickle.dumps(sums))
    for model in models:
        timings = {"total": time.perf_counter() - began}
        document = scores_document(
            model.name, model.code, model.challenger, region, model.tables(), timings, selection
        )
        write_scores_file(document, str(arguments.output / f"{model.name}.json"))
    evaluation._count("tables", began_tables)
    evaluation._count("total", began)
    report = {
        "models": [model.name for model in models],
        "starts": len(evaluation.starts),
        "gpu": arguments.gpu,
        "seconds": evaluation.seconds,
        "cpu_seconds": time.process_time(),
        "cpu_seconds_of_pod": _pod_number("cpu.stat", "usage_usec") / 1e6,
        "peak_memory_of_pod_gb": _pod_number("memory.peak") / 1e9,
        "peak_memory_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9,
        "received_gb": reader.received_bytes / 1e9,
        "decoded_gb": reader.decoded_bytes / 1e9,
        "requests": reader.requests,
        "waiting_seconds": reader.waiting_seconds,
        "decoding_seconds": reader.decoding_seconds,
    }
    if arguments.gpu:
        report["packing_seconds"] = reader.gpu_decoder.packing_seconds
        report["gpu_memory_gb"] = xp.get_default_memory_pool().total_bytes() / 1e9
    (arguments.output / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
