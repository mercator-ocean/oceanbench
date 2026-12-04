# SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
import gc
import hashlib
from contextlib import contextmanager
from time import perf_counter
import uuid
import dask
import numpy
import pandas
import shutil
from parcels import StatusCode
from parcels import (
    FieldSet,
    ParticleSet,
    JITParticle,
    AdvectionRK4,
    FieldSetWarning,
    Variable as ParcelsVariable,
)
import xarray


from oceanbench.core.climate_forecast_standard_names import (
    rename_dataset_with_standard_names,
)
from oceanbench.core.dataset_utils import Dimension, Variable, is_global_longitude_grid
from oceanbench.core.lagrangian_support import (
    LAGRANGIAN_ROW_LABEL,
    all_weekly_lagrangian_deviations,
    mean_weekly_lagrangian_deviations,
    surface_current_dataset,
)
from oceanbench.core.lead_day_utils import lead_day_labels
import logging

logger = logging.getLogger("parcels.tools.loggers")
logger.setLevel(level=logging.WARNING)
import warnings

# Same logger as the steps of evaluate_metrics: the shard step markers also record these sub-steps, with their duration.
_STEP_LOGGER = logging.getLogger("oceanbench.steps")


@contextmanager
def _timed_sub_step(name: str):
    """Log the duration of one part of the Lagrangian step (a ``sub`` event of the step markers), timing only."""
    start = perf_counter()
    try:
        yield
    finally:
        seconds = perf_counter() - start
        _STEP_LOGGER.info(
            "lagrangian %s %.2f s",
            name,
            seconds,
            extra={"step": f"lagrangian {name}", "event": "sub", "seconds": seconds},
        )


warnings.filterwarnings(
    "ignore",
    message=".*'where' used without 'out'.*",
)


class NumberedParticle(JITParticle):
    pid = ParcelsVariable("pid", dtype=numpy.int32)


LEAD_DAY_START = 2
KILOMETERS_PER_DEGREE = 111


def _delete_error_particle(particle, _fieldset, _time):
    if particle.state == StatusCode.ErrorOutOfBounds:
        particle.delete()


def _wrap_particle_longitude(particle, fieldset, time):
    # particle_dlon is defined by parcels in the kernel scope and added to particle.lon after the kernels run
    if particle.lon < fieldset.first_longitude:
        particle_dlon += 360  # noqa
    elif particle.lon >= fieldset.first_longitude + 360:
        particle_dlon -= 360  # noqa


@dataclass(frozen=True)
class LagrangianStartDeviations:
    """
    The mean deviation of each lead day for each start date, in start date order, and the SHA-256 digest of the seeded
    particle positions: what a merge of several evaluations, each on some of the start dates, needs.
    """

    by_start: tuple[numpy.ndarray, ...]
    particles_sha256: str


def deviation_of_lagrangian_trajectories(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    particle_count: int = 10000,
    surface_ocean_mask: xarray.DataArray | None = None,
    keep_start_deviations: bool = False,
) -> pandas.DataFrame | tuple[pandas.DataFrame, LagrangianStartDeviations]:
    """
    The deviation of Lagrangian trajectories advected by the challenger and by the reference surface currents. The
    particles are seeded on the not-NaN sea surface height of the first start date and lead day of the challenger or,
    with ``surface_ocean_mask`` (see ``seeding_surface_ocean_mask``), on that mask regridded to the challenger grid by
    nearest point. With ``keep_start_deviations``, the deviations of each start date are returned too.
    """
    with _timed_sub_step("reference cull"):
        reference_currents = _culled_surface_currents(
            _harmonise_dataset(reference_dataset)
        )
    table, start_deviations = _deviation_of_lagrangian_trajectories(
        _harmonise_dataset(challenger_dataset),
        reference_currents,
        particle_count,
        surface_ocean_mask,
    )
    return (table, start_deviations) if keep_start_deviations else table


def _culled_surface_currents(dataset: xarray.Dataset) -> xarray.Dataset:
    # copernicusmarine references are lazy subsets of the whole archive, with millions of dask tasks per variable.
    # Cull the graph once here, so that each later compute does not walk the whole archive again.
    current_dataset = dataset[
        [
            Variable.EASTWARD_SEA_WATER_VELOCITY.key(),
            Variable.NORTHWARD_SEA_WATER_VELOCITY.key(),
        ]
    ]
    if Dimension.DEPTH.key() in current_dataset.dims:
        current_dataset = current_dataset.isel({Dimension.DEPTH.key(): 0}, drop=True)
    return current_dataset.map(
        lambda data_array: (
            data_array.copy(data=dask.optimize(data_array.data)[0])
            if dask.is_dask_collection(data_array.data)
            else data_array
        ),
        keep_attrs=True,
    )


def seeding_surface_ocean_mask(challenger_dataset: xarray.Dataset) -> xarray.DataArray:
    """
    The mask the particles are seeded on without ``surface_ocean_mask``: the not-NaN sea surface height of the first
    start date and lead day of ``challenger_dataset``. Computed on the first start date of a whole evaluation and given
    to an evaluation of some of its start dates, it seeds the same particles as the whole evaluation.
    """
    return _surface_ocean_point_mask(
        _harmonise_dataset(challenger_dataset),
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
    ).compute()


def _harmonise_dataset(dataset: xarray.Dataset) -> xarray.Dataset:
    return rename_dataset_with_standard_names(dataset)


def lagrangian_particle_count_for_region(
    global_challenger_dataset: xarray.Dataset,
    regional_challenger_dataset: xarray.Dataset,
    *,
    global_particle_count: int = 10000,
    minimum_particle_count: int = 2000,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> int:
    harmonised_global_dataset = _harmonise_dataset(global_challenger_dataset)
    harmonised_regional_dataset = _harmonise_dataset(regional_challenger_dataset)
    global_ocean_point_count = _available_ocean_point_count(
        harmonised_global_dataset,
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
        surface_ocean_mask,
    )
    regional_ocean_point_count = _available_ocean_point_count(
        harmonised_regional_dataset,
        Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
        surface_ocean_mask,
    )
    scaled_particle_count = int(
        round(
            global_particle_count
            * regional_ocean_point_count
            / global_ocean_point_count
        )
    )
    return min(
        regional_ocean_point_count,
        max(minimum_particle_count, scaled_particle_count),
    )


def _particles_sha256(latitudes: numpy.ndarray, longitudes: numpy.ndarray) -> str:
    digest = hashlib.sha256(numpy.ascontiguousarray(latitudes).tobytes())
    digest.update(numpy.ascontiguousarray(longitudes).tobytes())
    return digest.hexdigest()


def lagrangian_score_table(
    deviations: numpy.ndarray, lead_day_stop: int
) -> pandas.DataFrame:
    """The score table of the mean deviation of each lead day, from ``LEAD_DAY_START`` to ``lead_day_stop``."""
    score_dataframe = pandas.DataFrame(
        {LAGRANGIAN_ROW_LABEL: deviations[LEAD_DAY_START - 1 : lead_day_stop]}
    )
    score_dataframe.index = lead_day_labels(LEAD_DAY_START, lead_day_stop)
    return score_dataframe.T


def _deviation_of_lagrangian_trajectories(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    particle_count: int,
    surface_ocean_mask: xarray.DataArray | None,
) -> tuple[pandas.DataFrame, LagrangianStartDeviations]:
    lead_day_stop = challenger_dataset.sizes[Dimension.LEAD_DAY_INDEX.key()]
    with _timed_sub_step("seeding"):
        latitudes, longitudes = _get_random_ocean_points_from_file(
            challenger_dataset,
            variable_name=Variable.SEA_SURFACE_HEIGHT_ABOVE_GEOID.key(),
            n=particle_count,
            seed=123,
            surface_ocean_mask=surface_ocean_mask,
        )
    by_start = tuple(
        numpy.asarray(deviations)
        for deviations in _all_deviation_of_lagrangian_trajectories(
            challenger_dataset,
            reference_dataset,
            latitudes,
            longitudes,
        )
    )
    return lagrangian_score_table(
        mean_weekly_lagrangian_deviations(list(by_start)), lead_day_stop
    ), (
        LagrangianStartDeviations(
            by_start=by_start, particles_sha256=_particles_sha256(latitudes, longitudes)
        )
    )


def _rebuild_time(
    first_day_datetime: numpy.datetime64,
    dataset: xarray.Dataset,
) -> xarray.Dataset:
    first_day = datetime.fromisoformat(str(first_day_datetime))
    return (
        dataset.sel({Dimension.FIRST_DAY_DATETIME.key(): first_day_datetime})
        .rename({Dimension.LEAD_DAY_INDEX.key(): Dimension.TIME.key()})
        .assign(
            {
                Dimension.TIME.key(): [
                    first_day + timedelta(days=int(i))
                    for i in dataset[Dimension.LEAD_DAY_INDEX.key()].values
                ]
            }
        )
    )


def _split_dataset(dataset: xarray.Dataset) -> list[xarray.Dataset]:
    return list(
        map(
            partial(_rebuild_time, dataset=dataset),
            dataset[Dimension.FIRST_DAY_DATETIME.key()].values,
        )
    )


def _all_deviation_of_lagrangian_trajectories(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
):
    return all_weekly_lagrangian_deviations(
        _split_dataset(challenger_dataset),
        _split_dataset(reference_dataset),
        latitudes,
        longitudes,
        _one_deviation_of_lagrangian_trajectories,
    )


def _particle_positions_releasing_field_set(
    dataset: xarray.Dataset,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
    side: str = "",
) -> xarray.Dataset:
    positions = _get_all_particles_positions(
        dataset=dataset, latitudes=latitudes, longitudes=longitudes, side=side
    )
    # The parcels field set and particle set are kept alive by reference cycles: without a collection here, the
    # velocity fields of every simulation stay in memory until Python runs a full collection, which in a long
    # evaluation can be several starts later (about 1.4 GB per start at 1/12 degree).
    gc.collect()
    return positions


def _one_deviation_of_lagrangian_trajectories(
    challenger_dataset: xarray.Dataset,
    reference_dataset: xarray.Dataset,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
):
    challenger_trajectories = _particle_positions_releasing_field_set(
        dataset=surface_current_dataset(challenger_dataset),
        latitudes=latitudes,
        longitudes=longitudes,
        side="challenger",
    )

    reference_trajectories = _particle_positions_releasing_field_set(
        dataset=surface_current_dataset(reference_dataset),
        latitudes=latitudes,
        longitudes=longitudes,
        side="reference",
    )

    with _timed_sub_step("scoring"):
        euclideandistance = euclidean_distance(
            challenger_trajectories, reference_trajectories
        )
    return euclideandistance


def _run_simulation(particle_set: ParticleSet, kernels, runtime_days: int):
    unique_id = uuid.uuid4()
    output_path = f"/tmp/tmp_particles_{unique_id}.zarr"
    output_file = particle_set.ParticleFile(
        name=output_path, outputdt=timedelta(hours=24)
    )
    particle_set.execute(
        kernels,
        runtime=timedelta(days=runtime_days),
        dt=timedelta(minutes=60),
        output_file=output_file,
        verbose_progress=False,
    )
    output_file.write_latest_locations(particle_set, timedelta(days=runtime_days))
    return output_path


def _reorder_particles_by_pid(
    particle_latitudes: numpy.ndarray,
    particle_longitudes: numpy.ndarray,
    particle_ids: numpy.ndarray,
):
    sort_idx = numpy.argsort(particle_ids[:, 0])
    particle_latitudes = particle_latitudes[sort_idx, :]
    particle_longitudes = particle_longitudes[sort_idx, :]
    return particle_latitudes, particle_longitudes


def _read_output_file(file_path: str):
    dataset = xarray.open_zarr(file_path)
    particle_latitudes = dataset.lat.values  # shape: (time, n_particles)
    particle_longitudes = dataset.lon.values
    particle_ids = dataset.pid.values  # shape: (time, n_particles)
    dataset.close()
    shutil.rmtree(file_path)
    return particle_latitudes, particle_longitudes, particle_ids


def _get_all_particles_positions(
    dataset: xarray.Dataset,
    latitudes: numpy.ndarray,
    longitudes: numpy.ndarray,
    side: str = "",
) -> xarray.Dataset:
    prefix = f"{side} " if side else ""
    assert (
        latitudes.shape == longitudes.shape
    ), "latitudes and longitudes must be the same shape"
    variables = {
        "U": Variable.EASTWARD_SEA_WATER_VELOCITY.key(),
        "V": Variable.NORTHWARD_SEA_WATER_VELOCITY.key(),
    }
    dimensions = {"lat": "latitude", "lon": "longitude", "time": "time"}
    # Only the field set is built here: Parcels keeps the currents lazy and reads them during the advection, so their
    # load time is counted in the advection step, not in this one.
    with _timed_sub_step(f"{prefix}field set build"):
        field_set = FieldSet.from_xarray_dataset(dataset, variables, dimensions)
    is_global = is_global_longitude_grid(dataset.longitude.values)
    if is_global:
        field_set.add_constant("first_longitude", float(dataset.longitude.values[0]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FieldSetWarning)
            field_set.add_periodic_halo(zonal=True)

    particle_set = ParticleSet.from_list(
        fieldset=field_set,
        pclass=NumberedParticle,
        lon=longitudes,
        lat=latitudes,
        time=dataset.time[0],
        pid=numpy.arange(len(latitudes)),
    )

    kernels = [
        AdvectionRK4,
        *([_wrap_particle_longitude] if is_global else []),
        _delete_error_particle,
    ]

    runtime_days = len(dataset.time) - 1
    with _timed_sub_step(f"{prefix}advection"):
        output_path = _run_simulation(particle_set, kernels, runtime_days)
        particle_latitudes, particle_longitudes, particle_ids = _read_output_file(
            output_path
        )

    particle_latitudes, particle_longitudes = _reorder_particles_by_pid(
        particle_latitudes, particle_longitudes, particle_ids
    )

    n_particles = latitudes.shape[0]
    n_times = particle_latitudes.shape[1]

    return xarray.Dataset(
        {
            "lat": (["particle", "time"], particle_latitudes),
            "lon": (["particle", "time"], particle_longitudes),
        },
        coords={
            "time": dataset.time[:n_times],
            "particle": numpy.arange(n_particles),
            "lat0": ("particle", latitudes),
            "lon0": ("particle", longitudes),
        },
    )


def _get_random_ocean_points_from_file(
    dataset: xarray.Dataset,
    variable_name: str,
    n: int,
    seed: int,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    mask = _surface_ocean_point_mask(dataset, variable_name, surface_ocean_mask)

    latitude_grid, longitude_grid = numpy.meshgrid(
        dataset[Dimension.LATITUDE.key()],
        dataset[Dimension.LONGITUDE.key()],
        indexing="ij",
    )
    latitude_values = latitude_grid[mask.values]
    longitude_values = longitude_grid[mask.values]

    n_available_ocean_points = int(numpy.count_nonzero(mask.values))
    if n_available_ocean_points == 0:
        raise ValueError(
            "No ocean points available to initialize lagrangian trajectories."
        )

    n = min(n, n_available_ocean_points)

    sampling_probabilities = _ocean_point_area_probabilities(latitude_values)
    numpy.random.seed(seed)
    idx = numpy.random.choice(
        len(latitude_values), n, replace=False, p=sampling_probabilities
    )

    return latitude_values[idx], longitude_values[idx]


def _ocean_point_area_probabilities(latitude_values: numpy.ndarray) -> numpy.ndarray:
    point_weights = numpy.cos(
        numpy.deg2rad(numpy.asarray(latitude_values, dtype=float))
    )
    return point_weights / point_weights.sum()


def _surface_ocean_point_mask(
    dataset: xarray.Dataset,
    variable_name: str,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> xarray.DataArray:
    if surface_ocean_mask is not None:
        return _surface_ocean_mask_on_grid(surface_ocean_mask, dataset)
    variable_values = dataset[variable_name].isel({Dimension.LEAD_DAY_INDEX.key(): 0})
    if Dimension.FIRST_DAY_DATETIME.key() in variable_values.dims:
        variable_values = variable_values.isel({Dimension.FIRST_DAY_DATETIME.key(): 0})
    return ~numpy.isnan(variable_values).squeeze()


def _surface_ocean_mask_on_grid(
    surface_ocean_mask: xarray.DataArray, dataset: xarray.Dataset
) -> xarray.DataArray:
    latitude, longitude = Dimension.LATITUDE.key(), Dimension.LONGITUDE.key()
    if Dimension.DEPTH.key() in surface_ocean_mask.dims:
        surface_ocean_mask = surface_ocean_mask.isel(
            {Dimension.DEPTH.key(): 0}, drop=True
        )
    on_grid = surface_ocean_mask.sel(
        {latitude: dataset[latitude].values, longitude: dataset[longitude].values},
        method="nearest",
    )
    return on_grid.assign_coords(
        {latitude: dataset[latitude].values, longitude: dataset[longitude].values}
    ).astype(bool)


def _available_ocean_point_count(
    dataset: xarray.Dataset,
    variable_name: str,
    surface_ocean_mask: xarray.DataArray | None = None,
) -> int:
    ocean_point_count = int(
        numpy.count_nonzero(
            _surface_ocean_point_mask(dataset, variable_name, surface_ocean_mask).values
        )
    )
    if ocean_point_count == 0:
        raise ValueError(
            "No ocean points available to initialize lagrangian trajectories."
        )
    return ocean_point_count


def euclidean_distance(
    model_set: xarray.Dataset, reference_set: xarray.Dataset
) -> numpy.ndarray:
    model_set["time"] = model_set["time"].dt.floor("D")
    reference_set["time"] = reference_set["time"].dt.floor("D")
    latitude_reference_set_rad = numpy.deg2rad(reference_set["lat"])

    dlatitude = (model_set["lat"] - reference_set["lat"]) * KILOMETERS_PER_DEGREE
    longitude_difference = model_set["lon"] - reference_set["lon"]
    longitude_difference = xarray.where(
        abs(longitude_difference) > 180,
        longitude_difference - 360 * numpy.sign(longitude_difference),
        longitude_difference,
    )
    dlongitude = (
        longitude_difference
        * KILOMETERS_PER_DEGREE
        * numpy.cos(latitude_reference_set_rad)
    )

    distance = numpy.sqrt(dlatitude**2 + dlongitude**2)  # shape: (particle, time)
    distance = distance.mean(axis=0)  # shape: (time,)
    return distance.values
