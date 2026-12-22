# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""Compare scores.py with the functions of the repo on made-up fields. Add the argument gpu to use a card."""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy
import xarray

from fast.scores import (
    GeostrophicCurrents,
    GriddedScores,
    MixedLayerDepth,
    SalinityConversion,
    rmsd_and_missing_fraction,
)
from oceanbench.core import rmsd
from oceanbench.core.geostrophic_currents import compute_geostrophic_currents
from oceanbench.core.mixed_layer_depth import compute_mixed_layer_depth

TEMPERATURE, SALINITY = "sea_water_potential_temperature", "sea_water_salinity"
HEIGHT = "sea_surface_height_above_geoid"
STARTS, LEADS = 2, 3
DEPTHS = numpy.array([0.494025, 9.5, 29.4, 47.37369, 92.32607, 222.4752, 318.12741, 541.08893, 643.56677])
DIMENSIONS = ("first_day_datetime", "lead_day_index", "depth", "latitude", "longitude")


def made_up_dataset(random, latitude, longitude, dtype):
    shape = (STARTS, LEADS, DEPTHS.size, latitude.size, longitude.size)
    bottom = random.integers(0, DEPTHS.size + 3, shape[-2:])
    is_land = numpy.arange(DEPTHS.size)[:, None, None] >= bottom
    warm = 25 * numpy.exp(-DEPTHS / 300)[:, None, None] * numpy.cos(numpy.deg2rad(latitude))[:, None]
    temperature = warm + random.normal(0, 0.3, shape)
    salinity = 34 + DEPTHS[:, None, None] / 1000 + random.normal(0, 0.05, shape)
    salinity[..., :3, :3] = -0.2
    fields = {TEMPERATURE: temperature, SALINITY: salinity}
    for name in ("uo", "vo"):
        fields[name] = random.normal(0, 0.5, shape)
    for field in fields.values():
        field[..., is_land] = numpy.nan
    height = random.normal(0, 0.5, shape[:2] + shape[3:])
    height[..., is_land[0]] = numpy.nan
    variables = {name: (DIMENSIONS, field.astype(dtype)) for name, field in fields.items()}
    variables[HEIGHT] = (DIMENSIONS[:2] + DIMENSIONS[3:], height.astype(dtype))
    return xarray.Dataset(
        variables,
        coords={
            "first_day_datetime": numpy.array(["2024-01-03", "2024-01-10"], dtype="datetime64[ns]"),
            "lead_day_index": numpy.arange(LEADS),
            "depth": DEPTHS,
            "latitude": latitude,
            "longitude": longitude,
        },
    )


def largest_gap(name, ours, theirs):
    ours, theirs = numpy.asarray(ours), numpy.asarray(theirs)
    assert ours.shape == theirs.shape, (name, ours.shape, theirs.shape)
    assert (numpy.isnan(ours) == numpy.isnan(theirs)).all(), f"{name}: missing values differ"
    gap = numpy.abs(ours.astype("f8") - theirs)
    print(f"  {name:28s} absolute {numpy.nanmax(gap):.1e}, relative {numpy.nanmax(gap / numpy.abs(theirs)):.1e}")


def check(xp, latitude, longitude, dtype, is_global):
    to_host = xp.asnumpy if xp.__name__ == "cupy" else numpy.asarray
    random = numpy.random.default_rng(0)
    reference = made_up_dataset(random, latitude, longitude, dtype)
    noise = numpy.random.default_rng(1)
    challenger = reference.map(lambda field: (field + noise.normal(0, 0.1, field.shape)).astype(dtype))
    challenger = challenger.where(xarray.DataArray(noise.random(challenger[HEIGHT].shape) > 0.02, dims=challenger[HEIGHT].dims))
    challenger = challenger.transpose(*DIMENSIONS)
    mask_depths = rmsd.DepthLevel
    ocean_mask = xarray.DataArray(
        random.random((len(mask_depths), latitude.size, longitude.size)) > 0.3,
        coords={"depth": [level.value for level in mask_depths], "latitude": latitude, "longitude": longitude},
        dims=("depth", "latitude", "longitude"),
    )
    scores = GriddedScores(xp, latitude)

    def compare(name, ours, theirs_challenger, theirs_reference):
        theirs = [rmsd._harmonise_dataset(dataset)[[name]] for dataset in (theirs_challenger, theirs_reference)]
        mask = rmsd._ocean_mask_on_challenger_grid(ocean_mask, theirs[0])
        is_ocean = xp.asarray(rmsd._variable_ocean_mask(mask, theirs[0], name).values)
        rmsd_of_sums, missing = rmsd_and_missing_fraction_by_depth(to_host(scores.sums(*ours, is_ocean)))
        largest_gap(f"{name[:20]} score", rmsd_of_sums, rmsd._rmsd(*theirs, mask)[name].values)
        largest_gap(f"{name[:20]} missing", missing, rmsd._missing_fractions(*theirs, mask)[name].values)

    for name in (TEMPERATURE, HEIGHT):
        fields = [rmsd._harmonise_dataset(dataset)[name].values for dataset in (challenger, reference)]
        compare(name, [xp.asarray(field) for field in fields], challenger, reference)

    currents = [compute_geostrophic_currents(dataset[[HEIGHT]]) for dataset in (challenger, reference)]
    ours = GeostrophicCurrents(xp, latitude, longitude, is_global)
    pairs = [ours(xp.asarray(dataset[HEIGHT].values)) for dataset in (challenger, reference)]
    row = numpy.flatnonzero(ours.is_scored_row)
    band_scores = GriddedScores(xp, latitude[row])
    for index, name in enumerate(sorted(currents[0].data_vars)):
        sides = [xp.asarray(to_host(pair[index])[..., row, :]) for pair in pairs]
        largest_gap(f"{name[:18]} field", to_host(sides[0]), currents[0][name].values)
        theirs = [rmsd._harmonise_dataset(dataset.assign_coords(depth=DEPTHS))[[name]].compute() for dataset in currents]
        mask = rmsd._ocean_mask_on_challenger_grid(ocean_mask, theirs[0])
        is_ocean = xp.asarray(rmsd._variable_ocean_mask(mask, theirs[0], name).values)
        score, _ = rmsd_and_missing_fraction_by_depth(to_host(band_scores.sums(*sides, is_ocean)))
        largest_gap(f"{name[:18]} score", score, rmsd._rmsd(*theirs, mask)[name].values)

    kept = DEPTHS <= 600
    with ThreadPoolExecutor(4) as pool:
        conversion = SalinityConversion(DEPTHS[kept], latitude, longitude, pool)
    mixed_layer = MixedLayerDepth(xp, DEPTHS[kept], conversion)
    ours = mixed_layer(*(xp.asarray(challenger[name].values[:, :, kept]) for name in (TEMPERATURE, SALINITY)))
    theirs = compute_mixed_layer_depth(challenger)
    theirs = theirs[list(theirs.data_vars)[0]].transpose(*DIMENSIONS[:2], *DIMENSIONS[3:]).values
    ours = to_host(ours)
    print(f"  mixed layer depth: {numpy.nansum(ours != theirs) - numpy.isnan(theirs).sum()} cells of {theirs.size} differ")
    assert (numpy.isnan(ours) == numpy.isnan(theirs)).all()


def rmsd_and_missing_fraction_by_depth(sums):
    """Sums [start, lead, (depth,) 3], as arrays in the order of the repo."""
    if sums.ndim == 3:
        return rmsd_and_missing_fraction(sums)
    results = [rmsd_and_missing_fraction(sums[:, :, depth]) for depth in range(sums.shape[2])]
    return numpy.stack([score for score, _ in results], axis=1), numpy.array([missing for _, missing in results])


if __name__ == "__main__":
    if "gpu" in sys.argv:
        import cupy as array_module
    else:
        array_module = numpy
    for coordinate_dtype in ("f8", "f4"):
        for data_dtype in ("f8", "f4"):
            print(f"global, coordinates {coordinate_dtype}, data {data_dtype}")
            check(
                array_module,
                numpy.arange(-78, 90, 2.0).astype(coordinate_dtype),
                numpy.arange(-180, 180, 2.0).astype(coordinate_dtype),
                data_dtype,
                True,
            )
    print("Baltic Sea")
    check(array_module, numpy.arange(50, 66, 0.25), numpy.arange(8, 32, 0.25), "f8", False)
