# SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
#
# SPDX-License-Identifier: EUPL-1.2

"""The gridded scores, written once for numpy and cupy arrays.

Each score is kept as area-weighted sums per start and lead day, so that starts, members and resamplings can be
pooled later without reading the fields again.
"""

import gsw
import numpy

EARTH_ROTATION_RATE = 7.2921e-5
EARTH_RADIUS_METERS = 6371000
GRAVITATIONAL_ACCELERATION = 9.81
EQUATORIAL_BAND_HALF_WIDTH_DEGREES = 5
DENSITY_THRESHOLD = 0.03
GSW_SALINITY_SCALE = 0.0248826675584615
GSW_SALINITY_OFFSET = 5.971840214030754e-1
GSW_HEAT_CAPACITY = 3991.86795711963


def _fused(xp, function):
    return xp.fuse(function) if xp.__name__ == "cupy" else function


class Bands:
    """Cuts a computation into bands of rows for the threads of a CPU. A GPU takes all rows at once."""

    def __init__(self, xp, pool=None, rows: int = 32):
        self.pool = None if xp.__name__ == "cupy" else pool
        self.rows = rows

    def map(self, function, rows_count: int) -> list:
        if self.pool is None:
            return [function(slice(None))]
        return list(
            self.pool.map(function, [slice(begin, begin + self.rows) for begin in range(0, rows_count, self.rows)])
        )


def _error_sums(xp):
    # Inside cupy.fuse the dtype argument of a sum is ignored, so the values are converted before the sum.
    def squared_error_by_row(challenger, reference, is_ocean):
        is_scored = is_ocean & ~xp.isnan(challenger) & ~xp.isnan(reference)
        return xp.sum(xp.where(is_scored, (challenger - reference) ** 2, 0).astype("f8"), axis=-1)

    def scored_by_row(challenger, reference, is_ocean):
        return xp.sum((is_ocean & ~xp.isnan(challenger) & ~xp.isnan(reference)).astype("f8"), axis=-1)

    def scorable_by_row(reference, is_ocean):
        return xp.sum((is_ocean & ~xp.isnan(reference)).astype("f8"), axis=-1)

    return tuple(_fused(xp, function) for function in (squared_error_by_row, scored_by_row, scorable_by_row))


class GriddedScores:
    """Weighted sums of the squared error and of the scored and scorable areas, for fields [..., latitude, longitude]."""

    def __init__(self, xp, latitude: numpy.ndarray, pool=None):
        self.xp, self.bands = xp, Bands(xp, pool)
        self.weights = xp.asarray(numpy.cos(numpy.deg2rad(latitude)).astype("f8"))
        self.by_row = _error_sums(xp)

    def sums(self, challenger, reference, is_ocean):
        """Returns [..., 3]: squared error, scored area, scorable area."""

        def of_band(rows: slice):
            fields = (values[..., rows, :] for values in (challenger, reference, is_ocean))
            return self._sums(*fields, self.weights[rows])

        return sum(self.bands.map(of_band, self.weights.size))

    def _sums(self, challenger, reference, is_ocean, weights):
        squared_error_by_row, scored_by_row, scorable_by_row = self.by_row
        return self.xp.stack(
            [
                squared_error_by_row(challenger, reference, is_ocean) @ weights,
                scored_by_row(challenger, reference, is_ocean) @ weights,
                scorable_by_row(reference, is_ocean) @ weights,
            ],
            axis=-1,
        )


def rmsd_and_missing_fraction(sums: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    """From sums [start, lead, 3] to the score of each lead day and the missing fraction over all forecasts."""
    with numpy.errstate(invalid="ignore", divide="ignore"):
        return numpy.nanmean(numpy.sqrt(sums[..., 0] / sums[..., 1]), axis=0), numpy.nanmean(
            1 - sums[..., 1] / sums[..., 2]
        )


class GeostrophicCurrents:
    def __init__(self, xp, latitude: numpy.ndarray, longitude: numpy.ndarray, is_global: bool):
        self.xp, self.is_global = xp, is_global
        latitude_radian = numpy.deg2rad(latitude)
        coriolis = 2 * EARTH_ROTATION_RATE * numpy.sin(latitude_radian)
        coriolis = numpy.where(numpy.abs(coriolis) < 1e-10, numpy.nan, coriolis)[:, None]
        self.zonal_spacing = xp.asarray(
            numpy.deg2rad(numpy.gradient(longitude)) * EARTH_RADIUS_METERS * numpy.cos(latitude_radian[:, None])
        )
        self.meridional_spacing = xp.asarray(
            numpy.deg2rad(numpy.gradient(latitude))[:, None] * EARTH_RADIUS_METERS
        )
        self.eastward_factor = xp.asarray(-GRAVITATIONAL_ACCELERATION / coriolis)
        self.northward_factor = xp.asarray(GRAVITATIONAL_ACCELERATION / coriolis)
        self.is_scored_row = numpy.abs(latitude) >= EQUATORIAL_BAND_HALF_WIDTH_DEGREES

    def __call__(self, height):
        """Eastward and northward currents of surface heights [..., latitude, longitude], equator included."""
        xp = self.xp
        if self.is_global:
            slope_x = (xp.roll(height, -1, axis=-1) - xp.roll(height, 1, axis=-1)) / 2
        else:
            slope_x = xp.gradient(height, axis=-1)
        slope_y = xp.gradient(height, axis=-2)
        return (
            self.eastward_factor * (slope_y / self.meridional_spacing),
            self.northward_factor * (slope_x / self.zonal_spacing),
        )


def _potential_density(xp):
    """gsw.sigma0(SA, gsw.CT_from_pt(SA, T)) with the TEOS-10 coefficients of GSW-C, as one array expression."""

    def density(salinity, factor, offset, temperature):
        scaled = GSW_SALINITY_SCALE * xp.maximum(salinity.astype("f8") * factor + offset, 0.0)
        x = xp.sqrt(scaled)
        y = temperature.astype("f8") * 0.025
        enthalpy = 61.01362420681071 + y * (
            168776.46138048015
            + y
            * (
                -2735.2785605119625
                + y
                * (
                    2574.2164453821433
                    + y
                    * (
                        -1536.6644434977543
                        + y * (545.7340497931629 + (-50.91091728474331 - 18.30489878927802 * y) * y)
                    )
                )
            )
        )
        enthalpy = enthalpy + scaled * (
            268.5520265845071
            + y
            * (
                -12019.028203559312
                + y
                * (
                    3734.858026725145
                    + y
                    * (
                        -2046.7671145057618
                        + y * (465.28655623826234 + (-0.6370820302376359 - 10.650848542359153 * y) * y)
                    )
                )
            )
            + x
            * (
                937.2099110620707
                + y
                * (
                    588.1802812170108
                    + y * (248.39476522971285 + (-3.871557904936333 - 2.6268019854268356 * y) * y)
                )
                + x
                * (
                    -1687.914374187449
                    + x * (246.9598888781377 + x * (123.59576582457964 - 48.5891069025409 * x))
                    + y
                    * (
                        936.3206544460336
                        + y
                        * (
                            -942.7827304544439
                            + y * (369.4389437509002 + (-33.83664947895248 - 9.987880382780322 * y) * y)
                        )
                    )
                )
            )
        )
        s = xp.sqrt(scaled + GSW_SALINITY_OFFSET)
        t = enthalpy / GSW_HEAT_CAPACITY * 0.025
        volume = (
            1.0769995862e-3
            + s
            * (
                -3.1038981976e-4
                + s
                * (
                    6.6928067038e-4
                    + s * (-8.5047933937e-4 + s * (5.8086069943e-4 + s * (-2.1092370507e-4 + 3.1932457305e-5 * s)))
                )
            )
            + t
            * (
                -1.5649734675e-5
                + s
                * (
                    3.5009599764e-5
                    + s * (-4.3592678561e-5 + s * (3.4532461828e-5 + s * (-1.1959409788e-5 + 1.3864594581e-6 * s)))
                )
                + t
                * (
                    2.7762106484e-5
                    + s * (-3.7435842344e-5 + s * (3.5907822760e-5 + s * (-1.8698584187e-5 + 3.8595339244e-6 * s)))
                    + t
                    * (
                        -1.6521159259e-5
                        + s * (2.4141479483e-5 + s * (-1.4353633048e-5 + 2.2863324556e-6 * s))
                        + t
                        * (
                            6.9111322702e-6
                            + s * (-8.7595873154e-6 + 4.3703680598e-6 * s)
                            + t * (-8.0539615540e-7 - 3.3052758900e-7 * s + 2.0543094268e-7 * t)
                        )
                    )
                )
            )
        )
        return 1.0 / volume - 1000.0

    return _fused(xp, density)


class SalinityConversion:
    """Absolute salinity is factor * practical salinity + offset. gsw gives both once per grid, Baltic Sea included."""

    def __init__(self, depths: numpy.ndarray, latitude: numpy.ndarray, longitude: numpy.ndarray, pool):
        def one_level(depth):
            pressure = gsw.p_from_z(-depth, latitude)[:, None]
            offset = gsw.SA_from_SP(0.0, pressure, longitude, latitude[:, None])
            return (gsw.SA_from_SP(35.0, pressure, longitude, latitude[:, None]) - offset) / 35.0, offset

        factors, offsets = zip(*pool.map(one_level, depths))
        self.factors, self.offsets = numpy.stack(factors), numpy.stack(offsets)


class MixedLayerDepth:
    def __init__(self, xp, depths: numpy.ndarray, conversion: SalinityConversion, pool=None):
        self.xp, self.bands = xp, Bands(xp, pool)
        self.depths = depths
        self.factors = xp.asarray(conversion.factors)
        self.offsets = [xp.asarray(offset) if offset.any() else 0.0 for offset in conversion.offsets]
        self.density = _potential_density(xp)

        def next_level(depth_found, is_found, deepest, density, surface_density, temperature, depth):
            is_crossed = density - surface_density >= DENSITY_THRESHOLD
            return (
                xp.where(is_crossed & ~is_found, depth, depth_found),
                is_found | is_crossed,
                xp.where(xp.isfinite(temperature), depth, deepest),
            )

        self.next_level = _fused(xp, next_level)

    def __call__(self, temperature, salinity):
        """Mixed layer depth of [..., depth, latitude, longitude], one level after the other to save memory."""

        def of_band(rows: slice):
            return self._depth_of_band(temperature[..., rows, :], salinity[..., rows, :], rows)

        return self.xp.concatenate(self.bands.map(of_band, temperature.shape[-2]), axis=-2)

    def _depth_of_band(self, temperature, salinity, rows: slice):
        xp = self.xp
        surface_density = None
        shape = temperature.shape[:-3] + temperature.shape[-2:]
        # A column without any finite temperature has the deepest level in the reference code, and is masked below.
        found = xp.zeros(shape, dtype=self.depths.dtype)
        deepest = xp.full(shape, self.depths[-1], dtype=self.depths.dtype)
        is_found = xp.zeros(shape, dtype=bool)
        for level, depth in enumerate(self.depths):
            level_temperature = temperature[..., level, :, :]
            density = self.density(
                salinity[..., level, :, :],
                self.factors[level][rows],
                self.offsets[level] if numpy.isscalar(self.offsets[level]) else self.offsets[level][rows],
                level_temperature,
            )
            surface_density = density if surface_density is None else surface_density
            found, is_found, deepest = self.next_level(
                found, is_found, deepest, density, surface_density, level_temperature, depth
            )
        depth = xp.where(is_found, found, deepest)
        return xp.where(xp.isfinite(temperature[..., 0, :, :]), depth, xp.asarray(numpy.nan, dtype=depth.dtype))
