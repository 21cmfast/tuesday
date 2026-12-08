"""Tests of the patchy kSZ signal of lightcone fields."""

import warnings

import numpy as np
import powerbox
import pytest
from astropy import constants as const
from astropy import units as un
from astropy.cosmology import FlatLambdaCDM, Planck18

from tuesday.core.cosmology import comoving_distance_to_redshift
from tuesday.core.postprocessing import (
    KSZResult,
    ksz_map_angular,
    ksz_map_rectilinear,
)
from tuesday.core.postprocessing.ksz import (
    _angular_power_spectrum,
    _box_crossings,
    _remap_slices,
    _tau_fully_ionized,
)

COSMO = Planck18
N_SIDE = 16
N_SLICES = 80
CELL = 10 * un.Mpc
# Low enough that the lightcone spans a large fraction of its distance, so that ray
# tracing actually re-samples the slices.
RANDOM_ZMIN = 0.5
VELOCITY_SCALE = 30 * un.km / un.s

# The 80-slice test lightcones cross the 16-cell box 5 times, which is warned about
# without rotation; tests that do it on purpose ignore the warning.
IGNORE_REPEAT_WARNING = pytest.mark.filterwarnings(
    "ignore:The lines of sight of the lightcone pass through"
)
REPEAT_WARNING = "same structures of the simulation box more than once"


def _redshifts(zmin: float) -> np.ndarray:
    """Redshifts of N_SLICES slices one cell apart, starting at ``zmin``."""
    d0 = COSMO.comoving_distance(zmin)
    return comoving_distance_to_redshift(d0 + CELL * np.arange(N_SLICES), COSMO)


def _fields(
    *,
    density: np.ndarray | float = 0.0,
    neutral_fraction: np.ndarray | float = 0.0,
    velocity: un.Quantity = 0 * un.km / un.s,
) -> tuple[np.ndarray, np.ndarray, un.Quantity]:
    """Rectilinear lightcone fields, broadcast to (N_SIDE, N_SIDE, N_SLICES)."""
    shape = (N_SIDE, N_SIDE, N_SLICES)
    return (
        np.broadcast_to(density, shape).astype(float),
        np.broadcast_to(neutral_fraction, shape).astype(float),
        np.broadcast_to(velocity.value, shape).astype(float) * velocity.unit,
    )


def _rectilinear(fields: tuple, zmin: float = 7.0, **kwargs) -> KSZResult:
    # A fixed seed makes the default random shifts of the box reproducible.
    kwargs.setdefault("random_seed", 0)
    return ksz_map_rectilinear(*fields, _redshifts(zmin), CELL, COSMO, **kwargs)


@pytest.fixture(scope="module")
def random_fields() -> tuple[np.ndarray, np.ndarray, un.Quantity]:
    rng = np.random.default_rng(42)
    shape = (N_SIDE, N_SIDE, N_SLICES)
    return _fields(
        density=rng.normal(scale=0.3, size=shape),
        neutral_fraction=rng.uniform(size=shape),
        velocity=rng.normal(size=shape) * VELOCITY_SCALE,
    )


def _random(random_fields: tuple, **kwargs) -> KSZResult:
    return _rectilinear(random_fields, zmin=RANDOM_ZMIN, **kwargs)


def test_angular_power_spectrum_matches_powerbox():
    rng = np.random.default_rng(1)
    field = rng.normal(size=(32, 32))

    k, power, variance = _angular_power_spectrum(field, box_len=50.0, n_bins=12)
    expected = powerbox.get_power(
        field,
        50.0,
        bins=12,
        log_bins=True,
        get_variance=True,
        bins_upto_boxlen=False,
    )

    np.testing.assert_allclose(k, expected.bin_avg, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(power, expected.power, rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(variance, expected.variance, rtol=1e-10, equal_nan=True)


@pytest.mark.parametrize("z_max", [2.0, 7.0])
def test_tau_below_lightcone_matches_direct_integral(z_max):
    """Both below and across helium reionization (z = 3)."""
    baryons = (COSMO.critical_density0 * COSMO.Ob0 / const.m_p).to_value(un.cm**-3)
    hydrogen, helium = 0.76 * baryons, 0.06 * baryons

    def integral(z_low, z_high):
        z = np.linspace(z_low, z_high, 100_001)
        return np.trapezoid((1 + z) ** 2 / COSMO.H(z).to_value(1 / un.s), z)

    # Helium is doubly ionized below z = 3, and singly above.
    electrons_integral = (hydrogen + 2 * helium) * integral(0, min(z_max, 3.0))
    if z_max > 3.0:
        electrons_integral += (hydrogen + helium) * integral(3.0, z_max)
    expected = (const.sigma_T * const.c).cgs.value * electrons_integral

    assert _tau_fully_ionized(z_max, COSMO, 0.24, 3.0) == pytest.approx(
        expected, rel=1e-8
    )


def test_neutral_lightcone_has_no_signal():
    fields = _fields(neutral_fraction=1.0, velocity=VELOCITY_SCALE)
    result = _rectilinear(fields)

    np.testing.assert_allclose(result.temperature.to_value(un.K), 0.0, atol=1e-20)
    np.testing.assert_allclose(result.power.to_value(un.uK**2), 0.0, atol=1e-20)
    # With no free electrons in the lightcone, tau comes only from z < zmin.
    tau_start = _tau_fully_ionized(_redshifts(7.0)[0], COSMO, 0.24, 3.0)
    assert result.tau_e == pytest.approx(tau_start, rel=1e-12)


def test_uniform_ionized_lightcone_continues_tau():
    """A fully ionized, uniform lightcone adds to tau as if the universe were."""
    result = _rectilinear(_fields(neutral_fraction=0.0))
    tau_full = _tau_fully_ionized(_redshifts(7.0)[-1], COSMO, 0.24, 3.0)
    assert result.tau_e == pytest.approx(tau_full, rel=1e-5)


def test_ionized_lightcone_increases_tau():
    neutral = _rectilinear(_fields(neutral_fraction=1.0))
    ionized = _rectilinear(_fields(neutral_fraction=0.0))
    assert ionized.tau_e > neutral.tau_e


def test_defaults_are_ray_traced_with_rotation(random_fields):
    default = _random(random_fields)
    explicit = _random(random_fields, parallel_approx=False, rotation=True)
    np.testing.assert_array_equal(default.temperature, explicit.temperature)


def _repeating_box_fields() -> tuple[np.ndarray, np.ndarray, un.Quantity]:
    """A velocity field that repeats every N_SIDE slices (5 times)."""
    rng = np.random.default_rng(7)
    box = rng.normal(size=(N_SIDE, N_SIDE, N_SIDE))
    velocity = np.concatenate([box] * (N_SLICES // N_SIDE), axis=-1)
    return _fields(velocity=velocity * VELOCITY_SCALE)


@IGNORE_REPEAT_WARNING
def test_ray_tracing_reduces_box_repetition():
    """Parallel rays through a repeating box add up coherently.

    Close to the observer, rays diverge enough to cross different parts of the box.
    """
    fields = _repeating_box_fields()
    parallel = _rectilinear(fields, zmin=0.1, parallel_approx=True, rotation=False)
    traced = _rectilinear(fields, zmin=0.1, rotation=False)

    assert np.var(traced.temperature) < 0.6 * np.var(parallel.temperature)


@IGNORE_REPEAT_WARNING
def test_rotation_removes_box_repetition():
    """Far from the observer, ray tracing alone barely changes the rays."""
    fields = _repeating_box_fields()
    traced = _rectilinear(fields, rotation=False)
    rotated = _rectilinear(fields, rotation=True)

    assert np.var(rotated.temperature) < 0.5 * np.var(traced.temperature)


@pytest.mark.parametrize("zmin", [0.1, 7.0])
def test_rotation_shifts_the_box_at_every_crossing(zmin):
    """The random shift is the same within a box crossing, and changes between them."""
    distances = COSMO.comoving_distance(_redshifts(zmin)).to_value(un.Mpc)
    crossing = _box_crossings(distances, N_SIDE * CELL.to_value(un.Mpc))
    np.testing.assert_array_equal(crossing, np.arange(N_SLICES) // N_SIDE)

    pattern = np.random.default_rng(8).normal(size=(N_SIDE, N_SIDE, 1))
    field = np.repeat(pattern, N_SLICES, axis=-1)
    _remap_slices(
        field,
        scale=np.ones(N_SLICES),
        crossing=crossing,
        ray_trace=False,
        rng=np.random.default_rng(0),
    )

    first_slices = field[..., ::N_SIDE]
    np.testing.assert_array_equal(field, np.repeat(first_slices, N_SIDE, axis=-1))
    assert len({s.tobytes() for s in np.moveaxis(first_slices, -1, 0)}) > 1


@IGNORE_REPEAT_WARNING
def test_parallel_map_traces_transverse_velocity():
    """With uniform gas and a LoS-constant velocity, the map follows the velocity."""
    rng = np.random.default_rng(3)
    v_transverse = rng.normal(size=(N_SIDE, N_SIDE, 1))

    result = _rectilinear(
        _fields(velocity=v_transverse * VELOCITY_SCALE),
        parallel_approx=True,
        rotation=False,
    )

    temperature = result.temperature.to_value(un.K)
    expected = v_transverse[..., 0] - v_transverse.mean()
    coeff = np.sum(temperature * expected) / np.sum(expected**2)
    np.testing.assert_allclose(
        temperature, coeff * expected, atol=1e-10 * np.abs(temperature).max()
    )
    # Gas moving away from the observer gives a temperature decrement.
    assert coeff < 0


def test_signal_is_linear_in_velocity(random_fields):
    density, neutral_fraction, velocity = random_fields
    base = _random(random_fields)
    double = _random((density, neutral_fraction, 2 * velocity))

    np.testing.assert_allclose(double.temperature, 2 * base.temperature, rtol=1e-10)
    np.testing.assert_allclose(double.power, 4 * base.power, rtol=1e-10)
    assert double.tau_e == pytest.approx(base.tau_e, rel=1e-12)


def test_velocity_units_are_converted(random_fields):
    density, neutral_fraction, velocity = random_fields
    in_metres = _random((density, neutral_fraction, velocity.to(un.m / un.s)))
    np.testing.assert_allclose(
        in_metres.temperature, _random(random_fields).temperature, rtol=1e-10
    )


@IGNORE_REPEAT_WARNING
@pytest.mark.parametrize(
    ("parallel_approx", "rotation"),
    [(False, True), (False, False), (True, True), (True, False)],
)
def test_output_shapes(random_fields, parallel_approx, rotation):
    result = _random(random_fields, parallel_approx=parallel_approx, rotation=rotation)

    assert result.temperature.shape == (N_SIDE, N_SIDE)
    assert result.temperature.unit == un.K
    assert result.temperature.mean().to_value(un.K) == pytest.approx(0.0, abs=1e-15)
    assert np.all(np.isfinite(result.ell))
    assert np.all(np.diff(result.ell) > 0)
    assert result.ell.shape == result.power.shape == result.power_err.shape
    assert result.power.unit == result.power_err.unit == un.uK**2
    assert np.all(result.power >= 0)
    d0 = COSMO.comoving_distance(RANDOM_ZMIN)
    assert result.pixel_size.to_value(un.rad) == pytest.approx(
        (CELL / d0).to_value(un.one), rel=1e-6
    )


@IGNORE_REPEAT_WARNING
def test_ray_tracing_and_rotation_change_the_map(random_fields):
    plain = _random(random_fields, parallel_approx=True, rotation=False)
    traced = _random(random_fields, parallel_approx=False, rotation=False)
    rotated = _random(random_fields, parallel_approx=True, rotation=True)

    assert not np.allclose(plain.temperature, traced.temperature)
    assert not np.allclose(plain.temperature, rotated.temperature)
    # Neither changes the optical depth.
    assert traced.tau_e == pytest.approx(plain.tau_e, rel=1e-12)
    assert rotated.tau_e == pytest.approx(plain.tau_e, rel=1e-12)


def test_rotation_is_reproducible(random_fields):
    first = _random(random_fields, rotation=True, random_seed=5)
    second = _random(random_fields, rotation=True, random_seed=5)
    other = _random(random_fields, rotation=True, random_seed=6)

    np.testing.assert_array_equal(first.temperature, second.temperature)
    assert not np.allclose(first.temperature, other.temperature)


@pytest.mark.parametrize("parallel_approx", [False, True])
def test_warns_when_box_repeats_without_rotation(random_fields, parallel_approx):
    with pytest.warns(UserWarning, match=f"{REPEAT_WARNING}.*rotation=True"):
        _random(random_fields, parallel_approx=parallel_approx, rotation=False)


def test_no_repeat_warning_when_box_does_not_repeat(random_fields):
    # Ionized only over the first N_SIDE // 2 slices, i.e. less than one box length.
    partly_ionized = np.where(np.arange(N_SLICES) < N_SIDE // 2, 0.0, 1.0)
    no_rotation = {"rotation": False}
    calls = [
        (random_fields, {}),
        (random_fields, {"parallel_approx": True}),
        (_fields(neutral_fraction=1.0), no_rotation),
        (_fields(neutral_fraction=partly_ionized), no_rotation),
        (
            _fields(neutral_fraction=partly_ionized),
            {**no_rotation, "parallel_approx": True},
        ),
    ]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for fields, kwargs in calls:
            _random(fields, **kwargs)

    assert not [w for w in record if REPEAT_WARNING in str(w.message)]


def _to_angular(
    fields: tuple, *, permutation: np.ndarray | None = None, zmin: float = RANDOM_ZMIN
) -> tuple[tuple, un.Quantity, un.Quantity]:
    """Turn rectilinear fields into angular ones with the same pixels.

    Pixel ``(i, j)`` of the box gets latitude ``i`` and longitude ``j`` on a grid
    with the angular pixel size of the near face of the rectilinear lightcone. The
    pixels are stored in the order given by ``permutation`` (default: shuffled).
    """
    pixel = (CELL / COSMO.comoving_distance(zmin)).to_value(un.one)
    if permutation is None:
        permutation = np.random.default_rng(0).permutation(N_SIDE**2)

    lat, lon = np.meshgrid(
        (np.arange(N_SIDE) - N_SIDE / 2) * pixel,
        (np.arange(N_SIDE) + 1) * pixel,
        indexing="ij",
    )
    angular = tuple(f.reshape(N_SIDE**2, -1)[permutation] for f in fields)
    return (
        angular,
        lat.ravel()[permutation] * un.rad,
        lon.ravel()[permutation] * un.rad,
    )


def _angular(
    fields, latitude, longitude, zmin: float = RANDOM_ZMIN, **kwargs
) -> KSZResult:
    return ksz_map_angular(
        *fields, _redshifts(zmin), latitude, longitude, COSMO, **kwargs
    )


@IGNORE_REPEAT_WARNING
@pytest.mark.parametrize("unit", [un.rad, un.deg])
def test_angular_matches_parallel_rectilinear(random_fields, unit):
    """On the same pixels, an angular lightcone is a parallel-ray projection."""
    fields, latitude, longitude = _to_angular(random_fields)

    expected = _random(random_fields, parallel_approx=True, rotation=False)
    result = _angular(fields, latitude.to(unit), longitude.to(unit))

    np.testing.assert_allclose(
        result.temperature,
        expected.temperature,
        rtol=1e-10,
        atol=1e-12 * np.abs(expected.temperature).max(),
    )
    assert result.pixel_size.to_value(un.rad) == pytest.approx(
        expected.pixel_size.to_value(un.rad), rel=1e-6
    )
    assert result.tau_e == pytest.approx(expected.tau_e, rel=1e-12)
    np.testing.assert_allclose(result.ell, expected.ell, rtol=1e-6)
    np.testing.assert_allclose(result.power, expected.power, rtol=1e-8)
    np.testing.assert_allclose(result.power_err, expected.power_err, rtol=1e-8)


def test_angular_gas_moving_towards_observer_gives_increment():
    v_towards = np.random.default_rng(4).normal(size=(N_SIDE, N_SIDE, 1))
    fields, latitude, longitude = _to_angular(
        # The line-of-sight velocity is positive away from the observer.
        _fields(velocity=-v_towards * VELOCITY_SCALE),
        permutation=np.arange(N_SIDE**2),
        zmin=7.0,
    )

    result = _angular(fields, latitude, longitude, zmin=7.0)

    expected = (v_towards[..., 0] - v_towards.mean()).ravel()
    temperature = result.temperature.to_value(un.K).ravel()
    assert np.corrcoef(temperature, expected)[0, 1] > 0.999


def test_angular_warns_when_box_repeats(random_fields):
    fields, latitude, longitude = _to_angular(random_fields)
    box = N_SIDE * CELL
    with pytest.warns(UserWarning, match=f"{REPEAT_WARNING}.*larger box"):
        repeated = _angular(fields, latitude, longitude, box_length=box)

    # The box length only changes whether there is a warning.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        unknown = _angular(fields, latitude, longitude)
        large = _angular(fields, latitude, longitude, box_length=N_SLICES * box)
    assert not [w for w in record if REPEAT_WARNING in str(w.message)]
    np.testing.assert_array_equal(repeated.temperature, unknown.temperature)
    np.testing.assert_array_equal(large.temperature, unknown.temperature)


def test_angular_box_length_must_be_a_length(random_fields):
    fields, latitude, longitude = _to_angular(random_fields)
    with pytest.raises(ValueError, match="Expected unit length"):
        _angular(fields, latitude, longitude, box_length=1.0 * un.s)


def _scattered(latitude, longitude):
    rng = np.random.default_rng(2)
    return (
        rng.uniform(-0.01, 0.01, size=latitude.size) * un.rad,
        rng.uniform(0.01, 0.02, size=longitude.size) * un.rad,
    )


def _off_grid(latitude, longitude):
    """Swap the latitudes of two pixels in different rows and columns."""
    lat = latitude.copy()
    first = 0
    second = np.nonzero(
        (latitude != latitude[first]) & (longitude != longitude[first])
    )[0][0]
    lat[[first, second]] = lat[[second, first]]
    return lat, longitude


def _irregular(latitude, longitude):
    """Stretch the latitude spacing quadratically."""
    lat = latitude.to_value(un.rad)
    return (lat + 5 * lat**2) * un.rad, longitude


@pytest.mark.parametrize("distort", [_scattered, _off_grid, _irregular])
def test_angular_pixels_must_form_a_grid(random_fields, distort):
    fields, latitude, longitude = _to_angular(random_fields)
    with pytest.raises(ValueError, match="regularly spaced grid"):
        _angular(fields, *distort(latitude, longitude))


def test_angular_pixel_count_must_match(random_fields):
    fields, latitude, longitude = _to_angular(random_fields)
    with pytest.raises(ValueError, match="for 256 pixels"):
        _angular(fields, latitude[:-1], longitude[:-1])


def test_angular_pixels_must_be_flat_sky(random_fields):
    """A regular latitude-longitude grid far from the equator has distorted pixels."""
    fields, latitude, longitude = _to_angular(random_fields)
    with pytest.raises(ValueError, match="too far from square"):
        _angular(fields, latitude + 1.0 * un.rad, longitude)


def test_angular_coordinates_must_be_angles(random_fields):
    fields, latitude, longitude = _to_angular(random_fields)
    with pytest.raises(ValueError, match="Expected unit angle"):
        _angular(fields, latitude.value * un.Mpc, longitude)


def test_angular_fields_must_be_2d(random_fields):
    with pytest.raises(ValueError, match="must have 2 dimensions"):
        _angular(random_fields, *_to_angular(random_fields)[1:])


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d, x, v, z, c: (d[..., 0], x[..., 0], v[..., 0], z, c), "3 dimensions"),
        (lambda d, x, v, z, c: (d, x[..., 1:], v, z, c), "the same shape"),
        (lambda d, x, v, z, c: (d, x, v, z[1:], c), "redshifts for 80"),
        (lambda d, x, v, z, c: (d, x, v, z[::-1], c), "must increase"),
        (lambda d, x, v, z, c: (d, x, v.value * un.Mpc, z, c), "unit speed"),
        (lambda d, x, v, z, c: (d, x, v, z, c.value * un.s), "unit length"),
        (
            lambda d, x, v, z, c: (d[:, 1:], x[:, 1:], v[:, 1:], z, c),
            "must have the same size",
        ),
    ],
)
def test_rectilinear_input_errors(random_fields, change, match):
    args = change(*random_fields, _redshifts(RANDOM_ZMIN), CELL)
    with pytest.raises(ValueError, match=match):
        ksz_map_rectilinear(*args, COSMO)


@pytest.mark.parametrize(
    "cosmo",
    [
        FlatLambdaCDM(H0=67.7, Om0=0.31, Tcmb0=2.7255),
        FlatLambdaCDM(H0=67.7, Om0=0.31, Ob0=0.049),
    ],
    ids=["no-baryons", "no-cmb"],
)
def test_cosmology_needs_baryons_and_cmb(random_fields, cosmo):
    with pytest.raises(ValueError, match="baryon density"):
        ksz_map_rectilinear(*random_fields, _redshifts(RANDOM_ZMIN), CELL, cosmo)
