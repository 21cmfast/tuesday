"""Tests of the kSZ signal of 21cmFAST lightcones."""

import numpy as np
import py21cmfast as p21c
import pytest
from astropy import units as un
from py21cmfast.drivers.lightcone import AngularLightcone, LightCone

from tuesday.core.postprocessing import ksz_map_rectilinear
from tuesday.simulators.py21cmfast.postprocessing import calculate_ksz
from tuesday.simulators.py21cmfast.postprocessing.ksz import VELOCITY_UNIT

N_SLICES = 80
RANDOM_ZMIN = 0.5
# About 30 km/s, in the comoving Mpc/s of 21cmFAST.
VELOCITY_SCALE = 1e-15

# compute_tau takes H(z) of matter and a cosmological constant only, while the astropy
# cosmology of 21cmFAST also has radiation and massive neutrinos, which lower tau by
# about 0.3% (and compute_tau integrates to a relative tolerance of 1e-3).
TAU_RTOL = 5e-3

# The 80-slice test lightcones cross the 32-cell box more than once, which is warned
# about for angular lightcones and rectilinear ones without rotation; tests that do
# it on purpose ignore the warning.
IGNORE_REPEAT_WARNING = pytest.mark.filterwarnings(
    "ignore:The lines of sight of the lightcone pass through"
)
REPEAT_WARNING = "same structures of the simulation box more than once"


@pytest.fixture(scope="module")
def ksz_inputs() -> p21c.InputParameters:
    return p21c.InputParameters.from_template(["simple", "size-tiny"], random_seed=1)


def _make_lightcone(
    inputs: p21c.InputParameters,
    *,
    density: np.ndarray | float = 0.0,
    neutral_fraction: np.ndarray | float = 0.0,
    velocity: np.ndarray | float = 0.0,
    velocity_key: str = "los_velocity",
    zmin: float = 7.0,
) -> LightCone:
    """Build a synthetic rectilinear lightcone starting at ``zmin``."""
    n = inputs.simulation_options.HII_DIM
    shape = (n, n, N_SLICES)
    cell = inputs.simulation_options.cell_size.to_value(un.Mpc)
    d0 = inputs.cosmo_params.cosmo.comoving_distance(zmin).to_value(un.Mpc)
    return LightCone(
        lightcone_distances=(d0 + cell * np.arange(N_SLICES)) * un.Mpc,
        inputs=inputs,
        lightcones={
            "density": np.broadcast_to(density, shape).astype(np.float32),
            "neutral_fraction": np.broadcast_to(neutral_fraction, shape).astype(
                np.float32
            ),
            velocity_key: np.broadcast_to(velocity, shape).astype(np.float32),
        },
    )


@pytest.fixture(scope="module")
def random_lightcone(ksz_inputs) -> LightCone:
    rng = np.random.default_rng(42)
    n = ksz_inputs.simulation_options.HII_DIM
    shape = (n, n, N_SLICES)
    return _make_lightcone(
        ksz_inputs,
        density=rng.normal(scale=0.3, size=shape),
        neutral_fraction=rng.uniform(size=shape),
        velocity=rng.normal(scale=VELOCITY_SCALE, size=shape),
        # Low enough that the lightcone spans a large fraction of its distance,
        # so ray tracing actually re-samples the slices.
        zmin=RANDOM_ZMIN,
    )


def test_rectilinear_uses_peculiar_velocities_and_run_parameters(random_lightcone):
    """The comoving velocities of 21cmFAST are multiplied by the scale factor."""
    lcs = random_lightcone.lightcones
    redshifts = random_lightcone.lightcone_redshifts
    expected = ksz_map_rectilinear(
        lcs["density"],
        lcs["neutral_fraction"],
        lcs["los_velocity"] / (1 + redshifts) * VELOCITY_UNIT,
        redshifts,
        random_lightcone.simulation_options.cell_size,
        random_lightcone.cosmo_params.cosmo,
        helium_mass_fraction=random_lightcone.cosmo_params.Y_He,
        random_seed=random_lightcone.random_seed,
    )
    result = calculate_ksz(random_lightcone)

    np.testing.assert_array_equal(result.temperature, expected.temperature)
    assert result.tau_e == expected.tau_e


def test_rotation_seed_defaults_to_that_of_the_lightcone(random_lightcone):
    seed = random_lightcone.random_seed
    default = calculate_ksz(random_lightcone)
    same = calculate_ksz(random_lightcone, rotation=True, random_seed=seed)
    other = calculate_ksz(random_lightcone, rotation=True, random_seed=seed + 1)

    np.testing.assert_array_equal(default.temperature, same.temperature)
    assert not np.allclose(default.temperature, other.temperature)


def test_neutral_lightcone_tau_matches_compute_tau(ksz_inputs):
    """With no free electrons in the lightcone, tau comes only from z < zmin."""
    lc = _make_lightcone(ksz_inputs, neutral_fraction=1.0, velocity=VELOCITY_SCALE)
    result = calculate_ksz(lc)

    np.testing.assert_allclose(result.temperature.to_value(un.K), 0.0, atol=1e-20)
    tau_start = p21c.compute_tau(
        redshifts=[lc.lightcone_redshifts[0]], global_xHI=[1.0], inputs=ksz_inputs
    )
    assert result.tau_e == pytest.approx(tau_start, rel=TAU_RTOL)


def test_ionized_lightcone_tau_matches_compute_tau(ksz_inputs):
    """A fully ionized, uniform lightcone gives the same tau as the C integrator."""
    lc = _make_lightcone(ksz_inputs, neutral_fraction=0.0)
    result = calculate_ksz(lc)

    tau_full = p21c.compute_tau(
        redshifts=[lc.lightcone_redshifts[-1]], global_xHI=[1.0], inputs=ksz_inputs
    )
    assert result.tau_e == pytest.approx(tau_full, rel=TAU_RTOL)


@IGNORE_REPEAT_WARNING
def test_receding_gas_gives_decrement(ksz_inputs):
    """A positive z-velocity in a rectilinear lightcone points away from us."""
    n = ksz_inputs.simulation_options.HII_DIM
    v_away = np.random.default_rng(3).normal(scale=VELOCITY_SCALE, size=(n, n, 1))
    lc = _make_lightcone(ksz_inputs, velocity=v_away, velocity_key="velocity_z")

    result = calculate_ksz(lc, parallel_approx=True, rotation=False)

    expected = (v_away[..., 0] - v_away.mean()).ravel()
    temperature = result.temperature.to_value(un.K).ravel()
    assert np.corrcoef(temperature, expected)[0, 1] < -0.999


def test_velocity_z_fallback(ksz_inputs, random_lightcone):
    lc = _make_lightcone(
        ksz_inputs,
        density=random_lightcone.lightcones["density"],
        neutral_fraction=random_lightcone.lightcones["neutral_fraction"],
        velocity=random_lightcone.lightcones["los_velocity"],
        velocity_key="velocity_z",
        zmin=RANDOM_ZMIN,
    )
    np.testing.assert_array_equal(
        calculate_ksz(lc).temperature, calculate_ksz(random_lightcone).temperature
    )


def test_missing_quantity_raises(ksz_inputs):
    lc = _make_lightcone(ksz_inputs, velocity_key="brightness_temp")
    with pytest.raises(ValueError, match="los_velocity or velocity_z"):
        calculate_ksz(lc)


def _to_angular(
    lc: LightCone, *, permutation: np.ndarray | None = None
) -> tuple[AngularLightcone, p21c.AngularLightconer]:
    """Turn a rectilinear lightcone into an angular one with the same pixels.

    Pixel ``(i, j)`` of the box gets latitude ``i`` and longitude ``j`` on a grid
    with the angular pixel size of the near face of ``lc``. The pixels are stored in
    the order given by ``permutation`` (default: shuffled), and ``los_velocity`` is
    flipped to the angular convention (positive towards the observer).
    """
    n = lc.simulation_options.HII_DIM
    cell = lc.simulation_options.cell_size.to_value(un.Mpc)
    pixel = cell / lc.lightcone_distances[0].to_value(un.Mpc)
    if permutation is None:
        permutation = np.random.default_rng(0).permutation(n * n)

    lat, lon = np.meshgrid(
        (np.arange(n) - n / 2) * pixel, (np.arange(n) + 1) * pixel, indexing="ij"
    )
    lightconer = p21c.AngularLightconer(
        lc_distances=lc.lightcone_distances,
        cosmo=lc.cosmo_params.cosmo,
        latitude=lat.ravel()[permutation],
        longitude=lon.ravel()[permutation],
        quantities=tuple(lc.lightcones),
    )
    sign = {"los_velocity": -1.0}
    angular = AngularLightcone(
        lightcone_distances=lc.lightcone_distances,
        inputs=lc.inputs,
        lightcones={
            q: sign.get(q, 1.0) * v.reshape(n * n, -1)[permutation]
            for q, v in lc.lightcones.items()
        },
    )
    return angular, lightconer


@IGNORE_REPEAT_WARNING
def test_angular_matches_parallel_rectilinear(random_lightcone):
    """On the same pixels, an angular lightcone is a parallel-ray projection."""
    angular, lightconer = _to_angular(random_lightcone)

    expected = calculate_ksz(random_lightcone, parallel_approx=True, rotation=False)
    result = calculate_ksz(angular, lightconer=lightconer)

    np.testing.assert_allclose(
        result.temperature,
        expected.temperature,
        rtol=1e-10,
        atol=1e-12 * np.abs(expected.temperature).max(),
    )
    assert result.tau_e == pytest.approx(expected.tau_e, rel=1e-12)
    np.testing.assert_allclose(result.power, expected.power, rtol=1e-8)


@IGNORE_REPEAT_WARNING
def test_angular_gas_moving_towards_observer_gives_increment(ksz_inputs):
    n = ksz_inputs.simulation_options.HII_DIM
    v_towards = np.random.default_rng(4).normal(scale=VELOCITY_SCALE, size=(n, n, 1))
    angular, lightconer = _to_angular(
        _make_lightcone(ksz_inputs), permutation=np.arange(n * n)
    )
    # The los_velocity of angular lightcones is positive towards the observer.
    angular.lightcones["los_velocity"] = np.broadcast_to(
        v_towards.reshape(n * n, 1), (n * n, N_SLICES)
    ).astype(np.float32)

    result = calculate_ksz(angular, lightconer=lightconer)

    expected = (v_towards[..., 0] - v_towards.mean()).ravel()
    temperature = result.temperature.to_value(un.K).ravel()
    assert np.corrcoef(temperature, expected)[0, 1] > 0.999


def test_angular_warns_when_box_repeats(random_lightcone):
    angular, lightconer = _to_angular(random_lightcone)
    with pytest.warns(UserWarning, match=f"{REPEAT_WARNING}.*larger box"):
        calculate_ksz(angular, lightconer=lightconer)


def test_angular_requires_lightconer(random_lightcone):
    angular, _ = _to_angular(random_lightcone)
    with pytest.raises(TypeError, match="AngularLightconer"):
        calculate_ksz(angular)


@pytest.mark.parametrize(
    "kwargs", [{"parallel_approx": True}, {"rotation": True}], ids=["parallel", "rot"]
)
def test_angular_rejects_rectilinear_options(random_lightcone, kwargs):
    angular, lightconer = _to_angular(random_lightcone)
    with pytest.raises(ValueError, match="only apply to rectilinear"):
        calculate_ksz(angular, lightconer=lightconer, **kwargs)


def test_angular_requires_los_velocity(random_lightcone):
    angular, lightconer = _to_angular(random_lightcone)
    angular.lightcones["velocity_z"] = angular.lightcones.pop("los_velocity")
    with pytest.raises(ValueError, match="'los_velocity'"):
        calculate_ksz(angular, lightconer=lightconer)


def test_angular_lightconer_must_match_lightcone(random_lightcone):
    angular, lightconer = _to_angular(random_lightcone)
    smaller = p21c.AngularLightconer(
        lc_distances=lightconer.lc_distances,
        cosmo=lightconer.cosmo,
        latitude=lightconer.latitude[:-1],
        longitude=lightconer.longitude[:-1],
    )
    with pytest.raises(ValueError, match="for 1024 pixels"):
        calculate_ksz(angular, lightconer=smaller)
