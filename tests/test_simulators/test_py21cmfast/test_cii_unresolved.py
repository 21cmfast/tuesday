"""Tests of the [CII] emission of halos below the 21cmFAST sampler mass."""

import functools
import itertools
from types import SimpleNamespace

import numpy as np
import py21cmfast as p21c
import pytest
from astropy import units as un
from py21cmfast.io.caching import OutputCache, RunCache
from py21cmfast.io.h5 import read_output_struct
from py21cmfast.wrapper.cfuncs import (
    compute_mturns,
    convert_halo_properties,
    get_growth_factor,
    integrate_chmf_interval,
)
from scipy.stats import norm

from tuesday.core.postprocessing.line_intensities import cii_flux
from tuesday.simulators.py21cmfast.postprocessing import cii_lightcone, cii_unresolved
from tuesday.simulators.py21cmfast.postprocessing.cii_calculation import calculate_cii
from tuesday.simulators.py21cmfast.postprocessing.cii_lightcone import gen_coeval
from tuesday.simulators.py21cmfast.postprocessing.cii_unresolved import (
    cell_turnover_masses,
    grid_unresolved_halos,
    integral_stellar_ratio,
    mean_halo_properties,
    unresolved_cell_totals,
    unresolved_mass_range,
)

REDSHIFT = 7.0

# The tiny test box uses 2LPT at low resolution, for which 21cmFAST warns whenever
# its inputs are built or read. The accuracy of the density field does not matter
# here: the tests compare with the EmissivityFields of the same run. The size-tiny
# template also sets a small R_BUBBLE_MAX, and its box cannot hold halos up to the
# largest mass of the integrals, which 21cmFAST warns about too.
pytestmark = [
    pytest.mark.filterwarnings("ignore:Resolution is likely too low:UserWarning"),
    pytest.mark.filterwarnings("ignore:You are setting R_BUBBLE_MAX:UserWarning"),
    pytest.mark.filterwarnings("ignore:The maximum halo mass:UserWarning"),
]


def _run_tiny_box(cache_dir, template: str, **changes) -> SimpleNamespace:
    """Run a tiny coeval box with halos below SAMPLER_MIN_MASS = 1e9, down to z = 7.

    The spin temperature is computed (USE_TS_FLUCT), so that 21cmFAST grids the SFR
    in its EmissivityFields and models halo metallicities. Recombinations are off
    unless ``changes`` sets ``RECOMB_MODEL``.
    """
    changes = {"RECOMB_MODEL": "none", **changes}
    inputs = p21c.InputParameters.from_template(
        [template, "size-tiny"], random_seed=2
    ).evolve_input_structs(
        BOX_LEN=40,
        HII_DIM=10,
        DIM=None,
        HIRES_TO_LOWRES_FACTOR=2,
        SAMPLER_MIN_MASS=1e9,
        ZPRIME_STEP_FACTOR=1.2,
        **changes,
    )
    # End the node redshifts at REDSHIFT, so that every node is computed.
    nodes = [z for z in inputs.node_redshifts if z > REDSHIFT]
    inputs = inputs.clone(node_redshifts=sorted([*nodes, REDSHIFT], reverse=True))
    assert inputs.astro_options.USE_TS_FLUCT
    assert inputs.astro_options.USE_METALLICITY
    p21c.run_coeval(
        out_redshifts=[REDSHIFT],
        inputs=inputs,
        cache=OutputCache(cache_dir),
        write=True,
        progressbar=False,
    )
    run = RunCache.from_inputs(inputs, OutputCache(cache_dir))
    nodes = sorted(inputs.node_redshifts, reverse=True)
    previous = nodes[nodes.index(REDSHIFT) - 1]
    return SimpleNamespace(
        cache_dir=cache_dir,
        inputs=inputs,
        run=run,
        initial_conditions=read_output_struct(run.InitialConditions),
        previous_spin_temp=read_output_struct(run.TsBox[previous]),
        previous_ionize_box=read_output_struct(run.IonizedBox[previous]),
    )


@pytest.fixture(scope="module")
def subsampler_run(tmp_path_factory) -> SimpleNamespace:
    """A tiny box without minihalos or reionization feedback (~20 s)."""
    return _run_tiny_box(tmp_path_factory.mktemp("subsampler_cache"), "latest-discrete")


@pytest.fixture(scope="module")
def feedback_run(tmp_path_factory) -> SimpleNamespace:
    """A tiny box with minihalos, reionization feedback and median relations.

    The turnover masses of the cells then come from the TsBox and IonizedBox of the
    previous node redshift.
    """
    run = _run_tiny_box(
        tmp_path_factory.mktemp("feedback_cache"),
        "minihalos-discrete",
        HALO_SCALING_RELATIONS_MEDIAN=True,
        # 21cmFAST needs recombinations with minihalos.
        RECOMB_MODEL=p21c.InputParameters.from_template(
            "minihalos-discrete", random_seed=2
        ).astro_options.RECOMB_MODEL,
    )
    ao = run.inputs.astro_options
    assert ao.USE_MCGS
    assert ao.USE_REIONIZATION_PHOTOHEATING_FEEDBACK
    return run


def subsampler_sfr_grid(subsampler_run: SimpleNamespace) -> tuple[np.ndarray, float]:
    """The SFR (Msun/s) that 21cmFAST adds to its EmissivityFields below the sampler.

    The EmissivityFields recomputed with every halo mass set to zero (21cmFAST skips
    such halos) hold the halos below the sampler alone. Also returns the total SFR
    of the cached EmissivityFields.
    """
    inputs, run = subsampler_run.inputs, subsampler_run.run
    no_halos = read_output_struct(run.HaloCatalog[REDSHIFT])
    no_halos.load_all()
    no_halos.set("halo_masses", np.zeros_like(no_halos.get("halo_masses")))
    below_sampler = p21c.compute_emissivity_fields(
        redshift=REDSHIFT,
        inputs=inputs,
        initial_conditions=subsampler_run.initial_conditions,
        perturbed_field=read_output_struct(run.PerturbedField[REDSHIFT]),
        halo_catalog=no_halos,
        previous_spin_temp=subsampler_run.previous_spin_temp,
        previous_ionize_box=subsampler_run.previous_ionize_box,
        write=False,
        regenerate=True,
    )
    so = inputs.simulation_options
    cell_volume = (so.BOX_LEN / so.HII_DIM) ** 3
    full = read_output_struct(run.EmissivityFields[REDSHIFT]).get("sfrd_acg")
    return (
        below_sampler.get("sfrd_acg").astype(np.float64) * cell_volume,
        full.astype(np.float64).sum() * cell_volume,
    )


def test_unresolved_sfr_matches_emissivity_fields(subsampler_run):
    # The SFR of the halos below SAMPLER_MIN_MASS, gridded with the same CHMF,
    # Lagrangian-to-Eulerian move and cloud-in-cell as the [CII], must equal what
    # 21cmFAST adds to the EmissivityFields.
    expected, total = subsampler_sfr_grid(subsampler_run)
    grids = grid_unresolved_halos(
        subsampler_run.initial_conditions,
        REDSHIFT,
        models=[],
        inputs=subsampler_run.inputs,
        seed=0,
    )

    # The halos below the sampler contribute a sizeable part of the SFR here. The
    # Monte Carlo means are accurate to about a tenth of a percent.
    assert expected.sum() > 0.01 * total
    np.testing.assert_allclose(grids["sfr"].sum(), expected.sum(), rtol=2e-3)
    np.testing.assert_allclose(
        grids["sfr"], expected, rtol=1e-2, atol=1e-3 * expected.max()
    )


def test_unresolved_halo_mass_is_conserved(subsampler_run):
    # The CHMF integral of the halo mass, moved and gridded with cloud-in-cell,
    # keeps the total mass of the Lagrangian cells.
    ic, inputs = subsampler_run.initial_conditions, subsampler_run.inputs
    grids = grid_unresolved_halos(ic, REDSHIFT, models=[], inputs=inputs, seed=0)
    per_cell = unresolved_cell_totals(ic, REDSHIFT, models=[], inputs=inputs, seed=0)[
        "halo_mass"
    ]

    assert per_cell.shape == grids["halo_mass"].shape
    np.testing.assert_allclose(grids["halo_mass"].sum(), per_cell.sum(), rtol=1e-10)
    assert np.all(grids["halo_mass"] >= 0)


def test_gen_coeval_include_unresolved(subsampler_run):
    cache_dir = subsampler_run.cache_dir
    sampled = gen_coeval(REDSHIFT, "deLooze14", cache_dir, seed=4)
    total = gen_coeval(
        REDSHIFT, "deLooze14", cache_dir, seed=4, include_unresolved=True
    )
    unresolved = grid_unresolved_halos(
        subsampler_run.initial_conditions,
        REDSHIFT,
        models=["deLooze14"],
        inputs=subsampler_run.inputs,
        # gen_coeval uses the fixed default seed for these averages.
    )["deLooze14"]

    assert unresolved.sum() > 0
    np.testing.assert_allclose(
        total.cii_intensity - sampled.cii_intensity,
        unresolved,
        rtol=1e-10,
        atol=1e-10 * unresolved.max(),
    )


@pytest.mark.parametrize("model", ["Vallini15", "Horlaville24"])
def test_metallicity_models_on_a_run_with_metallicities(subsampler_run, model: str):
    grids = grid_unresolved_halos(
        subsampler_run.initial_conditions,
        REDSHIFT,
        models=[model],
        inputs=subsampler_run.inputs,
    )
    assert np.all(np.isfinite(grids[model]))
    assert grids[model].sum() > 0


def test_gen_coeval_list_passes_include_unresolved(monkeypatch):
    calls = []

    def fake_gen_coeval(
        z, model, directory_path, seed=None, inputs=None, include_unresolved=False
    ):
        calls.append(include_unresolved)
        raise RuntimeError("stop")

    monkeypatch.setattr(cii_lightcone, "gen_coeval", fake_gen_coeval)
    lc = SimpleNamespace(inputs=SimpleNamespace(node_redshifts=[7.0]))
    with pytest.raises(RuntimeError, match="stop"):
        cii_lightcone.gen_coeval_list(
            lc, "deLooze14", "unused", include_unresolved=True
        )
    assert calls == [True]


def test_include_unresolved_keeps_sampled_scatter(subsampler_run, monkeypatch):
    # The averages over the unresolved halos use the fixed default seed, not the
    # generator shared by all node redshifts, so the scatter of the sampled halos is
    # the same with and without include_unresolved: the difference at every node is
    # the unresolved [CII] alone, whatever the seed and the order of the nodes.
    # Fewer draws per mass, to keep the test short.
    fast_grid = functools.partial(grid_unresolved_halos, n_draws=2_000)
    monkeypatch.setattr(cii_lightcone, "grid_unresolved_halos", fast_grid)
    lc = SimpleNamespace(inputs=subsampler_run.inputs)
    without = cii_lightcone.gen_coeval_list(
        lc, "deLooze14", subsampler_run.cache_dir, seed=4
    )
    with_unresolved = cii_lightcone.gen_coeval_list(
        lc, "deLooze14", subsampler_run.cache_dir, seed=4, include_unresolved=True
    )

    assert len(without) > 1
    for a, b in zip(without, with_unresolved, strict=True):
        unresolved = fast_grid(
            subsampler_run.initial_conditions,
            a.redshift,
            models=["deLooze14"],
            inputs=subsampler_run.inputs,
        )["deLooze14"]
        np.testing.assert_allclose(
            b.cii_intensity - a.cii_intensity,
            unresolved,
            rtol=1e-10,
            atol=1e-10 * max(unresolved.max(), 1e-300),
        )

    # The last node computed alone, with another seed, as a resumed job would.
    alone = [
        cii_lightcone.gen_coeval(
            without[-1].redshift,
            "deLooze14",
            subsampler_run.cache_dir,
            seed=9,
            inputs=subsampler_run.inputs,
            include_unresolved=include,
        )
        for include in (False, True)
    ]
    np.testing.assert_allclose(
        alone[1].cii_intensity - alone[0].cii_intensity,
        unresolved,
        rtol=1e-10,
        atol=1e-10 * max(unresolved.max(), 1e-300),
    )


def test_mean_halo_properties_are_deterministic():
    # With the default seed the means depend only on the inputs, the redshift and
    # the masses, not on what was computed before.
    inputs = p21c.InputParameters.from_template("latest-discrete", random_seed=1)
    masses = np.array([3e8, 1e9])
    first = mean_halo_properties(
        inputs, REDSHIFT, masses, models=["deLooze14"], n_draws=2_000
    )
    mean_halo_properties(inputs, 8.0, masses[::-1], models=["deLooze14"], n_draws=2_000)
    again = mean_halo_properties(
        inputs, REDSHIFT, masses, models=["deLooze14"], n_draws=2_000
    )
    for key in ("sfr", "deLooze14"):
        np.testing.assert_array_equal(first[key], again[key])
    other = mean_halo_properties(
        inputs, REDSHIFT, masses, models=["deLooze14"], n_draws=2_000, seed=None
    )
    assert not np.array_equal(first["deLooze14"], other["deLooze14"])


@pytest.mark.parametrize("model", ["Vallini15", "Horlaville24"])
def test_metallicity_models_need_metallicities(subsampler_run, model: str):
    # 21cmFAST models no halo metallicities without USE_METALLICITY.
    inputs = subsampler_run.inputs.evolve_input_structs(USE_METALLICITY=False)
    ic = subsampler_run.initial_conditions
    with pytest.raises(ValueError, match="USE_METALLICITY"):
        grid_unresolved_halos(ic, REDSHIFT, models=[model], inputs=inputs)
    with pytest.raises(ValueError, match="USE_METALLICITY"):
        mean_halo_properties(inputs, REDSHIFT, np.array([1e8]), models=[model])


def test_unknown_model_raises_without_unresolved_halos(subsampler_run, monkeypatch):
    # With no mass range to integrate, the model name must still be checked.
    monkeypatch.setattr(
        cii_unresolved, "unresolved_mass_range", lambda inputs: (1e9, 1e8)
    )
    ic, inputs = subsampler_run.initial_conditions, subsampler_run.inputs
    with pytest.raises(ValueError, match="Unknown \\[CII\\] model"):
        unresolved_cell_totals(ic, REDSHIFT, models=["Silva15"], inputs=inputs)
    totals = unresolved_cell_totals(ic, REDSHIFT, models=["deLooze14"], inputs=inputs)
    assert not np.any(totals["deLooze14"])


def test_mean_cii_without_scatter_matches_power_law():
    # With no stellar-mass or SFR scatter, the mean deLooze14 luminosity is the
    # power law of the mean SFR times the mean of its 0.4 dex lognormal scatter.
    inputs = p21c.InputParameters.from_template(
        "latest-discrete", random_seed=1
    ).evolve_input_structs(SIGMA_STAR=0.0, SIGMA_SFR_LIM=0.0, SIGMA_SFR_INDEX=0.0)
    masses = np.array([3e8, 1e9])
    means = mean_halo_properties(
        inputs, REDSHIFT, masses, models=["deLooze14"], n_draws=200_000, seed=1
    )

    sfr_yr = (means["sfr"] * un.Msun / un.s).to_value(un.Msun / un.yr)
    expected = 10**7.10 * sfr_yr**1.05 * np.exp((0.4 * np.log(10)) ** 2 / 2)
    np.testing.assert_allclose(means["deLooze14"], expected, rtol=1e-2)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("model", ["Vallini15", "deLooze14"])
def test_halos_without_star_formation_do_not_emit(model: str):
    # Far below the turnover mass, 21cmFAST's float32 SFR is zero; the log of the
    # SFR in the [CII] relations must not turn the mean luminosity into NaN.
    inputs = p21c.InputParameters.from_template("latest-discrete", random_seed=1)
    means = mean_halo_properties(
        inputs, REDSHIFT, np.array([1e6, 1e9]), models=[model], seed=1
    )
    assert means["sfr"][0] == 0
    assert means[model][0] == 0
    assert means[model][1] > 0


def test_mean_sfr_is_the_integrals_relation():
    # The mean SFR uses the single power law of the 21cmFAST CHMF integrals. At
    # z = 7 the turnover mass is M_TURN_STELLAR_FEEDBACK, above the atomic-cooling
    # threshold.
    inputs = p21c.InputParameters.from_template("latest-discrete", random_seed=1)
    ap = inputs.astro_params.cdict
    masses = np.array([1e8, 1e9])
    means = mean_halo_properties(inputs, REDSHIFT, masses, models=[], seed=1)

    fstar = ap["F_STAR10_ACG"] * (masses / 1e10) ** ap["ALPHA_STAR_ACG"]
    fstar *= np.exp(-ap["M_TURN_STELLAR_FEEDBACK"] / masses)
    cosmo = inputs.cosmo_params
    hubble_time = (1 / cosmo.cosmo.H(REDSHIFT)).to_value(un.s)
    expected = fstar * cosmo.OMb / cosmo.OMm * masses / (ap["t_STAR"] * hubble_time)
    # The SFR scatter of the smallest halos is wide (about 0.8 dex at 1e8 Msun), and
    # the 1e5 stratified draws miss its far tail, which carries part of the mean:
    # the Monte Carlo mean is low by about 1.5% at 1e8 Msun and 0.3% at 1e9 Msun.
    np.testing.assert_allclose(means["sfr"], expected, rtol=2e-2)


def test_integral_stellar_ratio():
    inputs = p21c.InputParameters.from_template("latest-discrete", random_seed=1)
    ap = inputs.astro_params.cdict
    low_mass = np.array([1e7])
    expected = 1 / (
        1
        + (ap["UPPER_STELLAR_TURNOVER_MASS"] / 1e10)
        ** (ap["UPPER_STELLAR_TURNOVER_INDEX"] - ap["ALPHA_STAR_ACG"])
    )
    np.testing.assert_allclose(
        integral_stellar_ratio(inputs, low_mass), expected, rtol=1e-3
    )

    single = inputs.evolve_input_structs(USE_UPPER_STELLAR_TURNOVER=False)
    np.testing.assert_array_equal(
        integral_stellar_ratio(single, np.array([1e8, 1e11])), 1.0
    )


def test_unresolved_mass_range():
    inputs = p21c.InputParameters.from_template(
        "latest-discrete", random_seed=1
    ).evolve_input_structs(SAMPLER_MIN_MASS=1e9)
    m_min, m_max = unresolved_mass_range(inputs)

    assert m_min == pytest.approx(10**inputs.astro_params.M_TURN_STELLAR_FEEDBACK / 50)
    assert m_max == 1e9

    # With minihalos, 21cmFAST integrates from M_MIN_INTEGRAL = 1e5 Msun.
    minihalos = p21c.InputParameters.from_template(
        "minihalos-discrete", random_seed=1
    ).evolve_input_structs(SAMPLER_MIN_MASS=1e9)
    assert unresolved_mass_range(minihalos) == (1e5, 1e9)


@pytest.mark.parametrize(
    ("template", "changes", "match"),
    [
        ("latest", {}, "CHMF-SAMPLER"),
        ("latest-discrete", {"PERTURB_ON_HIGH_RES": True}, "PERTURB_ON_HIGH_RES"),
        ("latest-discrete", {"M_MIN_in_Mass": False}, "M_MIN_in_Mass"),
    ],
)
def test_unsupported_runs_raise(template, changes, match):
    inputs = p21c.InputParameters.from_template(
        template, random_seed=1
    ).evolve_input_structs(**changes)
    with pytest.raises(NotImplementedError, match=match):
        unresolved_mass_range(inputs)


def test_cii_flux_of_unresolved_grid(subsampler_run):
    # The [CII] grid is the flux of the gridded luminosity: compare the box total
    # with the CHMF-weighted luminosity integrated over the Lagrangian cells.
    ic, inputs = subsampler_run.initial_conditions, subsampler_run.inputs
    grids = grid_unresolved_halos(
        ic, REDSHIFT, models=["Lagache18"], inputs=inputs, seed=0
    )
    per_cell = unresolved_cell_totals(
        ic, REDSHIFT, models=["Lagache18"], inputs=inputs, seed=0
    )
    luminosity = per_cell["Lagache18"].sum() * un.Lsun

    np.testing.assert_allclose(
        grids["Lagache18"].sum(),
        cii_flux(luminosity, REDSHIFT, inputs.cosmo_params.cosmo).value,
        rtol=1e-10,
    )


# Consistency of the CHMF integral with sampled halos ---------------------------------
#
# A run whose sampler goes down to SAMPLED_MASS_RANGE[0] samples the halos that a run
# with a higher SAMPLER_MIN_MASS integrates. The integral of cii_unresolved over the
# same mass range, with the stellar fraction of sampled halos, must then give their
# number, SFR and [CII] luminosity in expectation, and follow them in space.

SAMPLED_MASS_RANGE = (1e8, 1e9)
CONSISTENCY_MODELS = ["Vallini15", "Horlaville24", "deLooze14"]


def _blocks(grid: np.ndarray, size: int) -> np.ndarray:
    """Sum a cubic grid over blocks of ``size**3`` cells."""
    n = grid.shape[0] // size
    return (
        grid[: n * size, : n * size, : n * size]
        .reshape(n, size, n, size, n, size)
        .sum(axis=(1, 3, 5))
    )


@pytest.fixture(scope="module")
def sampled_halos() -> SimpleNamespace:
    """Halos sampled down to 1e8 Msun at z = 7 and the integral over the same range.

    The halos are those of a 40 Mpc box (~4e5 halos above 1e8 Msun, ~5 s); the
    integral is gridded as for the halos below the sampler, with the stellar
    fraction of sampled halos.
    """
    inputs = p21c.InputParameters.from_template(
        ["latest-discrete", "size-tiny"], random_seed=2
    ).evolve_input_structs(
        BOX_LEN=40,
        HII_DIM=10,
        DIM=None,
        HIRES_TO_LOWRES_FACTOR=2,
        SAMPLER_MIN_MASS=SAMPLED_MASS_RANGE[0],
        ZPRIME_STEP_FACTOR=1.2,
        RECOMB_MODEL="none",
    )
    initial_conditions = p21c.compute_initial_conditions(inputs=inputs)
    halo_catalog = p21c.determine_halo_catalog(
        redshift=REDSHIFT, inputs=inputs, initial_conditions=initial_conditions
    )
    halo_catalog.load_all()
    perturbed = p21c.perturb_halo_catalog(
        initial_conditions=initial_conditions, inputs=inputs, halo_catalog=halo_catalog
    )
    n_halos = perturbed.n_halos
    masses = perturbed.get("halo_masses")[:n_halos].astype(np.float64)
    in_range = (masses >= SAMPLED_MASS_RANGE[0]) & (masses < SAMPLED_MASS_RANGE[1])
    so = inputs.simulation_options
    cell_size = so.BOX_LEN / so.HII_DIM
    positions = perturbed.get("halo_coords")[:n_halos][in_range] / cell_size

    # Per-halo quantities of the sampled halos in the range, and their grids, as
    # gen_coeval grids the sampled halos.
    per_halo = {
        "halo_mass": masses[in_range],
        "sfr": perturbed.get("sfr_acg")[:n_halos][in_range].astype(np.float64),
    }
    rng = np.random.default_rng(5)
    for model in CONSISTENCY_MODELS:
        per_halo[model] = cii_flux(
            calculate_cii(perturbed, model, seed=rng)[0][in_range] * un.Lsun,
            REDSHIFT,
            inputs.cosmo_params.cosmo,
        ).value
    sampled = {
        key: cii_lightcone._cic_grid(positions, values, so.HII_DIM)
        for key, values in per_halo.items()
    }
    integral = grid_unresolved_halos(
        initial_conditions,
        REDSHIFT,
        models=CONSISTENCY_MODELS,
        inputs=inputs,
        seed=0,
        mass_range=SAMPLED_MASS_RANGE,
        stellar_fraction="halos",
    )
    return SimpleNamespace(
        inputs=inputs,
        initial_conditions=initial_conditions,
        masses=masses,
        per_halo=per_halo,
        sampled=sampled,
        integral=integral,
    )


def test_chmf_counts_match_sampled_halos(sampled_halos):
    # The CHMF of the integrals predicts the number of sampled halos in each mass
    # bin, within Poisson noise.
    inputs = sampled_halos.inputs
    edges = np.geomspace(SAMPLED_MASS_RANGE[0], 1e10, 11)
    delta = sampled_halos.initial_conditions.get("lowres_density").astype(float)
    delta = delta.ravel() * get_growth_factor(inputs=inputs, redshift=REDSHIFT)
    expected = integrate_chmf_interval(
        inputs=inputs,
        redshift=REDSHIFT,
        lnm_lower=np.log(edges[:-1]),
        lnm_upper=np.log(edges[1:]),
        cond_values=delta,
    ).sum(axis=0)
    counts, _ = np.histogram(sampled_halos.masses, edges)

    assert counts.min() > 1000
    np.testing.assert_array_less(np.abs(counts - expected), 4 * np.sqrt(expected))
    np.testing.assert_allclose(counts.sum(), expected.sum(), rtol=5e-3)


@pytest.mark.parametrize("key", ["halo_mass", "sfr", *CONSISTENCY_MODELS])
def test_unresolved_totals_match_sampled_halos(sampled_halos, key: str):
    # The integral is the expectation of the sum over the sampled halos. The sum
    # has a sampling error of sqrt(sum x^2) (Poisson halo numbers and the scatter
    # of each halo); the halos of one run scatter by up to ~2.5 times that estimate
    # from the integral, as found over several random seeds.
    per_halo = sampled_halos.per_halo[key]
    total = per_halo.sum()
    sigma = np.sqrt((per_halo**2).sum()) / total

    assert sampled_halos.integral[key].sum() > 0
    np.testing.assert_allclose(
        sampled_halos.integral[key].sum(), total, rtol=max(4 * sigma, 1e-2)
    )


@pytest.mark.parametrize("key", ["halo_mass", "sfr", "Vallini15", "Horlaville24"])
def test_unresolved_grids_follow_sampled_halos(sampled_halos, key: str):
    # Moved to their Eulerian positions and gridded, the integrals follow the sampled
    # halos in space: on 8 Mpc blocks their only difference is the shot noise of the
    # sampled halos.
    sampled = _blocks(sampled_halos.sampled[key], 2).ravel()
    integral = _blocks(sampled_halos.integral[key], 2).ravel()
    assert np.corrcoef(sampled, integral)[0, 1] > 0.9


# Closure of sampled and sub-sampler halos -------------------------------------------
#
# The sampled halos above SAMPLER_MIN_MASS plus the integral below it must give the
# CHMF integral over all halo masses, whatever SAMPLER_MIN_MASS is: moving the sampler
# mass only moves halos between the two parts.

CLOSURE_SAMPLER_MASSES = (1e9, 5e9)
CLOSURE_MODELS = ["Horlaville24", "deLooze14", "Lagache18"]
# Mass bins of the sampled halos above 1e9 Msun for the per-halo check.
PER_HALO_EDGES = np.geomspace(1e9, 5e9, 5)


def _closure_inputs(sampler_min_mass: float) -> p21c.InputParameters:
    return p21c.InputParameters.from_template(
        ["latest-discrete", "size-tiny"], random_seed=2
    ).evolve_input_structs(
        BOX_LEN=100,
        HII_DIM=25,
        DIM=None,
        HIRES_TO_LOWRES_FACTOR=2,
        SAMPLER_MIN_MASS=sampler_min_mass,
        ZPRIME_STEP_FACTOR=1.2,
        RECOMB_MODEL="none",
    )


@pytest.fixture(scope="module")
def closure_runs() -> SimpleNamespace:
    """Sampled halos and sub-sampler totals at z = 7 for two SAMPLER_MIN_MASS (~1 min).

    The two runs of a 100 Mpc box (25^3 cells) have the same initial conditions.
    Their halos above SAMPLER_MIN_MASS are given the per-halo [CII] of
    :func:`calculate_cii`, the halos below the totals of
    :func:`unresolved_cell_totals`. The reference is the CHMF integral from the
    lowest mass of the integrals to well above the mass of a cell, with the stellar
    fraction of sampled halos.
    """
    runs = {}
    for sampler_min_mass in CLOSURE_SAMPLER_MASSES:
        inputs = _closure_inputs(sampler_min_mass)
        initial_conditions = p21c.compute_initial_conditions(inputs=inputs)
        halo_catalog = p21c.determine_halo_catalog(
            redshift=REDSHIFT, inputs=inputs, initial_conditions=initial_conditions
        )
        halo_catalog.load_all()
        perturbed = p21c.perturb_halo_catalog(
            initial_conditions=initial_conditions,
            inputs=inputs,
            halo_catalog=halo_catalog,
        )
        n_halos = perturbed.n_halos
        per_halo = {
            "halo_mass": perturbed.get("halo_masses")[:n_halos].astype(np.float64),
            "sfr": perturbed.get("sfr_acg")[:n_halos].astype(np.float64),
        }
        rng = np.random.default_rng(5)
        for model in CLOSURE_MODELS:
            per_halo[model] = calculate_cii(perturbed, model, seed=rng)[0]
        subsampler = unresolved_cell_totals(
            initial_conditions, REDSHIFT, CLOSURE_MODELS, inputs=inputs, seed=0
        )
        runs[sampler_min_mass] = SimpleNamespace(
            inputs=inputs,
            initial_conditions=initial_conditions,
            per_halo=per_halo,
            subsampler=subsampler,
        )

    run = runs[CLOSURE_SAMPLER_MASSES[0]]
    so, cosmo = run.inputs.simulation_options, run.inputs.cosmo_params.cosmo
    cell_mass = (
        cosmo.Om0
        * cosmo.critical_density0.to_value(un.Msun / un.Mpc**3)
        * (so.BOX_LEN / so.HII_DIM) ** 3
    )
    full = unresolved_cell_totals(
        run.initial_conditions,
        REDSHIFT,
        CLOSURE_MODELS,
        inputs=run.inputs,
        seed=0,
        mass_range=(unresolved_mass_range(run.inputs)[0], 20 * cell_mass),
        stellar_fraction="halos",
    )
    return SimpleNamespace(runs=runs, full=full)


@pytest.mark.parametrize("sampler_min_mass", CLOSURE_SAMPLER_MASSES)
@pytest.mark.parametrize("key", ["sfr", *CLOSURE_MODELS])
def test_sampled_plus_subsampler_matches_full_integral(
    closure_runs, sampler_min_mass: float, key: str
):
    # The sampled halos of the box scatter about their expectation by ~1-2% (see
    # test_unresolved_totals_match_sampled_halos). The sub-sampler halos, 7-10% of
    # the SFR and [CII] with SAMPLER_MIN_MASS = 1e9 and 27-39% with 5e9, follow the
    # single power law of the integrals, 1.5-2.5% below the halos. For random seeds
    # 2-4 the totals are within 3% of the full integral.
    run = closure_runs.runs[sampler_min_mass]
    per_halo = run.per_halo[key]
    total = per_halo.sum() + run.subsampler[key].sum()
    sigma = np.sqrt((per_halo**2).sum()) / total

    np.testing.assert_allclose(
        total, closure_runs.full[key].sum(), rtol=max(3 * sigma, 0.05)
    )


def test_subsampler_share_depends_on_sampler_mass(closure_runs):
    # The closure is a test of the integral only if the sub-sampler halos carry a
    # large part of the total in one of the runs.
    shares = []
    for sampler_min_mass in CLOSURE_SAMPLER_MASSES:
        run = closure_runs.runs[sampler_min_mass]
        subsampler = run.subsampler["sfr"].sum()
        shares.append(subsampler / (subsampler + run.per_halo["sfr"].sum()))
    assert shares[0] < 0.1
    assert shares[1] > 0.25


@pytest.mark.parametrize("key", ["sfr", *CLOSURE_MODELS])
def test_per_halo_means_match_sampled_halos(closure_runs, key: str):
    # In mass bins between 1e9 and 5e9 Msun, mean_halo_properties with the stellar
    # fraction of sampled halos gives the mean over the sampled halos (see
    # test_integral_stellar_fraction_is_below_halos for that of the integrals).
    run = closure_runs.runs[CLOSURE_SAMPLER_MASSES[0]]
    masses, values = run.per_halo["halo_mass"], run.per_halo[key]
    grid = np.geomspace(PER_HALO_EDGES[0], PER_HALO_EDGES[-1], 41)
    models = [key] if key in CLOSURE_MODELS else []
    means = mean_halo_properties(
        run.inputs, REDSHIFT, grid, models, seed=0, stellar_fraction="halos"
    )[key]
    for lower, upper in itertools.pairwise(PER_HALO_EDGES):
        in_bin = (masses >= lower) & (masses < upper)
        sampled = values[in_bin].sum()
        sigma = np.sqrt((values[in_bin] ** 2).sum()) / sampled
        expected = np.exp(
            np.interp(np.log(masses[in_bin]), np.log(grid), np.log(means))
        ).sum()

        assert in_bin.sum() > 3e4
        np.testing.assert_allclose(sampled, expected, rtol=max(3 * sigma, 0.02))


@pytest.mark.parametrize(
    ("key", "lower", "upper"),
    [
        ("sfr", 1.01, 1.035),
        ("deLooze14", 1.01, 1.035),
        ("Lagache18", 1.01, 1.035),
        # Horlaville24 depends mostly on the halo mass, little on the SFR.
        ("Horlaville24", 1.0, 1.01),
    ],
)
def test_integral_stellar_fraction_is_below_halos(key: str, lower: float, upper: float):
    # With USE_UPPER_STELLAR_TURNOVER, the single power law of the integrals (the
    # default) is below the double power law of sampled halos: the sub-sampler halos
    # are 1.5-2.5% fainter in SFR than sampled halos of the same mass, a step at
    # SAMPLER_MIN_MASS.
    inputs = _closure_inputs(CLOSURE_SAMPLER_MASSES[0])
    assert inputs.astro_options.USE_UPPER_STELLAR_TURNOVER
    masses = np.geomspace(1e9, 5e9, 5)
    models = [key] if key in CLOSURE_MODELS else []
    halos, integrals = (
        mean_halo_properties(
            inputs, REDSHIFT, masses, models, seed=0, stellar_fraction=fraction
        )[key]
        for fraction in ("halos", "integrals")
    )
    ratio = halos / integrals

    assert np.all(ratio > lower)
    assert np.all(ratio < upper)


def test_mass_range_and_stellar_fraction_are_checked(subsampler_run):
    ic, inputs = subsampler_run.initial_conditions, subsampler_run.inputs
    with pytest.raises(ValueError, match="mass_range"):
        unresolved_cell_totals(
            ic, REDSHIFT, models=[], inputs=inputs, mass_range=(1e9, 1e8)
        )
    with pytest.raises(ValueError, match="stellar_fraction"):
        mean_halo_properties(
            inputs, REDSHIFT, np.array([1e9]), [], stellar_fraction="median"
        )


# --- minihalos, reionization feedback and median relations -------------------------


@pytest.mark.parametrize("median", [False, True])
def test_draws_at_turnovers_match_21cmfast(median: bool):
    # The halo properties at the turnover masses of a cell with feedback, rescaled
    # from those of a cell without feedback, are those 21cmFAST computes there.
    inputs = p21c.InputParameters.from_template(
        ["minihalos-discrete", "size-tiny"], random_seed=1
    ).evolve_input_structs(HALO_SCALING_RELATIONS_MEDIAN=median)
    n = inputs.simulation_options.HII_DIM
    n_draws = 2_000
    quantiles = (np.arange(n_draws) + 0.5) / n_draws
    rng = np.random.default_rng(3)
    deviates = tuple(norm.ppf(rng.permutation(quantiles)) for _ in range(3))
    masses = np.array([2e5, 3e6, 1e8, 9e8])
    reference = cii_unresolved._reference_draws(inputs, REDSHIFT, masses, deviates)

    cell = (1, 2, 3)
    position = (np.array(cell) + 0.5) * inputs.simulation_options.BOX_LEN / n
    # Lyman-Werner background, relative velocity, photo-ionisation rate and
    # reionization redshift of the cell: weak, strong and no reionization feedback.
    for values in [(0.5, 20.0, 0.3, 8.5), (3.0, 40.0, 1.0, 9.5), (0.01, 5.0, 0.0, 0.0)]:
        grids = {
            name: np.zeros((n, n, n), dtype=np.float32)
            for name in ("J_21_LW_grid", "vcb_grid", "Gamma12_grid", "z_re_grid")
        }
        for grid, value in zip(grids.values(), values, strict=True):
            grid[cell] = value
        expected = convert_halo_properties(
            redshift=REDSHIFT,
            inputs=inputs,
            halo_masses=np.repeat(masses, n_draws),
            halo_coords=np.tile(position, (masses.size * n_draws, 1)),
            star_rng=np.tile(deviates[0], masses.size),
            sfr_rng=np.tile(deviates[1], masses.size),
            xray_rng=np.tile(deviates[2], masses.size),
            **grids,
        )
        mturns = float(expected["mturn_acg"][0]), float(expected["mturn_mcg"][0])
        star, sfr, _ = cii_unresolved._draws_at_turnovers(
            inputs, REDSHIFT, masses, reference, deviates[1], *mturns
        )
        expected_star = expected["stellar_mass_acg"].reshape(star.shape)
        expected_sfr = expected["sfr_acg"].reshape(sfr.shape).astype(np.float64)
        # 21cmFAST gives NaN for the SFR of halos without stars.
        expected_sfr = np.nan_to_num(expected_sfr)

        np.testing.assert_allclose(star, expected_star, rtol=1e-6)
        np.testing.assert_array_equal(sfr > 0, expected_sfr > 0)
        # The float32 SFR of 21cmFAST has few digits just above its underflow.
        normal = expected_sfr > 1e3 * np.finfo(np.float32).tiny
        np.testing.assert_allclose(sfr[normal], expected_sfr[normal], rtol=1e-5)


def test_cell_turnover_masses_follow_the_previous_boxes(feedback_run):
    # The turnover masses of each cell come from the Lyman-Werner background of the
    # previous TsBox, the relative velocity of the initial conditions, and the
    # photo-ionisation rate and reionization redshift of the previous IonizedBox.
    run = feedback_run
    mturn_acg, mturn_mcg = cell_turnover_masses(
        run.initial_conditions,
        REDSHIFT,
        inputs=run.inputs,
        previous_spin_temp=run.previous_spin_temp,
        previous_ionize_box=run.previous_ionize_box,
    )
    cells = (np.array([0, 3, 7, 9]), np.array([0, 5, 2, 9]), np.array([0, 1, 8, 4]))
    expected_acg, expected_mcg = compute_mturns(
        inputs=run.inputs,
        redshifts=np.full(4, REDSHIFT),
        J_LW_21=run.previous_spin_temp.get("J_21_LW")[cells],
        v_cb=run.initial_conditions.get("lowres_vcb")[cells],
        ionisation_rate_G12=run.previous_ionize_box.get("ionisation_rate_G12")[cells],
        z_reion=run.previous_ionize_box.get("z_reion")[cells],
    )

    np.testing.assert_allclose(mturn_acg[cells], expected_acg, rtol=1e-6)
    np.testing.assert_allclose(mturn_mcg[cells], expected_mcg, rtol=1e-6)
    assert mturn_mcg.max() > 1.1 * mturn_mcg.min()


def test_feedback_sfr_matches_emissivity_fields(feedback_run):
    # With minihalos, reionization feedback and median relations, the sub-sampler
    # SFR of the atomic-cooling galaxies, with the turnover masses of each cell, is
    # what 21cmFAST adds to the EmissivityFields.
    expected, total = subsampler_sfr_grid(feedback_run)
    grids = grid_unresolved_halos(
        feedback_run.initial_conditions,
        REDSHIFT,
        models=[],
        inputs=feedback_run.inputs,
        previous_spin_temp=feedback_run.previous_spin_temp,
        previous_ionize_box=feedback_run.previous_ionize_box,
    )

    assert expected.sum() > 0.01 * total
    np.testing.assert_allclose(grids["sfr"].sum(), expected.sum(), rtol=1e-2)
    np.testing.assert_allclose(
        grids["sfr"], expected, rtol=2e-2, atol=2e-3 * expected.max()
    )


def test_median_relations_match_the_integrals_mean():
    # With median relations, the integrals of 21cmFAST take the mean SFR of a halo
    # as its median times exp(sigma_star^2 / 2) exp(sigma_sfr_lim^2 / 2). The
    # default stellar fraction reproduces it; the relations of sampled halos give
    # the true mean, which is higher since the SFR scatter grows below 1e10 Msun.
    inputs = p21c.InputParameters.from_template(
        "latest-discrete", random_seed=1
    ).evolve_input_structs(HALO_SCALING_RELATIONS_MEDIAN=True)
    ap = inputs.astro_params.cdict
    masses = np.array([1e8, 1e9, 5e9])
    zeros = np.zeros(masses.size)
    median = convert_halo_properties(
        redshift=REDSHIFT,
        inputs=inputs,
        halo_masses=masses,
        star_rng=zeros,
        sfr_rng=zeros,
        xray_rng=zeros,
    )["sfr_acg"].astype(np.float64)
    expected = (
        median
        * integral_stellar_ratio(inputs, masses)
        * np.exp(0.5 * ap["SIGMA_STAR"] ** 2 + 0.5 * ap["SIGMA_SFR_LIM"] ** 2)
    )
    integrals = mean_halo_properties(inputs, REDSHIFT, masses, [])["sfr"]
    halos = mean_halo_properties(
        inputs, REDSHIFT, masses, [], stellar_fraction="halos"
    )["sfr"]

    np.testing.assert_allclose(integrals, expected, rtol=1e-2)
    assert np.all(halos / integrals > 1.05)


def test_gen_coeval_include_unresolved_with_feedback(feedback_run, monkeypatch):
    # gen_coeval gives the sub-sampler halos the turnover masses of the boxes of the
    # previous node redshift, from which it computes the sampled halos.
    fast_grid = functools.partial(grid_unresolved_halos, n_draws=2_000)
    monkeypatch.setattr(cii_lightcone, "grid_unresolved_halos", fast_grid)
    run = feedback_run
    sampled, total = (
        gen_coeval(
            REDSHIFT,
            "deLooze14",
            run.cache_dir,
            seed=4,
            inputs=run.inputs,
            include_unresolved=include,
        )
        for include in (False, True)
    )
    unresolved = fast_grid(
        run.initial_conditions,
        REDSHIFT,
        models=["deLooze14"],
        inputs=run.inputs,
        previous_spin_temp=run.previous_spin_temp,
        previous_ionize_box=run.previous_ionize_box,
    )["deLooze14"]

    assert unresolved.sum() > 0
    np.testing.assert_allclose(
        total.cii_intensity - sampled.cii_intensity,
        unresolved,
        rtol=1e-10,
        atol=1e-10 * unresolved.max(),
    )


# The grids are computed a slab of planes at a time, the turnover masses a chunk of
# cells at a time, and the cloud-in-cell a chunk of points at a time, so that no
# array of the size of the grid is made besides the output and, with feedback, the
# turnover masses. The result must not depend on the slab or chunk sizes.


def test_cic_grid_in_chunks_and_into_out(monkeypatch):
    rng = np.random.default_rng(3)
    positions = rng.uniform(-2, 9, size=(1000, 3))
    weights = rng.random(1000)
    whole = cii_lightcone._cic_grid(positions, weights, 7)
    monkeypatch.setattr(cii_lightcone, "_CIC_CHUNK", 37)
    out = np.ones((7, 7, 7))
    chunked = cii_lightcone._cic_grid(positions, weights, 7, out=out)

    assert chunked is out
    np.testing.assert_allclose(chunked - 1, whole, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(whole.sum(), weights.sum(), rtol=1e-12)
    with pytest.raises(ValueError, match="C-contiguous float64"):
        cii_lightcone._cic_grid(positions, weights, 7, out=np.zeros((7, 7, 7), "f4"))


@pytest.mark.parametrize("run_name", ["subsampler_run", "feedback_run"])
def test_slabs_and_chunks_give_the_same_grids(request, monkeypatch, run_name: str):
    run = request.getfixturevalue(run_name)
    kwargs = {
        "models": ["deLooze14"],
        "inputs": run.inputs,
        "n_draws": 2_000,
        "previous_spin_temp": run.previous_spin_temp,
        "previous_ionize_box": run.previous_ionize_box,
    }
    whole = grid_unresolved_halos(run.initial_conditions, REDSHIFT, **kwargs)
    totals = unresolved_cell_totals(run.initial_conditions, REDSHIFT, **kwargs)
    n = run.inputs.simulation_options.HII_DIM
    # One plane per slab, a few cells per call and a few points per cloud-in-cell.
    monkeypatch.setattr(cii_unresolved, "_CELLS_PER_SLAB", n**2)
    monkeypatch.setattr(cii_unresolved, "_CELLS_PER_CALL", 37)
    monkeypatch.setattr(cii_lightcone, "_CIC_CHUNK", 53)
    slabs = grid_unresolved_halos(run.initial_conditions, REDSHIFT, **kwargs)
    slab_totals = unresolved_cell_totals(run.initial_conditions, REDSHIFT, **kwargs)

    for key in whole:
        np.testing.assert_allclose(
            slabs[key], whole[key], rtol=1e-12, atol=1e-12 * whole[key].max()
        )
        np.testing.assert_array_equal(slab_totals[key], totals[key])


def test_grid_unresolved_halos_returns_the_requested_grids(subsampler_run):
    ic, inputs = subsampler_run.initial_conditions, subsampler_run.inputs
    options = {"models": ["deLooze14"], "inputs": inputs, "n_draws": 2_000}
    every = grid_unresolved_halos(ic, REDSHIFT, **options)
    some = grid_unresolved_halos(ic, REDSHIFT, keys=["deLooze14"], **options)

    assert set(every) == {"halo_mass", "sfr", "deLooze14"}
    assert set(some) == {"deLooze14"}
    np.testing.assert_array_equal(some["deLooze14"], every["deLooze14"])
    with pytest.raises(ValueError, match="Unknown grids"):
        grid_unresolved_halos(ic, REDSHIFT, keys=["Lagache18"], **options)
