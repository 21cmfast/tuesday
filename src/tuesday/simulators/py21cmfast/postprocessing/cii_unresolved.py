r"""[CII] emission of the halos below the 21cmFAST sampler mass.

With discrete halos (``SOURCE_MODEL='CHMF-SAMPLER'``), 21cmFAST samples halos only
above ``SAMPLER_MIN_MASS``. The halos below it are not in the ``HaloCatalog``, but
21cmFAST still adds their emission to the ``EmissivityFields``, and hence to the 21-cm
signal, by integrating the conditional halo mass function (CHMF) of each cell
(``EmissivityFields.c: add_integral_contribution``,
``map_mass.c: move_integral_emissivities``):

1. On the Lagrangian low-resolution grid, the linear density of each cell,
   ``delta = lowres_density * D(z)``, sets the CHMF of a region of the cell mass.
2. The CHMF is integrated from the minimum source mass to ``SAMPLER_MIN_MASS``,
   weighted by the mean galaxy property of a halo of mass ``M``.
3. Each Lagrangian cell is moved to its Eulerian position with the velocities of
   the initial conditions (Zel'dovich and 2LPT), and its integral is assigned to
   the grid with cloud-in-cell interpolation.

This module does the same with the mean [CII] luminosity of a halo,
``<L_CII>(M)``, in place of its mean SFR, so that the [CII] emission of these
halos is consistent with the 21-cm signal of the run. Because ``L_CII`` is a
nonlinear function of the SFR, with scatter, it cannot be computed from the gridded
SFR of the ``EmissivityFields``; it is averaged halo by halo, inside the integral:

.. math::

    L_{\rm cell} = \int_{M_{\rm min}}^{M_{\rm samp}}
    \langle L_{\rm CII}\rangle(M) \,
    \frac{dN}{dM}(M \mid \delta, M_{\rm cell}) \, dM .

``<L_CII>(M)`` is averaged over the 21cmFAST scatter of the stellar mass and SFR
(the same ``star_rng``, ``sfr_rng`` and ``xray_rng`` deviates as for sampled halos)
and over the scatter of the [CII] model, with the same 21cmFAST relations as for the
sampled halos (:func:`py21cmfast.wrapper.cfuncs.convert_halo_properties`), except
for the stellar fraction (see :func:`integral_stellar_ratio`).

The stellar fraction is a choice, and it makes a step at ``SAMPLER_MIN_MASS``.
21cmFAST gives sampled halos the double power law of ``USE_UPPER_STELLAR_TURNOVER``,
but its CHMF integrals the single power law ``F_STAR10_ACG (M / 1e10)^ALPHA_STAR_ACG``.
By default (``stellar_fraction="integrals"``) the halos below ``SAMPLER_MIN_MASS``
follow the integrals, so that their SFR is the one 21cmFAST adds to the
``EmissivityFields`` and their [CII] is consistent with the 21-cm signal of the run.
They are then fainter than sampled halos of the same mass: far below the pivot mass
``Mp`` their stellar mass and SFR are lower by the factor
``1 + (Mp / 1e10)^(ALPHA_UPPER - ALPHA_STAR_ACG)``, about 1.026 for the default
parameters. For the ``latest-discrete`` template at z = 7 and 1e9-5e9 Msun, the ratio
of the mean of sampled halos to that of the integrals is 1.016-1.023 for the SFR,
1.014-1.024 for deLooze14 and Lagache18, 1.022-1.032 for Vallini15, and 1.002-1.003
for Horlaville24, which depends mostly on the halo mass. ``stellar_fraction="halos"``
removes the step, but then the SFR of these halos no longer matches the
``EmissivityFields``.

With minihalos (``USE_MCGS``) or reionization feedback
(``USE_REIONIZATION_PHOTOHEATING_FEEDBACK``), the turnover masses vary from cell to
cell (:func:`cell_turnover_masses`), and the cell totals are tabulated in the
density and the turnover masses (:func:`unresolved_cell_totals`). With minihalos the
integral starts at 1e5 Msun. As for the sampled halos, only the atomic-cooling
galaxies of a halo emit [CII]; the molecular-cooling galaxies enter through the SFR
scatter, which depends on the total stellar mass of the halo.

With median scaling relations (``HALO_SCALING_RELATIONS_MEDIAN``), the integrals of
21cmFAST approximate the mean SFR of a halo with the lower limit ``SIGMA_SFR_LIM`` of
the SFR scatter, which underestimates the true mean of the median relations (by
about 14% at 1e8 Msun and 4% at 5e9 Msun for ``SIGMA_STAR = 0.24``,
``SIGMA_SFR_LIM = 0.093`` and ``SIGMA_SFR_INDEX = -0.0188``). The SFR scatter
grows as the stellar mass falls, so the difference is much larger for small halos
with a steep ``SIGMA_SFR_INDEX``: for the ``minihalos-discrete`` template with
median relations at z = 7, without feedback, the true mean is 2.5 times that of the
integrals at 1e9 Msun, 5 times at 1e8 Msun and 20 times at 3e6 Msun. By default the
SFR of the halos is rescaled to the mean of the integrals, so that it matches the
``EmissivityFields``; ``stellar_fraction="halos"`` gives the true mean.

The cell totals are interpolated, moved and gridded a slab of planes of Lagrangian
cells at a time, so that, besides the returned grids, only the density and, with
minihalos or reionization feedback, the turnover masses (float32) of the cells are
kept for the whole grid. :func:`py21cmfast.wrapper.cfuncs.convert_halo_properties`
copies the four low-resolution feedback grids at every call, so the turnover masses
are computed in a few large calls and the reference draws in a single call.

Runs with ``PERTURB_ON_HIGH_RES``, non-cubic boxes, or without ``M_MIN_in_Mass`` and
minihalos are not supported. (21cmFAST itself allows only the Sheth-Tormen and
Press-Schechter mass functions for discrete halos, for which it does not rescale the
integrated emission to a global mean.)
"""

import itertools
from collections.abc import Sequence

import numpy as np
import py21cmfast as p21c
from astropy import units as un
from py21cmfast.wrapper.cfuncs import (
    convert_halo_properties,
    get_atomic_cooling_mass_threshold,
    get_growth_factor,
    integrate_chmf_interval,
)
from scipy.stats import norm

from tuesday.core.postprocessing.line_intensities import (
    CII_MODELS,
    METALLICITY_MODELS,
    cii_flux,
    cii_luminosity,
    halo_metallicity,
    validate_cii_model,
)

#: Lower mass limit of the 21cmFAST integrals with minihalos, in Msun
#: (``M_MIN_INTEGRAL`` of ``hmf.h``, which is not exposed to Python).
_M_MIN_INTEGRAL = 1e5

#: Number of halos passed to one call of ``convert_halo_properties``.
_HALOS_PER_CALL = 2_000_000

#: Number of cells whose turnover masses are computed in one call of
#: ``convert_halo_properties``. Each call copies the four low-resolution feedback
#: grids, so the calls are made few and large.
_CELLS_PER_CALL = 100_000_000

#: Number of Lagrangian cells processed at a time: the cell totals, positions and
#: cloud-in-cell of a slab of whole planes of about this many cells are computed
#: together, so that no other array of the size of the grid is made.
_CELLS_PER_SLAB = 1 << 22


def _check_supported(inputs: p21c.InputParameters) -> None:
    """Raise if the run uses options that are not implemented here."""
    so, mo, ao = inputs.simulation_options, inputs.matter_options, inputs.astro_options
    unsupported = {
        "SOURCE_MODEL must be 'CHMF-SAMPLER'": mo.SOURCE_MODEL != "CHMF-SAMPLER",
        # Without minihalos the lower mass limit would be a virial temperature.
        "M_MIN_in_Mass=False is not supported without USE_MCGS": (
            not ao.M_MIN_in_Mass and not ao.USE_MCGS
        ),
        "PERTURB_ON_HIGH_RES is not supported": mo.PERTURB_ON_HIGH_RES,
        "NON_CUBIC_FACTOR != 1 is not supported": so.NON_CUBIC_FACTOR != 1,
    }
    problems = [message for message, bad in unsupported.items() if bad]
    if problems:
        raise NotImplementedError(
            "The [CII] of halos below the sampler mass is not implemented for this "
            f"run: {'; '.join(problems)}."
        )


def _has_turnover_feedback(inputs: p21c.InputParameters) -> bool:
    """Whether the turnover masses of the run vary from cell to cell."""
    ao = inputs.astro_options
    return bool(ao.USE_MCGS or ao.USE_REIONIZATION_PHOTOHEATING_FEEDBACK)


def _validate_models(inputs: p21c.InputParameters, models: Sequence[str]) -> None:
    """Check the [CII] model names, and that the run models halo metallicities."""
    ao = inputs.astro_options
    for model in models:
        validate_cii_model(model)
        if model in METALLICITY_MODELS and not (ao.USE_TS_FLUCT and ao.USE_METALLICITY):
            raise ValueError(
                f"The [CII] model '{model}' needs halo metallicities, which 21cmFAST "
                "only models when USE_TS_FLUCT=True and USE_METALLICITY=True. Use one "
                "of the SFR-only models: "
                f"{[m for m in CII_MODELS if m not in METALLICITY_MODELS]}."
            )


def unresolved_mass_range(inputs: p21c.InputParameters) -> tuple[float, float]:
    """Mass range of the halos that 21cmFAST integrates instead of sampling.

    The lower limit is ``minimum_source_mass`` of 21cmFAST (``hmf.c``), which is
    not exposed to Python: ``M_TURN_STELLAR_FEEDBACK / 50`` for discrete halos
    without minihalos and with ``M_MIN_in_Mass``, and ``M_MIN_INTEGRAL = 1e5`` Msun
    with minihalos (``USE_MCGS``). The upper limit is ``SAMPLER_MIN_MASS``.

    Parameters
    ----------
    inputs : py21cmfast.InputParameters
        Input parameters of the run.

    Returns
    -------
    m_min, m_max : float
        Mass range, in Msun. ``m_min >= m_max`` if no halos are integrated.

    Raises
    ------
    NotImplementedError
        If the run uses options that are not supported (see the module notes).
    """
    _check_supported(inputs)
    if inputs.astro_options.USE_MCGS:
        m_min = _M_MIN_INTEGRAL
    else:
        m_min = inputs.astro_params.cdict["M_TURN_STELLAR_FEEDBACK"] / 50.0
    return m_min, inputs.simulation_options.SAMPLER_MIN_MASS


def integral_stellar_ratio(
    inputs: p21c.InputParameters, masses: np.ndarray
) -> np.ndarray:
    """Ratio of the stellar fraction of the 21cmFAST integrals to that of halos.

    With ``USE_UPPER_STELLAR_TURNOVER``, the stellar fraction of sampled halos
    (``get_halo_stellar_mass``) is the double power law
    ``F_STAR10_ACG * r / ((M / Mp)^-ALPHA_STAR_ACG + (M / Mp)^-ALPHA_UPPER)``, with
    ``r = (Mp / 1e10)^ALPHA_STAR_ACG + (Mp / 1e10)^ALPHA_UPPER``, but the CHMF
    integrals of the ``EmissivityFields`` (``hmf.c``) use the single power law
    ``F_STAR10_ACG * (M / 1e10)^ALPHA_STAR_ACG``. Below the pivot ``Mp`` the double
    power law is higher by ``1 + (Mp / 1e10)^(ALPHA_UPPER - ALPHA_STAR_ACG)``, about
    2.5% for the default parameters. Multiplying the stellar mass (and hence the SFR)
    of a halo by this ratio reproduces the integrals.

    Parameters
    ----------
    inputs : py21cmfast.InputParameters
        Input parameters of the run.
    masses : np.ndarray
        Halo masses, in Msun.

    Returns
    -------
    np.ndarray
        The ratio at each mass; one if the single power law is used for halos too.
    """
    ap = inputs.astro_params.cdict
    alpha, alpha_upper = ap["ALPHA_STAR_ACG"], ap["UPPER_STELLAR_TURNOVER_INDEX"]
    masses = np.asarray(masses, dtype=float)
    if not inputs.astro_options.USE_UPPER_STELLAR_TURNOVER or alpha <= alpha_upper:
        return np.ones_like(masses)
    pivot = ap["UPPER_STELLAR_TURNOVER_MASS"]
    norm_ratio = (pivot / 1e10) ** alpha + (pivot / 1e10) ** alpha_upper
    double = norm_ratio / (
        (masses / pivot) ** -alpha + (masses / pivot) ** -alpha_upper
    )
    return (masses / 1e10) ** alpha / double


def cell_turnover_masses(
    initial_conditions: p21c.InitialConditions,
    redshift: float,
    inputs: p21c.InputParameters | None = None,
    previous_spin_temp: p21c.TsBox | None = None,
    previous_ionize_box: p21c.IonizedBox | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Turnover masses of the atomic- and molecular-cooling galaxies of each cell.

    With minihalos (``USE_MCGS``) or reionization feedback
    (``USE_REIONIZATION_PHOTOHEATING_FEEDBACK``), 21cmFAST sets the turnover masses
    of each low-resolution cell from the boxes of the previous node redshift
    (``get_log10_turnovers``): the Lyman-Werner background ``J_21_LW`` of the
    ``TsBox`` and the relative velocity ``lowres_vcb`` of the initial conditions
    (with ``V_CB_MODEL='FLUCTS'``) for minihalos, and the photo-ionisation rate and
    reionization redshift of the ``IonizedBox`` for reionization feedback. Above
    ``Z_HEAT_MAX`` there is no feedback. The CHMF integral of the Lagrangian cell
    ``i`` uses the turnover masses of cell ``i``.

    The turnover masses are computed by 21cmFAST itself: a halo is placed at the
    centre of each cell, and
    :func:`py21cmfast.wrapper.cfuncs.convert_halo_properties` returns its turnover
    masses.

    Parameters
    ----------
    initial_conditions : py21cmfast.InitialConditions
        Initial conditions of the run.
    redshift : float
        Redshift of the halos.
    inputs : py21cmfast.InputParameters, optional
        Input parameters of the run; if None, those of ``initial_conditions``.
    previous_spin_temp : py21cmfast.TsBox, optional
        ``TsBox`` of the previous node redshift, for runs with minihalos. If None,
        there is no Lyman-Werner background, as at the first node redshift.
    previous_ionize_box : py21cmfast.IonizedBox, optional
        ``IonizedBox`` of the previous node redshift, for runs with reionization
        feedback. If None, there is no feedback, as at the first node redshift.

    Returns
    -------
    mturn_acg, mturn_mcg : np.ndarray
        Turnover masses (Msun, float32 as 21cmFAST computes them) of the atomic-
        and molecular-cooling galaxies, of the low-resolution shape. ``mturn_mcg``
        is zero without minihalos.
    """
    inputs = initial_conditions.inputs if inputs is None else inputs
    so, ao = inputs.simulation_options, inputs.astro_options
    n = so.HII_DIM
    shape = (n, n, n)
    zeros = None

    def field(box, name: str, used: bool) -> np.ndarray:
        nonlocal zeros
        if not used or box is None:
            if zeros is None:
                zeros = np.zeros(shape, dtype=np.float32)
            return zeros
        return np.asarray(box.get(name), dtype=np.float32).reshape(shape)

    feedback = ao.USE_REIONIZATION_PHOTOHEATING_FEEDBACK
    grids = {
        "vcb_grid": field(
            initial_conditions,
            "lowres_vcb",
            ao.USE_MCGS and inputs.matter_options.V_CB_MODEL == "FLUCTS",
        ),
        "J_21_LW_grid": field(previous_spin_temp, "J_21_LW", ao.USE_MCGS),
        "Gamma12_grid": field(previous_ionize_box, "ionisation_rate_G12", feedback),
        "z_re_grid": field(previous_ionize_box, "z_reion", feedback),
    }
    # 21cmFAST returns float32 turnover masses.
    mturn_acg = np.empty(n**3, dtype=np.float32)
    mturn_mcg = np.empty(n**3, dtype=np.float32)
    for start in range(0, n**3, _CELLS_PER_CALL):
        cells = slice(start, min(start + _CELLS_PER_CALL, n**3))
        n_cells = cells.stop - start
        # The cell centres, C-contiguous: convert_halo_properties passes the memory
        # of its arrays to C as it is laid out.
        index = np.unravel_index(np.arange(start, cells.stop), shape)
        centres = (np.stack(index, axis=-1) + 0.5) * (so.BOX_LEN / n)
        props = convert_halo_properties(
            redshift=redshift,
            inputs=inputs,
            halo_masses=np.full(n_cells, 1e10),
            halo_coords=centres,
            star_rng=np.zeros(n_cells),
            sfr_rng=np.zeros(n_cells),
            xray_rng=np.zeros(n_cells),
            **grids,
        )
        mturn_acg[cells] = props["mturn_acg"]
        mturn_mcg[cells] = props["mturn_mcg"]
    return mturn_acg.reshape(shape), mturn_mcg.reshape(shape)


def _sigma_sfr(inputs: p21c.InputParameters, stellar_mass: np.ndarray) -> np.ndarray:
    """Scatter of the SFR (natural log) at a total stellar mass (``get_halo_sfr``)."""
    ap = inputs.astro_params.cdict
    limit, index = ap["SIGMA_SFR_LIM"], ap["SIGMA_SFR_INDEX"]
    if limit <= 0:
        return np.zeros_like(stellar_mass)
    with np.errstate(divide="ignore"):
        sigma = index * np.log10(stellar_mass / 1e10) + limit
    return np.where(stellar_mass > 0, np.maximum(sigma, limit), limit)


def _reference_draws(
    inputs: p21c.InputParameters,
    redshift: float,
    masses: np.ndarray,
    deviates: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, np.ndarray]:
    """Properties of halos of the given masses without feedback on the turnovers.

    Each halo of ``masses`` gets every draw of the ``deviates`` (``star_rng``,
    ``sfr_rng``, ``xray_rng``). The halos are placed in a cell with no Lyman-Werner
    background, relative velocity or ionization, so that their turnover masses are
    the lowest of the run. Returns arrays of shape ``(len(masses), n_draws)``.
    """
    star_rng, sfr_rng, xray_rng = deviates
    n_draws, n_masses = len(star_rng), len(masses)
    grids = {}
    if _has_turnover_feedback(inputs):
        n = inputs.simulation_options.HII_DIM
        zeros = np.zeros((n, n, n), dtype=np.float32)
        names = ("vcb_grid", "J_21_LW_grid", "Gamma12_grid", "z_re_grid")
        grids = dict.fromkeys(names, zeros)
    props = convert_halo_properties(
        redshift=redshift,
        inputs=inputs,
        halo_masses=np.repeat(masses, n_draws),
        halo_coords=np.zeros((n_masses * n_draws, 3)),
        star_rng=np.tile(star_rng, n_masses),
        sfr_rng=np.tile(sfr_rng, n_masses),
        xray_rng=np.tile(xray_rng, n_masses),
        **grids,
    )
    keys = ("stellar_mass_acg", "stellar_mass_mcg", "sfr_acg", "mturn_acg", "mturn_mcg")
    return {
        key: props[key].astype(np.float64).reshape(n_masses, n_draws) for key in keys
    }


def _draws_at_turnovers(
    inputs: p21c.InputParameters,
    redshift: float,
    masses: np.ndarray,
    reference: dict[str, np.ndarray],
    sfr_rng: np.ndarray,
    mturn_acg: float,
    mturn_mcg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stellar mass and SFR of the reference halos at other turnover masses.

    The turnover masses enter the stellar fractions of 21cmFAST
    (``get_halo_stellar_mass``) only as the factors ``exp(-Mturn_acg / M)`` and
    ``exp(-Mturn_mcg / M)``, and no molecular-cooling galaxies form if
    ``Mturn_acg`` is above the atomic-cooling threshold. The SFR scatter
    (``get_halo_sfr``) depends on the total stellar mass. The reference draws are
    rescaled accordingly, with the same deviates.

    Returns the stellar mass and SFR of the atomic-cooling galaxies, and the SFR
    scatter of each draw, each of shape ``(len(masses), n_draws)``.
    """
    ao = inputs.astro_options
    halo_mass = np.asarray(masses, dtype=float)[:, None]
    star_ref, sfr_ref = reference["stellar_mass_acg"], reference["sfr_acg"]
    baryon_ratio = inputs.cosmo_params.OMb / inputs.cosmo_params.OMm
    # f* is capped at 1 in 21cmFAST: a capped reference halo cannot be rescaled.
    if np.any(star_ref >= (1 - 1e-6) * baryon_ratio * halo_mass):
        raise NotImplementedError(
            "A halo below the sampler mass has a stellar fraction of 1, which cannot "
            "be rescaled to the turnover masses of each cell."
        )
    factor_acg = np.exp(-(mturn_acg - reference["mturn_acg"]) / halo_mass)
    star_acg = star_ref * factor_acg
    star_mcg = np.zeros_like(star_acg)
    if ao.USE_MCGS:
        atomic_threshold = get_atomic_cooling_mass_threshold(
            redshifts=redshift, inputs=inputs
        )
        if mturn_acg <= atomic_threshold * 1.001:
            star_mcg = reference["stellar_mass_mcg"] * np.exp(
                -(mturn_mcg - reference["mturn_mcg"]) / halo_mass
            )
    sigma_ref = _sigma_sfr(inputs, star_ref + reference["stellar_mass_mcg"])
    sigma = _sigma_sfr(inputs, star_acg + star_mcg)
    # Mean relations shift the lognormal SFR by -sigma^2 / 2; median ones do not.
    shift = 0.0 if ao.HALO_SCALING_RELATIONS_MEDIAN else 0.5 * (sigma**2 - sigma_ref**2)
    with np.errstate(over="ignore", invalid="ignore"):
        sfr = sfr_ref * factor_acg * np.exp(sfr_rng * (sigma - sigma_ref) - shift)
    sfr = np.nan_to_num(np.where(star_acg > 0, sfr, 0.0), posinf=0.0)
    # 21cmFAST returns float32 properties, whose smallest values underflow to zero
    # (such halos do not emit): round in the same way.
    star_acg = star_acg.astype(np.float32).astype(np.float64)
    sfr = sfr.astype(np.float32).astype(np.float64)
    return star_acg, sfr, sigma


def mean_halo_properties(
    inputs: p21c.InputParameters,
    redshift: float,
    masses: np.ndarray,
    models: Sequence[str],
    n_draws: int = 100_000,
    seed: int | np.random.Generator | None = 0,
    stellar_fraction: str = "integrals",
    turnovers: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Mean SFR and [CII] luminosity of halos of given masses.

    For each mass, ``n_draws`` halos are given the 21cmFAST scatter of the stellar
    mass, SFR and X-ray luminosity. Their stellar mass and SFR are computed with
    :func:`py21cmfast.wrapper.cfuncs.convert_halo_properties`, as for the sampled
    halos, and, by default, rescaled to the relations of the 21cmFAST integrals
    (see ``stellar_fraction``); their metallicity follows from them with
    :func:`~tuesday.core.postprocessing.line_intensities.halo_metallicity`, the
    relation of 21cmFAST, and their [CII] luminosity, with the scatter of the model,
    from :func:`~tuesday.core.postprocessing.line_intensities.cii_luminosity`. As for
    the sampled halos, only the atomic-cooling galaxies of a halo emit [CII]; with
    minihalos, the molecular-cooling galaxies enter through the SFR scatter, which
    depends on the total stellar mass. The means are the averages over these halos.
    The deviates are stratified (every quantile ``(i + 0.5) / n_draws`` is used once
    by each of the three), and the same deviates are used at every mass and turnover.

    Parameters
    ----------
    inputs : py21cmfast.InputParameters
        Input parameters of the run.
    redshift : float
        Redshift of the halos.
    masses : np.ndarray
        Halo masses, in Msun.
    models : sequence of str
        [CII] luminosity models; see
        :data:`~tuesday.core.postprocessing.line_intensities.CII_MODELS`.
    n_draws : int, optional
        Number of halos averaged at each mass.
    seed : int or np.random.Generator, optional
        Seed or generator for the pairing of the deviates and the [CII] scatter.
        The default, a fixed seed, makes the means deterministic: the same inputs,
        redshift and masses always give the same means, whatever was computed
        before. None gives a random seed.
    stellar_fraction : {"integrals", "halos"}, optional
        Relations of the halos. ``"integrals"`` (default): those of the CHMF
        integrals of the ``EmissivityFields``, so that the mean SFR matches what
        21cmFAST adds for the halos below ``SAMPLER_MIN_MASS``. Their stellar
        fraction is the single power law
        ``F_STAR10_ACG * (M / 1e10)^ALPHA_STAR_ACG`` (see
        :func:`integral_stellar_ratio`). With median scaling relations
        (``HALO_SCALING_RELATIONS_MEDIAN``), the integrals approximate the mean SFR
        with the SFR scatter ``SIGMA_SFR_LIM``, a lower limit, so the SFR of the
        halos at each mass and turnover is rescaled to that mean. ``"halos"``: those
        of sampled halos, e.g. to compare with the halos of a run with a lower
        ``SAMPLER_MIN_MASS``. With ``USE_UPPER_STELLAR_TURNOVER`` their stellar
        fraction is the double power law of :func:`integral_stellar_ratio`, about
        2.5% higher below the pivot mass for the default parameters.
    turnovers : np.ndarray, optional
        Pairs of turnover masses ``(Mturn_acg, Mturn_mcg)`` in Msun, of shape
        ``(n_turnovers, 2)``, e.g. from :func:`cell_turnover_masses`. ``Mturn_mcg``
        is ignored without minihalos. If None (default), the turnover masses of a
        cell without feedback.

    Returns
    -------
    dict of str to np.ndarray
        ``"sfr"``: mean SFR in Msun/s; one entry per model: mean [CII] luminosity
        in Lsun. Of shape ``(len(masses),)``, or ``(len(masses), n_turnovers)`` if
        ``turnovers`` is given.

    Raises
    ------
    ValueError
        If a model is unknown, if it needs metallicities and the run was done
        without ``USE_TS_FLUCT`` and ``USE_METALLICITY``, if ``stellar_fraction``
        is not one of the options, or if ``turnovers`` is not of shape
        ``(n_turnovers, 2)``.
    NotImplementedError
        If a halo has a stellar fraction of 1 and ``turnovers`` is given.
    """
    _validate_models(inputs, models)
    if stellar_fraction not in ("integrals", "halos"):
        raise ValueError(
            "stellar_fraction must be 'integrals' or 'halos', not "
            f"{stellar_fraction!r}."
        )
    if turnovers is not None:
        turnovers = np.asarray(turnovers, dtype=float)
        if turnovers.ndim != 2 or turnovers.shape[1] != 2:
            raise ValueError(
                f"turnovers must be of shape (n_turnovers, 2), not {turnovers.shape}."
            )
    rng = np.random.default_rng(seed)
    quantiles = (np.arange(n_draws) + 0.5) / n_draws
    deviates = tuple(norm.ppf(rng.permutation(quantiles)) for _ in range(3))
    sfr_rng = deviates[1]
    cii_seed = rng.integers(2**32)
    masses = np.asarray(masses, dtype=float)
    integrals = stellar_fraction == "integrals"
    star_ratio = (
        integral_stellar_ratio(inputs, masses) if integrals else np.ones_like(masses)
    )
    median_mean = integrals and inputs.astro_options.HALO_SCALING_RELATIONS_MEDIAN
    sigma_limit = inputs.astro_params.cdict["SIGMA_SFR_LIM"]

    pairs = [None] if turnovers is None else list(turnovers)
    out = {key: np.zeros((len(masses), len(pairs))) for key in ("sfr", *models)}
    per_call = max(1, _HALOS_PER_CALL // n_draws)
    if _has_turnover_feedback(inputs):
        # Each call then copies four low-resolution grids: make a single call.
        per_call = len(masses)
    for start in range(0, len(masses), per_call):
        chunk = masses[start : start + per_call]
        reference = _reference_draws(inputs, redshift, chunk, deviates)
        for j, pair in enumerate(pairs):
            if pair is None:
                star, sfr = reference["stellar_mass_acg"], reference["sfr_acg"]
                sigma = _sigma_sfr(inputs, star + reference["stellar_mass_mcg"])
            else:
                star, sfr, sigma = _draws_at_turnovers(
                    inputs, redshift, chunk, reference, sfr_rng, *pair
                )
            for i in range(len(chunk)):
                k = start + i
                _average_halos(
                    out,
                    (k, j),
                    stellar_mass=star[i] * star_ratio[k],
                    sfr=sfr[i] * star_ratio[k],
                    halo_mass=chunk[i],
                    # The integrals use the SFR scatter SIGMA_SFR_LIM for the mean
                    # of median relations: rescale the SFR to that mean.
                    sfr_to_integrals=(
                        np.exp(sfr_rng * (sigma_limit - sigma[i]))
                        if median_mean
                        else None
                    ),
                    models=models,
                    redshift=redshift,
                    cii_seed=cii_seed,
                )
    if turnovers is None:
        return {key: value[:, 0] for key, value in out.items()}
    return out


def _average_halos(
    out: dict[str, np.ndarray],
    index: tuple[int, int],
    stellar_mass: np.ndarray,
    sfr: np.ndarray,
    halo_mass: float,
    sfr_to_integrals: np.ndarray | None,
    models: Sequence[str],
    redshift: float,
    cii_seed: int,
) -> None:
    """Store the mean SFR and [CII] luminosity of the draws of one halo mass."""
    if sfr_to_integrals is not None and sfr.sum() > 0:
        sfr = sfr * ((sfr * sfr_to_integrals).sum() / sfr.sum())
    # 21cmFAST gives the SFR in Msun/s.
    out["sfr"][index] = sfr.mean()
    # Far below the turnover mass, the float32 SFR of 21cmFAST underflows to zero:
    # such halos do not emit.
    forming = sfr > 0
    if not models or not forming.any():
        return
    sfr_forming = sfr[forming] * un.Msun / un.s
    metallicity = halo_metallicity(
        sfr_forming, stellar_mass[forming] * un.Msun, redshift
    )
    for model in models:
        luminosity = cii_luminosity(
            sfr=sfr_forming,
            metallicity=metallicity,
            halo_mass=np.full(forming.sum(), halo_mass) * un.Msun,
            redshift=redshift,
            model=model,
            seed=cii_seed,
        )
        out[model][index] = luminosity.to_value(un.Lsun).sum() / len(sfr)


def unresolved_cell_totals(
    initial_conditions: p21c.InitialConditions,
    redshift: float,
    models: Sequence[str],
    inputs: p21c.InputParameters | None = None,
    n_bins: int = 80,
    n_delta: int = 400,
    n_draws: int = 100_000,
    seed: int | np.random.Generator | None = 0,
    mass_range: tuple[float, float] | None = None,
    stellar_fraction: str = "integrals",
    previous_spin_temp: p21c.TsBox | None = None,
    previous_ionize_box: p21c.IonizedBox | None = None,
    n_turnovers: int = 16,
) -> dict[str, np.ndarray]:
    """Totals of the halos below the sampler mass in each Lagrangian cell.

    The expected number of halos of each of ``n_bins`` logarithmic mass bins in a
    low-resolution cell of linear density ``delta`` is given by the sampler's CHMF
    (:func:`py21cmfast.wrapper.cfuncs.integrate_chmf_interval`), and multiplied by
    the mean properties of :func:`mean_halo_properties` at the bin centre. The sums
    are tabulated on ``n_delta`` densities and interpolated to each cell.

    With minihalos or reionization feedback, the mean properties also depend on the
    turnover masses of the cell (:func:`cell_turnover_masses`). Each turnover mass
    that varies between cells is then tabulated on ``n_turnovers`` values, evenly
    spaced in its logarithm between its extremes, and the sums are interpolated
    linearly in the density and the logarithms of the turnover masses.

    This returns one array of the size of the grid per quantity;
    :func:`grid_unresolved_halos` computes the same totals a slab of cells at a time.

    Parameters
    ----------
    initial_conditions : py21cmfast.InitialConditions
        Initial conditions of the run.
    redshift : float
        Redshift of the halos.
    models : sequence of str
        [CII] luminosity models.
    inputs : py21cmfast.InputParameters, optional
        Input parameters of the run. If None, those of ``initial_conditions`` are
        used; pass the run's own when the initial conditions may have been made for
        a run with other astrophysical parameters.
    n_bins : int, optional
        Number of logarithmic halo-mass bins.
    n_delta : int, optional
        Number of densities in the interpolation table.
    n_draws : int, optional
        Number of halos averaged at each mass; see :func:`mean_halo_properties`.
    seed : int or np.random.Generator, optional
        Seed or generator for :func:`mean_halo_properties`; the default, a fixed
        seed, makes the result deterministic.
    mass_range : tuple of float, optional
        Halo-mass range (Msun) of the integral. If None (default), the range of the
        halos that 21cmFAST integrates instead of sampling
        (:func:`unresolved_mass_range`). Another range gives the expected totals of
        any halos of the CHMF, e.g. those that a run with a lower
        ``SAMPLER_MIN_MASS`` samples.
    stellar_fraction : {"integrals", "halos"}, optional
        Passed to :func:`mean_halo_properties`.
    previous_spin_temp : py21cmfast.TsBox, optional
        ``TsBox`` of the previous node redshift, for runs with minihalos; see
        :func:`cell_turnover_masses`.
    previous_ionize_box : py21cmfast.IonizedBox, optional
        ``IonizedBox`` of the previous node redshift, for runs with reionization
        feedback; see :func:`cell_turnover_masses`.
    n_turnovers : int, optional
        Number of values of each turnover mass that varies between cells.

    Returns
    -------
    dict of str to np.ndarray
        Arrays of the low-resolution shape, on the Lagrangian grid: ``"halo_mass"``
        (Msun), ``"sfr"`` (Msun/s, of the atomic-cooling galaxies), and one [CII]
        luminosity (Lsun) per model.

    Raises
    ------
    ValueError
        If a model is unknown, if it needs metallicities and the run was done
        without ``USE_TS_FLUCT`` and ``USE_METALLICITY``, if ``mass_range`` is not
        increasing and positive, or if ``stellar_fraction`` is not one of the options.
    NotImplementedError
        If the run uses options that are not supported (see the module notes).
    """
    inputs = initial_conditions.inputs if inputs is None else inputs
    tables = _CellTotals(
        initial_conditions,
        redshift,
        models,
        inputs,
        n_bins=n_bins,
        n_delta=n_delta,
        n_draws=n_draws,
        seed=seed,
        mass_range=mass_range,
        stellar_fraction=stellar_fraction,
        previous_spin_temp=previous_spin_temp,
        previous_ionize_box=previous_ionize_box,
        n_turnovers=n_turnovers,
    )
    n = inputs.simulation_options.HII_DIM
    totals = {key: np.zeros((n, n, n)) for key in tables.keys}
    for planes in _slabs(n):
        for key, values in tables.slab(planes).items():
            totals[key][planes] = values
    return totals


def _slabs(n: int) -> list[slice]:
    """Slabs of whole planes (first axis) of about ``_CELLS_PER_SLAB`` cells."""
    planes = max(1, _CELLS_PER_SLAB // n**2)
    return [slice(i, min(i + planes, n)) for i in range(0, n, planes)]


class _CellTotals:
    """The tables of :func:`unresolved_cell_totals`, evaluated a slab at a time.

    The tables (CHMF counts times mean properties, on densities and turnover masses)
    are computed once; :meth:`slab` interpolates them to the cells of a slab of
    planes. Only the density, and with feedback the turnover masses, are kept for
    the whole grid.
    """

    def __init__(
        self,
        initial_conditions: p21c.InitialConditions,
        redshift: float,
        models: Sequence[str],
        inputs: p21c.InputParameters,
        n_bins: int = 80,
        n_delta: int = 400,
        n_draws: int = 100_000,
        seed: int | np.random.Generator | None = 0,
        mass_range: tuple[float, float] | None = None,
        stellar_fraction: str = "integrals",
        previous_spin_temp: p21c.TsBox | None = None,
        previous_ionize_box: p21c.IonizedBox | None = None,
        n_turnovers: int = 16,
    ):
        _validate_models(inputs, models)
        if mass_range is None:
            m_min, m_max = unresolved_mass_range(inputs)
        else:
            _check_supported(inputs)
            m_min, m_max = (float(m) for m in mass_range)
            if not 0 < m_min < m_max:
                raise ValueError(
                    f"mass_range must be (m_min, m_max) with 0 < m_min < m_max, not "
                    f"{mass_range}."
                )
        self.keys = ("halo_mass", "sfr", *models)
        n = inputs.simulation_options.HII_DIM
        self._density = initial_conditions.get("lowres_density")
        self._growth = get_growth_factor(inputs=inputs, redshift=redshift)
        self.empty = m_min >= m_max
        if self.empty:
            return

        edges = np.linspace(np.log(m_min), np.log(m_max), n_bins + 1)
        centres = np.exp(0.5 * (edges[1:] + edges[:-1]))
        # The table range is widened slightly, as in add_integral_contribution.
        # The extremes of the density times the (positive) growth factor are those
        # of the linear densities of the cells.
        low = float(np.min(self._density)) * self._growth
        high = float(np.max(self._density)) * self._growth
        self._deltas = np.linspace(low * 1.001, high * 1.001, n_delta)
        counts = integrate_chmf_interval(
            inputs=inputs,
            redshift=redshift,
            lnm_lower=edges[:-1],
            lnm_upper=edges[1:],
            cond_values=self._deltas,
        )
        options = {
            "n_draws": n_draws,
            "seed": seed,
            "stellar_fraction": stellar_fraction,
        }
        self._tables = {"halo_mass": counts @ centres}
        self._feedback = _has_turnover_feedback(inputs)
        if not self._feedback:
            means = mean_halo_properties(inputs, redshift, centres, models, **options)
            self._tables.update({key: counts @ values for key, values in means.items()})
            return

        self._turnovers = cell_turnover_masses(
            initial_conditions,
            redshift,
            inputs=inputs,
            previous_spin_temp=previous_spin_temp,
            previous_ionize_box=previous_ionize_box,
        )
        self._axes = [
            _TurnoverAxis(float(values.min()), float(values.max()), n_turnovers)
            for values in self._turnovers
        ]
        # The pairs of tabulated turnover masses around some cell; only those are
        # computed.
        size_mcg = self._axes[1].size
        needed = np.unique(
            np.concatenate([np.unique(self._codes(planes)) for planes in _slabs(n)])
        )
        self._column = np.full(self._axes[0].size * size_mcg, -1)
        self._column[needed] = np.arange(len(needed))
        pairs = np.stack(
            [
                self._axes[0].values[needed // size_mcg],
                self._axes[1].values[needed % size_mcg],
            ],
            axis=-1,
        )
        means = mean_halo_properties(
            inputs, redshift, centres, models, turnovers=pairs, **options
        )
        self._tables.update({key: counts @ values for key, values in means.items()})

    def _corners(self, planes: slice) -> list:
        """Index and weight of each pair of tabulated turnovers around the cells."""
        return list(
            itertools.product(
                *(
                    axis.corners(values[planes])
                    for axis, values in zip(self._axes, self._turnovers, strict=True)
                )
            )
        )

    def _codes(self, planes: slice, corners: list | None = None) -> np.ndarray:
        """Code of the turnover pair of each cell of a slab (cells x corners)."""
        corners = self._corners(planes) if corners is None else corners
        size_mcg = self._axes[1].size
        return np.stack([ia * size_mcg + im for (ia, _), (im, _) in corners], axis=-1)

    def slab(self, planes: slice) -> dict[str, np.ndarray]:
        """Totals of each cell of a slab of planes, of shape ``(n_planes, n, n)``."""
        delta = self._density[planes].astype(float)
        delta *= self._growth
        shape = delta.shape
        if self.empty:
            return {key: np.zeros(shape) for key in self.keys}
        if not self._feedback:
            return {
                key: np.interp(delta, self._deltas, table)
                for key, table in self._tables.items()
            }

        totals = {
            "halo_mass": np.interp(delta, self._deltas, self._tables["halo_mass"])
        }
        corners = self._corners(planes)
        columns = self._column[self._codes(planes, corners)]
        # Linear interpolation in the density, as for the tables of a single turnover.
        deltas = self._deltas
        position = (delta.ravel() - deltas[0]) / (deltas[1] - deltas[0])
        lower = np.clip(np.floor(position).astype(int), 0, len(deltas) - 2)
        weight = np.clip(position - lower, 0.0, 1.0)
        for key, table in self._tables.items():
            if key == "halo_mass":
                continue
            total = np.zeros(delta.size)
            for c, ((_, w_acg), (_, w_mcg)) in enumerate(corners):
                column = columns[:, c]
                corner_weight = w_acg * w_mcg
                total += corner_weight * (
                    (1 - weight) * table[lower, column]
                    + weight * table[lower + 1, column]
                )
            totals[key] = total.reshape(shape)
        return totals


class _TurnoverAxis:
    """Values of one turnover mass at which the mean halo properties are tabulated.

    A turnover mass that is the same in every cell has a single value; otherwise
    ``n`` values evenly spaced in its logarithm between its extremes ``low`` and
    ``high`` over the cells.
    """

    def __init__(self, low: float, high: float, n: int):
        if high <= low * (1 + 1e-6):
            self.values = np.array([high])
            self._log_values = None
        else:
            self._log_values = np.linspace(np.log10(low), np.log10(high), n)
            self.values = 10**self._log_values

    @property
    def size(self) -> int:
        """Number of tabulated values."""
        return len(self.values)

    def corners(self, cell_values: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Index and interpolation weight of each neighbouring value, for each cell."""
        cell_values = np.asarray(cell_values, dtype=float).ravel()
        if self._log_values is None:
            lower = np.zeros(cell_values.size, dtype=int)
            return [(lower, np.ones(cell_values.size))]
        log_values = self._log_values
        position = (np.log10(cell_values) - log_values[0]) / (
            log_values[1] - log_values[0]
        )
        lower = np.clip(np.floor(position).astype(int), 0, self.size - 2)
        weight = np.clip(position - lower, 0.0, 1.0)
        return [(lower, 1 - weight), (lower + 1, weight)]


def lagrangian_to_eulerian(
    initial_conditions: p21c.InitialConditions,
    redshift: float,
    inputs: p21c.InputParameters | None = None,
    planes: slice | None = None,
) -> np.ndarray:
    """Eulerian positions of the centres of the Lagrangian low-resolution cells.

    Follows ``move_integral_emissivities`` in ``map_mass.c``: the low-resolution
    velocities of the initial conditions are scaled by the growth since the initial
    redshift, with the 2LPT correction if ``PERTURB_ALGORITHM='2LPT'``.

    Parameters
    ----------
    initial_conditions : py21cmfast.InitialConditions
        Initial conditions of the run.
    redshift : float
        Redshift of the positions.
    inputs : py21cmfast.InputParameters, optional
        Input parameters of the run; if None, those of ``initial_conditions``.
    planes : slice, optional
        Planes (along the first axis) of the cells to move; all cells if None.

    Returns
    -------
    np.ndarray
        Positions of shape ``(n_cells, 3)``, in units of the low-resolution cell
        size, in the C order of the low-resolution grid.
    """
    inputs = initial_conditions.inputs if inputs is None else inputs
    so = inputs.simulation_options
    growth = get_growth_factor(inputs=inputs, redshift=redshift)
    growth_init = get_growth_factor(inputs=inputs, redshift=so.INITIAL_REDSHIFT)
    n = so.HII_DIM
    planes = slice(0, n) if planes is None else planes
    first, stop, _ = planes.indices(n)
    factor = (growth - growth_init) / so.BOX_LEN * n
    factor_2lpt = -(3.0 / 7.0) * (growth**2 - growth_init**2) / so.BOX_LEN * n

    cells = np.indices((stop - first, n, n), dtype=float)
    cells[0] += first
    positions = np.empty((cells[0].size, 3))
    for axis, name in enumerate("xyz"):
        pos = cells[axis] + initial_conditions.get(f"lowres_v{name}")[planes] * factor
        if inputs.matter_options.PERTURB_ALGORITHM == "2LPT":
            pos -= initial_conditions.get(f"lowres_v{name}_2LPT")[planes] * factor_2lpt
        positions[:, axis] = pos.ravel()
    return positions


def grid_unresolved_halos(
    initial_conditions: p21c.InitialConditions,
    redshift: float,
    models: Sequence[str],
    inputs: p21c.InputParameters | None = None,
    seed: int | np.random.Generator | None = 0,
    keys: Sequence[str] | None = None,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Grid the halos below the sampler mass as 21cmFAST does for EmissivityFields.

    The totals of each Lagrangian cell (:func:`unresolved_cell_totals`) are moved
    to the Eulerian positions of :func:`lagrangian_to_eulerian` and assigned to the
    low-resolution grid with cloud-in-cell interpolation, so that the ``"sfr"`` grid
    equals what 21cmFAST adds to ``EmissivityFields.sfrd_acg`` (times the cell
    volume). This is done a slab of planes of Lagrangian cells at a time, so that,
    besides the returned grids, only the density and, with feedback, the turnover
    masses of the cells are kept for the whole grid.

    Parameters
    ----------
    initial_conditions : py21cmfast.InitialConditions
        Initial conditions of the run.
    redshift : float
        Redshift of the halos.
    models : sequence of str
        [CII] luminosity models.
    inputs : py21cmfast.InputParameters, optional
        Input parameters of the run; if None, those of ``initial_conditions``.
    seed : int or np.random.Generator, optional
        Seed or generator for :func:`mean_halo_properties`; the default, a fixed
        seed, makes the result deterministic.
    keys : sequence of str, optional
        The grids to return, among ``"halo_mass"``, ``"sfr"`` and ``models``; all of
        them if None.
    **kwargs
        Passed to :func:`unresolved_cell_totals`; for runs with minihalos or
        reionization feedback, these include the ``previous_spin_temp`` and
        ``previous_ionize_box`` of the previous node redshift.

    Returns
    -------
    dict of str to np.ndarray
        Eulerian grids of the low-resolution shape: ``"halo_mass"`` (Msun),
        ``"sfr"`` (Msun/s), and, for each model, the velocity-integrated [CII]
        flux density in Jy km/s.

    Raises
    ------
    ValueError
        If a model is unknown, needs metallicities and the run was done without
        ``USE_TS_FLUCT`` and ``USE_METALLICITY``, or if a key is not one of the
        grids.
    NotImplementedError
        If the run uses options that are not supported (see the module notes).
    """
    # Imported here: cii_lightcone imports this module.
    from .cii_lightcone import _cic_grid

    inputs = initial_conditions.inputs if inputs is None else inputs
    available = ("halo_mass", "sfr", *models)
    keys = available if keys is None else tuple(keys)
    unknown = [key for key in keys if key not in available]
    if unknown:
        raise ValueError(f"Unknown grids {unknown}; the grids are {list(available)}.")
    tables = _CellTotals(
        initial_conditions, redshift, models, inputs, seed=seed, **kwargs
    )
    n = inputs.simulation_options.HII_DIM
    cosmo = inputs.cosmo_params.cosmo
    grids = {key: np.zeros((n, n, n)) for key in keys}
    if tables.empty:
        return grids
    for planes in _slabs(n):
        totals = tables.slab(planes)
        positions = lagrangian_to_eulerian(
            initial_conditions, redshift, inputs=inputs, planes=planes
        )
        for key in keys:
            weights = totals[key].ravel()
            if key in models:
                weights = cii_flux(weights * un.Lsun, redshift, cosmo).value
            _cic_grid(positions, weights, n, out=grids[key])
    return grids
