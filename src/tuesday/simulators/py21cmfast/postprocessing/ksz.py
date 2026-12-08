r"""The patchy kinetic Sunyaev-Zel'dovich (kSZ) signal of 21cmFAST lightcones.

:func:`calculate_ksz` reads the density, neutral fraction and line-of-sight velocity
of a 21cmFAST lightcone and computes its kSZ signal with
:func:`~tuesday.core.postprocessing.ksz.ksz_map_rectilinear` or
:func:`~tuesday.core.postprocessing.ksz.ksz_map_angular`. The cosmology, helium
fraction and cell size are those of the run.

21cmFAST velocities are comoving (:math:`dx/dt`, in Mpc/s), so they are multiplied by
the scale factor to get the peculiar velocities that the core functions take. The
``los_velocity`` of an angular lightcone is positive towards the observer (as made by
:func:`cosmotile.make_lightcone_slice_vector_field`), while that of a rectilinear
lightcone (and its ``velocity_z``) is positive away from the observer; both are
converted to the latter convention.
"""

import numpy as np
from astropy import units as un
from py21cmfast import AngularLightconer, LightCone
from py21cmfast.drivers.lightcone import AngularLightcone

from tuesday.core.postprocessing.ksz import (
    KSZResult,
    ksz_map_angular,
    ksz_map_rectilinear,
)

# Lightcone quantities that can be used as the line-of-sight velocity of a
# rectilinear lightcone, in order of preference.
_VELOCITY_QUANTITIES = ("los_velocity", "velocity_z")

#: Unit of the velocities of 21cmFAST.
VELOCITY_UNIT = un.Mpc / un.s


def calculate_ksz(
    lightcone: LightCone,
    *,
    lightconer: AngularLightconer | None = None,
    parallel_approx: bool = False,
    rotation: bool | None = None,
    random_seed: int | None = None,
    n_bins: int = 30,
    z_helium_reionization: float = 3.0,
) -> KSZResult:
    r"""Calculate the patchy kSZ signal of a 21cmFAST lightcone.

    The universe is taken to be fully ionized between z=0 and the lowest redshift of
    the lightcone. The optical depth is integrated with the astropy cosmology of the
    run, which has radiation and massive neutrinos, so it is about 0.3% lower than
    that of :func:`py21cmfast.compute_tau`, which has matter and a cosmological
    constant only.

    Angular lightcones pass through the same structures of the box more than once if
    their ionized part is longer than the box, which overestimates the power on large
    scales and cannot be corrected here; a warning is emitted in that case.

    Parameters
    ----------
    lightcone : py21cmfast.LightCone
        A lightcone with the ``density``, ``neutral_fraction`` and ``los_velocity``
        quantities. A rectilinear lightcone may have ``velocity_z`` instead of
        ``los_velocity``. An angular lightcone needs ``los_velocity``, which requires
        ``KEEP_3D_VELOCITIES=True`` in the matter options.
    lightconer : py21cmfast.AngularLightconer, optional
        The lightconer used to make an angular lightcone, which gives the angular
        coordinates of its pixels. Its pixels must form a regular grid in latitude
        and longitude, small enough for the flat-sky approximation, e.g. from
        :meth:`py21cmfast.AngularLightconer.like_rectilinear`. Required for angular
        lightcones and ignored for rectilinear ones.
    parallel_approx : bool, optional
        Only for rectilinear lightcones: use the parallel-ray approximation instead
        of ray tracing through the periodic box. See
        :func:`~tuesday.core.postprocessing.ksz.ksz_map_rectilinear`.
    rotation : bool, optional
        Only for rectilinear lightcones: shift the box by a random transverse offset
        every time the line of sight crosses it, so that the same structures are not
        seen more than once. By default (None), True for rectilinear lightcones and
        False for angular ones, which cannot be shifted. Without it, the power on large
        scales is overestimated when the ionized part of the lightcone is longer
        than the box; see
        :func:`~tuesday.core.postprocessing.ksz.ksz_map_rectilinear`.
    random_seed : int, optional
        Seed of the random shifts used when ``rotation`` is True. By default, the
        random seed of the lightcone, so that the map is reproducible.
    n_bins : int, optional
        Number of logarithmic multipole bins of the angular power spectrum.
    z_helium_reionization : float, optional
        Redshift below which helium is doubly ionized. The default is that of
        :func:`py21cmfast.compute_tau`.

    Returns
    -------
    KSZResult
        The kSZ temperature map, mean optical depth and angular power spectrum.

    Raises
    ------
    ValueError
        If a required quantity is missing from the lightcone; or, for an angular
        lightcone, if ``lightconer`` does not match the lightcone, if its pixels do
        not form a regular flat-sky grid, or if ``parallel_approx`` or ``rotation``
        is True.
    TypeError
        If the lightcone is angular and ``lightconer`` is not an
        :class:`~py21cmfast.AngularLightconer`.
    """
    angular = isinstance(lightcone, AngularLightcone)
    density, neutral_fraction, velocity = _get_lightcone_fields(
        lightcone, angular=angular
    )
    redshifts = np.asarray(lightcone.lightcone_redshifts, dtype=float)
    peculiar_velocity = velocity / (1 + redshifts) * VELOCITY_UNIT
    common = {
        "cosmo": lightcone.cosmo_params.cosmo,
        "n_bins": n_bins,
        "helium_mass_fraction": lightcone.cosmo_params.Y_He,
        "z_helium_reionization": z_helium_reionization,
    }

    if not angular:
        return ksz_map_rectilinear(
            density,
            neutral_fraction,
            peculiar_velocity,
            redshifts,
            lightcone.simulation_options.cell_size,
            parallel_approx=parallel_approx,
            rotation=True if rotation is None else rotation,
            random_seed=lightcone.random_seed if random_seed is None else random_seed,
            **common,
        )

    if parallel_approx or rotation:
        raise ValueError(
            "parallel_approx and rotation only apply to rectilinear lightcones: "
            "angular lightcones already follow the true lines of sight."
        )
    if not isinstance(lightconer, AngularLightconer):
        raise TypeError(
            "calculate_ksz needs the AngularLightconer used to make an angular "
            "lightcone, passed as `lightconer`, to know where its pixels are."
        )
    return ksz_map_angular(
        density,
        neutral_fraction,
        peculiar_velocity,
        redshifts,
        np.asarray(lightconer.latitude) * un.rad,
        np.asarray(lightconer.longitude) * un.rad,
        box_length=lightcone.simulation_options.BOX_LEN * un.Mpc,
        **common,
    )


def _get_lightcone_fields(
    lightcone: LightCone, *, angular: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Get the density, neutral fraction and outward line-of-sight velocity."""
    lcs = lightcone.lightcones
    missing = [q for q in ("density", "neutral_fraction") if q not in lcs]
    # The z-velocity is only the line-of-sight velocity for rectilinear lightcones.
    candidates = ("los_velocity",) if angular else _VELOCITY_QUANTITIES
    velocity_key = next((q for q in candidates if q in lcs), None)
    if velocity_key is None:
        missing.append(" or ".join(candidates))
    if missing:
        raise ValueError(
            f"The lightcone is missing quantities required for kSZ: {missing}. "
            "Add them to the quantities of the lightconer."
        )
    velocity = lcs[velocity_key]
    if angular:
        # The los_velocity of angular lightcones is positive towards the observer.
        velocity = -velocity
    return lcs["density"], lcs["neutral_fraction"], velocity
