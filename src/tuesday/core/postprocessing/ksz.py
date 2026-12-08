r"""The patchy kinetic Sunyaev-Zel'dovich (kSZ) signal of a lightcone.

The kSZ temperature anisotropy is the free-electron momentum field of a lightcone
projected along the line of sight,

.. math::

    \frac{\Delta T}{T_{\rm CMB}}(\hat{n}) = -\sigma_T \int dz \,
    \frac{n_{e,0} (1+z)^2\, v}{H(z)} (1+\delta)(1-x_{\rm HI})\, e^{-\tau(z)},

where :math:`v` is the peculiar line-of-sight velocity of the gas (positive away
from the observer, so that receding gas gives a decrement), :math:`n_{e,0}` the
comoving electron density of fully ionized gas (hydrogen and singly ionized helium,
with helium doubly ionized below ``z_helium_reionization``) and :math:`\tau` the
Thomson optical depth along each line of sight. Below the near end of the lightcone,
the universe is taken to be fully ionized.

:func:`ksz_map_rectilinear` computes the signal of a rectilinear lightcone, whose
transverse axes are the axes of a periodic simulation box, by ray tracing through the
box or with the parallel-ray approximation. :func:`ksz_map_angular` computes it for
an angular lightcone, which already samples the simulation along true lines of sight;
its pixels must form a regular grid in latitude and longitude, small enough for the
flat-sky approximation. Both return a :class:`KSZResult`, with the map, the mean
optical depth and the angular power spectrum of the map.

When the ionized part of the lightcone is longer than the simulation box, lines of
sight pass through the same structures of the periodic box more than once. Along rays
close to the box axis, the repeated velocities add up coherently, which overestimates
the kSZ power on large scales (by a factor of 3-5 at :math:`\ell < 2000` for a 300 Mpc
box covering z=5-15, with ray tracing) and imprints radial streaks on the map. By
default, :func:`ksz_map_rectilinear` therefore shifts the box randomly at every
crossing (``rotation=True``), and warns when the box repeats without such shifts.
Angular lightcones cannot be corrected this way; :func:`ksz_map_angular` warns when
the box repeats if it is given the box length.

These functions work on plain arrays and do not depend on any simulation code; see
:mod:`tuesday.simulators.py21cmfast.postprocessing` for a wrapper that reads
21cmFAST lightcones.
"""

import warnings
from collections.abc import Callable

import attrs
import numpy as np
from astropy import constants as const
from astropy import units as un
from astropy.cosmology import FLRW
from scipy.integrate import cumulative_trapezoid, quad, trapezoid

from ..units import validate

_SIGMA_T = const.sigma_T.cgs.value
_C_CGS = const.c.cgs.value

# Slices whose mean ionized fraction is below this do not count as "ionized" when
# checking whether parallel rays see the same structures more than once.
_IONIZED_SLICE_THRESHOLD = 0.01

# Start of the warning emitted when lines of sight cross the box more than once.
_BOX_REPEATS_WARNING = (
    "The lines of sight of the lightcone pass through the same structures of the "
    "simulation box more than once"
)

# Relative tolerance on the spacing of an angular pixel grid to count as regular.
_GRID_RTOL = 1e-6
# Largest allowed relative difference between the width (dlon * cos(lat)) and height
# (dlat) of the angular pixels anywhere in the map, for the flat-sky approximation.
# A map starting at the equator can be up to ~18 degrees across.
_FLAT_SKY_DISTORTION = 0.05


@attrs.define(frozen=True, kw_only=True, eq=False)
class KSZResult:
    r"""The kSZ signal of a lightcone.

    Parameters
    ----------
    temperature : un.Quantity
        2D map of the kSZ temperature anisotropy (mean subtracted), in K. For a
        rectilinear lightcone the axes are the two transverse axes of the box. For an
        angular lightcone, rows are ordered by increasing latitude and columns by
        increasing longitude.
    pixel_size : un.Quantity
        Angular size of a map pixel. For a rectilinear lightcone, this is the cell
        size divided by the comoving distance to the near end of the lightcone.
    tau_e : float
        Mean Thomson optical depth from z=0 to the far end of the lightcone.
    ell : np.ndarray
        Multipoles of the angular power spectrum bins (mean multipole in each bin).
    power : un.Quantity
        Angular power spectrum :math:`D_\ell = \ell(\ell+1)C_\ell/2\pi`, in
        :math:`\mu K^2`.
    power_err : un.Quantity
        Standard error of the mean of :math:`D_\ell` in each bin, in
        :math:`\mu K^2`.
    """

    temperature: un.Quantity
    pixel_size: un.Quantity
    tau_e: float
    ell: np.ndarray
    power: un.Quantity
    power_err: un.Quantity


def ksz_map_rectilinear(
    density: np.ndarray,
    neutral_fraction: np.ndarray,
    los_velocity: un.Quantity,
    redshifts: np.ndarray,
    cell_size: un.Quantity,
    cosmo: FLRW,
    *,
    parallel_approx: bool = False,
    rotation: bool = True,
    random_seed: int | None = None,
    n_bins: int = 30,
    helium_mass_fraction: float = 0.24,
    z_helium_reionization: float = 3.0,
) -> KSZResult:
    r"""Compute the patchy kSZ signal of a rectilinear lightcone.

    Parameters
    ----------
    density : np.ndarray
        Matter overdensity :math:`\delta`, of shape ``(n, n, n_slices)``, where the
        first two axes are the transverse axes of a periodic box of side
        ``n * cell_size`` and the last is the line of sight.
    neutral_fraction : np.ndarray
        Neutral hydrogen fraction, of the same shape as ``density``.
    los_velocity : un.Quantity
        Peculiar line-of-sight velocity of the gas, positive away from the observer,
        of the same shape as ``density``.
    redshifts : np.ndarray
        Redshift of each slice, increasing along the line of sight.
    cell_size : un.Quantity
        Comoving size of the transverse cells.
    cosmo : FLRW
        The cosmology of the simulation. It must have a baryon density ``Ob0`` and a
        CMB temperature ``Tcmb0``.
    parallel_approx : bool, optional
        If False (default), slices are re-sampled so that each map pixel subtends the
        same angle at all distances (ray tracing through the periodic box). If True,
        use the parallel-ray approximation, i.e. every slice is projected with the
        same transverse comoving size, which misplaces the small-scale power of
        distant slices (by about a factor of 2 at :math:`\ell > 3000` for a lightcone
        covering z=5-15).
    rotation : bool, optional
        If True (default), shift the box by a random transverse offset every time the
        line of sight crosses it, i.e. every ``n * cell_size`` along the lightcone,
        so that the same structures are not seen more than once. Without it, the
        velocities of the repeated structures add up coherently along rays close to
        the box axis, which overestimates the power on large scales whenever the
        ionized part of the lightcone is longer than the box (by a factor of 3-5 at
        :math:`\ell < 2000` for a 300 Mpc box covering z=5-15, even with ray
        tracing), and a warning is emitted in that case. The shifts make the
        lightcone discontinuous at each box crossing, and remove correlations on
        scales larger than the box along the line of sight.
    random_seed : int, optional
        Seed of the random shifts used when ``rotation`` is True. If None (default),
        the shifts, and so the map, change from call to call.
    n_bins : int, optional
        Number of logarithmic multipole bins of the angular power spectrum.
    helium_mass_fraction : float, optional
        Primordial helium mass fraction :math:`Y_{\rm He}`. The default is that of
        21cmFAST.
    z_helium_reionization : float, optional
        Redshift below which helium is doubly ionized.

    Returns
    -------
    KSZResult
        The kSZ temperature map, mean optical depth and angular power spectrum.

    Raises
    ------
    ValueError
        If the fields do not have the same shape, if their transverse axes are not
        square, if ``redshifts`` does not match their last axis or does not increase,
        if a quantity has the wrong unit, or if the cosmology has no baryons or no
        CMB temperature.
    """
    _check_fields(density, neutral_fraction, los_velocity, redshifts, n_transverse=2)
    validate(cell_size, "length")
    n = density.shape[0]
    if density.shape[1] != n:
        raise ValueError(
            "The transverse axes of a rectilinear lightcone must have the same size, "
            f"but they are {density.shape[:2]}."
        )

    distances = cosmo.comoving_distance(redshifts).to_value(un.Mpc)
    cell_mpc = cell_size.to_value(un.Mpc)
    box_len = n * cell_mpc
    if not rotation:
        _warn_if_box_repeats(
            neutral_fraction,
            distances,
            box_len,
            advice="Use rotation=True (the default).",
        )

    remap = None
    if rotation or not parallel_approx:
        rng = np.random.default_rng(random_seed)

        def remap(field: np.ndarray) -> None:
            _remap_slices(
                field,
                scale=distances / distances[0],
                crossing=_box_crossings(distances, box_len) if rotation else None,
                ray_trace=not parallel_approx,
                rng=rng,
            )

    delta_t, tau_e = _integrate_los(
        density,
        neutral_fraction,
        los_velocity,
        redshifts,
        cosmo,
        helium_mass_fraction=helium_mass_fraction,
        z_helium_reionization=z_helium_reionization,
        remap=remap,
    )
    return _result(
        delta_t,
        pixel_size=cell_mpc / distances[0],
        tau_e=tau_e,
        cosmo=cosmo,
        n_bins=n_bins,
    )


def ksz_map_angular(
    density: np.ndarray,
    neutral_fraction: np.ndarray,
    los_velocity: un.Quantity,
    redshifts: np.ndarray,
    latitude: un.Quantity,
    longitude: un.Quantity,
    cosmo: FLRW,
    *,
    box_length: un.Quantity | None = None,
    n_bins: int = 30,
    helium_mass_fraction: float = 0.24,
    z_helium_reionization: float = 3.0,
) -> KSZResult:
    r"""Compute the patchy kSZ signal of an angular lightcone.

    Parameters
    ----------
    density : np.ndarray
        Matter overdensity :math:`\delta`, of shape ``(n_pixels, n_slices)``.
    neutral_fraction : np.ndarray
        Neutral hydrogen fraction, of the same shape as ``density``.
    los_velocity : un.Quantity
        Peculiar line-of-sight velocity of the gas, positive away from the observer,
        of the same shape as ``density``.
    redshifts : np.ndarray
        Redshift of each slice, increasing along the line of sight.
    latitude, longitude : un.Quantity
        Angular coordinates of the ``n_pixels`` pixels. They must form a square,
        regularly spaced grid in latitude and longitude, whose pixels are close to
        square on the sky (within 5%) for the flat-sky approximation.
    cosmo : FLRW
        The cosmology of the simulation. It must have a baryon density ``Ob0`` and a
        CMB temperature ``Tcmb0``.
    box_length : un.Quantity, optional
        Comoving side length of the periodic simulation box that the lightcone was
        made from. If given, a warning is emitted when the ionized part of the
        lightcone is longer than the box, so that its lines of sight pass through
        the same structures more than once, which overestimates the power on large
        scales (see :func:`ksz_map_rectilinear`).
    n_bins : int, optional
        Number of logarithmic multipole bins of the angular power spectrum.
    helium_mass_fraction : float, optional
        Primordial helium mass fraction :math:`Y_{\rm He}`. The default is that of
        21cmFAST.
    z_helium_reionization : float, optional
        Redshift below which helium is doubly ionized.

    Returns
    -------
    KSZResult
        The kSZ temperature map, mean optical depth and angular power spectrum.

    Raises
    ------
    ValueError
        If the fields do not have the same shape, if ``redshifts`` does not match
        their last axis or does not increase, if a quantity has the wrong unit, if
        the pixels do not form a regular flat-sky grid, or if the cosmology has no
        baryons or no CMB temperature.
    """
    _check_fields(density, neutral_fraction, los_velocity, redshifts, n_transverse=1)
    pixel_order, n_side, pixel_size = _angular_grid(
        latitude, longitude, density.shape[0]
    )
    if box_length is not None:
        validate(box_length, "length")
        _warn_if_box_repeats(
            neutral_fraction,
            cosmo.comoving_distance(redshifts).to_value(un.Mpc),
            box_length.to_value(un.Mpc),
            advice=(
                "Use a larger box (at least as long as the ionized part of the "
                "lightcone), or a rectilinear lightcone with rotation=True."
            ),
        )
    delta_t, tau_e = _integrate_los(
        density,
        neutral_fraction,
        los_velocity,
        redshifts,
        cosmo,
        helium_mass_fraction=helium_mass_fraction,
        z_helium_reionization=z_helium_reionization,
    )
    return _result(
        delta_t[pixel_order].reshape(n_side, n_side),
        pixel_size=pixel_size,
        tau_e=tau_e,
        cosmo=cosmo,
        n_bins=n_bins,
    )


def _check_fields(
    density: np.ndarray,
    neutral_fraction: np.ndarray,
    los_velocity: un.Quantity,
    redshifts: np.ndarray,
    *,
    n_transverse: int,
) -> None:
    """Check the shapes of the lightcone fields and the units of the velocity."""
    validate(los_velocity, "speed")
    shape = np.shape(density)
    if len(shape) != n_transverse + 1:
        raise ValueError(
            f"The lightcone fields must have {n_transverse + 1} dimensions, but they "
            f"have {len(shape)}."
        )
    if np.shape(neutral_fraction) != shape or los_velocity.shape != shape:
        raise ValueError(
            "density, neutral_fraction and los_velocity must have the same shape, but "
            f"they have {shape}, {np.shape(neutral_fraction)} and "
            f"{los_velocity.shape}."
        )
    redshifts = np.asarray(redshifts)
    if redshifts.shape != shape[-1:]:
        raise ValueError(
            f"There are {redshifts.size} redshifts for {shape[-1]} lightcone slices."
        )
    if np.any(np.diff(redshifts) <= 0):
        raise ValueError("The redshifts of the slices must increase.")


def _integrate_los(
    density: np.ndarray,
    neutral_fraction: np.ndarray,
    los_velocity: un.Quantity,
    redshifts: np.ndarray,
    cosmo: FLRW,
    *,
    helium_mass_fraction: float,
    z_helium_reionization: float,
    remap: Callable[[np.ndarray], None] | None = None,
) -> tuple[np.ndarray, float]:
    r"""Integrate the kSZ signal and optical depth along each line of sight.

    ``remap`` is applied, in place, to the kSZ integrand (but not to the optical
    depth) before the integration along the line of sight.

    Returns
    -------
    delta_t
        :math:`\Delta T / T_{\rm CMB}` along each line of sight (not mean subtracted).
    tau_e
        Mean optical depth from z=0 to the far end of the lightcone.
    """
    redshifts = np.asarray(redshifts, dtype=float)
    hubble = cosmo.H(redshifts).to_value(1 / un.s)
    electrons = (
        _electron_density_today(
            cosmo, redshifts, helium_mass_fraction, z_helium_reionization
        )
        * (1.0 + density)
        * (1.0 - neutral_fraction)
    )

    # Optical depth (dtau/dz) and kSZ (d(dT/T)/dz) contributions of each cell.
    dtau_dz = _SIGMA_T * _C_CGS * electrons * ((1 + redshifts) ** 2 / hubble)
    dtemp_dz = (
        -_SIGMA_T
        * electrons
        * los_velocity.to_value(un.cm / un.s)
        * ((1 + redshifts) ** 2 / hubble)
    )
    del electrons

    tau_start = _tau_fully_ionized(
        redshifts[0], cosmo, helium_mass_fraction, z_helium_reionization
    )
    tau = cumulative_trapezoid(dtau_dz, x=redshifts, axis=-1, initial=0.0) + tau_start
    tau_e = float(np.mean(tau[..., -1]))
    del dtau_dz

    if remap is not None:
        remap(dtemp_dz)
    return trapezoid(dtemp_dz * np.exp(-tau), x=redshifts, axis=-1), tau_e


def _result(
    delta_t: np.ndarray, *, pixel_size: float, tau_e: float, cosmo: FLRW, n_bins: int
) -> KSZResult:
    """Subtract the mean of a kSZ map and compute its angular power spectrum."""
    temperature = (delta_t - delta_t.mean()) * cosmo.Tcmb0.to_value(un.K)

    # Work in pixel units, so that the binning depends only on the map size. In the
    # flat-sky approximation ell = k / pixel_size, and D_ell = ell^2 C_ell / 2pi =
    # k^2 P(k) in pixel units (the 1/2pi is applied to the map), independent of the
    # pixel size.
    k, power, variance = _angular_power_spectrum(
        temperature * 1e6 / np.sqrt(2 * np.pi),
        box_len=temperature.shape[0],
        n_bins=n_bins,
    )
    keep = ~np.isnan(k)
    k = k[keep]
    return KSZResult(
        temperature=temperature * un.K,
        pixel_size=float(pixel_size) * un.rad,
        tau_e=tau_e,
        ell=k / pixel_size,
        power=power[keep] * k**2 * un.uK**2,
        power_err=np.sqrt(variance[keep]) * k**2 * un.uK**2,
    )


def _angular_grid(
    latitude: un.Quantity, longitude: un.Quantity, n_pixels: int
) -> tuple[np.ndarray, int, float]:
    """Find how to arrange the pixels of an angular lightcone on a square 2D grid.

    Returns
    -------
    order
        Indices that sort the pixels by latitude, then longitude, so that
        ``values[order].reshape(n_side, n_side)`` is the map.
    n_side
        Number of pixels along each side of the map.
    pixel_size
        Angular size of the pixels, in radians.
    """
    validate(latitude, "angle")
    validate(longitude, "angle")
    latitude = np.ravel(latitude.to_value(un.rad))
    longitude = np.ravel(longitude.to_value(un.rad))
    if latitude.size != n_pixels or longitude.size != n_pixels:
        raise ValueError(
            f"There are {latitude.size} latitudes and {longitude.size} longitudes for "
            f"{n_pixels} pixels."
        )

    not_a_grid = ValueError(
        "The pixels of an angular lightcone must form a square, regularly spaced "
        "grid in latitude and longitude, small enough for the flat-sky "
        "approximation."
    )
    lat_values = np.unique(latitude)
    lon_values = np.unique(longitude)
    n_side = lat_values.size
    if n_side < 2 or lon_values.size != n_side or n_side**2 != n_pixels:
        raise not_a_grid

    order = np.lexsort((longitude, latitude))
    lat_on_grid = np.array_equal(latitude[order], np.repeat(lat_values, n_side))
    lon_on_grid = np.array_equal(longitude[order], np.tile(lon_values, n_side))
    if not (lat_on_grid and lon_on_grid):
        raise not_a_grid

    dlat = np.diff(lat_values)
    dlon = np.diff(lon_values)
    pixel_size = dlat.mean()
    if not (
        np.allclose(dlat, pixel_size, rtol=_GRID_RTOL, atol=0)
        and np.allclose(dlon, dlon.mean(), rtol=_GRID_RTOL, atol=0)
    ):
        raise not_a_grid

    # On the sphere, a longitude step dlon spans dlon * cos(latitude).
    aspect = dlon.mean() * np.cos(lat_values) / pixel_size
    distortion = np.abs(aspect - 1).max()
    if distortion > _FLAT_SKY_DISTORTION:
        raise ValueError(
            "The angular pixels of the lightcone are too far from square for the "
            f"flat-sky approximation: their width (dlon * cos(lat)) differs from "
            f"their height by up to {distortion:.1%} (at most "
            f"{_FLAT_SKY_DISTORTION:.0%} allowed). Use a smaller field, or one "
            "closer to the equator."
        )
    return order, n_side, float(pixel_size)


def _warn_if_box_repeats(
    neutral_fraction: np.ndarray, distances: np.ndarray, box_len: float, *, advice: str
) -> None:
    """Warn if the ionized part of the lightcone is longer than the periodic box."""
    transverse_axes = tuple(range(neutral_fraction.ndim - 1))
    ionized_fraction = 1.0 - neutral_fraction.mean(axis=transverse_axes)
    ionized = np.nonzero(ionized_fraction > _IONIZED_SLICE_THRESHOLD)[0]
    if ionized.size == 0:
        return
    length = distances[ionized[-1]] - distances[ionized[0]]
    if length > box_len:
        warnings.warn(
            f"{_BOX_REPEATS_WARNING}: its {length:.0f} Mpc ionized part is longer "
            f"than the {box_len:.0f} Mpc box, so the velocities of the repeated "
            "structures add up coherently, which overestimates the kSZ power on "
            f"large scales. {advice}",
            stacklevel=3,
        )


def _box_crossings(distances: np.ndarray, box_len: float) -> np.ndarray:
    """Count the box lengths between the near end of the lightcone and each slice."""
    # Counting from half a slice early puts slices that are a whole number of box
    # lengths away in the next box, despite rounding errors in the distances.
    half_slice = 0.5 * np.median(np.diff(distances))
    return np.floor((distances - distances[0] + half_slice) / box_len).astype(int)


def _electron_density_today(
    cosmo: FLRW,
    redshifts: np.ndarray | float,
    helium_mass_fraction: float,
    z_helium_reionization: float,
) -> np.ndarray:
    """Comoving electron density (cm^-3) of fully ionized gas at each redshift.

    Hydrogen plus singly ionized helium, with helium doubly ionized below
    ``z_helium_reionization``, as in 21cmFAST.
    """
    if not cosmo.Ob0 or not cosmo.Tcmb0.value:
        raise ValueError(
            "The cosmology needs a baryon density (Ob0) and a CMB temperature (Tcmb0) "
            f"for the kSZ signal, but it has Ob0={cosmo.Ob0} and "
            f"Tcmb0={cosmo.Tcmb0}."
        )
    baryons = (cosmo.critical_density0 * cosmo.Ob0 / const.m_p).to_value(un.cm**-3)
    n_hydrogen = baryons * (1 - helium_mass_fraction)
    n_helium = baryons * helium_mass_fraction / 4.0
    return n_hydrogen + n_helium * np.where(
        np.asarray(redshifts) < z_helium_reionization, 2.0, 1.0
    )


def _tau_fully_ionized(
    z_max: float,
    cosmo: FLRW,
    helium_mass_fraction: float,
    z_helium_reionization: float,
) -> float:
    """Thomson optical depth of a fully ionized, homogeneous universe from z=0."""

    def dtau_dz(z: float) -> float:
        electrons = _electron_density_today(
            cosmo, z, helium_mass_fraction, z_helium_reionization
        )
        return float(electrons) * (1 + z) ** 2 / cosmo.H(z).to_value(1 / un.s)

    # The electron density jumps at z_helium_reionization.
    points = [z_helium_reionization] if 0 < z_helium_reionization < z_max else None
    integral, _ = quad(dtau_dz, 0.0, z_max, points=points)
    return _SIGMA_T * _C_CGS * integral


def _remap_slices(
    field: np.ndarray,
    *,
    scale: np.ndarray,
    crossing: np.ndarray | None,
    ray_trace: bool,
    rng: np.random.Generator,
) -> None:
    """Remap the transverse pixels of each lightcone slice, in place.

    With ``ray_trace``, slice ``k`` is re-sampled (periodically) so that the map has
    the angular size of the near face of the lightcone; ``scale[k]`` is the ratio of
    the comoving distance of slice ``k`` to that of the first slice. If ``crossing``
    is given, slices are shifted by a random transverse offset (in whole cells) that
    changes whenever ``crossing[k]``, the number of box lengths from the near end of
    the lightcone, changes.
    """
    n = field.shape[0]
    centred = np.arange(-n / 2, n / 2)
    shift = (0, 0)
    for k in range(field.shape[-1]):
        if ray_trace:
            idx = np.round(centred * scale[k] + 3 * n / 2).astype(int)
            field[..., k] = (
                field[..., k]
                .take(idx, axis=0, mode="wrap")
                .take(idx, axis=1, mode="wrap")
            )
        if crossing is not None:
            if k == 0 or crossing[k] != crossing[k - 1]:
                shift = tuple(-rng.integers(0, n, size=2))
            field[..., k] = np.roll(field[..., k], shift, axis=(0, 1))


def _angular_power_spectrum(
    field: np.ndarray, *, box_len: float, n_bins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the azimuthally averaged power spectrum of a square 2D field.

    This follows the conventions of :func:`powerbox.get_power` with logarithmic bins:
    the Fourier transform is normalised as a continuous transform, the power is
    normalised by the area, and the variance is the standard error of the mean
    power in each bin.

    Returns
    -------
    k
        Mean wavenumber (radians per unit length) of each bin. NaN for empty bins.
    power
        Mean power in each bin, in units of ``field**2 * length**2``.
    variance
        Variance of the mean power in each bin.
    """
    n = field.shape[0]
    dx = box_len / n
    power = np.abs(np.fft.fft2(field) * dx**2) ** 2 / box_len**2

    k1d = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    kmag = np.sqrt(k1d[:, None] ** 2 + k1d[None, :] ** 2).ravel()
    power = power.ravel()

    edges = np.logspace(
        np.log10(kmag[kmag > 0].min()), np.log10(kmag.max()), n_bins + 1
    )
    idx = np.digitize(kmag, edges)

    def _binsum(weights: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(idx, weights=weights, minlength=n_bins + 2)[1:-1]

    counts = _binsum()
    with np.errstate(invalid="ignore", divide="ignore"):
        k_mean = _binsum(kmag) / counts
        p_mean = _binsum(power) / counts
        resid = (power - np.concatenate(([0], p_mean, [0]))[idx]) ** 2
        variance = _binsum(resid) / (counts - 1) / counts

    return k_mean, p_mean, variance
