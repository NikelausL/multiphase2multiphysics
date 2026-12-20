import numpy as np
from scipy.interpolate import RegularGridInterpolator,interp1d
from importlib.resources import files
import h5py
from functools import lru_cache
from . import constants as cst

def load_cooling_h5(filename):
    """Open a cooling table shipped with the package (read-only h5py file)."""
    data_path = files("astromultiphase.cooling_dat") / filename
    return h5py.File(data_path, "r")

# ========================================================================================
# Interpolation of net cooling rates for a given arrays of T and d  
# ========================================================================================
# Function to cache the cooling-heating interpolator and not open the h5 file at each call
@lru_cache(maxsize=1)
def _get_lnet_interpolators():
    """Load the cooling table and construct interpolators once per process."""
    # Load PIE cooling rates
    with load_cooling_h5(r"cooling_heating_table_PIE.h5") as f:
        z_grid = f["z"][:]
        log_Z_grid = f["Z"][:]
        log_T_grid = np.log10(f["T"][:])
        log_nH_grid = f["nH"][:]
        nH_grid = 10.0 ** log_nH_grid
        cooling_grid = f["cooling"][:] / nH_grid[:, None, None, None]**2
        heating_grid = f["heating"][:] / nH_grid[:, None, None, None]**2

    axes = (log_nH_grid, log_Z_grid, z_grid, log_T_grid)

    cooling_interpolator_PIE = RegularGridInterpolator(
        axes,
        cooling_grid,
        bounds_error=False,
        fill_value=None,
    )
    heating_interpolator_PIE = RegularGridInterpolator(
        axes,
        heating_grid,
        bounds_error=False,
        fill_value=None,
    )
    
    # Load CIE cooling rates
    with load_cooling_h5(r"cooling_heating_table_CIE.h5") as f:
        z_grid = f["z"][:]
        log_Z_grid = f["Z"][:]
        log_T_grid = np.log10(f["T"][:])
        log_nH_grid = f["nH"][:]
        nH_grid = 10.0 ** log_nH_grid
        cooling_grid = f["cooling"][:] / nH_grid[:, None, None, None]**2
        heating_grid = f["heating"][:] / nH_grid[:, None, None, None]**2

    axes = (log_nH_grid, log_Z_grid, z_grid, log_T_grid)

    cooling_interpolator_CIE = RegularGridInterpolator(
        axes,
        cooling_grid,
        bounds_error=False,
        fill_value=None,
    )
    heating_interpolator_CIE = RegularGridInterpolator(
        axes,
        heating_grid,
        bounds_error=False,
        fill_value=None,
    )

    return cooling_interpolator_PIE, heating_interpolator_PIE, cooling_interpolator_CIE, heating_interpolator_CIE

    
def interpolate_Lnet(log_T_vals, log_d_vals, z=2, Z=0.1, CIE=False, T_CIE=1.e6):
    """
    Interpolate net cooling/heating rates.

    If CIE is True, use CIE data for T > T_CIE and PIE data otherwise.
    Inputs may be scalars, profiles, or N-dimensional grids.
    """
    if T_CIE <= 0.0:
        raise ValueError(f"T_CIE must be positive; received {T_CIE}.")

    log_T_vals, log_d_vals = np.broadcast_arrays(
        np.asarray(log_T_vals, dtype=float),
        np.asarray(log_d_vals, dtype=float),
    )
    shape = log_T_vals.shape

    points = np.column_stack((
        log_d_vals.ravel(),
        np.full(log_T_vals.size, np.log10(Z)),
        np.full(log_T_vals.size, z),
        log_T_vals.ravel(),
    ))

    (   pie_cooling,
        pie_heating,
        cie_cooling,
        cie_heating,
    ) = _get_lnet_interpolators()

    # PIE is always used below the threshold, and everywhere if CIE=False.
    lnet = pie_heating(points) - pie_cooling(points)

    if not CIE:
        return lnet.reshape(shape)


    # Ensure a smooth transition between PIE and CIE with 0.2dex width.
    log_T_CIE = np.log10(T_CIE)
    log_T_low = log_T_CIE - 0.2
    log_T_high = log_T_CIE + 0.2

    log_T_flat = log_T_vals.ravel()

    # Only evaluate CIE where it can contribute.
    transition_mask = log_T_flat > log_T_low

    if np.any(transition_mask):
        cie_points = points[transition_mask]

        lnet_cie = (
            cie_heating(cie_points) - cie_cooling(cie_points)
        )

        # Smoothstep: w=0 at lower boundary, w=1 at upper boundary,
        # with zero slope at both boundaries.
        x = (
            (log_T_flat[transition_mask] - log_T_low)
            / (log_T_high - log_T_low)
        )
        x = np.clip(x, 0.0, 1.0)
        weight_cie = x * x * (3.0 - 2.0 * x)

        lnet[transition_mask] = (
            (1.0 - weight_cie) * lnet[transition_mask]
            + weight_cie * lnet_cie
        )

    return lnet.reshape(shape)

# ========================================================================================
# Interpolation of equilibrium temperature Teq such that Lnet(Teq)=0
# ========================================================================================
def T_eq(nH_c, z=2, Z=0.1, T_min=10., T_max=10**5.5, dlogT=0.005):
    """
    Equilibrium temperature [K] of photo-ionised gas, where L_net(T_eq) = 0.

    L_net(T) is evaluated on a log T grid from T_min to T_max. T_eq is the warmest
    thermally stable equilibrium below T_max: the warmest crossing from net heating
    (L_net > 0) to net cooling (L_net <= 0) as T increases. Minima of |L_net| that
    do not cross zero are not equilibria and are ignored.

    nH_c : hydrogen density [cm^-3], scalar or array of any shape.
    z, Z : redshift and metallicity [Z_sun] of the cooling table.
    dlogT: grid step [dex]; the zero is then refined by linear interpolation.
    Returns np.inf where no stable equilibrium exists in [T_min, T_max].
    """
    nH_c = np.asarray(nH_c, dtype=float)
    T_equilibrium = np.full(nH_c.shape, np.inf)
    valid = np.isfinite(nH_c) & (nH_c > 0.)
    # Solve once per distinct density (2D maps repeat the same n_H along one axis)
    nH_unique, inverse = np.unique(nH_c[valid], return_inverse=True)
    if nH_unique.size == 0:
        return T_equilibrium

    logT = np.arange(np.log10(T_min), np.log10(T_max) + 0.5 * dlogT, dlogT)
    logT_eq = np.full(nH_unique.size, np.inf)
    chunk = 2000   # densities per call, limits the memory of the (n_H, T) array
    for first in range(0, nH_unique.size, chunk):
        lognH = np.log10(nH_unique[first:first + chunk])
        lnet = interpolate_Lnet(logT[None, :], lognH[:, None], z=z, Z=Z)   # shape (n_H, T)

        # Stable equilibria: heating below, cooling above
        stable = (lnet[:, :-1] > 0.) & (lnet[:, 1:] <= 0.)
        has_eq = stable.any(axis=1)
        # Warmest crossing: last True along T
        i = stable.shape[1] - 1 - np.argmax(stable[:, ::-1], axis=1)
        rows = np.arange(lognH.size)
        lnet_lo, lnet_hi = lnet[rows, i], lnet[rows, i + 1]
        logT_zero = logT[i] + lnet_lo / (lnet_lo - lnet_hi) * (logT[i + 1] - logT[i])
        logT_eq[first:first + chunk] = np.where(has_eq, logT_zero, np.inf)

    T_equilibrium[valid] = (10.**logT_eq)[inverse]
    return T_equilibrium

# =============================================================================
# Equilibrium (nH,T) at a given pressure
# =============================================================================
_PT_CACHE = {}
def PT_eq(P, X=0.76, z=2.0, Z=0.1,
          lognH_min=-8., lognH_max=6., Ngrid=800, branch="warm"):
    """
    Equilibrium hydrogen density and temperature for a given gas pressure.

    The equilibrium curve P_eq(n_H) = n_tot k T_eq(n_H) is built on a density grid.
    Along the warm (photo-ionised, T ~ 10^4 K) branch, P_eq rises with n_H up to a
    maximum pressure P_max, beyond which T_eq drops to the cold neutral branch and
    P_eq first decreases. Interpolating across both branches mixes them, so that
    T_eq may jump by an order of magnitude between neighbouring pressures.

    Parameters
    ----------
    P : float or ndarray        Gas pressure [erg cm^-3].
    X : float, optional        Hydrogen mass fraction.
    z : float, optional        Redshift passed to T_eq().
    Z : float, optional        Metallicity [Z_sun] passed to T_eq().
    lognH_min, lognH_max : float        Limits of the density grid.
    Ngrid : int        Number of grid points used to build the interpolation.
    branch : {"warm", "all"}, optional
        "warm" (default): only the warm branch, from the lowest density of the grid
        up to the first maximum of P_eq. Pressures above P_max have no warm
        equilibrium and return NaN; pressures below the grid are extrapolated.
        "all": every equilibrium of the grid, sorted by pressure (previous
        behaviour; may mix the warm and cold branches).
    Returns
    -------
    Teq : ndarray        Equilibrium temperature [K].
    nH : ndarray        Hydrogen number density [cm^-3].
    """
    if branch not in ("warm", "all"):
        raise ValueError(f"Unknown branch {branch!r}: expected 'warm' or 'all'.")
    # -------------------------------------------------------------------------
    # Re-use interpolation if already computed
    key = (X, z, Z, lognH_min, lognH_max, Ngrid, branch)
    if key not in _PT_CACHE:
        # -------------------------------------------------------------
        # Density grid
        lognH_grid = np.linspace(lognH_min, lognH_max, Ngrid)
        nH_grid = 10.0**lognH_grid
        # -------------------------------------------------------------
        # Warmest stable equilibrium at each density
        Teq_grid = T_eq(nH_grid, z=z, Z=Z)
        # -------------------------------------------------------------
        # Remove failed points
        valid = (np.isfinite(Teq_grid) & (Teq_grid > 0.))
        nH_grid = nH_grid[valid]
        Teq_grid = Teq_grid[valid]
        # -------------------------------------------------------------
        # Total particle density (fully ionised)
        nHe = nH_grid * (1.0 - X) / X / 4.0
        ntot = 2.0 * nH_grid + 3.0 * nHe
        Peq = ntot * cst.kb_cgs * Teq_grid
        logP = np.log10(Peq)
        lognH = np.log10(nH_grid)
        logT = np.log10(Teq_grid)

        if branch == "warm":
            # -------------------------------------------------------------
            # Keep the grid (ordered by density) up to the first maximum of P_eq
            decreasing = np.diff(logP) <= 0.
            last = np.argmax(decreasing) if np.any(decreasing) else logP.size - 1
            logP, lognH, logT = logP[:last + 1], lognH[:last + 1], logT[:last + 1]
            logP_max = logP[-1]
        else:
            # -------------------------------------------------------------
            # All equilibria, sorted by pressure, duplicate pressures removed
            order = np.argsort(logP)
            logP, lognH, logT = logP[order], lognH[order], logT[order]
            logP, unique_idx = np.unique(logP, return_index=True)
            lognH, logT = lognH[unique_idx], logT[unique_idx]
            logP_max = np.inf

        # -------------------------------------------------------------
        # Build interpolators
        interp_nH = interp1d(logP, lognH, kind='linear', bounds_error=False, fill_value='extrapolate')
        interp_T = interp1d(logP, logT, kind='linear', bounds_error=False, fill_value='extrapolate')
        _PT_CACHE[key] = (interp_nH, interp_T, logP_max)
    interp_nH, interp_T, logP_max = _PT_CACHE[key]

    # -------------------------------------------------------------------------
    # Interpolation; no warm equilibrium above P_max
    logP_in = np.log10(np.asarray(P, dtype=float))
    above_max = logP_in > logP_max
    nH = np.where(above_max, np.nan, 10.0**interp_nH(logP_in))
    Teq = np.where(above_max, np.nan, 10.0**interp_T(logP_in))
    return Teq, nH


# =============================================================================
# Minimum of the cooling time (or cooling length) along an isobar
# =============================================================================
def isobaric_minimum(nH_cold, T_cold, T_max, cfg, quantity="t_cool",
                     n_coarse=200, n_fine=200, max_points=2_000_000):
    """
    Minimum of t_cool [s] ("t_cool") or c_s t_cool [cm] ("l_cool") along the isobar
    n_H T = n_H,cold T_cold, for T_cold <= T <= T_max. Fully ionised gas, adiabatic c_s.

    Vectorised: points sharing the same cold state are scanned once up to their largest
    T_max (running minimum), then each minimum is refined on a fine grid. Returns inf
    where the gas never cools in the range, or for invalid inputs.
    """
    nH_cold, T_cold, T_max = np.broadcast_arrays(np.asarray(nH_cold, dtype=float),
                                                 np.asarray(T_cold, dtype=float),
                                                 np.asarray(T_max, dtype=float))
    shape = nH_cold.shape
    nH_cold, T_cold, T_max = nH_cold.ravel(), T_cold.ravel(), T_max.ravel()
    result = np.full(nH_cold.size, np.inf)
    valid = (np.isfinite(nH_cold) & np.isfinite(T_cold) & np.isfinite(T_max)
             & (nH_cold > 0.) & (T_cold > 0.) & (T_max > T_cold))
    if not np.any(valid):
        return result.reshape(shape)

    def along_isobar(lognH_cold, logT_cold, logT):
        """t_cool or c_s t_cool at temperatures logT (rows: one cold state each)."""
        T = 10.**logT
        nH = 10.**(lognH_cold + logT_cold - logT)            # n_H T = constant
        nHe = nH * (1. - cfg.X) / (4. * cfg.X)
        n_total = 2. * nH + 3. * nHe                           # fully ionised
        values = np.empty(logT.shape)
        rows_per_chunk = max(1, max_points // logT.shape[1])
        for first in range(0, logT.shape[0], rows_per_chunk):
            part = slice(first, first + rows_per_chunk)
            lnet = interpolate_Lnet(logT[part], np.log10(nH[part]), z=cfg.z, Z=cfg.Zmetal,
                                    CIE=cfg.CIE, T_CIE=cfg.T_CIE)
            cooling_rate = -lnet * nH[part]**2
            with np.errstate(divide="ignore", invalid="ignore"):
                t_cool = np.where(cooling_rate > 0.,
                                  n_total[part] * cst.kb_cgs * T[part] / (cst.gamma_cgs - 1.) / cooling_rate,
                                  np.inf)
            if quantity == "l_cool":
                rho = cst.mp_cgs * (nH[part] + 4. * nHe[part])
                t_cool = t_cool * np.sqrt(cst.gamma_cgs * n_total[part] * cst.kb_cgs * T[part] / rho)
            values[part] = t_cool
        return values

    if quantity not in ("t_cool", "l_cool"):
        raise ValueError(f"Unknown quantity {quantity!r}: expected 't_cool' or 'l_cool'.")

    # ---- Coarse scan, once per distinct cold state, up to the largest T_max of that state
    lognH_c, logT_c, logT_max = (np.log10(a[valid]) for a in (nH_cold, T_cold, T_max))
    states, state_of_point = np.unique(np.column_stack((lognH_c, logT_c)), axis=0,
                                       return_inverse=True)
    state_of_point = state_of_point.ravel()
    logT_top = np.full(len(states), -np.inf)
    np.maximum.at(logT_top, state_of_point, logT_max)

    fraction = np.linspace(0., 1., n_coarse)
    logT_grid = states[:, 1:2] + fraction[None, :] * (logT_top - states[:, 1])[:, None]
    coarse = along_isobar(states[:, 0:1], states[:, 1:2], logT_grid)

    # Running minimum along T, and where it is reached
    running_min = np.minimum.accumulate(coarse, axis=1)
    columns = np.broadcast_to(np.arange(n_coarse), coarse.shape)
    running_argmin = np.maximum.accumulate(np.where(coarse <= running_min, columns, 0), axis=1)

    # ---- Each point: last coarse node below its own T_max, and the bracket of its minimum
    step = (logT_top[state_of_point] - logT_c) / (n_coarse - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        last_node = np.floor((logT_max - logT_c) / step + 1e-9).astype(int)
    last_node = np.clip(last_node, 0, n_coarse - 1)
    best_node = running_argmin[state_of_point, last_node]
    bracket_low = logT_c + np.maximum(best_node - 1, 0) * step
    bracket_high = np.minimum(logT_c + (best_node + 1) * step, logT_max)

    # ---- Fine scan of each distinct bracket (includes T_max itself when it bounds the bracket)
    brackets, bracket_of_point = np.unique(
        np.column_stack((state_of_point, bracket_low, bracket_high)), axis=0, return_inverse=True)
    bracket_of_point = bracket_of_point.ravel()
    state_of_bracket = brackets[:, 0].astype(int)
    fine_grid = (brackets[:, 1:2]
                 + np.linspace(0., 1., n_fine)[None, :] * (brackets[:, 2] - brackets[:, 1])[:, None])
    fine = along_isobar(states[state_of_bracket, 0:1], states[state_of_bracket, 1:2], fine_grid)
    fine_min = np.min(fine, axis=1)

    result[valid] = np.minimum(fine_min[bracket_of_point],
                               running_min[state_of_point, last_node])
    return result.reshape(shape)
