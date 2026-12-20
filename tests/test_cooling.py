"""Cooling tables: equilibrium temperature T_eq, pressure equilibrium PT_eq, and their use in the model."""
import numpy as np
import pytest

from astromultiphase.physics import cooling_utils
from astromultiphase.physics import constants as cst
from astromultiphase.physics.cooling_utils import T_eq, PT_eq, isobaric_minimum, interpolate_Lnet


# ------------------------------------------------------------------ #
# T_eq: warmest thermally stable equilibrium between 10 K and 10^5.5 K
# ------------------------------------------------------------------ #
def test_T_eq_low_metallicity():
    """Z = 1e-3, n_H = 0.1: ~1.3e4 K (a false minimum gave ~1e6 K before the fix)."""
    T = T_eq(0.1, z=2, Z=1e-3)
    assert 1e4 < T < 1.6e4


@pytest.mark.parametrize("Z", [1e-3, 1e-2, 0.1, 1.])
def test_T_eq_in_search_range(Z):
    """Equilibria exist for all CGM-like densities and lie within [10 K, 10^5.5 K]."""
    T = T_eq(np.logspace(-4, 2, 13), z=2, Z=Z)
    assert np.all(np.isfinite(T))
    assert np.all((T >= 10.) & (T <= 10**5.5))


def test_T_eq_warm_and_cold_branches():
    """z = 2, Z = 0.1: warm branch ends near n_H ~ 200 cm^-3, then only the cold branch exists."""
    assert T_eq(10**2.2) > 5e3       # warm branch
    assert T_eq(10**2.5) < 2.5e3     # cold branch


def test_T_eq_shapes_and_invalid_densities():
    assert np.shape(T_eq(1.)) == ()
    assert np.shape(T_eq(np.ones(3))) == (3,)
    assert np.shape(T_eq(np.full((2, 3), 0.1))) == (2, 3)
    # One solve per distinct density: a map repeating densities gives identical columns
    nH_map = np.tile(np.logspace(-3, 1, 5)[:, None], (1, 4))
    T_map = T_eq(nH_map)
    np.testing.assert_array_equal(T_map[:, 0], T_map[:, -1])
    # No equilibrium for zero, negative or undefined densities
    assert np.all(np.isinf(T_eq(np.array([0., -1., np.nan]))))


# ------------------------------------------------------------------ #
# PT_eq: (T, n_H) of the cold gas in pressure equilibrium
# ------------------------------------------------------------------ #
def test_PT_eq_depends_on_metallicity():
    """The cache must distinguish metallicities (it returned the first Z for all Z before the fix)."""
    cooling_utils._PT_CACHE.clear()
    pressures = np.array([1e-13, 1e-12])
    T_Z01, nH_Z01 = PT_eq(pressures, z=2, Z=0.1, lognH_min=-4, lognH_max=2, Ngrid=200)
    T_Z1, nH_Z1 = PT_eq(pressures, z=2, Z=1., lognH_min=-4, lognH_max=2, Ngrid=200)
    assert not np.allclose(T_Z01, T_Z1, rtol=1e-3)

    # Same answer as with an empty cache
    cooling_utils._PT_CACHE.clear()
    T_fresh, nH_fresh = PT_eq(pressures, z=2, Z=1., lognH_min=-4, lognH_max=2, Ngrid=200)
    np.testing.assert_allclose(T_Z1, T_fresh)
    np.testing.assert_allclose(nH_Z1, nH_fresh)


# ------------------------------------------------------------------ #
# Model: T_c = 0 means T_c = T_eq(n_H,c) for the configured z and Z
# ------------------------------------------------------------------ #
def test_model_T_c_zero_uses_config_redshift_and_metallicity(run_model):
    nH_c = np.logspace(-2, 1, 4)
    result = run_model(nH_c=nH_c, T_c=0, z=0.5, Zmetal=1.)
    np.testing.assert_allclose(result["parameters"]["T_c"], T_eq(nH_c, z=0.5, Z=1.))
    # and differs from the defaults (z = 2, Z = 0.1)
    assert not np.allclose(result["parameters"]["T_c"], T_eq(nH_c), rtol=1e-3)


# ------------------------------------------------------------------ #
# isobaric_minimum: minimum of t_cool or c_s t_cool along the isobar
# (t_cool_min2, L_shatter2)
# ------------------------------------------------------------------ #
def _brute_force_minimum(nH_cold, T_cold, T_max, quantity, cfg, n_T=50000):
    """Reference: dense scan of the isobar, one point at a time."""
    minima = []
    for nH_c, T_c, T_top in zip(nH_cold, T_cold, T_max):
        logT = np.linspace(np.log10(T_c), np.log10(T_top), n_T)
        T = 10.**logT
        nH = nH_c * T_c / T
        nHe = nH * (1. - cfg.X) / (4. * cfg.X)
        n_total = 2. * nH + 3. * nHe
        rate = -interpolate_Lnet(logT, np.log10(nH), z=cfg.z, Z=cfg.Zmetal) * nH**2
        with np.errstate(divide="ignore"):
            value = np.where(rate > 0., n_total * cst.kb_cgs * T / (cst.gamma_cgs - 1.) / rate, np.inf)
        if quantity == "l_cool":
            value = value * np.sqrt(cst.gamma_cgs * n_total * cst.kb_cgs * T / (cst.mp_cgs * (nH + 4. * nHe)))
        minima.append(value.min())
    return np.array(minima)


@pytest.mark.parametrize("quantity", ["t_cool", "l_cool"])
def test_isobaric_minimum_matches_dense_scan(quantity):
    from conftest import make_config
    cfg = make_config()
    nH_cold = np.logspace(-3, 2, 8)
    T_cold = T_eq(nH_cold)
    T_max = T_cold * np.logspace(1, 4, 8)
    fast = isobaric_minimum(nH_cold, T_cold, T_max, cfg, quantity=quantity)
    reference = _brute_force_minimum(nH_cold, T_cold, T_max, quantity, cfg)
    np.testing.assert_allclose(np.log10(fast), np.log10(reference), atol=3e-4)


def test_isobaric_minimum_map_equals_profiles():
    """Each pixel of a map uses its own range: same values as the corresponding profile."""
    from conftest import make_config
    cfg = make_config()
    nH_cold, chi = np.logspace(-3, 2, 12), np.logspace(1, 4, 5)
    nH_map, chi_map = np.meshgrid(nH_cold, chi, indexing="ij")
    T_map = T_eq(nH_map)
    on_map = isobaric_minimum(nH_map, T_map, T_map * chi_map, cfg, quantity="l_cool")
    for j, contrast in enumerate(chi):
        profile = isobaric_minimum(nH_cold, T_eq(nH_cold), T_eq(nH_cold) * contrast, cfg, quantity="l_cool")
        np.testing.assert_allclose(np.log10(on_map[:, j]), np.log10(profile), atol=3e-4)


def test_isobaric_minimum_invalid_inputs():
    from conftest import make_config
    cfg = make_config()
    values = isobaric_minimum(np.array([0., 1., 1.]), np.array([1e4, 1e4, 1e4]),
                              np.array([1e6, 1e4, np.nan]), cfg)
    assert np.all(np.isinf(values))
