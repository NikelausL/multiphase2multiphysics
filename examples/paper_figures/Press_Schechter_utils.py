"""
Illustrative dark-matter halo growth in flat LCDM (Planck 2018-like).

Idea (Press-Schechter / peak-height approach):
    nu(M, z) = delta_c / [ sigma(M) * D(z) ]
The characteristic mass of an "n-sigma" halo at redshift z is the M that
satisfies nu = n, i.e.  sigma(M) D(z) = delta_c / n.
Following M_n(z) across redshift gives an illustrative growth track.

Ingredients:
  - Linear P(k): Eisenstein & Hu (1998) no-wiggle transfer function,
    normalised to sigma_8.
  - Linear growth factor D(z): exact integral for flat LCDM.
  - Bryan & Norman (1998) Delta_vir(z) -> R_vir, V_vir (relative to rho_crit).

Units: masses in Msun, radii in kpc (physical), velocities in km/s.
Requires numpy and scipy.
"""
import numpy as np
from scipy.integrate import quad

_trapz = getattr(np, "trapezoid", None) or np.trapz  # NumPy 1.x and 2.x

# ---- Planck 2018 (TT,TE,EE+lowE+lensing) ------------------------------------
PLANCK18 = dict(h=0.6889, Om=0.3111, Ob=0.04898, ns=0.965, sigma8=0.811)
# PLANCK (2018) parameters (TT,TE,EE+lowE+lensing+BAO)


RHO_CRIT0_H2 = 2.775e11      # Msun / Mpc^3 * h^-2  (critical density today / h^2)
G_KPC = 4.30091e-6           # G in kpc (km/s)^2 / Msun


# ---- Cosmology helpers ------------------------------------------------------
def _E(z, Om):
    return np.sqrt(Om * (1 + z) ** 3 + 1 - Om)

def _Om_z(z, Om):
    return Om * (1 + z) ** 3 / _E(z, Om) ** 2

def _growth_unnorm(z, Om):
    """D(z) ~ E(z) * int_z^inf (1+z')/E(z')^3 dz'  (flat LCDM)."""
    integrand = lambda zp: (1 + zp) / _E(zp, Om) ** 3
    val, _ = quad(integrand, z, np.inf, limit=200)
    return 2.5 * Om * _E(z, Om) * val

def growth_factor(z, Om):
    """Linear growth factor normalised to D(0) = 1."""
    z = np.atleast_1d(z)
    D0 = _growth_unnorm(0.0, Om)
    return np.array([_growth_unnorm(zi, Om) / D0 for zi in z])

def delta_vir_BN98(z, Om):
    """Bryan & Norman (1998) virial overdensity relative to rho_crit(z)."""
    x = _Om_z(z, Om) - 1.0
    return 18 * np.pi ** 2 + 82 * x - 39 * x ** 2

# ---- Linear power spectrum and sigma(M) -------------------------------------
def _transfer_EH_nowiggle(k, h, Om, Ob):
    """EH98 zero-baryon-wiggle transfer function; k in h/Mpc."""
    omh2, obh2, fb = Om * h ** 2, Ob * h ** 2, Ob / Om
    theta = 2.7255 / 2.7
    s = 44.5 * np.log(9.83 / omh2) / np.sqrt(1 + 10 * obh2 ** 0.75)  # Mpc
    alpha = 1 - 0.328 * np.log(431 * omh2) * fb + 0.38 * np.log(22.3 * omh2) * fb ** 2
    gamma_eff = Om * h * (alpha + (1 - alpha) / (1 + (0.43 * k * h * s) ** 4))
    q = k * theta ** 2 / gamma_eff
    L0 = np.log(2 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1 + 62.5 * q)
    return L0 / (L0 + C0 * q ** 2)

def _tophat(x):
    return 3 * (np.sin(x) - x * np.cos(x)) / x ** 3

class _SigmaOfM:
    """sigma(M, z=0) tabulated on a log-mass grid (M in Msun/h)."""
    def __init__(self, h, Om, Ob, ns, sigma8):
        self.Om, self.h = Om, h
        lnk = np.linspace(np.log(1e-4), np.log(1e3), 4000)
        k = np.exp(lnk)
        Pk = k ** ns * _transfer_EH_nowiggle(k, h, Om, Ob) ** 2

        def sig2(R):  # R in Mpc/h
            integrand = Pk * _tophat(k * R) ** 2 * k ** 3   # k^2 dk = k^3 dlnk
            return _trapz(integrand, lnk) / (2 * np.pi ** 2)

        A = sigma8 ** 2 / sig2(8.0)
        self.rho_m0 = RHO_CRIT0_H2 * Om                      # Msun h^2 / Mpc^3
        self.lnM = np.linspace(np.log(1e4), np.log(1e17), 400)   # Msun/h
        R = (3 * np.exp(self.lnM) / (4 * np.pi * self.rho_m0)) ** (1 / 3)
        self.sigma = np.sqrt(A * np.array([sig2(r) for r in R]))

    def mass_at(self, target_sigma):
        """Invert sigma(M) = target (sigma is monotonically decreasing in M)."""
        if not (self.sigma.min() < target_sigma < self.sigma.max()):
            return np.nan
        lnM = np.interp(target_sigma, self.sigma[::-1], self.lnM[::-1])
        return np.exp(lnM)                                   # Msun/h


# ---- Main function ----------------------------------------------------------
def halo_mass_evolution(z_range=(0.0, 10.0), n_sigma=2.0, n_z=100,
                        delta_c=1.686, Delta_vir=None, cosmo=None):
    """
    Characteristic mass of n-sigma dark-matter halos versus redshift.

    Parameters
    ----------
    z_range   : (z_min, z_max) or array of redshifts.
    n_sigma   : peak height nu (e.g. 2 or 4). Higher = rarer, more massive halo.
    n_z       : number of redshift samples if z_range is a 2-tuple.
    delta_c   : linear collapse threshold (1.686 for EdS-like collapse).
    Delta_vir : overdensity wrt rho_crit(z) for R_vir; None -> Bryan & Norman
                (1998) evaluated at each z. A float overrides it (e.g. 200).
    cosmo     : dict with h, Om, Ob, ns, sigma8 (default Planck 2018).

    Returns
    -------
    dict with arrays: z, M [Msun], Delta_vir, R_vir [kpc physical], V_vir [km/s].
    NaN where the requested nu lies outside the tabulated mass range.
    """
    c = dict(PLANCK18 if cosmo is None else cosmo)
    h, Om = c["h"], c["Om"]

    z = (np.linspace(*z_range, n_z) if len(np.atleast_1d(z_range)) == 2
         else np.asarray(z_range, float))
    D = growth_factor(z, Om)

    sig = _SigmaOfM(**c)
    M = np.array([sig.mass_at(delta_c / (n_sigma * Di)) for Di in D]) / h  # Msun

    Dvir = (delta_vir_BN98(z, Om) if Delta_vir is None
            else np.full_like(z, float(Delta_vir)))
    rho_crit_z = RHO_CRIT0_H2 * h ** 2 * _E(z, Om) ** 2 * 1e-9   # Msun / kpc^3
    R_vir = (3 * M / (4 * np.pi * Dvir * rho_crit_z)) ** (1 / 3)    # kpc, physical
    V_vir = np.sqrt(G_KPC * M / R_vir)                               # km/s

    return dict(z=z, M=M, Delta_vir=Dvir, R_vir=R_vir, V_vir=V_vir)


if __name__ == "__main__":
    for n in (2, 5):
        out = halo_mass_evolution((0, 12), n_sigma=n, n_z=7)
        print(f"\n{n}-sigma halos")
        print(" z     log10(M/Msun)  Delta_vir  R_vir[kpc]  V_vir[km/s]")
        for zz, m, d, r, v in zip(out["z"], out["M"], out["Delta_vir"],
                                  out["R_vir"], out["V_vir"]):
            print(f"{zz:5.1f}  {np.log10(m):9.2f}     {d:7.1f}   {r:9.1f}  {v:9.1f}")