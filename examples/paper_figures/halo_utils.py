"""
Halo and circum-galactic medium model of the paper figure scripts (Figs. 5-8, A1).

Virial quantities: Planck (2018) cosmology, Bryan & Norman (1998) overdensity,
NFW concentration from Correa et al. (2015). Hot gas at the virial temperature
(floor Th_lim) at R_v, with a fraction fh of the baryons. Radial profiles
(cgm_profiles): Komatsu & Seljak (2001) polytropic hot gas, cold gas in thermal
and pressure equilibrium with it at each radius (PT_eq), and free fall from R_v.
Units: cgs, halo masses in g.
"""
import numpy as np
kpc_cgs = 3.086e18 * 1000  # cm
yr_cgs = 3600*24*365            # s                     1 year
mp_cgs = 1.6726e-24             # g                     Mass of a proton
kb_cgs  = 1.38064852*1e-16      # cm^2 g s^-2 K-1       Boltzman const.
Msol_cgs = 1.989e33             # g                     Solar mass
G_cgs =   6.6743e-8              # cm^3 g^-1 s^-2        Newton's grav. constant
# PLANCK (2018) parameters (TT,TE,EE+lowE+lensing+BAO)
Omega_L, Omega_m,Omega_c,Omega_b,H0 = 0.6889, 0.3111, 0.2607, 0.04898, 67.66
# baryon fraction:
fb = Omega_b/Omega_m
# hydrogen mass fraction
X = 0.75
Th_lim = 1e5                    # K, floor of the hot-gas temperature


def rhov(z):
    """Mean density of a virialised halo at redshift z [g cm^-3] (Bryan & Norman 1998)."""
    H0_cgs = H0 *(1e5) / (1e3*kpc_cgs)    
    # Computing \Delta_c from  Bryan and Norman (1998)
    Ez2 = Omega_m*(1+z)**3 + Omega_L 
    Omega_z = (Omega_m*(1+z)**3) / Ez2
    x= Omega_z -1. 
    Delta_c = 18*np.pi*np.pi + 82*x -39*x**2 #*1.78
    dens_c = 3/8 * Ez2 * (H0_cgs**2) / np.pi / G_cgs            # critical density at redshift z (H(z)^2 = Ez2 * (H0_cgs**2) )
    rho_v = dens_c*Delta_c
    return rho_v

def c_NFW(z,Mh):
    """
    Compute NFW concentration parameter from C.A. Correa et al. 2015
    Parameters:
    - z: redshift
    - Mh: halo mass in Solar mass
    Returns:
    - c_NFW (scalar or array)
    """
    log_Mh = np.log10(Mh)
    if z<=4:
        alpha = 1.62774 - 0.2458*(1 + z) + 0.01716*np.power((1 + z),2)
        beta = 1.66079 + 0.00359*(1 + z) - 1.6901*np.power((1 + z),0.00417)
        gam = -0.02049 + 0.0253*np.power((1 + z),-0.1044)
        log_c= alpha + beta* log_Mh*(1 + gam*np.power(log_Mh,2))
    else:
        alpha = 1.226 - 0.1009*(1 + z) + 0.00378*np.power((1 + z),2)
        beta = 0.008634 - 0.08814*np.power((1 + z),-0.58816)
        log_c= alpha + beta* log_Mh
    return 10**log_c

def hot_gas_Rv(Mh, z=2, fh=0.3):
    """
    Hot gas at the virial radius of a halo of mass Mh [g] at redshift z (Eq. nHh_Rv).
    The density follows the NFW profile at R_v, scaled by f_b f_h; the temperature
    is the virial one, with the floor Th_lim. The gas is fully ionised.
    Returns T_h [K], n_H,h [cm^-3], P_h [erg cm^-3], R_v [cm], V_v [cm s^-1] and
    the NFW concentration c.
    """
    rho_v = rhov(z)                                   # mean density of the halo
    c = c_NFW(z, Mh / Msol_cgs)
    Rv = np.power(Mh * 3. / rho_v / 4. / np.pi, 1/3)

    Vv = np.sqrt(G_cgs * Mh / Rv)
    Tv = 0.6 * mp_cgs * Vv**2 / 2. / kb_cgs
    Th = np.maximum(Tv, Th_lim)

    mc = np.log(1 + c) - c / (1 + c)
    dens_hv = (c**2) / (3. * mc * ((c + 1)**2)) * rho_v * fb * fh
    nH_h = X * dens_hv / mp_cgs
    nHe_h = (1. - X) * dens_hv / (4. * mp_cgs)
    ntot_h = 2. * nH_h + 3. * nHe_h                   # fully ionised H and He
    P_h = ntot_h * kb_cgs * Th
    return Th, nH_h, P_h, Rv, Vv, c


def halo_param_Rv(Mh, z=2, fh=0.3, Z=0.1):
    """
    Gas at the virial radius of a halo of mass Mh [g] at redshift z.
    Returns T_c, T_h [K], n_H,c [cm^-3] (cold gas in pressure equilibrium with the hot gas,
    metallicity Z [Z_sun]), R_v [cm], V_v [cm s^-1] and the NFW concentration c.
    fh: fraction of the halo baryons in the hot phase.
    """
    from astromultiphase.physics.cooling_utils import PT_eq

    Th, _, P_h, Rv, Vv, c = hot_gas_Rv(Mh, z=z, fh=fh)
    Tc, nHc = PT_eq(P_h, X=X, z=z, Z=Z)
    return Tc, Th, nHc, Rv, Vv, c


def cgm_profiles(M_h, z, r_over_Rv, fh=0.3, Z=0.1):
    """
    Hot- and cold-gas properties at r = r_over_Rv * R_v in a halo of mass M_h [g]
    at redshift z.

    Hot gas: Komatsu & Seljak (2001) polytrope, P_hot propto rho_hot^gamma_p, normalised
    at R_v (hot_gas_Rv), so that with y = rho_hot / rho_hot,0
        n_hot(r) = n_hot(R_v) (y/y_Rv),
        T_hot(r) = T_hot(R_v) (y/y_Rv)^(gamma_p - 1),
        P_hot(r) = P_hot(R_v) (y/y_Rv)^gamma_p.
    Cold gas: in thermal (CLOUDY radiative equilibrium) and pressure equilibrium with
    the hot gas at each radius, (T_c, n_H,c) = PT_eq(P_hot(r)).
    Shear velocity: free fall from R_v in the NFW potential.
    fh: fraction of the halo baryons in the hot phase; Z: metallicity [Z_sun].
    Returns a dict (cgs): nH_c, T_c, nH_h, T_h, P_h, Chi, v_sh, Mach, cs_hot, R_v.
    """
    from astromultiphase.physics.cooling_utils import PT_eq

    T_h_Rv, nH_h_Rv, P_h_Rv, R_v, V_v, c = hot_gas_Rv(M_h, z=z, fh=fh)
    x = r_over_Rv * c                                 # r / r_s
    m_c = np.log(1 + c) - c / (1 + c)

    # Hot-gas profile, Komatsu & Seljak (2001), see also Ledos et al. (2024)
    gamma_p = 1.15 + 0.01 * (c - 6.5)
    eta = 0.00676 * (c - 6.5)**2 + 0.206 * (c - 6.5) + 2.48

    def y_gas(x_):
        return (1. + 3. / eta / gamma_p * (gamma_p - 1.) * c / m_c
                * (np.log(1 + x_) / x_ - 1.))**(1. / (gamma_p - 1.))

    y_ratio = y_gas(x) / y_gas(c)                     # rho_hot(r) / rho_hot(R_v)
    nH_h = nH_h_Rv * y_ratio
    T_h = T_h_Rv * y_ratio**(gamma_p - 1.)
    P_h = P_h_Rv * y_ratio**gamma_p
    cs_hot = np.sqrt(kb_cgs * T_h / (0.6 * mp_cgs))   # hot-phase sound speed (mu = 0.6)

    # Cold gas in thermal and pressure equilibrium with the local hot gas
    T_c, nH_c = PT_eq(P_h, X=X, z=z, Z=Z)

    # Free-fall velocity from R_v
    phi_fac = G_cgs * M_h / m_c / (R_v / c)
    v_sh = np.sqrt(np.abs(V_v**2 - 2. * phi_fac * (np.log(1 + c) / c - np.log(1 + x) / x)))

    # Density contrast, both phases fully ionised (same mean molecular weight)
    Chi = T_h / T_c
    return dict(nH_c=nH_c, T_c=T_c, nH_h=nH_h, T_h=T_h, P_h=P_h, Chi=Chi,
                v_sh=v_sh, Mach=v_sh / cs_hot, cs_hot=cs_hot, R_v=R_v)
