import numpy as np
import inspect
from dataclasses import dataclass
from typing import Callable, Tuple

from .microphysics import alpha_H, diffusion_coefficient, sigma_pp, Coulomb_log
from . import constants as cst
from . import cooling_utils as cool


# ==========================================================
# Registry
# ==========================================================
TIMESCALE_REGISTRY = {}

@dataclass
class Timescale:
    name: str
    func: Callable
    phases: Tuple[str, ...] = ("cold", "hot", "mix")

    def compute(self, context):
        """Call function with compatible arguments only."""
        sig = inspect.signature(self.func)
        kwargs = {k: v for k, v in context.items() if k in sig.parameters}
        return self.func(**kwargs)

def register_timescale(name, phases=("cold", "hot", "mix")):
    def decorator(func):
        TIMESCALE_REGISTRY[name] = Timescale(
            name=name,
            func=func,
            phases=phases
        )
        return func
    return decorator


# ==========================================================
# Dynamical timescales
# ==========================================================
@register_timescale("t_sc", phases=("cold","hot"))
def t_sc(cs, L_c):
    """
    Sound crossing times [cgs]
    inputs:
        - cs : sound speed in the phase gas
        - L_c: cold gas characteristic scale
    outputs:
        - sound speed crossing time
    """
    return L_c / cs

@register_timescale("t_KH", phases=("hot",))
def t_KH(cs, L_c, Mach, cfg, *,k=10):
    """
    Kelvin-Helmholtz time [cgs]
    inputs:
        - cs : sound speed in the phase gas
        - L_c: cold gas characteristic scale
        - k: fiducial wave number of the instability
        - Mach: flow Mach number        
    outputs:
        - Kelvin-Helmholtz time
    """
    return L_c / (Mach * cs * k)

@register_timescale("t_sh", phases=("hot",))
def t_sh(cs, L_c, Chi, Mach, cfg):
    """
    Shearing time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - Mach: flow Mach number        
    outputs:
        - shearing time
    """
    
    Mtot = Mach*np.sqrt(Chi)/(np.sqrt(Chi)+1)
    alpha = 0.21*(0.8*np.exp(-3*Mtot)+0.2)    
    return L_c/(Mach * cs)/alpha


@register_timescale("t_adv", phases=("hot",))
def t_adv(cs, L_c, Mach, cfg):
    """
    Dynamical time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - Mach: flow Mach number        
    outputs:
        - advection time
    """
    
    return L_c / (Mach * cs)

# ========================================================================================
# Thermal conduction timescales
# ========================================================================================
@register_timescale("t_cond", phases=("cold","mix",))
def t_cond(rho,nH,n, T, L_c, Chi, m0, cfg, phase_name):
    """
    Conduction times [cgs]
    inputs:
        - rho : phase gas density
        - T: phase gas temperature
        - L: cold gas characteristic scale
        - Chi: temperature ratio Chi
        - cfg.get('eps_cond'): efficiency factor of the Spitzer conductivity  
        - cfg.Phase_ion_frac: ionisation fraction          
    outputs:
        - conduction time for the phase gas 
    """    
    t_L = np.zeros_like(rho)
    
    if phase_name == "cold": 
        rho_mix = rho / np.sqrt(Chi)
        T_mix = T * np.sqrt(Chi)
        nH_mix = nH/ np.sqrt(Chi)
        L_scale = L_c.copy()
    elif phase_name == "mix":        
        rho_mix = rho.copy()
        T_mix = T.copy()
        nH_mix = nH.copy()
        L_scale = 0.1*L_c    
    nHe_mix = (1-cfg.X)*nH_mix/4/cfg.X
    m0_mix = rho_mix / (2.*nH_mix+3.*nHe_mix)
    n_mix = rho_mix / m0_mix
    lnLC = Coulomb_log(T_mix,n_mix)
    ratio = (1-cfg.X)/4/cfg.X
    
    # assumes mixing layer fully ionised
    Z= (1+2*ratio)/(1+ratio)
    
    kappa_0 = 3.16*3/4 * (cst.kb_cgs**(7/2)) / (Z*np.sqrt(2*np.pi*cst.me_cgs)*lnLC *(cst.e_cgs**4))
    conductivity = kappa_0*(cst.gamma_cgs-1)*(T_mix**2.5)*m0 / (rho_mix*cst.kb_cgs) * cfg.get('eps_cond')
    t_L =  (L_scale**2) / conductivity
    
    return t_L

# ========================================================================================
# Non-ideal MHD timescales 
# ========================================================================================
@register_timescale("t_alfven", phases=("cold","mix","hot"))
def t_alfven(L_c,B,rho):
    """
    Alfven time in the phase [cgs]
    inputs:
        - L: cold gas characteristic scale
        - B : phase magnetic field
        - dens: phase gas density     
    outputs:
        - phase Alfven time
    """    
    va = B / np.sqrt(cst.mu0_cgs*rho)
    return L_c / va

@register_timescale("t_amb", phases=("cold","mix","hot"))
def t_amb(B,rho,nH,L_c,cfg):
    """
    Ambipolar time in the phase [cgs]
    inputs:
        - B: magnetic field in the phase
        - rho : phase gas density
        - L: cold gas characteristic scale      
    outputs:
        - Ambipolar time in the  phase
    """    
    dumb_factor = 1e15 # needed to avoid values below machine accuracy
    sig_i = 1.3*(1e-9)
    nHe = (1-cfg.X)*nH/4/cfg.X
    m_all = cst.mp_cgs*nH + cst.mp_cgs*4*nHe
    gam_i = sig_i / m_all
    eta_A = B*B/cst.mu0_cgs / (rho*dumb_factor*rho)/gam_i
    return np.square(L_c) / dumb_factor / eta_A

@register_timescale("t_visMHD", phases=("cold","mix","hot"))
def t_visMHD(n,T,rho,nH,L_c,m0,Chi,cfg,phase_name):
    """
    ref: Hopkins P. F., MNRAS, 492, 3465, 2020. doi:10.1093/mnras/stz3321.
    MHD fluid viscous time in the phase [cgs]
    inputs:
        - T: phase temperature
        - rho : phase gas density
        - nH : phase hydrogen number density
        - L: cold gas characteristic scale 
        - m0: mean atomic mass
        - cfg.X: hydrogen mass fraction   
        - cfg.get('eps_cond'): efficiency factor of the Spitzer conductivity 
        - cfg.Phase_ion_frac: ionisation fraction    
    outputs:
        - MHD fluid viscous time in the phase 
    """
    dumb_factor = 1e10 # needed to avoid values below machine accuracy for intermediate calculation
    
    lnLC = Coulomb_log(T,n)
    nHe = (1-cfg.X)*nH/4/cfg.X
    ni = nH + nHe
    ne = np.clip(n-ni,0.,n)
    
    mi = cst.mp_cgs*(nH+4.*nHe)/ni
    lnLC = Coulomb_log(T,n)
    
    Z= ne/ni
    
    nu_0 = 2.88*(cst.kb_cgs**(5/2)) * np.sqrt(mi) / (np.sqrt(np.pi)*lnLC *((Z*cst.e_cgs)**4))
    nu_kin = nu_0 / rho*(T**2.5) / dumb_factor * cfg.get('eps_cond')
    
    return np.square(L_c) / dumb_factor / nu_kin

# ========================================================================================
# Radiation transport dimensionless numbers
# ========================================================================================
@register_timescale("eta", phases=("cold",))
def eta(nH,T,cfg,L_c,type_rec='B'):
    """
    RHD cold neutral parameter [-]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - L_c: cold gas characteristic scale 
        - cfg.get('Fq'): ionising photon flux [cm2 s^-1]
        - type_rec: recombination assumption (case A or B) 
    outputs:
        - eta
    """    
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    t_rec = 1./nH/alpha    
    tI = 2*L_c *nH/cfg.get('Fq')
    
    return tI / t_rec

@register_timescale("eta_i", phases=("cold",))
def eta_i(nH,T,cfg,L_c,type_rec='B'):
    """
    RHD cold ionised parameter [-]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - L_c: cold gas characteristic scale 
        - cfg.get('Fq'): ionising photon flux [cm2 s^-1]
        - type_rec: recombination assumption (case A or B) 
    outputs:
        - eta_i
    """    
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    t_rec = 1./nH/alpha
    delta2 = np.square(Ti_ / T)
    delta2[delta2<1] = 1.
    
    tI = 2*L_c *nH/cfg.get('Fq')
    
    return tI / t_rec / delta2

# ========================================================================================
# Radiative cooling times
# ========================================================================================
@register_timescale("t_cool", phases=("mix",))
def t_cool(n, nH, T, m0):
    """
    Cooling time in the mixing layer [cgs]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
    outputs:
        - Cooling time in the mixing layer
    """    
    lTmix = np.log10(T)
    lnH_mix = np.log10(nH)
    Nnh = len(nH[:,0])
    NT = len(T[0,:])
    Lnet_mix = np.empty((Nnh, NT))

    for i in range(NT):
        lT = lTmix[:,i]
        Lnet_mix[:, i] = cool.interpolate_Lnet(lT, lnH_mix[:,i])
        Lnet_mix[:, i] = -Lnet_mix[:, i] * n[:,i]**2 #/ (nH[:,i]**2)

    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    return e_0 / Lnet_mix
 
# ========================================================================================
# Cosmic Ray heating timescales
# ========================================================================================

@register_timescale("t_heat_pp", phases=("cold", "mix"))
def t_heat_pp(T, n, cfg):
    """
    Hadronic (pp) heating timescale [cgs]
    
    Timescale for CR protons to heat the gas via hadronic collisions.
    Compares the thermal energy content to the hadronic heating rate.
    
    inputs:
        - nH: hydrogen number density [cm^-3]
        - T: gas temperature [K]
        - n: total gas number density [cm^-3]
        - E_CR_eV: CR proton energy [eV]
        - U_CR: CR energy density [eV cm^-3]
    outputs:
        - pp heating timescale [s]
    
    Physics from CR_heating_profile.py:
        Q_had = f_heat * E_CR * n_CR / t_pp
        t_heat_pp = e_thermal / Q_had
    """
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
    sig_pp = sigma_pp(E_CR_cgs)
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # pp collision rate per CR proton
    rate_pp = n * sig_pp * cst.c_light_cgs
    
    # Approximate heating fraction (inelasticity minus escaping secondaries)
    # From Kafexhiu parameterization: κ ≈ 0.5 at high energy
    # f_heat ≈ 0.1-0.2 after subtracting gamma, e±, neutrinos
    f_heat = 0.1998  # Value I obatin from careful microphysics treatement (as set-out in the paper)
    
    # Heating rate per unit volume
    Q_had = f_heat * cfg.get('U_CR')* cst.eV_cgs * rate_pp
    
    t_heat = e_thermal / Q_had
    
    return t_heat
 
@register_timescale("t_Dnp", phases=("cold", "mix"))
def t_Dnp(L_c, B, cfg):
    """
    CR proton diffusion timescale [cgs]
    
    Characteristic time for CR protons to diffuse across the 
    cold cloud length scale.
    
    inputs:
        - L_c: characteristic length scale [cm]
        - B: magnetic field strength [G]
        - cfg.E_CR_eV: CR proton energy [eV]
    outputs:
        - CR diffusion timescale [s]
    
    Physics: t_diff = L^2 / D(E, B)
    Uses diffusion coefficient from microphysics.py
    """
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
    
    # Get energy-dependent diffusion coefficient
    D_cr = diffusion_coefficient(B, E_CR_cgs)
    
    # Diffusion timescale
    t_diff = L_c**2 / D_cr
    
    return t_diff
 
 
@register_timescale("t_heat_stream", phases=("cold", "mix"))
def t_heat_stream(T, n, rho, L_c, B, cfg):
    """
    CR streaming heating timescale [cgs]
    
    Timescale for CR streaming to heat the gas.
    Streaming heating rate: Q_stream = -v_A · ∇P_CR
    
    inputs:
        - T: gas temperature [K]
        - n: total number density [cm^-3]
        - rho: gas mass density [g.cm^-3]
        - L_c: characteristic length scale [cm]
        - B: magnetic field strength [G]
        - U_CR: CR energy density [eV cm^-3]
        - E_CR_eV  CR proton energy [eV]
    outputs:
        - streaming heating timescale [s]
    
    Physics from CR_heating_profile.py:
        Q_stream = |v_A · ∇P_cr|
        P_CR ≈ (gamma_CR - 1) * U_CR
        ∇P_CR ~ P_CR / L_c
    """    
    # Alfvén speed
    v_A = B / np.sqrt(cst.mu0_cgs * rho)
    
    # CR pressure (approximate)
    gamma_CR = 4.0 / 3.0  # relativistic CR adiabatic index
    U_CR = cfg.get('U_CR') * cst.eV_cgs # CR energy density
    P_CR = (gamma_CR - 1.0) * U_CR
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # Streaming heating rate (approximate gradient as P_CR / L_c)
    Q_stream = v_A * P_CR / L_c
    
    t_stream = e_thermal / Q_stream
    
    return t_stream


@register_timescale("t_heat_coul_p", phases=("cold", "mix"))
def t_heat_coul_p(n, ne, T, cfg):
    """
    Proton Coulomb HEATING timescale [cgs]
    
    Timescale for CR proton Coulomb losses to heat the thermal gas.
    
    inputs:
        - n: total gas number density [cm^-3]
        - ne: thermal electron number density [cm^-3]
        - T: gas temperature [K]
        - n: total number density [cm^-3]
        - cfg.E_CR_eV: CR proton energy [eV]
        - U_CR: CR energy density [eV cm^-3]
    outputs:
        - Coulomb heating timescale [s]
    
    Physics:
        Q_coul = n_CR * |dE/dt|_coul
        t_heat = e_thermal / Q_coul
    """
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
        
    # Coulomb logarithm
    ln_Lambda = Coulomb_log(T,n) #30.0 #Coulomb logarithm approximate value
    
    # Proton kinematics
    E_rest_p = cst.mp_cgs * cst.c_light_cgs**2
    gamma_p = 1.0 + E_CR_cgs / E_rest_p
    beta_p = np.sqrt(1.0 - 1.0 / gamma_p**2)
    v_p = beta_p * cst.c_light_cgs
    
    # Coulomb energy loss rate per proton
    coeff = 4.0 * np.pi * cst.e_cgs**4 * ln_Lambda / cst.me_cgs
    dE_dt = coeff * ne / v_p
        
    # Heating rate = CR density × energy loss rate
    Q_coul = cfg.get('U_CR')/cfg.get('E_CR_eV') * dE_dt
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # Heating timescale
    t_heat = e_thermal / Q_coul
    
    # ================================
    #  Check (Ellis version with CR dependent Coulomb log)
    
    # Proton kinetic energy -> gamma, beta
    E_erg = cfg.get('E_CR_eV') * cst.eV_cgs
    gamma = 1.0 + (E_erg / (cst.mp_cgs * cst.c_light_cgs**2))    # dimensionless quantity
        
    beta2 = 1.0 - 1.0 / gamma**2
    
    beta2_val = np.clip(beta2, 1e-8,1.0)          # dimensionless
    beta = np.sqrt(beta2_val)
    
    # Plasma frequency ω_pl = sqrt(4π e^2 ne / me)
    omega_pl = np.sqrt(4.0 * np.pi * cst.e_cgs**2 * ne / cst.me_cgs)  # [1/s]
    
    # Coulomb logarithm A_p
    # numerator and denominator are energies -> ratio is dimensionless
    num = 2.0 * gamma * cst.me_cgs * cst.c_light_cgs**2 * beta2_val
    den = cst.h_cgs / 2. / np.pi * omega_pl
    arg = (num / den)
        
    A_p = np.log(arg) - 0.5 * beta2_val
    
    # b_coul,p = (3 σ_T n_e m_e c^3 / 2β) A_p [erg/s]
    sigma_T = 6.6524*1e-25#1.97*1e-31
    prefac = 3.0 * sigma_T * ne * cst.me_cgs * cst.c_light_cgs**3 / (2.0 * beta)
    b_coul = (prefac * A_p)
    
    Q_heat_p = cfg.get('U_CR')/cfg.get('E_CR_eV') * b_coul #* 1e4
    
    # Timescale t_coul = E / |dE/dt|
    #t_heat = e_thermal / Q_heat_p
        
    return t_heat
"""
@register_timescale("t_heat_coul_p", phases=("cold", "mix"))
def t_heat_coul_p(n, ne, T, cfg):  
    ""
    Coulomb cooling timescale for CR protons at radius rk (kpc).
    Implements (Jacob & Pfrommer-style) Coulomb loss rate:
    b_coul,p = (3 σ_T n_e m_e c^3 / (2 β)) * A_p
    with
    A_p = ln( 2 γ m_e c^2 β^2 / (ħ ω_pl) ) - β^2 / 2 ,
    where ω_pl^2 = 4π e^2 n_e / m_e and n_e is the electron number
    density corresponding to the local gas density.
    ""
        
    # Proton kinetic energy -> gamma, beta    
    E_CR_cgs = cfg.E_CR_eV * cst.eV_cgs
    E_rest_p = cst.mp_cgs * cst.c_light_cgs**2
    gamma_p = 1.0 + E_CR_cgs / E_rest_p
        
    
    beta_p = np.sqrt(1.0 - 1.0 / gamma_p**2)
    
    # Plasma frequency ω_pl = sqrt(4π e^2 ne / me)
    omega_pl = np.sqrt(4.0 * np.pi *cst.e_cgs**2 * ne / cst.me_cgs)  # [1/s]
    
    # Coulomb logarithm A_p
    # numerator and denominator are energies -> ratio is dimensionless
    num = 2.0 * gamma_p * cst.me_cgs * cst.c_light_cgs**2 * beta_p**2
    den = cst.h_cgs * omega_pl / (2*np.pi)
    arg = (num / den)
    
    A_p = np.log(arg) - 0.5 * beta_p**2
    
    print(rf'gamma_p = {gamma_p}')
    
    # b_coul,p = (3 σ_T n_e m_e c^3 / 2β) A_p [erg/s]
    sigma_T = 6.6524*1e-25#1.97*1e-31
    prefac = 3.0 * sigma_T * ne * cst.me_cgs * cst.c_light_cgs**3 / (2.0 * beta_p)
    b_coul = prefac * A_p
    
    # Heating rate = CR density × energy loss rate
    Q_coul = cfg.n_CR * b_coul
    
    # Thermal energy density
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    # Heating timescale
    t_heat = e_thermal / Q_coul
    
    return t_heat


def t_coul_p(E, rk):
    
    Coulomb cooling timescale for CR protons at radius rk (kpc).
    Implements (Jacob & Pfrommer-style) Coulomb loss rate:
    b_coul,p = (3 σ_T n_e m_e c^3 / (2 β)) * A_p
    with
    A_p = ln( 2 γ m_e c^2 β^2 / (ħ ω_pl) ) - β^2 / 2 ,
    where ω_pl^2 = 4π e^2 n_e / m_e and n_e is the electron number
    density corresponding to the local gas density.
    
    # Gas density and electron density
    rho_g = self.interp_density(rk) * (u.g / u.cm**3)
    # local gas density
    if (rho_g <= 0 * u.g/u.cm**3) or (not np.isfinite(rho_g.value)):
        return np.inf * u.s
    
    # ne ≈ 0.88 ρ / m_p (for X_H ≈ 0.76)
    n_e = 0.88 * (rho_g / const.m_p)      # [cm^-3]
    
    # Proton kinetic energy -> gamma, beta
    E_erg = E.to("erg")
    gamma = 1.0 + (E_erg / (const.m_p * const.c**2))    # dimensionless quantity
    gamma = gamma.decompose()
    
    # Guard against numerical issues at low energies
    if gamma.value <= 1.0:
        return np.inf * u.s
    
    beta2 = 1.0 - 1.0 / gamma**2
    
    beta2_val = np.clip(beta2.value, 1e-8,1.0)          # dimensionless
    beta = np.sqrt(beta2_val)
    
    # Plasma frequency ω_pl = sqrt(4π e^2 ne / me)
    omega_pl = np.sqrt(4.0 * np.pi * const.e.esu**2 * n_e / const.m_e)  # [1/s]
    
    # Coulomb logarithm A_p
    # numerator and denominator are energies -> ratio is dimensionless
    num = 2.0 * gamma.value * const.m_e * const.c**2 * beta2_val
    den = const.hbar * omega_pl
    arg = (num / den).decompose().value
    
    # Avoid non-physical values
    if (arg <= 1.0) or (not np.isfinite(arg)): 
        return np.inf * u.s
    
    A_p = np.log(arg) - 0.5 * beta2_val
    if A_p <= 0.0:
        return np.inf * u.s
    
    # b_coul,p = (3 σ_T n_e m_e c^3 / 2β) A_p [erg/s]
    prefac = 3.0 * const.sigma_T * n_e * const.m_e * const.c**3 / (2.0 * beta)
    b_coul = (prefac * A_p).to("erg/s")
    
    # Timescale t_coul = E / |dE/dt|
    t_coul = (E_erg / b_coul).to("s")

return t_coul
"""





@register_timescale("t_heat_coul_e", phases=("cold", "mix"))
def t_heat_coul_e(n, ne, T, cfg):
    """
    Electron Coulomb+ionization HEATING timescale [cgs]
    
    Combined timescale for CR electron energy losses (Coulomb + 
    ionization + bremsstrahlung) to heat the thermal gas.
    
    Note: Not all energy lost by electrons heats the gas:
    - Coulomb losses → mostly heating (Ignores ionization and bremsstrahlung)
    
    inputs:
        - n: total gas number density [cm^-3]
        - ne: thermal electron number density [cm^-3]
        - T: gas temperature [K]
        - n: total number density [cm^-3]
        - cfg.E_CR_eV: CR electron energy [eV]
        - U_CR: CR energy density [eV cm^-3]
    outputs:
        - electron heating timescale [s]
    """
    E_CR_cgs = cfg.get('E_CR_eV') * cst.eV_cgs
    
    ln_Lambda = Coulomb_log(T,n) #30.0 #Coulomb logarithm approximate value
    
    # Electron kinematics
    E_rest_e = cst.me_cgs * cst.c_light_cgs**2
    gamma_e = 1.0 + E_CR_cgs / E_rest_e
    beta_e = np.sqrt(1.0 - 1.0 / gamma_e**2)
    
    # Coulomb losses (all goes to heating)
    coeff_coul = 4.0 * np.pi * cst.e_cgs**4 * ln_Lambda / (cst.me_cgs * cst.c_light_cgs)
    dE_dt_coul = coeff_coul * ne * gamma_e / beta_e
    
    # Use same n_CR as proxy (user can adjust K_pe ratio in config)
    n_CR_e = cfg.get('U_CR')/cfg.get('E_CR_eV') *cfg.get('K_pe') #Electron to proton ratio to get number density of CR electrons
    
    Q_heat_e = n_CR_e * dE_dt_coul
    
    # Thermal energy
    e_thermal = n * cst.kb_cgs * T / (cst.gamma_cgs - 1.0)
    
    t_heat = e_thermal / Q_heat_e
    
    return t_heat
