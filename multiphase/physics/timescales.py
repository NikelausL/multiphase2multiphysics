import numpy as np
import inspect
from dataclasses import dataclass
from typing import Callable, Tuple

from .microphysics import alpha_H, diffusion_coefficient, sigma_pp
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
def t_KH(cs, L_c, cfg, *,k=10):
    """
    Kelvin-Helmholtz time [cgs]
    inputs:
        - cs : sound speed in the phase gas
        - L_c: cold gas characteristic scale
        - k: fiducial wave number of the instability
        - cfg.Mach: flow Mach number        
    outputs:
        - Kelvin-Helmholtz time
    """
    return L_c / (cfg.Mach * cs * k)

@register_timescale("t_sh", phases=("hot",))
def t_sh(cs, L_c, Chi, cfg):
    """
    Shearing time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - cfg.Mach: flow Mach number        
    outputs:
        - shearing time
    """
    
    Mtot = cfg.Mach*np.sqrt(Chi)/(np.sqrt(Chi)+1)
    alpha = 0.21*(0.8*np.exp(-3*Mtot)+0.2)    
    return L_c/(cfg.Mach * cs)/alpha


@register_timescale("t_adv", phases=("hot",))
def t_adv(cs, L_c, cfg):
    """
    Dynamical time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - cfg.Mach: flow Mach number        
    outputs:
        - advection time
    """
    
    return L_c / (cfg.Mach * cs)

# ========================================================================================
# Thermal conduction timescales
# ========================================================================================
@register_timescale("t_cond", phases=("cold","mix",))
def t_cond(rho, T, L_c, Chi, m0, cfg, phase_name):
    """
    Conduction times [cgs]
    inputs:
        - rho : phase gas density
        - T: phase gas temperature
        - L: cold gas characteristic scale
        - Chi: temperature ratio Chi
        - cfg.eps_cond: efficiency factor of the Spitzer conductivity  
        - cfg.Phase_ion_frac: ionisation fraction          
    outputs:
        - conduction time for the phase gas 
    """
    t_L = np.zeros_like(rho)
    kappa_0 = 0.96 * (cst.kb_cgs**(7/2)) / (np.sqrt(cst.me_cgs)*37 *(cst.e_cgs**4))
    kappa_0 = cst.s_spitzer_cgs
    if phase_name == "cold": 
        rho_mix = rho / np.sqrt(Chi)
        T_mix = T * np.sqrt(Chi)
        #Tcond = 0.5*(T*Chi+T*Chi)
        conductivity = kappa_0*(cst.gamma_cgs-1)*(T_mix**2.5)*m0 / (rho_mix*cst.kb_cgs) * cfg.eps_cond
        t_L = L_c**2 / conductivity
    elif phase_name == "mix":
        conductivity = kappa_0*(cst.gamma_cgs-1)*(T**2.5)*m0 / (rho*cst.kb_cgs) * cfg.eps_cond
        t_L =  (L_c*0.1)**2 / conductivity
    return t_L#* cfg.Phase_ion_frac[phase_name]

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
def t_amb(B,rho,L_c):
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
    gam_i = sig_i / (2.*cst.mp_cgs)
    eta_A = B*B/cst.mu0_cgs / (rho*dumb_factor*rho)/gam_i
    return np.square(L_c) / dumb_factor / eta_A

@register_timescale("t_visMHD", phases=("cold","mix","hot"))
def t_visMHD(T,rho,nH,L_c,m0,cfg,phase_name):
    """
    MHD fluid viscous time in the phase [cgs] from Hopkins et al. (2020)
    inputs:
        - T: phase temperature
        - rho : phase gas density
        - nH : phase hydrogen number density
        - L: cold gas characteristic scale 
        - m0: mean atomic mass
        - cfg.X: hydrogen mass fraction   
        - cfg.eps: efficiency factor of the Spitzer conductivity 
        - cfg.Phase_ion_frac: ionisation fraction    
    outputs:
        - MHD fluid viscous time in the phase 
    """        
    nHe = (1-cfg.X)*nH/4/cfg.X
    dumb_factor = 1e10 # needed to avoid values below machine accuracy for intermediate calculation
    nu = (0.406*np.sqrt(m0)*np.power(cst.kb_cgs*T,5/2)
      /( np.power((nH+2*nHe)/(nH+nHe)*cst.e_cgs,4)*37) )
    eta_MHD = nu / dumb_factor / rho * cfg.eps_cond * cfg.Phase_ion_frac[phase_name]
    return np.square(L_c) / dumb_factor / eta_MHD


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
        - cfg.Fq: ionising photon flux [cm2 s^-1]
        - type_rec: recombination assumption (case A or B) 
    outputs:
        - eta
    """    
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    t_rec = 1./nH/alpha    
    tI = 2*L_c *nH/cfg.Fq
    
    return tI / t_rec

@register_timescale("eta_i", phases=("cold",))
def eta_i(nH,T,cfg,L_c,type_rec='B'):
    """
    RHD cold ionised parameter [-]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - L_c: cold gas characteristic scale 
        - cfg.Fq: ionising photon flux [cm2 s^-1]
        - type_rec: recombination assumption (case A or B) 
    outputs:
        - eta_i
    """    
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    t_rec = 1./nH/alpha
    delta2 = np.square(Ti_ / T)
    delta2[delta2<1] = 1.
    
    tI = 2*L_c *nH/cfg.Fq
    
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
        Lnet_mix[:, i] = cool.interpolate_Lnet(lT, lnH_mix[:,i], Z="cgm")
        Lnet_mix[:, i] = -Lnet_mix[:, i] * n[:,i]**2 #/ (nH[:,i]**2)

    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    return e_0 / Lnet_mix

# ========================================================================================
# Cosmic-Rays physics
# ========================================================================================
@register_timescale("t_Dnp", phases=("cold","mix",))
def t_Dnp(B,L_c,cfg):
    """
    Diffusion time of non thermal proton:
        - B : magnetic field in the gas
        - E :Cosmic rays peak energy
        - L : characteristic length
    outputs:
        - Diffusion time of non thermal proton in s
    """
    E = cfg.E_CR_eV * cst.eV_cgs
    return L_c**2 / diffusion_coefficient(B,E)

@register_timescale("t_pp", phases=("cold","mix",))
def t_pp(n,cfg):
    """
    Collision timescale of non-thermal protons:
        - E :Cosmic rays peak energy
        - n : hydrogen number density of the gas
    outputs:
        - proton-pion decay time in s
    """    
    E = cfg.E_CR_eV * cst.eV_cgs
    return 1.0/(n*sigma_pp(E)*cst.c_light_cgs)


@register_timescale("t_heat_pp", phases=("cold","mix",))
def t_heat_pp(n, T, cfg):
    """
    Heating from non-thermal p+ collision [cgs] from Schlickeiser 2002 (Cosmic Rays Astrophysics)
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - E :Cosmic rays peak energy
    outputs:
        - Heating from non-thermal p+ to Pions decay
    """    
    n_cr = cfg.n_CR
    E = cfg.E_CR_eV * cst.eV_cgs
    
    gamma_N = E / cst.mp_cgs / (cst.c_light_cgs**2) -1
    H = 1
    if gamma_N - 1.3 <= 0: H =0.
    
    Q_had = 4.9*cst.mpion_cgs * (cst.c_light_cgs**3) * n * n_cr * H *sigma_pp(E) * gamma_N
    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    
    return e_0 / Q_had

@register_timescale("t_heat_stream", phases=("cold","mix",))
def t_heat_stream(n, T, phase_name, L_c, B, cfg):
    """
    Heating from streaming [cgs]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - Chi: temperature ratio Chi
        - E :Cosmic rays peak energy
        - X : hydrogen mass fraction
        - B : magnetic field in the gas
        - L : characteristic length
    outputs:
        - Heating from streaming in the phase
    """
    n_cr = cfg.n_CR
    E = cfg.E_CR_eV * cst.eV_cgs
    
    L_c_here = L_c.copy()
    if phase_name=="mix": L_c_here *= 0.1
    
    #Q_stream = 5.2e-28 * (E_cr/eV) * (n_cr/cm-3) *(B/muG) 
    # * (n_gas/1e-2 cm-2)^{-1/2} * (L_scale/kpc)^-1 [in erg cm-3 s-1]
    Q_stream = 5.2e-28 * (E/cst.eV_cgs) * n_cr * (B/1e-6) * ((n/1e-2)**-0.5) / (L_c_here/cst.kpc_cgs)

    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    return e_0 / Q_stream


@register_timescale("t_heat_coulomb", phases=("cold","mix",))
def t_heat_coulomb(n, T, cfg):
    """
    Heating from streaming [cgs]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - Chi: temperature ratio Chi
        - E :Cosmic rays peak energy
        - X : hydrogen mass fraction
        - B : magnetic field in the gas
        - L : characteristic length
    outputs:
        - Heating from streaming in the phase
    """
    n_cr = cfg.n_CR
    E = cfg.E_CR_eV * cst.eV_cgs
    
    gamma_N = E / cst.mp_cgs / (cst.c_light_cgs**2) -1    
    
    
    Beta = np.sqrt(1-(gamma_N**2))
    Beta_e = np.sqrt(2*cst.kb_cgs*T/cst.me_cgs/(cst.c_light_cgs**2))
    
    Q_Coulomb = 3.1*1e-7 * n* (Beta**2) / (Beta**3 +(1.1*Beta_e)**3)* cst.eV_cgs * n_cr
    
    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    return e_0 / Q_Coulomb

