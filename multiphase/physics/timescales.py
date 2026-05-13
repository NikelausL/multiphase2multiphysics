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
        Lnet_mix[:, i] = cool.interpolate_Lnet(lT, lnH_mix[:,i], Z="cgm")
        Lnet_mix[:, i] = -Lnet_mix[:, i] * n[:,i]**2 #/ (nH[:,i]**2)

    e_0 = T * n * cst.kb_cgs / (cst.gamma_cgs - 1.)
    return e_0 / Lnet_mix