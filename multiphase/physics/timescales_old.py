import numpy as np
from .thermodynamics import dens 
from .microphysics import alpha_H
from . import constants as cst
from . import cooling_utils as cool

# ========================================================================================
# Dynamical timescales
# ========================================================================================

def t_sc(cs_c, L, Chi):
    """
    Sound crossing times [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - Chi: temperature ratio Chi
    outputs:
        - cold sound speed crossing time
        - hot sound speed crossing time
    """
    return L / cs_c, L / (cs_c * np.sqrt(Chi))

def t_KH(cs_c, L, Chi, *,k=10, Mach=1.):
    """
    Kelvin-Helmholtz time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - Chi: temperature ratio Chi
        - k: fiducial wave number of the instability
        - Mach: flow Mach number        
    outputs:
        - Kelvin-Helmholtz time
    """
    return np.sqrt(Chi) / (Mach * np.sqrt(Chi) * cs_c) * L / k

def t_sh(cs_c, L, Chi, *, Mach=1.):
    """
    Shearing time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - Chi: temperature ratio Chi
        - Mach: flow Mach number        
    outputs:
        - shearing time
    """
    return L / (Mach * np.sqrt(Chi) * cs_c)

# ========================================================================================
# Thermal conduction timescales
# ========================================================================================

def t_conds(rho_c, T_c, L, Chi, eps=0.01):
    """
    Conduction times [cgs]
    inputs:
        - rho_c : cold gas density
        - T_c: cold gas temperature
        - L: cold gas characteristic scale
        - Chi: temperature ratio Chi
        - eps: efficiency factor of the Spitzer conductivity        
    outputs:
        - conduction time for the cold gas structure
        - conduction time for the mixing layer with assumed size of 10% of L
    """
    rho_mix = rho_c / np.sqrt(Chi)
    T_mix = T_c * np.sqrt(Chi)
    kappa_0 = cst.s_spitzer_cgs * eps
    t_L = rho_mix * L**2 / kappa_0 / T_mix**2.5
    t_mix = t_L * 0.01
    return t_L, t_mix

# ========================================================================================
# Non-ideal MHD timescales 
# ========================================================================================

def t_alven(L,nH,Chi,T_c,X=0.76):
    """
    Alfven time in the mixing layer [cgs]
    inputs:
        - L: cold gas characteristic scale
        - nH : cold gas hydrogen number density
        - Chi: temperature ratio Chi
        - T_c: cold gas temperature
        - X: hydrogen mass fraction       
    outputs:
        - amplified B field in the mixing layer assuming beta=1
        - Alfven time
    """    
    nHe = (1-X)*nH/4/X
    n = nH+nHe
    P = n*cst.kb_cgs*T_c
    B_mix = np.sqrt(2.0*P*cst.mu0_cgs)  
    rho_mix = dens(nH,X) / np.sqrt(Chi)
    
    va_mix = B_mix / np.sqrt(cst.mu0_cgs*rho_mix)
    ta_mix = 0.1*L / va_mix
    return B_mix, ta_mix

def t_amb(B,rho,L):
    """
    Ambipolar time in the cold phase [cgs]
    inputs:
        - B: magnetic field in the cold gas
        - rho : cold gas density
        - L: cold gas characteristic scale      
    outputs:
        - Ambipolar time in the cold phase
    """    
    dumb_factor = 1e15 # needed to avoid values below machine accuracy
    sig_i = 1.3*(1e-9)
    gam_i = sig_i / (2.*cst.mp_cgs)
    eta_A = B*B/cst.mu0_cgs / (rho*dumb_factor*rho)/gam_i
    return np.square(L) / dumb_factor / eta_A

def t_visMHD(T_c,nH_c,L,Chi,X=0.76,eps=0.01):
    """
    MHD fluid viscous time in the hot phase [cgs]
    inputs:
        - T_c: cold gas temperature
        - nH_c : cold gas hydrogen number density
        - L: cold gas characteristic scale 
        - Chi: temperature ratio Chi
        - X: hydrogen mass fraction   
        - eps: efficiency factor of the Spitzer conductivity     
    outputs:
        - MHD fluid viscous time in the hot phase 
    """    
    T_h = T_c*Chi
    nH_h = nH_c / Chi
    nHe_h = (1-X)*nH_h/4/X
    rho_h = dens(nH_h,X)
    mu = 0.6
    dumb_factor = 1e10 # needed to avoid values below machine accuracy for intermediate calculation
    nu = (0.406*np.sqrt(mu*cst.mp_cgs)*np.power(cst.kb_cgs*T_h,5/2)
      /( np.power((nH_h+4*nHe_h)/(nH_h+nHe_h)*cst.e_cgs,4)*37) )
    eta_MHD = nu / dumb_factor / rho_h * eps
    return np.square(L) / dumb_factor / eta_MHD


# ========================================================================================
# Radiation transport dimensionless numbers
# ========================================================================================
def eta0(nH,T,L,Fq=1e9,type_rec='B'):
    """
    MHD fluid viscous time in the hot phase [cgs]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - L: cold gas characteristic scale 
        - Fq: ionising photon flux [cm2 s^-1]
        - type_rec: recombination assumption (case A or B) 
    outputs:
        - eta
        - eta*delta^-2
        - tI (ionisation front crossing time)
    """    
    Ti_ = 10**4.6
    alpha = alpha_H(Ti_,type_rec=type_rec)
    
    t_rec = 1./nH/alpha
    delta2 = np.square(Ti_ / T)
    delta2[delta2<1] = 1.
    
    tI = 2*L *nH/Fq
    eta = tI / t_rec
    eta_i = eta / delta2
    return eta, eta_i, tI

# ========================================================================================
# Radiative cooling times
# ========================================================================================
def get_tcoolmix(nH, T, Chi):
    """
    Cooling time in the mixing layer [cgs]
    inputs:
        - nH : cold gas hydrogen number density
        - T: cold gas temperature
        - Chi: temperature ratio Chi
    outputs:
        - Cooling time in the mixing layer
    """    
    lTmix = np.log10(np.sqrt(Chi) * T)
    nH_mix = nH / np.sqrt(Chi)
    lnH_mix = np.log10(nH_mix)
    Nnh = len(nH[:,0])
    NT = len(T[0,:])
    Lnet_mix = np.empty((Nnh, NT))

    for i in range(NT):
        lT = lTmix[:,i]
        Lnet_mix[:, i] = cool.interpolate_Lnet(lT, lnH_mix[:,i], Z="cgm")
        Lnet_mix[:, i] = -Lnet_mix[:, i] * nH_mix[:,i]**2

    e_0 = T * nH * cst.kb_cgs / (cst.gamma_cgs - 1.)
    return e_0 / Lnet_mix