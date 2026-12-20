import numpy as np
from . import constants as cst

def ntot(nH,X,x_ion):
    """Total particle density n_H + n_He + n_e [cm^-3], for ionisation fraction x_ion."""
    nHe = (1 - X) * nH / 4 / X
    ne = x_ion*nH + 2.*x_ion*nHe
    return ne + nHe + nH

def ne(nH,X,x_ion):
    """Electron density [cm^-3], for ionisation fraction x_ion."""
    nHe = (1 - X) * nH / 4 / X
    return x_ion*nH + 2.*x_ion*nHe

def dens(nH,X):
    """Mass density, n_H m_p / X [g cm^-3]."""
    return nH * cst.mp_cgs / X

def m0(nH,X,x_ion):
    """Mean particle mass, rho / n [g]."""
    n = ntot(nH,X,x_ion)
    rho = dens(nH,X)
    return rho/n

def cs(nH,T,X,x_ion):
    """Adiabatic sound speed, (gamma P / rho)^1/2 [cm s^-1]."""
    n = ntot(nH,X,x_ion)
    rho = dens(nH, X)
    return np.sqrt(cst.gamma_cgs * n * cst.kb_cgs * T / rho)

def pressure(nH,T,X,x_ion):
    """Thermal pressure, n k_B T [erg cm^-3]."""
    n = ntot(nH,X,x_ion)
    return n*cst.kb_cgs*T

def B(nH,T,X,x_ion,Beta_plasma):
    """Magnetic field [G] for a plasma beta Beta_plasma = P_th / P_mag."""
    Pth = pressure(nH,T,X,x_ion)
    Pmag = Pth / Beta_plasma
    return np.sqrt(2.*cst.mu0_cgs*Pmag) # in G

