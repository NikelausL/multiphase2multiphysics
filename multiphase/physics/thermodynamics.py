import numpy as np
from . import constants as cst

def ntot(nH,X,x_ion):
    nHe = (1 - X) * nH / 4 / X
    ne = x_ion*nH + 2.*x_ion*nHe
    return ne + nHe + nH

def ne(nH,X,x_ion):
    nHe = (1 - X) * nH / 4 / X
    return x_ion*nH + 2.*x_ion*nHe

def dens(nH,X):
    nHe = (1 - X) * nH / 4 / X
    return X * nH * cst.mp_cgs + (1 - X) * nHe * 4 * cst.mp_cgs

def m0(nH,X,x_ion):
    n = ntot(nH,X,x_ion)
    rho = dens(nH,X)
    return rho/n

def cs(nH,T,X,x_ion):
    n = ntot(nH,X,x_ion)
    rho = dens(nH, X)
    return np.sqrt(cst.gamma_cgs * n * cst.kb_cgs * T / rho)

def pressure(nH,T,X,x_ion):
    n = ntot(nH,X,x_ion)
    return n*cst.kb_cgs*T

def B(nH,T,X,x_ion,Beta_plasma):
    Pth = pressure(nH,T,X,x_ion)
    Pmag = Pth / Beta_plasma
    return np.sqrt(2.*cst.mu0_cgs*Pmag) # in G

