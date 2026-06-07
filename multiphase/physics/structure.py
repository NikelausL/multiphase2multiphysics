import numpy as np
from . import constants as cst
from .microphysics import Coulomb_log
#import constants as cst

def L_jeans(rho, cs):
    return cs / np.sqrt(cst.G_cgs * rho)

def L_Debye(nH, T, Chi,X=0.76):
    nHe = (1 - X) * nH / 4 / X
    n = nH + nHe
    return np.sqrt(cst.eps0_cgs*T/n*cst.kb_cgs)/cst.e_cgs

def L_mfp_MHD(nH, T, Chi,X=0.76):
    
    nHe = (1 - X) * nH / 4 / X
    n = nH + nHe
    m0 = nH*cst.mp_cgs/X/n
    vt = np.sqrt(2*T/m0*cst.kb_cgs)
    
    Lambda = 4*np.pi/3 * n *(L_Debye(nH, T, Chi,X=X)**3)
    Pi = np.sqrt(n*(cst.e_cgs**2)/cst.eps0_cgs/cst.me_cgs)
    
    nu = np.log(Lambda)/Lambda * Pi
    
    return Pi,L_Debye(nH, T, Chi,X=X),Lambda,vt / nu

def L_mfp(nH,T, Chi,X=0.76):
    nHe = (1 - X) * nH / 4 / X
    n = nH + nHe
    P = n * cst.kb_cgs* T
    return cst.kb_cgs*T*Chi / (np.sqrt(2)*np.pi*(cst.d_bohr_cgs**2) * P)

def L_mfpe(nH,T,X=0.76):
    nHe = (1 - X) * nH / 4 / X
    ni = nH + nHe
    ne = nH + 2.*nHe
    n = ni + ne
    lmbdCoul = Coulomb_log(T,n)
    lmfpe = (3/(4*np.sqrt(np.pi)) * np.square(cst.kb_cgs*T)
             / (lmbdCoul*(cst.e_cgs**4)*ne))
    return lmfpe

def L_mfpi(nH,T,X=0.76):
    nHe = (1 - X) * nH / 4 / X
    ni = nH + nHe
    ne = nH + 2.*nHe
    n = ni + ne
    lmbdCoul = Coulomb_log(T,n)
    lmfpi = ((3**1.5)/(4*np.sqrt(np.pi)) * np.square(cst.kb_cgs*T)
             / (lmbdCoul*(cst.e_cgs**4)*ni))
    return lmfpi

def L_cool(tcool,cs_h):
    return tcool*cs_h

"""Pi = 2*1e5
n = 1e7
T = 10/cst.kb_cgs
eps0 = n*(cst.e_cgs**2)/cst.me_cgs/Pi/Pi"""