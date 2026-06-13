import numpy as np
from . import constants as cst

# ========================================================================================
# Chemistry
# ========================================================================================
def alpha_H(T,type_rec='A'):
    """
    Recombination rate coefficients for hydrogen
    """
    lambdas = 2.*157809.1/T
    if (type_rec=='A'):
        temp = np.power(1.+np.power(lambdas/0.522,0.470),1.923)
        a = (1.269*1e-13)*np.power(lambdas,1.503)/temp
    elif (type_rec=='B'):
        temp = np.power(1.+np.power(lambdas/2.74,0.407),2.242)
        a = (2.753*1e-14)*np.power(lambdas,1.5)/temp        
    return a

def beta_H(T):
    """
    Collisional rate coefficients for hydrogen
    """
    lambdas = 2.*157809.1/T
    temp = np.power(1.+np.power(lambdas/0.354,0.874),1.101)
    b = 21.11*np.exp(-lambdas/2.)*np.power(lambdas,-1.089) /temp*np.power(T,-1.5)
    b[lambdas>=140]=0
    return b

# ========================================================================================
# Plasma parameters
# ========================================================================================
def Coulomb_log(T,n):
    """
    Coulomb logarithm as defined 
    Here assuming T=Te
    """
    Te_eV = T / cst.eV_cgs * cst.kb_cgs
    
    ln_Coulomb = 23.4 - 1.15*np.log(n) + 3.45*np.log(Te_eV)
    icond = np.where(Te_eV>50.)[0]
    ln_Coulomb[icond] = 25.3 - 1.15*np.log(n[icond]) + 2.3*np.log(Te_eV[icond])        
    return ln_Coulomb

# ========================================================================================
# Cosmic-Rays physics
# ========================================================================================
def larmour_radius(B, E): #
    """
    Larmour radius:
        - B : magnetic field in the gas
        - E :Cosmic rays peak energy
    outputs:
        - larmour radius
    """    
    return 3.3*(1e12)*(E/(1.0*(1e9*cst.eV_cgs)))*(1.0e-6/B) #* in cm

def diffusion_coefficient(B, E):
    """
    Non-thermal proton and electron diffusion coefficient:
        - B : magnetic field in the gas
        - E :Cosmic rays peak energy
    outputs:
        - diffusivity in cm^2 s^-1
    """    
    eref = 1.0*1e9*cst.eV_cgs # GeV in cgs
    d0 = 3.*1e28 # cm^2 s^-1
    bref = 0.00005 # in G
    return d0*(larmour_radius(B, E)/larmour_radius(bref, eref))**(0.5)

def sigma_pp(E):
    """
    Non thermal proton collision cross-section:
        - E :Cosmic rays peak energy
    outputs:
        - Non thermal proton collision cross-section in cm^2
    """
    #From Kafexhiu
    GeV = cst.eV_cgs
    if (E<(0.2797* 1e9*GeV)):
        sigma_pp = 1e-60 #I.e. doesn't happen
    else:
        T_p = E
        sigma_pp = ((30.7 - 0.96 * np.log10(T_p / (0.2797*GeV)) + 0.18 * (np.log10(T_p / (0.2797*GeV)))**2) *
            ((1 - (0.2797*GeV / T_p)**1.9)**3) * 1e-27)
    return sigma_pp


