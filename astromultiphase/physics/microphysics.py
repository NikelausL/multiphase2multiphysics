import numpy as np
from . import constants as cst

# ========================================================================================
# Chemistry
# ========================================================================================
def alpha_H(T,type_rec='A'):
    """Hydrogen recombination coefficient [cm^3 s^-1], case 'A' or 'B' (Hui & Gnedin 1997 fits)."""
    lambdas = 2.*157809.1/T
    if (type_rec=='A'):
        temp = np.power(1.+np.power(lambdas/0.522,0.470),1.923)
        a = (1.269*1e-13)*np.power(lambdas,1.503)/temp
    elif (type_rec=='B'):
        temp = np.power(1.+np.power(lambdas/2.74,0.407),2.242)
        a = (2.753*1e-14)*np.power(lambdas,1.5)/temp        
    return a

def beta_H(T):
    """Hydrogen collisional-ionisation coefficient [cm^3 s^-1] (Hui & Gnedin 1997 fit)."""
    lambdas = 2.*157809.1/T
    temp = np.power(1.+np.power(lambdas/0.354,0.874),1.101)
    b = 21.11*np.exp(-lambdas/2.)*np.power(lambdas,-1.089) /temp*np.power(T,-1.5)
    # No collisional ionisation at low temperature (lambdas >= 140).
    # np.where works element by element, for single values and arrays alike.
    b = np.where(lambdas >= 140, 0., b)
    return b

# ========================================================================================
# Plasma parameters
# ========================================================================================
def Coulomb_log(T,n):
    """Coulomb logarithm, Braginskii (1965) form with T_e = T [K] and n [cm^-3]."""
    Te_eV = T / cst.eV_cgs * cst.kb_cgs
    
    # Braginskii (1965) form, two temperature regimes (paper Eq. 15):
    ln_Coulomb_low_T = 23.4 - 1.15*np.log10(n) + 3.45*np.log10(Te_eV)    # Te < 50 eV
    ln_Coulomb_high_T = 25.3 - 1.15*np.log10(n) + 2.3*np.log10(Te_eV)    # Te >= 50 eV
    # Choose the regime point by point (valid for single values, profiles and maps)
    ln_Coulomb = np.where(Te_eV > 50., ln_Coulomb_high_T, ln_Coulomb_low_T)
    return ln_Coulomb


# ========================================================================================
# Plasma transport coefficients
# ========================================================================================
def L_mfp_ie(nH,T,X=0.76):
    """Electron-ion Coulomb mean free path [cm]."""
    nHe = (1 - X) * nH / 4 / X
    ni = nH + nHe
    ne = nH + 2.*nHe
    n = ni + ne
    lmbdCoul = Coulomb_log(T,n)
    Z = ne/ni    
    lmfpie = ( (3) / (2.*np.pi) * np.square(cst.kb_cgs*T)
             / (lmbdCoul*(cst.e_cgs**4)*ne*Z) )
    return lmfpie

def conductivity_class(T, nH, cfg): #
    """Spitzer thermal conductivity, k_B n_e v_th,e lambda_mfp,ie [erg s^-1 cm^-1 K^-1]."""
    nHe = (1. - cfg.X) * nH / 4. / cfg.X
    ne = nH + 2.*nHe
    v_the = np.sqrt(8.*cst.kb_cgs*T/cst.me_cgs/np.pi)
    l_mfp_ie = L_mfp_ie(nH, T, cfg.X)
    
    kappa_class = cst.kb_cgs*ne*v_the*l_mfp_ie
    
    return kappa_class # in cgs

def viscosity_class(T, nH, cfg): #
    """Braginskii dynamic viscosity, n_i m_i v_th,i lambda_mfp,ie [g cm^-1 s^-1]."""
    
    nHe = (1-cfg.X)*nH/4/cfg.X
    ni = nH + nHe
    mi = cst.mp_cgs*(nH+4.*nHe)/ni
    
    v_thi = np.sqrt(8.*cst.kb_cgs*T/mi/np.pi)
    l_mfp_ie = L_mfp_ie(nH, T, cfg.X)
    nu_class = ni*mi*v_thi*l_mfp_ie
    
    return nu_class # in cgs

# ========================================================================================
# Cosmic-Rays physics
# ========================================================================================
def larmour_radius(B, E): #
    """Cosmic-ray Larmor radius [cm], for energy E [erg] and field B [G]."""
    return 3.3*(1e12)*(E/(1.0*(1e9*cst.eV_cgs)))*(1.0e-6/B) #* in cm

def diffusion_coefficient(B, E):
    """Cosmic-ray diffusion coefficient [cm^2 s^-1]: 3e28 (r_L / r_L(1 GeV, 50 microG))^1/2."""
    eref = 1.0*1e9*cst.eV_cgs # GeV in cgs
    d0 = 3.*1e28 # cm^2 s^-1
    bref = 0.00005 # in G
    return d0*(larmour_radius(B, E)/larmour_radius(bref, eref))**(0.5)

def sigma_pp(E):
    """Inelastic proton-proton cross-section [cm^2] at cosmic-ray energy E [erg] (Kafexhiu et al. 2014 fit)."""
    #From Kafexhiu
    GeV = cst.eV_cgs
    if (E<(0.2797* 1e9*GeV)):
        sigma_pp = 1e-60 #I.e. doesn't happen
    else:
        T_p = E
        sigma_pp = ((30.7 - 0.96 * np.log10(T_p / (0.2797*GeV)) + 0.18 * (np.log10(T_p / (0.2797*GeV)))**2) *
            ((1 - (0.2797*GeV / T_p)**1.9)**3) * 1e-27)
    return sigma_pp


