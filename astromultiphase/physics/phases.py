import numpy as np
from dataclasses import dataclass
from types import SimpleNamespace
from . import thermodynamics as thermo

@dataclass
class Phase:
    """
    Container for phase thermodynamic quantities.
    """
    phase_name: str
    n: np.ndarray
    ne: np.ndarray
    m0: np.ndarray
    nH: np.ndarray
    T: np.ndarray
    rho: np.ndarray
    cs: np.ndarray
    B: np.ndarray | None = None

def build_phases(nH_c, T_c, Chi, cfg):
    """Cold, hot and mixing-layer Phase objects from n_H,c, T_c and Chi (isobaric contrast)."""
    NAME_PHASES = np.array(['cold','hot','mix'])
    N_phase = len(NAME_PHASES)
    
    # Initial properties:
    # hydrogen number densities and temperatures
    shape = np.shape(nH_c)
    nH = np.empty((N_phase, *shape))
    T = np.empty((N_phase, *shape))
    nH[0] = nH_c
    T[0] = T_c
    nH[1] = nH_c / Chi
    T[1] = T_c * Chi
    nH[2] = nH_c / np.sqrt(Chi)
    T[2] = T_c * np.sqrt(Chi)
    
    ds = {}
    # Loop to initialise the Phase class for each phases
    for ip,phase in enumerate(NAME_PHASES):
        x_ion = cfg.Phase_ion_frac[phase]
        nH_p = nH[ip]
        T_p = T[ip]
        Beta_plasma_p = cfg.Beta_plasma[phase]
        
        n_p  = thermo.ntot(nH_p,cfg.X,x_ion)
        ne_p = thermo.ne(nH_p,cfg.X,x_ion)
        rho_p= thermo.dens(nH_p,cfg.X)
        m0_p = thermo.m0(nH_p,cfg.X,x_ion)
        cs_p = thermo.cs(nH_p,T_p,cfg.X,x_ion)
        B_p  = thermo.B(nH_p,T_p,cfg.X,x_ion,Beta_plasma_p)
        ds[phase] = Phase(  phase_name= phase,
                            n   = n_p,
                            ne  = ne_p,
                            m0  = m0_p,
                            nH  = nH_p,
                            T   = T_p,
                            rho = rho_p,
                            cs  = cs_p,
                            B   = B_p   )        

    return ds


def mixing_layer(phase_name, nH, T, Chi, cfg):
    """
    Mixing layer (and bounding cold/hot temperatures) rebuilt from the properties of one phase.

    phase_name: phase of the inputs nH, T ('cold', 'mix' or 'hot').
    Same construction as build_phases (n_H,mix = n_H,c / Chi^1/2, T_mix = T_c Chi^1/2,
    ionisation fractions from cfg.Phase_ion_frac), so the result does not depend on phase_name.
    Returns a namespace with the mixing-layer nH, T, n, ne, rho, m0, and T_cold, T_hot, cs_hot.
    """
    sqrt_chi = np.sqrt(Chi)
    if phase_name == "cold":
        nH_cold, T_cold = nH, T
    elif phase_name == "mix":
        nH_cold, T_cold = nH * sqrt_chi, T / sqrt_chi
    elif phase_name == "hot":
        nH_cold, T_cold = nH * Chi, T / Chi
    else:
        raise ValueError(f"Unknown phase {phase_name!r}: expected 'cold', 'mix' or 'hot'.")

    nH_mix, T_mix = nH_cold / sqrt_chi, T_cold * sqrt_chi
    nH_hot, T_hot = nH_cold / Chi, T_cold * Chi
    x_mix, x_hot = cfg.Phase_ion_frac["mix"], cfg.Phase_ion_frac["hot"]
    return SimpleNamespace(
        nH=nH_mix, T=T_mix,
        n=thermo.ntot(nH_mix, cfg.X, x_mix),
        ne=thermo.ne(nH_mix, cfg.X, x_mix),
        rho=thermo.dens(nH_mix, cfg.X),
        m0=thermo.m0(nH_mix, cfg.X, x_mix),
        T_cold=T_cold, T_hot=T_hot,
        cs_hot=thermo.cs(nH_hot, T_hot, cfg.X, x_hot),
    )
