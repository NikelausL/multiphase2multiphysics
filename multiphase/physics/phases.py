import numpy as np
from dataclasses import dataclass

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
    """
    Build cold, hot and mixing phases.
    """
    NAME_PHASES = np.array(['cold','hot','mix'])
    N_phase = len(NAME_PHASES)
    
    # Initial properties:
    # hydrogen number densities and temperatures
    nH = np.empty((N_phase,np.shape(nH_c)[0],np.shape(nH_c)[1]))
    T  = np.empty((N_phase,np.shape(nH_c)[0],np.shape(nH_c)[1]))
    nH[0,:,:] = nH_c
    T[0,:,:] = T_c
    nH[1,:,:] = nH_c / Chi
    T[1,:,:] = T_c * Chi
    nH[2,:,:] = nH_c / np.sqrt(Chi)
    T[2,:,:] = T_c * np.sqrt(Chi)
    
    ds = {}
    # Loop to initialise the Phase class for each phases
    for ip,phase in enumerate(NAME_PHASES):
        x_ion = cfg.Phase_ion_frac[phase]
        nH_p = nH[ip,:,:]
        T_p = T[ip,:,:]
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