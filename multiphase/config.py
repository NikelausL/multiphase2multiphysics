from dataclasses import dataclass, field
from typing import Dict, Tuple

@dataclass
class ModelConfig:
    # ==============================
    # Gas flow properties
    X: float = 0.76                 # Hydrogen mass fraction
    Mach: float = 1.0               # Default Mach number (based on the hot gas)
    eps_cond: float = 1             # Default efficiency parameter of the thermal conduction
    Lc: float = 0.0                 # Cold gas characteristic length (if 0, then not constant and defined by NL)
    NL: int = 2                     # Lc defined as = LJ/NL, with LJ the Jeans length
    # Plasma beta parameter (Thermal pressure / Magnetic pressure) for each phase
    Beta_plasma: Dict[str, float] = field(default_factory=lambda: 
                                          {'cold':1e2, 'hot':1e5, 'mix':1.})
    # Ionisation fraction for each phase
    Phase_ion_frac: Dict[str, float] = field(default_factory=lambda: 
                                             {'cold':0.1, 'hot':1.0, 'mix':1.0})
    
    # ==============================
    # Radiation properties
    Fq: float = 1e9                 # Ionising photon flux reaching the cold gas (in cm^-2 s^-1)
    
    # ==============================
    # Cosmic Rays (CRs) properties
    E_CR_eV: float = 1e9            # default CRs peak energy in eV (=1GeV)
    U_CR: float = 0.1               # default CRs energy density in eV.cm^-3
    n_CR: float = U_CR/E_CR_eV      # default CRs density in cm^-3
    K_pe: float = 0.01              # default ratio of number of CRs electrons to CR proton 
    
    # ==============================
    # Utils.
    resolution: int = 400           # default map resolution
    # default parameters to plot
    dim_to_plot: Tuple[str,...] = ("Da","Pe","Pe_mix","Ka","Fi","Fi_mix","eta0","eta_i","upsilon","Re","Kn")