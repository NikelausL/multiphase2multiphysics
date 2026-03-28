from dataclasses import dataclass, field
from typing import Dict, Tuple

@dataclass
class ModelConfig:
    eps_cond: float = 1 #1e-5
    Mach: float = 1.0
    X: float = 0.76
    Fq: float = 1e9
    Lc: float = 0.0
    NL: int = 2
    resolution: int = 400    
    E_CR_eV: float = 0.0
    U_CR: float = 0.1 
    n_CR: float = U_CR/E_CR_eV
    K_pe: float = 0.01  # K_pe ~ 100 CR proton to electron ratio 
    Beta_plasma: Dict[str, float] = field(default_factory=lambda: {'cold':1e2, 'hot':1e5, 'mix':1.})
    Phase_ion_frac: Dict[str, float] = field(default_factory=lambda: {'cold':0.1, 'hot':1.0, 'mix':1.0})
    dim_to_plot: Tuple[str,...] = ("Da","Pe","Pe_mix","Ka","Fi","Fi_mix","eta0","eta_i","upsilon","Re","Kn")