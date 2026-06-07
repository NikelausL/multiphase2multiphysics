from dataclasses import dataclass, field
from typing import Dict, Tuple, Any, Optional
import numpy as np


# ==========================================================
# Parameter definition
# ==========================================================
@dataclass
class Parameter:
    name: str
    value: Any
    label: Optional[str] = None
    unit: Optional[str] = None
    plot_fac: Optional[float] = None
    log: bool = True
    description: Optional[str] = None


# ==========================================================
# Model configuration
# ==========================================================
@dataclass
class ModelConfig:
    # ==============================
    # PARAMETERS
    # ==============================
    params: Dict[str, Parameter] = field(default_factory=lambda: {

        # Gas
        "nH_c": Parameter("nH_c", 1.0, label=r"n_{\rm H,c}", unit="cm^{-3}"),
        "T_c":  Parameter("T_c", 1e4, label=r"T_{\rm c}", unit="K"),
        "Chi":  Parameter("Chi", 100.0, label=r"\chi"),
        "L_c":  Parameter("L_c", 0.0, label=r"L_{\rm c}", unit="kpc",),
        "NL":   Parameter("NL", 2, description="Lc = LJ / NL"),
        "Mach": Parameter("Mach", 1.0, label=r"\mathcal{M}"),
        "eps_cond": Parameter("eps_cond", 1.0),

        # Radiation
        "Fq": Parameter("Fq", 1e9, unit="cm^{-2} s^{-1}"),

        # Cosmic Rays
        "E_CR_eV": Parameter("E_CR_eV", 1e9, unit="eV"),
        "U_CR": Parameter("U_CR", 0.1, unit="eV cm^{-3}"),
        "K_pe": Parameter("K_pe", 0.01),
    })

    # ==============================
    # AXIS CONTROL
    # ==============================
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None

    # ==============================
    # PHASE PROPERTIES
    # ==============================
    Beta_plasma: Dict[str, float] = field(default_factory=lambda: {
        'cold': 1e2, 'hot': 1e5, 'mix': 1.0
    })

    Phase_ion_frac: Dict[str, float] = field(default_factory=lambda: {
        'cold': 0.1, 'hot': 1.0, 'mix': 1.0
    })

    # ==============================
    # GLOBAL CONSTANTS
    # ==============================
    X: float = 0.76

    # ==============================
    # NUMERICS
    # ==============================
    resolution: int = 400

    # ==============================
    # PLOTTING
    # ==============================
    dim_to_plot: Tuple[str, ...] = (
        "Da","Pe","Pe_mix","Ka","Fi","Fi_mix",
        "eta0","eta_i","upsilon","Re","Kn"
    )
    Fast_plot: bool = False

    # ==============================
    # PARAMETER ACCESS
    # ==============================
    def get(self, name):
        if name in self.params:
            return self.params[name].value
        elif name == "x":
            return self.x_axis
        elif name == "y":
            return self.y_axis
        else:
            raise KeyError(f"Parameter '{name}' not defined.")

    def set(self, name, value):
        if name in self.params:
            self.params[name].value = value
        elif name == "x":
            self.x_axis = value
        elif name == "y":
            self.y_axis = value
        else:
            raise KeyError(f"Parameter '{name}' not defined.")

    # ==============================
    # HELPERS
    # ==============================
    def is_array(self, value):
        return isinstance(value, (list, tuple, np.ndarray))

    def get_scan_parameters(self):
        """
        Return parameters that are arrays (i.e. varying).
        """
        return {
            name: p.value
            for name, p in self.params.items()
            if self.is_array(p.value)
        }

    def get_axis_parameters(self):
        """
        Determine x and y axes.
        Priority:
        1) user-defined
        2) inferred from arrays
        """
        scan_params = list(self.get_scan_parameters().keys())

        # --- user-defined axes
        if self.x_axis and self.y_axis:
            return self.x_axis, self.y_axis

        # --- automatic inference
        if len(scan_params) != 2:
            raise ValueError(
                f"Need exactly 2 varying parameters or explicit x/y. Got: {scan_params}"
            )

        return scan_params[0], scan_params[1]

    # ==============================
    # DERIVED PROPERTIES
    # ==============================
    @property
    def n_CR(self):
        return self.get("U_CR") / self.get("E_CR_eV")
>>>>>>> origin/main
