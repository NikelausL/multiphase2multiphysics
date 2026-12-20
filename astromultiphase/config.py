from dataclasses import dataclass, field
from typing import Dict, Tuple, Any, Optional
import numpy as np

from .physics.constants import kpc_cgs


# ==========================================================
# Parameter definition
# ==========================================================
@dataclass
class Parameter:
    """
    One input parameter of the model.

    value is in cgs units: a scalar, or a 1D array to scan the parameter.
    label, unit and plot_fac are used for plot axes (plotted value = value / plot_fac),
    log tells whether the axis is logarithmic.
    """
    name: str
    value: Any                          # value in cgs units
    label: Optional[str] = None
    unit: Optional[str] = None          # unit shown on plot axes
    plot_fac: Optional[float] = None    # size of that unit in cgs (plotted value = value / plot_fac)
    log: bool = True
    description: Optional[str] = None


# ==========================================================
# Model configuration
# ==========================================================
@dataclass
class ModelConfig:
    """
    Configuration of a model: input parameters and options.

    Input parameters, in cgs units, are set with cfg.set(name, value) and read
    with cfg.get(name). A scalar gives a single value; a 1D array scans the
    parameter: arrays of the same length give a 1D profile, arrays of two
    different lengths a 2D map.

        nH_c      cold-gas hydrogen density [cm^-3]                       (1)
        T_c       cold-gas temperature [K]; 0: equilibrium T_eq(nH_c)     (1e4)
        Chi       contrast rho_cold / rho_hot = T_hot / T_cold            (100)
        L_c       size of the cold structure [cm]; 0: L_jeans,cold / NL   (0)
        NL        L_c = L_jeans,cold / NL when L_c = 0                    (2)
        Mach      shear Mach number, v_sh = Mach c_s,hot                  (1)
        eps_cond  transport efficiency (conduction and viscosity)         (1)
        f_sat     saturation fraction of the free-streaming heat flux     (0.15)
        Fq        ionising photon flux [cm^-2 s^-1]                       (1e9)
        E_CR_eV   cosmic-ray energy [eV]                                  (1e9)
        U_CR      cosmic-ray energy density [eV cm^-3]                    (0.1)
        K_pe      cosmic-ray electron-to-proton number ratio              (0.01)
        r         radius [cm], optional                                   (None)
        x, y      names of the parameters on the map axes (plot_map)

    Options are attributes, e.g. cfg.z = 0.5:

        z, Zmetal       redshift and metallicity [Z_sun] of the cooling tables (2, 0.1)
        CIE, T_CIE      collisional-ionisation-equilibrium cooling above T_CIE [K] (False, 1e6)
        X               hydrogen mass fraction (0.76)
        Phase_ion_frac  ionisation fraction of each phase (cold 0.1, hot 1, mix 1)
        Beta_plasma     plasma beta of each phase (100)
        L_inj           turbulence injection length [cm], used by L_CCA
        dim_to_plot     dimensionless numbers to compute (and plot)
        Fast_calc       skip the quantities in fast_skip_timescales, fast_skip_lengthscales
                        (default True: the legacy t_cool_min2 and L_shatter2)
        Fast_plot       quicker, rougher placement of the map labels

    Example
    -------
    >>> cfg = ModelConfig(dim_to_plot=["Da", "Fi"])
    >>> cfg.set("nH_c", np.logspace(-3, 2, 100))   # 1D profile in n_H,c
    >>> cfg.set("L_c", 100 * 3.086e18)             # 100 pc
    >>> cfg.z = 0.5
    """
    # ==============================
    # PARAMETERS
    # ==============================
    params: Dict[str, Parameter] = field(default_factory=lambda: {

        # Gas
        "nH_c": Parameter("nH_c", 1.0, label=r"n_{\rm H,c}", unit="cm^{-3}"),
        "T_c":  Parameter("T_c", 1e4, label=r"T_{\rm c}", unit="K"),
        "Chi":  Parameter("Chi", 100.0, label=r"\chi"),
        "L_c":  Parameter("L_c", 0.0, label=r"L_{\rm c}", unit="kpc", plot_fac=kpc_cgs),
        "NL":   Parameter("NL", 2, description="Lc = LJ / NL"),
        "Mach": Parameter("Mach", 1.0, label=r"\mathcal{M}"),
        "eps_cond": Parameter("eps_cond", 1.0),
        "f_sat": Parameter("f_sat", 0.15),

        # Radiation
        "Fq": Parameter("Fq", 1e9, unit="cm^{-2} s^{-1}"),

        # Cosmic Rays
        "E_CR_eV": Parameter("E_CR_eV", 1e9, unit="eV"),
        "U_CR": Parameter("U_CR", 0.1, unit="eV cm^{-3}"),
        "K_pe": Parameter("K_pe", 0.01),
        
        # Coordinates (optional)
        "r": Parameter("r", None, label=r"r", unit="kpc", plot_fac=kpc_cgs, log=True),
        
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
        'cold': 1e2, 'hot': 1e2, 'mix': 1e2
    })

    Phase_ion_frac: Dict[str, float] = field(default_factory=lambda: {
        'cold': 0.1, 'hot': 1.0, 'mix': 1.0
    })

    # ==============================
    # GLOBAL CONSTANTS
    # ==============================
    X: float = 0.76
    
    # ==============================
    # REDSHIFT
    # ==============================
    z: float = 2.0
    
    # ==============================
    # COOLING OPTION
    # ==============================
    # Can use CIE for gas above a defined T = T_CIE
    Zmetal: float = 0.1     # in Z_sol
    CIE: bool = False
    T_CIE: float = 1.e6     # in K
    
    # ==============================
    # TURBULENCE OPTION
    # ==============================
    # Injection length (assumes Kolmogorov)
    L_inj: float = 1.     # in cm
    
    # ==============================
    # PLOTTING
    # ==============================
    dim_to_plot: Tuple[str, ...] = (
        "Da","Fi","Fi_mix","Re_hot","Kn"
    )
    Fast_plot: bool = False
    Fast_calc: bool = True
    fast_skip_timescales: tuple[str, ...] = ("t_cool_min2",)    
    fast_skip_lengthscales: tuple[str, ...] = ("L_shatter2",)

    # ==============================
    # PARAMETER ACCESS
    # ==============================
    def get(self, name):
        """Value of the input parameter `name` (cgs units), or the map axis for "x", "y"."""
        if name in self.params:
            return self.params[name].value
        elif name == "x":
            return self.x_axis
        elif name == "y":
            return self.y_axis
        else:
            raise KeyError(f"Parameter '{name}' not defined.")

    def set(self, name, value):
        """
        Set the input parameter `name` (cgs units): a scalar, or a 1D array to scan it.
        "x" and "y" set the parameters shown on the map axes. Unknown names raise KeyError.
        """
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
        """True for one-dimensional parameter values."""
        return value is not None and np.asarray(value).ndim == 1
    
    
    def get_parameter_values(self, include_none=False):
        """Return configured values, excluding unset optional coordinates."""
        return {
            name: parameter.value
            for name, parameter in self.params.items()
            if include_none or parameter.value is not None
        }
    
    
    def get_varying_parameters(self):
        """Names of one-dimensional input arrays."""
        return [
            name
            for name, parameter in self.params.items()
            if self.is_array(parameter.value)
        ]
    
    
    def get_fixed_parameters(self):
        """Names of scalar input parameters."""
        return [
            name
            for name, parameter in self.params.items()
            if parameter.value is not None
            and np.asarray(parameter.value).ndim == 0
        ]

    # ==============================
    # DERIVED PROPERTIES
    # ==============================
    @property
    def n_CR(self):
        """Cosmic-ray number density [cm^-3]: U_CR / E_CR_eV."""
        return self.get("U_CR") / self.get("E_CR_eV")
        
    # ----------------------------------------------------------
    # Scan helpers
    # ----------------------------------------------------------    
    def get_plot_axes(self):
        """
        Return plotting axes.
    
        User-defined axes have priority.
        """
    
        if self.x_axis is not None and self.y_axis is not None:
            return self.x_axis, self.y_axis
    
        varying = self.get_varying_parameters()
    
        if len(varying) >= 2:
            return varying[0], varying[1]
    
        if len(varying) == 1:
            return varying[0], None
    
        return None, None