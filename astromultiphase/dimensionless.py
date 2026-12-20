from dataclasses import dataclass
from typing import Callable, Dict
import numpy as np

@dataclass
class DimensionlessNumber:
    """
    A dimensionless number: a formula of the computed quantities.

    name         key used in cfg.dim_to_plot
    formula      function of the quantities dict, e.g.
                 lambda q: q["t_adv_hot"] / q["t_cool_mix"]
    label        LaTeX label of its contour on maps
    color        colour of the contour and shading
    lim          value at which the contour is drawn
    contour_dir  side of the contour where `keyword` applies and that is shaded:
                 +1 where the number < lim, -1 where it is > lim
    keyword      name of the regime on that side (e.g. "Condensation")
    lstyle       line style of the contour
    """
    name: str
    formula: Callable[[Dict], object]

    label: str = ""
    color: str = "k"
    lim: float = 1.0
    contour_dir: int = 1
    keyword: str = ""
    lstyle: str = ""

    def compute(self, qts):
        """Value of the number from the quantities dict."""
        return self.formula(qts)


DIMENSIONLESS_REGISTRY = {}

def register_dimensionless(obj: DimensionlessNumber):
    """
    Add (or replace) a dimensionless number, then usable in cfg.dim_to_plot.

    >>> register_dimensionless(DimensionlessNumber(
    ...     name="Da10", lim=10, label="Da = 10",
    ...     formula=lambda q: q["t_adv_hot"] / q["t_cool_mix"]))
    """
    DIMENSIONLESS_REGISTRY[obj.name] = obj

def _register_defaults():
    """Register the built-in dimensionless numbers."""
    defs = [
        DimensionlessNumber(
            name="Da",
            label=r"$\rm Da$",
            color="#2E86AB",
            lim=1,
            contour_dir=-1,
            keyword="Condensation",
            lstyle = '-',
            formula=lambda qts: qts["t_adv_hot"] / qts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Da_hot",
            label=r"$\rm Da_{hot}$",
            color="#574D68",
            lim=1,
            contour_dir=-1,
            keyword="No pressure eq.",
            lstyle = '-',
            formula=lambda qts: qts["t_adv_hot"] / qts["t_cool_hot"]
        ),
        
        
        DimensionlessNumber(
            name="Je",
            label=r"$\rm Je$",
            color="#A23B72",
            lim=1,
            contour_dir=-1,
            keyword="Jeans unstable",
            lstyle = '-',
            formula=lambda qts: qts["Lc_cold"] / qts["L_jeans_cold"]
        ),

        DimensionlessNumber(
            name="Pe",
            label=r"$\rm Pe$",
            color="#3B1F2B",
            lim=1,
            contour_dir=1,
            keyword="Advection$>$Conduction",
            lstyle = '-',
            formula=lambda qts: qts["t_cond_cold"] / qts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Pe_mix",
            label=r"$\rm Pe_{mix}$",
            color="grey",
            lim=1.,
            contour_dir=1,
            keyword="Diffusion mixing layer",
            lstyle = '-',
            formula=lambda qts: qts["t_cond_mix"] / qts["t_sh_hot"]
        ),

        DimensionlessNumber(
            name="Ka",
            label=r"$\rm Ka$",
            color="k",
            lim=1,
            contour_dir=-1,
            keyword="Viscous cooling front",
            lstyle = '-',
            formula=lambda qts: qts["t_cool_mix"] / qts["t_visMHD_hot"]
        ),

        DimensionlessNumber(
            name="Fi",
            label=r"$\rm Fi$",
            color="#C73E1D",
            lim=1,
            contour_dir=1,
            keyword="Diffusion of the cold gas",
            lstyle = '-',
            formula=lambda qts: qts["t_cond_cold"] / qts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Fi_mix",
            label=r"$\rm Fi_{mix}$",
            color="#F18F01",
            lim=1,
            contour_dir=1,
            keyword="Diffusion of the mixing-layer",
            lstyle = '-',
            formula=lambda qts: qts["t_cond_mix"] / qts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="St",
            label=r"$\rm St$",
            color="#e6ab02",
            lim=1,
            contour_dir=-1,
            keyword="rocket effect",
            lstyle = '-',
            formula=lambda qts: qts["Lc_cold"] / qts["L_St_cold"]
        ),

        DimensionlessNumber(
            name="St_i",
            label=r"$\rm St_i$",
            color="#ff7f00",
            lim=1,
            contour_dir=-1,
            keyword="radiation-shielded",
            lstyle = '-',
            formula=lambda qts: qts["Lc_cold"] / qts["L_Sti_cold"]
        ),

        DimensionlessNumber(
            name="Re_turb_hot",
            label=r"$\rm Re_{hot}$",
            color="#053225",
            lim=1000,
            contour_dir=-1,
            keyword="Turbulent hot gas",
            lstyle = '-',
            formula=lambda qts: qts["t_visMHD_hot"] / qts["t_adv_hot"]
        ),
        
        DimensionlessNumber(
            name="Re_hot",
            label=r"$\rm Re_{hot}$",
            color="#3D2645",
            lim=100,
            contour_dir=1,
            keyword="Laminar hot gas",
            lstyle = '-',
            formula=lambda qts: qts["t_visMHD_hot"] / qts["t_adv_hot"]
        ),
        

        DimensionlessNumber(
            name="Re_turb_mix",
            label=r"$\rm Re_{mix}$",
            color="#053225",
            lim=1000,
            contour_dir=-1,
            keyword="Turbulent layer",
            lstyle = '-',
            formula=lambda qts: qts["t_visMHD_mix"] / qts["t_adv_hot"]
        ),
        

        DimensionlessNumber(
            name="Re_mix",
            label=r"$\rm Re_{mix}$",
            color="#053225",
            lim=100,
            contour_dir=1,
            keyword="Laminar layer",
            lstyle = '-',
            formula=lambda qts: qts["t_visMHD_mix"] / qts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Re_MHD_cold",
            label=r"$\rm Re_{cold}$",
            color="#053225",
            lim=1000,
            contour_dir=-1,
            keyword="Turbulent cold gas",
            lstyle = '-',
            formula=lambda qts: qts["t_visMHD_cold"] / qts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Re_A_cold",
            label=r"$\rm Re_{A}$",
            color="#053225",
            lim=100,
            contour_dir=1,
            keyword="B-field diffusion",
            lstyle = '-',
            formula=lambda qts: qts["t_amb_cold"] / qts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Re_A_mix",
            label=r"$\rm Re_{A}$",
            color="#053225",
            lim=100,
            contour_dir=1,
            keyword="B-field diffusion",
            lstyle = '-',
            formula=lambda qts: qts["t_amb_mix"] / qts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Kn",
            label=r"$\rm Kn$",
            color="#A23B72",
            lim=0.1,
            contour_dir=-1,
            keyword="Rarefied gas",
            lstyle = '-',
            formula=lambda qts: qts["L_mfpie_hot"] / qts["Lc_cold"]
        ),

        DimensionlessNumber(
            name="Net_CR_str_cold",
            label=r"$\tau_{\mathrm{str,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_stream_cold"] / qts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_str_mix",
            label=r"$\tau_{\mathrm{str,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_stream_mix"] / qts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Net_CR_e_Coulomb_mix",
            label=r"$\tau_{\mathrm{C,e,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_coul_e_mix"] / qts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_e_Coulomb_cold",
            label=r"$\tau_{\mathrm{C,e,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_coul_e_cold"] / qts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Net_CR_p_Coulomb_cold",
            label=r"$\tau_{\mathrm{C,p,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_coul_p_cold"] / qts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_p_Coulomb_mix",
            label=r"$\tau_{\mathrm{C,p,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Stream evaporation",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_coul_p_mix"] / qts["t_cool_mix"]
        ),        
        
        DimensionlessNumber(
            name="Net_CR_pp_cold",
            label=r"$\tau_{\mathrm{pp,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_pp_cold"] / qts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_pp_mix",
            label=r"$ \tau_{\mathrm{pp,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Stream evaporation",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_pp_mix"] / qts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Pe_CR_coulomb_p_mix",
            label=r"$\rm t_{heat,C,p}/t_{adv}$",
            color="#450920",
            lim=1,
            contour_dir=-1,
            keyword="Advection $>$ evaporation",
            lstyle = '-',
            formula=lambda qts: qts["t_heat_coul_p_mix"] / qts["t_adv_hot"]
        ),
        
        DimensionlessNumber(
            name="Cool_cold",
            label=r"$\rm Co_c$",
            color="#86A873",
            lim=1,
            contour_dir=1,
            keyword="Isobaric (cold)",
            lstyle = '-',
            formula=lambda qts: qts["t_sc_cold"] / (1./np.absolute(1./qts["t_heat_coul_p_cold"]-1./qts["t_cool_cold"])) 
        ),
        
        DimensionlessNumber(
            name="Cool_mix",
            label=r"$\rm Co_m$",
            color="#5AAA95",
            lim=1,
            contour_dir=1,
            keyword="Isobaric (mix)",
            lstyle = '-',
            formula=lambda qts: qts["t_sc_mix"] / (1./np.absolute(1./qts["t_heat_coul_p_mix"]-1./qts["t_cool_mix"])) 
        ),
        
    ]

    for obj in defs:
        register_dimensionless(obj)

def compute_dimensionless(qts, cfg, failures=None):
    """
    Compute the dimensionless numbers requested in `cfg.dim_to_plot`.

    Parameters
    ----------
    qts : dict
        Computed quantities, keyed "<name>_<phase>" (e.g. "t_cool_mix").
    cfg : ModelConfig
        Configuration; `cfg.dim_to_plot` lists the numbers to compute.
    failures : dict, optional
        Quantities that could not be computed, {"<name>_<phase>": "error"},
        used to explain why a number cannot be computed.

    Raises
    ------
    ValueError
        If a requested name is not a registered dimensionless number.
    KeyError
        If a number needs a quantity that is missing (with the reason).
    """
    failures = failures or {}

    # Unknown names: fail early with the list of valid names
    unknown = [name for name in cfg.dim_to_plot if name not in DIMENSIONLESS_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown dimensionless number(s) in dim_to_plot: {unknown}.\n"
            f"Available: {sorted(DIMENSIONLESS_REGISTRY)}.\n"
            "New numbers can be added with register_dimensionless()."
        )

    result = { "value": {},
               "meta": {}
              }

    for name in cfg.dim_to_plot:
        obj = DIMENSIONLESS_REGISTRY[name]
        try:
            result["value"][name] = obj.compute(qts)
        except KeyError as missing:
            key = missing.args[0]
            reason = (f"it could not be computed ({failures[key]})" if key in failures
                      else "no quantity has this name")
            raise KeyError(
                f"Cannot compute '{name}': it needs the quantity '{key}', but {reason}."
            ) from None
        result["meta"][name] = obj

    return result

# Initialize default dimensionless numbers
_register_defaults()