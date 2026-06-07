from dataclasses import dataclass, field
from typing import Callable, Dict

@dataclass
class DimensionlessNumber:
    name: str
    formula: Callable[[Dict], object]

    label: str = ""
    color: str = "k"
    lim: float = 1.0
    contour_dir: int = 1
    keyword: str = ""
    lstyle: str = ""

    def compute(self, ts):
        return self.formula(ts)


DIMENSIONLESS_REGISTRY = {}

def register_dimensionless(obj: DimensionlessNumber):
    DIMENSIONLESS_REGISTRY[obj.name] = obj

def _register_defaults():
    defs = [
        DimensionlessNumber(
            name="Da",
            label=r"$\rm Da$",
            color="#2E86AB",
            lim=1,
            contour_dir=-1,
            keyword="Condensation",
            lstyle = '-',
            formula=lambda ts: ts["t_sh_hot"] / ts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Pe",
            label=r"$\rm Pe$",
            color="#3B1F2B",
            lim=1,
            contour_dir=1,
            keyword="Advection$>$Conduction",
            lstyle = '-',
            formula=lambda ts: ts["t_cond_cold"] / ts["t_sh_hot"]
        ),

        DimensionlessNumber(
            name="Pe_mix",
            label=r"$\rm Pe_{mix}$",
            color="grey",
            lim=1,
            contour_dir=1,
            keyword="Diffusion mixing layer",
            lstyle = '-',
            formula=lambda ts: ts["t_cond_mix"] / ts["t_sh_hot"]
        ),

        DimensionlessNumber(
            name="Ka",
            label=r"$\rm Ka$",
            color="k",
            lim=1,
            contour_dir=-1,
            keyword="Viscous cooling front",
            lstyle = '-',
            formula=lambda ts: ts["t_cool_mix"] / ts["t_visMHD_hot"]
        ),

        DimensionlessNumber(
            name="Fi",
            label=r"$\rm Fi$",
            color="#C73E1D",
            lim=1,
            contour_dir=1,
            keyword="Diffusion of the cold gas",
            lstyle = '-',
            formula=lambda ts: ts["t_cond_cold"] / ts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Fi_mix",
            label=r"$\rm Fi_{mix}$",
            color="#F18F01",
            lim=1,
            contour_dir=1,
            keyword="Diffusion of the mixing-layer",
            lstyle = '-',
            formula=lambda ts: ts["t_cond_mix"] / ts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="eta0",
            label=r"$\rm \eta$",
            color="#e6ab02",
            lim=1,
            contour_dir=-1,
            keyword="rocket effect",
            lstyle = '-',
            formula=lambda ts: ts["eta_cold"]
        ),

        DimensionlessNumber(
            name="eta_i",
            label=r"$\rm \Delta^2 \eta$",
            color="#ff7f00",
            lim=1,
            contour_dir=-1,
            keyword="radiation-shielded",
            lstyle = '-',
            formula=lambda ts: ts["eta_i_cold"]
        ),

        DimensionlessNumber(
            name="upsilon",
            label=r"$\rm \upsilon$",
            color="#8A8E91",
            lim=1,
            contour_dir=1,
            keyword=r"$\rm \upsilon$",
            lstyle = '-',
            formula=lambda ts: ts["tI"] / ts["t_sh_hot"]
        ),

        DimensionlessNumber(
            name="Re_MHD_hot",
            label=r"$\rm Re_{hot}$",
            color="#053225",
            lim=1000,
            contour_dir=-1,
            keyword="Turbulent hot gas",
            lstyle = '-',
            formula=lambda ts: ts["t_visMHD_hot"] / ts["t_adv_hot"]
        ),
        
        DimensionlessNumber(
            name="Re_MHD_hot_1",
            label=r"$\rm Re_{hot}$",
            color="#3D2645",
            lim=1,
            contour_dir=1,
            keyword="Viscous flow",
            lstyle = '-',
            formula=lambda ts: ts["t_visMHD_hot"] / ts["t_adv_hot"]
        ),
        

        DimensionlessNumber(
            name="Re_MHD_mix",
            label=r"$\rm Re_{mix}$",
            color="#053225",
            lim=1000,
            contour_dir=-1,
            keyword="Turbulent layer",
            lstyle = '-',
            formula=lambda ts: ts["t_visMHD_mix"] / ts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Re_MHD_cold",
            label=r"$\rm Re_{cold}$",
            color="#053225",
            lim=1000,
            contour_dir=-1,
            keyword="Turbulent cold gas",
            lstyle = '-',
            formula=lambda ts: ts["t_visMHD_cold"] / ts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Re_A_cold",
            label=r"$\rm Re_{A}$",
            color="#053225",
            lim=1e7,
            contour_dir=1,
            keyword="B-field diffusion",
            lstyle = '-',
            formula=lambda ts: ts["t_amb_cold"] / ts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Re_A_mix",
            label=r"$\rm Re_{A}$",
            color="#053225",
            lim=1e3,
            contour_dir=1,
            keyword="B-field diffusion",
            lstyle = '-',
            formula=lambda ts: ts["t_amb_mix"] / ts["t_adv_hot"]
        ),

        DimensionlessNumber(
            name="Kn",
            label=r"$\rm Kn$",
            color="#A23B72",
            lim=0.1,
            contour_dir=-1,
            keyword="Rarefied gas",
            lstyle = '-',
            formula=lambda ts: ts["Kn"]
        ),

        DimensionlessNumber(
            name="Net_CR_str_cold",
            label=r"$\tau_{\mathrm{str,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_stream_cold"] / ts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_str_mix",
            label=r"$\tau_{\mathrm{str,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_stream_mix"] / ts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Net_CR_e_Coulomb_mix",
            label=r"$\tau_{\mathrm{C,e,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_coul_e_mix"] / ts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_e_Coulomb_cold",
            label=r"$\tau_{\mathrm{C,e,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_coul_e_cold"] / ts["t_cool_mix"]
        ),

        DimensionlessNumber(
            name="Net_CR_p_Coulomb_cold",
            label=r"$\tau_{\mathrm{C,p,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_coul_p_cold"] / ts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_p_Coulomb_mix",
            label=r"$\tau_{\mathrm{C,p,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Stream evaporation",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_coul_p_mix"] / ts["t_cool_mix"]
        ),        
        
        DimensionlessNumber(
            name="Net_CR_pp_cold",
            label=r"$\tau_{\mathrm{pp,cold}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Cold stream heating",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_pp_cold"] / ts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Net_CR_pp_mix",
            label=r"$ \tau_{\mathrm{pp,mix}}$",
            color="#450920",
            lim=1,
            contour_dir=1,
            keyword="Stream evaporation",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_pp_mix"] / ts["t_cool_mix"]
        ),
        
        DimensionlessNumber(
            name="Pe_CR_coulomb_p_mix",
            label=r"$\rm t_{heat,C,p}/t_{adv}$",
            color="#450920",
            lim=1,
            contour_dir=-1,
            keyword="Advection $>$ evaporation",
            lstyle = '-',
            formula=lambda ts: ts["t_heat_coul_p_mix"] / ts["t_adv_hot"]
        ),
        
        DimensionlessNumber(
            name="Cool",
            label=r"$\rm Co$",
            color="#A23B72",
            lim=1,
            contour_dir=-1,
            keyword="Isobaric cooling",
            lstyle = '-',
            formula=lambda ts: ts["Cool"]
        ),
        
    ]

    for obj in defs:
        register_dimensionless(obj)

def compute_dimensionless(ts, cfg):
    """
    Compute requested dimensionless numbers from timescales.

    ts : dict
        Dictionary of timescales.
    dim_to_plot : list[str], optional
        List of keys to compute. Defaults to all available.
    """
    result = { "value": {},
               "meta": {}
              }

    for name in cfg.dim_to_plot:
        if name not in DIMENSIONLESS_REGISTRY:
            continue

        obj = DIMENSIONLESS_REGISTRY[name]

        result["value"][name] = obj.compute(ts)
        result["meta"][name] = obj

    return result

# Initialize default dimensionless numbers
_register_defaults()