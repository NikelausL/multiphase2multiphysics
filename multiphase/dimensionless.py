# dimensionless.py

DIMENSIONLESS_META = {
    "Da": {
        "label": r"$\rm Da$",
        "color": "#2E86AB",
        "lim": 1,
        "contour_dir": -1,
        "keyword": "Condensation",
        "keyword_loc": 1.7,
        "z_order": 3,
        "formula": lambda ts: ts["t_sh_hot"] / ts["t_cool_mix"]
    },

    "Pe": {
        "label": r"$\rm Pe$",
        "color": "#3B1F2B",
        "lim": 1,
        "contour_dir": -1,
        "keyword": "Advection$>$Conduction",
        "keyword_loc": 1.7,
        "z_order": 1,
        "formula": lambda ts: ts["t_cond_cold"] / ts["t_adv_hot"]
    },

    "Pe_mix": {
        "label": r"$\rm Pe_{mix}$",
        "color": "grey",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Diffusion mixing layer",
        "keyword_loc": 1.0,
        "z_order": 10,
        "formula": lambda ts: ts["t_cond_mix"] / ts["t_sh_hot"]
    },

    "Ka": {
        "label": r"$\rm Ka$",
        "color": "k",
        "lim": 1,
        "contour_dir": -1,
        "keyword": "Viscous cooling front",
        "keyword_loc": 5,
        "z_order": 2,
        "formula": lambda ts: ts["t_cool_mix"] / ts["t_visMHD_hot"]
    },

    "Fi": {
        "label": r"$\rm Fi$",
        "color": "#C73E1D",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Diffusion of the cold gas",
        "keyword_loc": 0.2,
        "z_order": 2,
        "formula": lambda ts: ts["t_cond_cold"] / ts["t_cool_mix"]
    },

    "Fi_mix": {
        "label": r"$\rm Fi_{mix}$",
        "color": "#F18F01",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Diffusion of the mixing-layer",
        "keyword_loc": 0.2,
        "z_order": 2,
        "formula": lambda ts: ts["t_cond_mix"] / ts["t_cool_mix"]
    },

    "eta0": {
        "label": r"$\rm \eta$",
        "color": "#e6ab02",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "rocket effect",
        "keyword_loc": 1.5,
        "z_order": 1.5,
        "formula": lambda ts: ts["eta0_cold"]
    },

    "eta_i": {
        "label": r"$\rm \Delta^2 \eta$",
        "color": "#ff7f00",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "radiation-shielded",
        "keyword_loc": 1.5,
        "z_order": 1.5,
        "formula": lambda ts: ts["eta_i_cold"]
    },

    "upsilon": {
        "label": r"$\rm \upsilon$",
        "color": "#8A8E91",
        "lim": 1,
        "contour_dir": 1,
        "keyword": r"$\rm \upsilon$",
        "keyword_loc": 1.0,
        "z_order": 1.0,
        "formula": lambda ts: ts["tI"] / ts["t_sh_hot"]
    },

    "Re_MHD": {
        "label": r"$\rm Re_{MHD}$",
        "color": "#053225",
        "lim": 100,
        "contour_dir": -1,
        "keyword": "Turbulent",
        "keyword_loc": 3,
        "z_order": 2,
        "formula": lambda ts: ts["t_visMHD_hot"] / ts["t_adv_hot"]
    },

    "Re_A": {
        "label": r"$\rm Re_{A}$",
        "color": "#053225",
        "lim": 100,
        "contour_dir": -1,
        "keyword": "B-field diffusion",
        "keyword_loc": 0.2,
        "z_order": 1.1,
        "formula": lambda ts: ts["t_amb_cold"] / ts["t_adv_hot"]
    },

    "Kn": {
        "label": r"$\rm Kn$",
        "color": "#A23B72",
        "lim": 1,
        "contour_dir": -1,
        "keyword": "Rarefied gas",
        "keyword_loc": 1.5,
        "z_order": 1,
        "formula": lambda ts: ts["Kn"]
    },

    "Pe_CR_p": {
        "label": r"$\rm Pe_{CR,p}$",
        "color": "#69B578",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "p$_+$ Diffusion",
        "keyword_loc": 0.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_stream_mix"] / ts["t_adv_hot"]
    },

    "Re_CR_p": {
        "label": r"$\rm Re_{CR,p}$",
        "color": "#3A7D44",
        "lim": 1,
        "contour_dir": -1,
        "keyword": "Collision$>$Advection",
        "keyword_loc": 1.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_stream_mix"] / ts["t_sh_hot"]
    },

    "Pr_CR_p": {
        "label": r"$\rm Pr_{CR,p}$",
        "color": "#254D32",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "p$_+$ Diffusion$>$Collision",
        "keyword_loc": 0.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_pp_cold"] / ts["t_Dnp_cold"]
    },

    "Pe_CR": {
        "label": r"$\rm Pe_{CR,cascade}$",
        "color": "#181D27",
        "lim": 1,
        "contour_dir": -1,
        "keyword": "p$^+$ and e$^+$ Diffusion",
        "keyword_loc": 1.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_cascade"] / ts["t_sh"]
    },

    "Net_pp_c": {
        "label": r"$\rm t_{heat,pp,c}/t_{cool}$",
        "color": "#e6ab02",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Heated stream",
        "keyword_loc": 0.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_pp_cold"] / ts["t_cool_mix"]
    },
    
    "Net_pp_mix": {
        "label": r"$\rm t_{heat,pp,mix}/t_{cool}$",
        "color": "#e6ab02",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Heated mixing layer",
        "keyword_loc": 0.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_pp_mix"] / ts["t_cool_mix"]
    },
    
    "Net_coulomb_c": {
        "label": r"$\rm t_{heat,Coulomb,c}/t_{cool}$",
        "color": "#e6ab02",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Heated stream",
        "keyword_loc": 0.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_pp_cold"] / ts["t_cool_mix"]
    },
    
    "Net_coulomb_mix": {
        "label": r"$\rm t_{heat,Coul,mix}/t_{cool}$",
        "color": "#e6ab02",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Heated mixing layer",
        "keyword_loc": 0.5,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_pp_mix"] / ts["t_cool_mix"]
    },

    "Net_stream_c": {
        "label": r"$\rm t_{heat,str}/t_{cool}$",
        "color": "#ff7f00",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Heated mixing layer",
        "keyword_loc": 0.15,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_stream_mix"] / ts["t_cool_mix"]
    },

    "Net_stream_mix": {
        "label": r"$\rm t_{heat,str}/t_{cool}$",
        "color": "#ff7f00",
        "lim": 1,
        "contour_dir": 1,
        "keyword": "Heated cold stream",
        "keyword_loc": 0.15,
        "z_order": 1,
        "formula": lambda ts: ts["t_heat_stream_cold"] / ts["t_cool_mix"]
    },

}

def compute_dimensionless(ts, dim_to_plot=None):
    """
    Compute requested dimensionless numbers from timescales.

    ts : dict
        Dictionary of timescales.
    dim_to_plot : list[str], optional
        List of keys to compute. Defaults to all available.
    """
    if dim_to_plot is None:
        dim_to_plot = list(DIMENSIONLESS_META.keys())

    dim_out = {
        "value": {},
        "label": {},
        "colors": {},
        "lim": {},
        "contour_dir": {},
        "keyword": {},
        "keyword_loc": {},
        "z_order": {}
    }

    for key in dim_to_plot:

        meta = DIMENSIONLESS_META[key]

        # compute value
        dim_out["value"][key] = meta["formula"](ts)

        # copy other metadata
        dim_out["label"][key] = meta["label"]
        dim_out["colors"][key] = meta["color"]
        dim_out["lim"][key] = meta["lim"]
        dim_out["contour_dir"][key] = meta["contour_dir"]
        dim_out["keyword"][key] = meta["keyword"]
        dim_out["keyword_loc"][key] = meta["keyword_loc"]
        dim_out["z_order"][key] = meta["z_order"]

    return dim_out