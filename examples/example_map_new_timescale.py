# -*- coding: utf-8 -*-
"""
Adding your own timescale, and using it in a dimensionless number.

A timescale is a function registered with @register_timescale. It is
computed for each phase listed in `phases`, and stored as
"<name>_<phase>" (here "t_cc_hot").

The function may ask, by argument name, for any of these inputs, all taken
in the phase being computed and in cgs units:
    T, rho, nH, n, ne, m0, cs, B      (temperature, densities, mean particle
                                       mass, sound speed, magnetic field)
    L_c, Chi, Mach                    (cold-structure size, density contrast,
                                       Mach number)
    cfg, phase_name                   (the configuration and the phase name)

Example: the cloud-crushing time of a cloud in a hot wind (Paper I, Eq. 8),
    t_cc = chi^(1/2) L_c / v_sh,   v_sh = Mach c_s,h,
used e.g. by Gronke & Oh (2018) in the survival criterion t_cool,mix < t_cc.
"""
import numpy as np
import matplotlib.pyplot as plt

from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import plot_map
from astromultiphase.physics.quantities import register_timescale
from astromultiphase.dimensionless import DIMENSIONLESS_REGISTRY

pc_cgs = 3.086e18  # 1 parsec in cm


# ------------------------------------------------------------------
# New timescale, computed for the hot phase only
# ------------------------------------------------------------------
@register_timescale("t_cc", phases=("hot",))
def t_cc(cs, L_c, Chi, Mach):
    """Cloud-crushing time [s] (Paper I, Eq. 8). `cs` is the hot-phase sound speed."""
    v_shear = Mach * cs                      # shear velocity
    return np.sqrt(Chi) * L_c / v_shear


# ------------------------------------------------------------------
# Use it in the Damkohler number (changes Da for the rest of the session)
# ------------------------------------------------------------------
DIMENSIONLESS_REGISTRY["Da"].color = "red"
DIMENSIONLESS_REGISTRY["Da"].formula = lambda q: q["t_cc_hot"] / q["t_cool_mix"]

# ------------------------------------------------------------------
# Configuration (all inputs in cgs units) and map
# ------------------------------------------------------------------
cfg = ModelConfig(dim_to_plot=["Da", "Fi", "Fi_mix"])
cfg.set("nH_c", np.logspace(-3, 3, 200))   # [cm^-3]
cfg.set("Chi", np.logspace(1, 4, 201))     # different length -> 2D map
cfg.set("T_c", 1e4)                        # [K]
cfg.set("L_c", 10 * pc_cgs)                # [cm]
cfg.set("Mach", 1.)
cfg.set("x", "nH_c")
cfg.set("y", "Chi")

result = MultiphaseModel(cfg).run()

# The new timescale is available like any other quantity
# t_cc = L_c / (Mach c_s,c): here a single value, as T_c and L_c are fixed
t_cc_hot = result["quantities"]["t_cc_hot"]
print(f"t_cc = {t_cc_hot.flat[0]:.2e} s")

fig, ax = plot_map(result, cfg)
fig.savefig("example_map_new_timescale.png", bbox_inches="tight", dpi=200)
plt.show()
