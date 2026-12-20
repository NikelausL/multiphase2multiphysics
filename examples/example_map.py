# -*- coding: utf-8 -*-
"""
Regime map of a cold gas structure embedded in a hot medium.

The map shows, as a function of the cold-gas density n_H,c and of the
density contrast chi = rho_c / rho_h, where each physical process dominates:
  - Da    : radiative cooling vs shear disruption       (condensation)
  - Fi    : radiative cooling vs thermal conduction     (cold gas / mixing layer)
  - Re    : inertia vs viscosity in the hot gas         (turbulence)
  - Kn    : validity of the fluid description           (rarefied gas)

All inputs are in cgs units.
"""
import numpy as np
import matplotlib.pyplot as plt

from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import plot_map

pc_cgs = 3.086e18  # 1 parsec in cm

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
# Dimensionless numbers to draw (see DIMENSIONLESS_REGISTRY for all names)
cfg = ModelConfig(dim_to_plot=["Da", "Fi", "Fi_mix", "Re_hot", "Kn"])

# Two parameters vary -> a 2D map.
# NOTE: give the two arrays DIFFERENT lengths. Two arrays of the same
# length are read as a 1D profile (paired values), not as a map.
cfg.set("nH_c", np.logspace(-3, 3, 200))   # cold-gas hydrogen density [cm^-3]
cfg.set("Chi", np.logspace(1, 4, 201))     # density contrast rho_c / rho_h

# Fixed parameters
cfg.set("T_c", 1e4)            # cold-gas temperature [K]
cfg.set("L_c", 10 * pc_cgs)    # size of the cold structure [cm]
cfg.set("Mach", 1.0)           # shear Mach number (hot-phase sound speed)

# Map axes
cfg.set("x", "nH_c")
cfg.set("y", "Chi")

# ------------------------------------------------------------------
# Compute and plot
# ------------------------------------------------------------------
result = MultiphaseModel(cfg).run()

# Values are available directly, e.g. the Damkohler number on the grid:
Da = result["dimensionless"]["value"]["Da"]
print(f"Da ranges from {Da.min():.2e} to {Da.max():.2e}")

fig, ax = plot_map(result, cfg)
fig.savefig("example_map.png", bbox_inches="tight", dpi=200)
plt.show()
