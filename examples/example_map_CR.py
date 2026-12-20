# -*- coding: utf-8 -*-
"""
Regime map including cosmic-ray (CR) heating.

Each CR number compares a CR heating time with the cooling time of the
mixing layer (or, for the Peclet-like number, with the advection time):
  - Net_CR_str_cold       : streaming heating of the cold gas
  - Net_CR_pp_cold        : hadronic (proton-proton) heating of the cold gas
  - Net_CR_e_Coulomb_cold : Coulomb heating by CR electrons, cold gas
  - Net_CR_p_Coulomb_*    : Coulomb heating by CR protons, cold gas / mixing layer
  - Pe_CR_coulomb_p_mix   : CR proton Coulomb heating vs advection

All inputs are in cgs units, except the CR energy (eV) and CR energy
density (eV cm^-3).
"""
import numpy as np
import matplotlib.pyplot as plt

from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import plot_map
from astromultiphase.dimensionless import DIMENSIONLESS_REGISTRY

kpc_cgs = 3.086e21  # 1 kiloparsec in cm

cfg = ModelConfig(dim_to_plot=[
    "Net_CR_str_cold", "Net_CR_pp_cold", "Net_CR_e_Coulomb_cold",
    "Net_CR_p_Coulomb_cold", "Net_CR_p_Coulomb_mix", "Pe_CR_coulomb_p_mix",
])

# Gas (two arrays of different lengths -> 2D map)
cfg.set("nH_c", np.logspace(-3.8, 2, 201))   # [cm^-3]
cfg.set("Chi", np.logspace(1, 3.3, 200))
cfg.set("T_c", 1.5e4)                        # [K]
cfg.set("L_c", 10 * kpc_cgs)                 # [cm]
cfg.set("Mach", 1.5)

# Cosmic rays
cfg.set("E_CR_eV", 1e7)   # CR particle energy [eV]
cfg.set("U_CR", 0.5)      # CR energy density [eV cm^-3]

cfg.set("x", "nH_c")
cfg.set("y", "Chi")

# Optional: colours of the CR contours
DIMENSIONLESS_REGISTRY["Net_CR_str_cold"].color = "#450920"
DIMENSIONLESS_REGISTRY["Net_CR_e_Coulomb_cold"].color = "#A53860"
DIMENSIONLESS_REGISTRY["Net_CR_pp_cold"].color = "#DA627D"
DIMENSIONLESS_REGISTRY["Net_CR_p_Coulomb_cold"].color = "#FFA5AB"

result = MultiphaseModel(cfg).run()
fig, ax = plot_map(result, cfg)
fig.savefig("example_map_CR.png", bbox_inches="tight", dpi=200)
plt.show()
