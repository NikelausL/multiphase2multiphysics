# -*- coding: utf-8 -*-
"""
Adding your own dimensionless number, and modifying an existing one.

A dimensionless number is a formula of the computed quantities, which are
named "<quantity>_<phase>", e.g. "t_adv_hot" (advection time of the hot phase)
or "t_cool_mix" (cooling time of the mixing layer). Its contour is drawn
where the number equals `lim`.

Here the map is drawn in the plane (L_c, n_H,c) at fixed chi = 100.
"""
import numpy as np
import matplotlib.pyplot as plt

from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import plot_map
from astromultiphase.dimensionless import (
    DIMENSIONLESS_REGISTRY, DimensionlessNumber, register_dimensionless,
)

kpc_cgs = 3.086e21  # 1 kiloparsec in cm

# ------------------------------------------------------------------
# A new dimensionless number: Da = 10 instead of Da = 1
# ------------------------------------------------------------------
register_dimensionless(DimensionlessNumber(
    name="Da10",
    label=r"$\rm Da$",
    color="#2E86AB",
    lim=10,                  # contour drawn where the number equals 10
    contour_dir=-1,          # side of the contour that is shaded
    keyword="Strong condensation",
    formula=lambda q: q["t_adv_hot"] / q["t_cool_mix"],
))

# ------------------------------------------------------------------
# Modifying an existing number (changes it for the rest of the session):
# the Damkohler number with the Kelvin-Helmholtz time instead of the
# advection time
# ------------------------------------------------------------------
DIMENSIONLESS_REGISTRY["Da"].color = "red"
DIMENSIONLESS_REGISTRY["Da"].formula = lambda q: q["t_KH_hot"] / q["t_cool_mix"]

# ------------------------------------------------------------------
# Configuration (all inputs in cgs units)
# ------------------------------------------------------------------
cfg = ModelConfig(dim_to_plot=["Da", "Da10", "Fi", "Fi_mix"])

# Two arrays of different lengths -> 2D map
cfg.set("L_c", np.logspace(-3, 1, 200) * kpc_cgs)   # 1 pc to 10 kpc [cm]
cfg.set("nH_c", np.logspace(-3, 3, 201))            # [cm^-3]
cfg.set("Chi", 100.)
cfg.set("T_c", 1e4)
cfg.set("Mach", 1.)

cfg.set("x", "L_c")       # L_c is displayed in kpc on the axis
cfg.set("y", "nH_c")

# ------------------------------------------------------------------
# Compute and plot
# ------------------------------------------------------------------
result = MultiphaseModel(cfg).run()
fig, ax = plot_map(result, cfg)
fig.savefig("example_map_new_dim.png", bbox_inches="tight", dpi=200)
plt.show()
