# -*- coding: utf-8 -*-
"""
Paper I, Fig. 6 -- Critical length scales of the cold gas as a function of r / R_v,
for a M_h = 1e11 M_sun halo at z = 0.5.

Requires matplotlib-label-lines (pip install matplotlib-label-lines) for the in-line labels.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from labellines import labelLines

import halo_utils as hu
from halo_utils import Msol_cgs
from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.physics.quantities import LENGTH_REGISTRY
from astromultiphase.plotting import use_style

use_style()   # package plot style (presentation.mplstyle)

# ================================================================== #
# =========                  CONSTANTS                     ========= #
# ================================================================== #
pc_cgs = 3.086e18            # 1 parsec in cm (the package works in cgs units)

# Figure files are written to <repository>/figures/
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "figures"
OUTPUT_NAME = "fig_Mzr_illust"

# ================================================================== #
# =========                CONFIGURATION                   ========= #
# ================================================================== #
HALO_MASS = 1e11 * Msol_cgs  # [g]
REDSHIFT = 0.2
r_over_Rv = np.linspace(0.1, 1., 200)
FIXED_MACH = True           # True: also draw l_crit for a fixed M = 1

# Length scales to draw: (name in LENGTH_REGISTRY, phase, colour, label or None for the registry one)
LENGTH_SCALES = [
    ("L_jeans",   "cold", "#3B1F2B", None),
    ("L_shatter", "cold", "#383961", None),
    ("L_crit",    "cold", "#B5927B", None), 
    ("L_Field",   "cold", "#DB162F", None),
    ("L_crit",    "hot",  "#A23B72", r"$L_{\rm crit,hot}$"),
]


# ================================================================== #
# =========                  COMPUTING                     ========= #
# ================================================================== #
profile = hu.cgm_profiles(HALO_MASS, REDSHIFT, r_over_Rv)

# All inputs are arrays of the same length => 1D profiles along r
cfg = ModelConfig()
cfg.set("nH_c", profile["nH_c"])
cfg.set("T_c", profile["T_c"])
cfg.set("Chi", profile["Chi"])
cfg.set("Mach", profile["Mach"])
cfg.set("L_c", 0.1 * profile["R_v"])   #not used
cfg.z = REDSHIFT   #not used
result = MultiphaseModel(cfg).run()

lengths_pc = {}
for name, phase, _, _ in LENGTH_SCALES:
    length = result["quantities"][f"{name}_{phase}"] / pc_cgs
    length[length < 0.] = np.nan   # undefined values are negative
    lengths_pc[(name, phase)] = length

# ================================================================== #
# =========                   PLOTTING                     ========= #
# ================================================================== #
fig, ax = plt.subplots(figsize=(3.0, 3.0))
fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9)

for name, phase, color, label in LENGTH_SCALES:
    ax.plot(r_over_Rv, lengths_pc[(name, phase)],
            label=label or LENGTH_REGISTRY[name].label,
            c=color, linewidth=1.5)

if FIXED_MACH:
    # l_crit is proportional to v_sh: rescale it to M = 1
    ax.plot(r_over_Rv, lengths_pc[("L_crit", "cold")] / profile["Mach"],
            label=r"$\ell_\mathrm{crit}\vert_{\mathcal{M}=1}$",
            c="#B5927B", linestyle="--", linewidth=1.5)

ax.plot(r_over_Rv, r_over_Rv * profile["R_v"] / pc_cgs, label=r"$r$", c="gray", linewidth=1.5)

ax.set_yscale("log")
ax.set_ylim(0.9, 9e5)

tag = rf"$z={REDSHIFT}, \, M_{{ \rm h }} = 10^{{ {int(np.log10(HALO_MASS / Msol_cgs))} }}\, \rm M_\odot $"
y_tag = np.maximum(np.nanmin(list(lengths_pc.values())),0.9) * 2.
ax.text(0.45, y_tag, tag, fontfamily="Verdana", fontsize=8)

# In-line labels, evenly spaced in log(r / R_v)
lines = ax.get_lines()
xvals = np.logspace(np.log10(r_over_Rv.min() * 1.5), np.log10(r_over_Rv.max() / 1.5), len(lines))
labelLines(lines, align=True, fontsize=8., xvals=xvals)

ax.set_xlabel(r"$r / R_{\rm v}$", fontsize=8, fontfamily="DejaVu Sans")
ax.set_ylabel(r"$\ell \,\, \rm [pc]$", fontsize=8, fontfamily="DejaVu Sans")
ax.tick_params(axis="both", which="both", labelsize=7, labelfontfamily="sans-serif")

# ================================================================== #
# =========                    SAVING                      ========= #
# ================================================================== #
OUTPUT_DIR.mkdir(exist_ok=True)
for fmt in ("pdf", "jpg"):
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.{fmt}", bbox_inches="tight", dpi=900, format=fmt)

plt.show()
