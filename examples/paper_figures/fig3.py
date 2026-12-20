# -*- coding: utf-8 -*-
"""
Paper I, Fig. 3 -- Characteristic length scales as a function of the cold-gas density,
in the cold phase, the mixing layer and the hot phase (chi = 100, M = 1).

Requires matplotlib-label-lines (pip install matplotlib-label-lines) for the in-line labels.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from labellines import labelLines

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
OUTPUT_NAME = "fig_ls_Chi100_M1"

# ================================================================== #
# =========                CONFIGURATION                   ========= #
# ================================================================== #
cfg = ModelConfig()

# Only n_H,c is an array => 1D profiles along n_H,c
cfg.set("nH_c", np.logspace(-3.1, 2.2, 200))   # cold-gas hydrogen density [cm^-3]
cfg.set("Chi", 100.)                           # density contrast rho_cold / rho_hot
cfg.set("T_c", 0)            # 0: T_c from radiative equilibrium, T_eq(n_H,c)
cfg.set("L_c", 1e7 * pc_cgs) # not used
cfg.set("Mach", 1.)          # shear velocity in units of the hot-phase sound speed
cfg.Beta_plasma["cold"] = 1. # plasma beta of the cold phase (default 100)

# ================================================================== #
# =========               PLOT SETTINGS                    ========= #
# ================================================================== #
# Length scales to draw (names from LENGTH_REGISTRY) and their colours.
# A length scale not defined in a phase is skipped in that panel.
LENGTH_SCALES = ["L_Amb", "L_jeans", "L_mfpie", "L_nu", "L_shatter", "L_Field", "L_crit"]
COLORS = ["#7692FF", "#3B1F2B", "#808782", "#EB6851", "#383961", "#DB162F", "#AD9880"]

PHASES = {"cold": "Cold phase", "mix": "Mixing layer", "hot": "Hot phase"}

# ================================================================== #
# =========            COMPUTING AND PLOTTING              ========= #
# ================================================================== #
result = MultiphaseModel(cfg).run()
nH_c = result["parameters"]["nH_c"]

fig, axs = plt.subplots(1, len(PHASES), figsize=(3.0 * len(PHASES), 3.0),
                        sharex=True, sharey="row")
fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9, wspace=0., hspace=0.)

for ax, (phase, phase_tag) in zip(axs, PHASES.items()):
    for name, color in zip(LENGTH_SCALES, COLORS):
        key = f"{name}_{phase}"   # quantity keys are "<name>_<phase>"
        if key not in result["quantities"] or name not in LENGTH_REGISTRY:
            continue
        length_pc = result["quantities"][key] / pc_cgs
        length_pc[length_pc < 0.] = np.nan   # undefined values are negative
        label=LENGTH_REGISTRY[name].label
        if name=="L_crit" and phase=='hot': 
            label=r'$L_{\rm crit,hot}$'
            color="#A23B72"
        ax.plot(nH_c, length_pc, label=label, c=color, linewidth=1.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.text(3e0, 4e5, phase_tag, fontfamily="Verdana", fontsize=8)

    # In-line labels, evenly spaced in log n_H,c
    lines = ax.get_lines()
    xvals = np.logspace(np.log10(nH_c.min() * 4), np.log10(nH_c.max() / 4), len(lines))
    labelLines(lines, align=True, fontsize=8., xvals=xvals)

    ax.set_xlabel(r"$n_\mathrm{H,cold} \,\, \rm [cm^{-3}]$", fontsize=8, fontfamily="DejaVu Sans")
    ax.tick_params(axis="both", which="both", labelsize=7, labelfontfamily="sans-serif")

axs[0].set_ylabel(r"$\ell \,\, \rm [pc]$", fontsize=8, fontfamily="DejaVu Sans")

# ================================================================== #
# =========                    SAVING                      ========= #
# ================================================================== #
OUTPUT_DIR.mkdir(exist_ok=True)
for fmt in ("pdf", "jpg"):
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.{fmt}", bbox_inches="tight", dpi=900, format=fmt)

plt.show()
