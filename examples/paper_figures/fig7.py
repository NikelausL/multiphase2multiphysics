# -*- coding: utf-8 -*-
"""
Paper I, Fig. 7 -- Critical length scales as a function of halo mass at z = 2,
in the inner (r = 0.3 R_v) and outer (r = 0.9 R_v) CGM.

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

# ================================================================== #
# =========                CONFIGURATION                   ========= #
# ================================================================== #
HALO_MASSES = np.logspace(9, 15, 100) * Msol_cgs   # [g]
REDSHIFT = 2.
RADII = {0.3: "Inner CGM", 0.9: "Outer CGM"}        # r / R_v -> panel tag
FIXED_MACH = True            # True: also draw l_crit,cold for a fixed M = 1

OUTPUT_NAME = "fig_Mz" if FIXED_MACH else "fig_Mz_noM1"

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
# One model per radius; all inputs are arrays over halo mass => 1D profiles along M_h
lengths_pc = {}   # (r / R_v, name, phase) -> length [pc]
mach = {}         # r / R_v -> Mach number
for r_frac in RADII:
    profile = hu.cgm_profiles(HALO_MASSES, REDSHIFT, r_frac)
    R_v = profile["R_v"]

    cfg = ModelConfig()
    cfg.set("nH_c", profile["nH_c"])
    cfg.set("T_c", profile["T_c"])
    cfg.set("Chi", profile["Chi"])
    cfg.set("Mach", profile["Mach"])
    cfg.set("L_c", 0.1 * R_v)    # size of the cold structure
    cfg.set("eps_cond", 1.)      # transport efficiency eps_trans (1 = maximal)
    result = MultiphaseModel(cfg).run()

    mach[r_frac] = profile["Mach"]
    for name, phase, _, _ in LENGTH_SCALES:
        length = result["quantities"][f"{name}_{phase}"] / pc_cgs
        length[length < 0.] = np.nan   # undefined values are negative
        lengths_pc[(r_frac, name, phase)] = length

# ================================================================== #
# =========                   PLOTTING                     ========= #
# ================================================================== #
M_h_sun = HALO_MASSES / Msol_cgs
all_lengths = np.array(list(lengths_pc.values()))
y_tag = np.min(all_lengths[np.isfinite(all_lengths)]) * 20.   # same height in both panels

fig, axs = plt.subplots(len(RADII), 1, figsize=(3.0, 3.0 * len(RADII)), sharex=True, sharey=True)
fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9, wspace=0., hspace=0.)

for ax, (r_frac, region) in zip(axs, RADII.items()):
    for name, phase, color, label in LENGTH_SCALES:
        ax.plot(M_h_sun, lengths_pc[(r_frac, name, phase)], c=color, linewidth=1.5,
                label=label or LENGTH_REGISTRY[name].label)

    if FIXED_MACH:
        # l_crit is proportional to v_sh: rescale it to M = 1
        ax.plot(M_h_sun, lengths_pc[(r_frac, "L_crit", "cold")] / mach[r_frac],
                label=r"$\ell_\mathrm{crit}\vert_{\mathcal{M}=1}$",
                c="#B5927B", linestyle="--", linewidth=1.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.text(2e9, y_tag, rf"\noindent {region} \\ $r = {r_frac} R_{{\rm v}}$",
            fontfamily="Verdana", fontsize=8)

    # In-line labels, evenly spaced in log M_h
    lines = ax.get_lines()
    xvals = np.logspace(np.log10(M_h_sun.min() * 1.5), np.log10(M_h_sun.max() / 1.5), len(lines))
    labelLines(lines, align=True, fontsize=8., xvals=xvals)

    # Galactocentric radius of the panel, for comparison
    radius_line = ax.plot(M_h_sun, r_frac * R_v / pc_cgs, color="gray", linewidth=1.5,
                          label=rf"$r = {r_frac} R_{{\rm v}}$")
    labelLines(radius_line, align=True, fontsize=8.)

    ax.set_xlabel(r"$M_{\rm h}\, \rm [M_\odot]$", fontsize=8, fontfamily="DejaVu Sans")
    ax.set_ylabel(r"$\ell \,\, \rm [pc]$", fontsize=8, fontfamily="DejaVu Sans")
    ax.tick_params(axis="both", which="both", labelsize=7, labelfontfamily="sans-serif")

# ================================================================== #
# =========                    SAVING                      ========= #
# ================================================================== #
OUTPUT_DIR.mkdir(exist_ok=True)
for fmt in ("pdf", "jpg"):
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.{fmt}", bbox_inches="tight", dpi=900, format=fmt)

plt.show()
