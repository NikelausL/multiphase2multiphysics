# -*- coding: utf-8 -*-
"""
Paper I, Fig. 5 -- CGM model profiles at z = 2 for three halo masses:
cold-gas density, shear velocity and Mach number as a function of r / R_v.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import halo_utils as hu
from halo_utils import Msol_cgs
from astromultiphase.plotting import use_style

use_style()   # package plot style (presentation.mplstyle)

# ================================================================== #
# =========                  CONSTANTS                     ========= #
# ================================================================== #
km_s = 1e5                   # 1 km/s in cm/s

# Figure files are written to <repository>/figures/
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "figures"
OUTPUT_NAME = "fig_halo_prop"

# ================================================================== #
# =========                CONFIGURATION                   ========= #
# ================================================================== #
HALO_MASSES = np.array([1e11, 1e12, 1e13]) * Msol_cgs   # [g]
HALO_COLORS = ["#DC9596", "#730071", "#390040"]
REDSHIFT = 2.
r_over_Rv = np.linspace(0.1, 1., 200)


# ================================================================== #
# =========            COMPUTING AND PLOTTING              ========= #
# ================================================================== #
fig, (ax_n, ax_v, ax_M) = plt.subplots(3, 1, figsize=(3.0, 9.0), sharex=True)
fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9, wspace=0., hspace=0.)

for M_h, color in zip(HALO_MASSES, HALO_COLORS):
    profile = hu.cgm_profiles(M_h, REDSHIFT, r_over_Rv)
    ax_n.plot(r_over_Rv, profile["nH_c"], c=color, linewidth=1.8)
    ax_v.plot(r_over_Rv, profile["v_sh"] / km_s, c=color, linewidth=1.8)
    # dashed: v_sh = c_s,hot(r), i.e. fixed M = 1 (polytropic hot gas)
    ax_v.plot(r_over_Rv, profile["cs_hot"] / km_s,
              c=color, linestyle="--", linewidth=1.8)
    ax_M.plot(r_over_Rv, profile["Mach"], c=color, linewidth=1.8)

ax_n.set_yscale("log")
ax_v.set_yscale("log")

ax_M.set_xlabel(r"$r / R_\mathrm{v}$", fontsize=8, fontfamily="DejaVu Sans")
ax_n.set_ylabel(r"$n_\mathrm{H,cold} \,\, \rm [cm^{-3}]$", fontsize=8, fontfamily="DejaVu Sans")
ax_v.set_ylabel(r"$v_\mathrm{sh} \,\, \rm [km\, s^{-1}]$", fontsize=8, fontfamily="DejaVu Sans")
ax_M.set_ylabel(r"$\mathcal{M}$", fontsize=8, fontfamily="DejaVu Sans")

# Legends: halo masses, and fixed-Mach line style
mass_handles = [Line2D([0], [0], color=color, lw=1.8,
                       label=rf" $M_\mathrm{{h}} = 10^{{ {np.log10(M_h / Msol_cgs):.0f} }} \, \rm M_\odot$")
                for M_h, color in zip(HALO_MASSES, HALO_COLORS)]
ax_n.legend(handles=mass_handles, fontsize=8, loc=0, frameon=False)

mach_handle = [Line2D([0], [0], color="k", linestyle="--", lw=1.8,
                      label=r"$\,$ fixed  $\mathcal{M} =1$")]
ax_v.legend(handles=mach_handle, fontsize=8, loc=0, frameon=False)

# ================================================================== #
# =========                    SAVING                      ========= #
# ================================================================== #
OUTPUT_DIR.mkdir(exist_ok=True)
for fmt in ("pdf", "jpg"):
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.{fmt}", bbox_inches="tight", dpi=900, format=fmt)

plt.show()
