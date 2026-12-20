# -*- coding: utf-8 -*-
"""
Paper I, Fig. 2 -- Physics regime atlas of astrophysical multiphase gas.
Left panel: cold structure of size L_c = 10 pc; right panel: L_c = 1 kpc.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import plot_map, use_style
from astromultiphase.dimensionless import DIMENSIONLESS_REGISTRY
from astromultiphase import plotting_utils

use_style()   # package plot style (presentation.mplstyle)

# ================================================================== #
# =========                  CONSTANTS                     ========= #
# ================================================================== #
pc_cgs = 3.086e18            # 1 parsec in cm (the package works in cgs units)

# Figure files are written to <repository>/figures/
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "figures"
OUTPUT_NAME = "fig_map_nHcvsChi_3"

# ================================================================== #
# =========                CONFIGURATION                   ========= #
# ================================================================== #
# Dimensionless numbers drawn on the map. Each name refers to an entry of
# DIMENSIONLESS_REGISTRY (see astromultiphase/dimensionless.py):
dim_to_plot = ["Je", "Da_hot", "Fi_mix", "Da", "Re_hot", "Re_mix", "Fi"]

# Initialise a configuration
cfg = ModelConfig(dim_to_plot=dim_to_plot)

# Parameters are set with cfg.set(name, value), in cgs units.
# all parameters are scalars => returns scalar (0D)
# one or more parameters are 1D array of the same length N => returns array size N (1D)
# two array have different size N1,N2 => returns array size N1,N2 (2D)
# Here, we create a 2D map giving 2 arrays of different size
cfg.set("nH_c", np.logspace(-3.2, 2.2, 200))   # cold-gas hydrogen density [cm^-3]
cfg.set("Chi", np.logspace(1, 4.9, 150))       # density contrast rho_cold / rho_hot

# T_c = 0 means: compute the cold-gas temperature from radiative
# equilibrium, T_eq(n_H,c), using the CLOUDY cooling tables (~1e4 K).
cfg.set("T_c", 0)
cfg.set("Mach", 1.)          # shear velocity in units of the hot-phase sound speed
cfg.set("eps_cond", 1.)      # transport efficiency eps_trans (1 = maximal)
# The size of the cold structure, L_c, is set for each panel below.

# Axes of the map: names of the two varying parameters
cfg.set("x", "nH_c")
cfg.set("y", "Chi")

# Speed options
cfg.Fast_calc = True    # skip the slow quantities not needed here (cfg.fast_skip_*)
cfg.Fast_plot = False   # False: full optimisation of the label positions

# ================================================================== #
# =========       CUSTOMISING THE DIMENSIONLESS NUMBERS    ========= #
# ================================================================== #
# Each entry of the registry is a DimensionlessNumber whose attributes
# (formula, lim, label, keyword, color, contour_dir) can be changed.
# Changes apply to the whole session.
DIMENSIONLESS_REGISTRY["Fi"].keyword = "Thermal diffusion"
DIMENSIONLESS_REGISTRY["Fi_mix"].keyword = "Mixing layer diffusion"
DIMENSIONLESS_REGISTRY["Re_hot"].color = "#3D2645"

# Appearance of the contour labels and keywords (astromultiphase/plotting_utils.py)
plotting_utils.LABEL_FONTSIZE = 8.            # label, e.g. "Da = 1" [pt]
plotting_utils.KEYWORD_FONTSIZE = 8.          # keyword, e.g. "Condensation" [pt]
plotting_utils.TEXT_STROKE_WIDTH = 3.5        # white outline around the texts [pt]
plotting_utils.TEXT_DARKENING = 0.            # 0: texts in the contour colour, 1: black
plotting_utils.KEYWORD_OFFSET_FRACTION = 0.07 # label-keyword distance / axes height

# ================================================================== #
# =========               PANELS SETTINGS                  ========= #
# ================================================================== #
# One panel per cold-structure size, with the position.
# `hide_keywords`: keywords not printed in that panel.
panels = [
    dict(L_c=10 * pc_cgs, text=r"$L_\mathrm{cold}=10\,\rm pc$", text_xy=(-3.0, 4.5),
         hide_keywords=["Da_hot"]),
    dict(L_c=1e3 * pc_cgs, text=r"$L_\mathrm{cold}=1\,\rm kpc$", text_xy=(-3., 4.5),
         hide_keywords=["Re_mix"]),
]

# Parameters to place "CGM" and "ISM" text and arrows above each panel:
ENVIRONMENTS = [
    dict(name="CGM", log_nH=(-3.28, 0.84), height=1.04, label_x=-1.85, color="#2F2F2F"),
    dict(name="ISM", log_nH=(-0.84, 2.20), height=1.08, label_x=0.6, color="#2E2836"),
]


def add_environment_arrow(ax, name, log_nH, height, label_x, color):
    """
    Place "CGM" and "ISM" arrows spanning a range of log10 n_H,c, drawn above the panel,
    with its name just above it.
    """
    data_x_axes_y = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.annotate("", xy=(log_nH[1], height), xytext=(log_nH[0], height),
                xycoords=data_x_axes_y, textcoords=data_x_axes_y,
                arrowprops=dict(arrowstyle="<|-|>", lw=1.5, color=color, mutation_scale=9),
                annotation_clip=False)
    ax.text(label_x, height + 0.03, name, transform=data_x_axes_y, color=color, fontsize=8)


# ================================================================== #
# =========            COMPUTING AND PLOTTING              ========= #
# ================================================================== #
fig, axs = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 3.0),
                        sharex=True, sharey=True)
fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9, wspace=0., hspace=0.)

for ax, panel in zip(axs, panels):
    # 1) Compute: all time scales, length scales and dimensionless numbers
    #    on the (n_H,c, chi) grid for this cold-structure size
    cfg.set("L_c", panel["L_c"])
    result = MultiphaseModel(cfg).run()

    # 2) Draw the regime map into this panel (contours, shading, labels)
    saved_keywords = {k: DIMENSIONLESS_REGISTRY[k].keyword for k in panel["hide_keywords"]}
    for k in panel["hide_keywords"]:
        DIMENSIONLESS_REGISTRY[k].keyword = ""
    plot_map(result, cfg, fig=fig, ax=ax)
    for k, keyword in saved_keywords.items():
        DIMENSIONLESS_REGISTRY[k].keyword = keyword

    # 3) Annotations: environments and cold-structure size
    for environment in ENVIRONMENTS:
        add_environment_arrow(ax, **environment)    
    ax.text(*panel["text_xy"],panel["text"],color="k", fontsize=8,
            backgroundcolor="w", bbox=dict(boxstyle="square",ec='k',fc='w'),)

    ax.set_xlabel(r"$\log_{10}(n_{\mathrm{H,cold}} \, \rm [cm^{-3}])$",
                  fontsize=8, fontfamily="DejaVu Sans")
    ax.tick_params(axis="both", which="both", labelsize=7, labelfontfamily="sans-serif")

axs[0].set_ylabel(r"$\log_{10}(\chi)$", fontsize=8, fontfamily="DejaVu Sans")

# ================================================================== #
# =========                    SAVING                      ========= #
# ================================================================== #
OUTPUT_DIR.mkdir(exist_ok=True)
for fmt in ("pdf", "jpg"):
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_NAME}.{fmt}", bbox_inches="tight", dpi=900, format=fmt)

plt.show()
