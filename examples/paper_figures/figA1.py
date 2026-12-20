# -*- coding: utf-8 -*-
"""
Paper I, Fig. A1 -- Sensitivity of the critical length scales of Fig. 7 to the model parameters:
hot-gas fraction f_h, metallicity Z, Mach number M and transport efficiency eps_trans.
One figure per parameter: the line is the fiducial value, the shaded band spans [low, high].

Requires matplotlib-label-lines (pip install matplotlib-label-lines) for the in-line labels.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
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

# Varied parameters: (fiducial, low, high)
PARAM_RANGES = {
    "fh":      (0.3,  0.1,   0.9),   # hot-gas fraction of the halo (sets n_H,c)
    "Zmetal":  (0.1,  0.01,  1.),    # metallicity [Z_sun]
    "Mach":    (1.,   0.3,   10.),   # fixed Mach number (replaces the free-fall profile)
    "e_trans": (1.,   0.001, 1.),    # transport efficiency eps_trans
    "f_sat":   (0.15, 0.03,  3.),    # saturation fraction (not shown in the paper)
}
# One output figure per parameter (the four panels of Fig. A1)
PARAMS_TO_PLOT = ["fh", "Zmetal", "Mach", "e_trans"]

# Length scales to draw: (name in LENGTH_REGISTRY, phase, colour, label or None for the registry one)
LENGTH_SCALES = [
    ("L_jeans",   "cold", "#3B1F2B", None),
    ("L_shatter", "cold", "#383961", None),
    ("L_crit",    "cold", "#B5927B", None),
    ("L_Field",   "cold", "#DB162F", None),
    ("L_crit",    "hot",  "#A23B72", r"$L_{\rm crit,hot}$"),
    ("L_nu",    "hot",  "#136F63", None),
]


def compute_lengths(fh, Zmetal, Mach, e_trans, f_sat, fixed_mach=False):
    """
    Length scales [pc] along the halo-mass sequence, for each radius in RADII.
    Returns {(r / R_v, name, phase): length} and {r / R_v: R_v [cm]}.
    fixed_mach: use the constant `Mach` instead of the free-fall Mach number.
    """
    lengths_pc, R_v = {}, {}
    for r_frac in RADII:
        profile = hu.cgm_profiles(HALO_MASSES, REDSHIFT, r_frac, fh=fh,Z=Zmetal)
        R_v[r_frac] = profile["R_v"]

        cfg = ModelConfig()
        cfg.set("nH_c", profile["nH_c"])
        cfg.set("T_c", profile["T_c"])
        cfg.set("Chi", profile["Chi"])
        cfg.set("Mach", np.full_like(profile["Mach"], Mach) if fixed_mach else profile["Mach"])
        cfg.set("L_c", 0.1 * profile["R_v"])   # size of the cold structure
        cfg.set("eps_cond", e_trans)
        cfg.set("f_sat", f_sat)
        cfg.Zmetal = Zmetal
        result = MultiphaseModel(cfg).run()

        for name, phase, _, _ in LENGTH_SCALES:
            length = result["quantities"][f"{name}_{phase}"] / pc_cgs
            length[length < 0.] = np.nan   # undefined values are negative
            lengths_pc[(r_frac, name, phase)] = length
    return lengths_pc, R_v


def plot_bounds(param, central, low, high, R_v):
    """One figure (inner and outer CGM panels): fiducial lines and [low, high] bands."""
    _, low_value, high_value = PARAM_RANGES[param]
    M_h_sun = HALO_MASSES / Msol_cgs
    all_lengths = np.array(list(central.values()))
    y_tag = np.max(all_lengths[np.isfinite(all_lengths)]) /2.   # same height in both panels

    fig, axs = plt.subplots(len(RADII), 1, figsize=(3.0, 3.0 * len(RADII)), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9, wspace=0., hspace=0.)

    for ax, (r_frac, region) in zip(axs, RADII.items()):
        for name, phase, color, label in LENGTH_SCALES:
            key = (r_frac, name, phase)
            # Invisible edges of the band: they only carry the in-line labels of the bounds
            ax.plot(M_h_sun, low[key], c=color, linewidth=0.01, label=rf"${low_value:g}$")
            ax.plot(M_h_sun, central[key], c=color, linewidth=1.5,
                    label=label or LENGTH_REGISTRY[name].label)
            ax.plot(M_h_sun, high[key], c=color, linewidth=0.01, label=rf"${high_value:g}$")
            ax.fill_between(M_h_sun, low[key], high[key], color=color, linewidth=0.01, alpha=0.3)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.text(2e9, y_tag, rf"\noindent {region} \\ $r = {r_frac} R_{{\rm v}}$",
                fontfamily="Verdana", fontsize=8)
        n_texts_before = len(ax.texts)

        # In-line labels, evenly spaced in log M_h
        lines = ax.get_lines()
        xvals = np.logspace(np.log10(M_h_sun.min() * 1.5), np.log10(M_h_sun.max() / 1.5), len(lines))
        labelLines(lines, align=True, fontsize=8., xvals=xvals)

        # Galactocentric radius of the panel, for comparison
        radius_line = ax.plot(M_h_sun, r_frac * R_v[r_frac] / pc_cgs, color="gray", linewidth=1.5,
                              label=rf"$r = {r_frac} R_{{\rm v}}$")
        labelLines(radius_line, align=True, fontsize=8.)

        # White outline on the in-line labels, readable over the bands
        for text in ax.texts[n_texts_before:]:
            text.set_path_effects([pe.withStroke(linewidth=3., foreground="w")])

        ax.set_xlabel(r"$M_{\rm h}\, \rm [M_\odot]$", fontsize=8, fontfamily="DejaVu Sans")
        ax.set_ylabel(r"$\ell \,\, \rm [pc]$", fontsize=8, fontfamily="DejaVu Sans")
        ax.tick_params(axis="both", which="both", labelsize=7, labelfontfamily="sans-serif")
    return fig


# ================================================================== #
# =========       COMPUTING, PLOTTING AND SAVING           ========= #
# ================================================================== #
OUTPUT_DIR.mkdir(exist_ok=True)
fiducials = {param: values[0] for param, values in PARAM_RANGES.items()}

for param in PARAMS_TO_PLOT:
    print(f"Varying {param}")
    runs = []
    for value in PARAM_RANGES[param]:            # fiducial, low, high
        settings = dict(fiducials, **{param: value})
        # When M is varied, the fiducial line also uses a fixed M (= 1)
        runs.append(compute_lengths(**settings, fixed_mach=(param == "Mach")))
    (central, R_v), (low, _), (high, _) = runs

    fig = plot_bounds(param, central, low, high, R_v)
    for fmt in ("pdf", "jpg"):
        fig.savefig(OUTPUT_DIR / f"fig_Mz_{param}_bounds.{fmt}", bbox_inches="tight", dpi=900, format=fmt)

plt.show()
