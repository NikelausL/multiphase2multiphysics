# -*- coding: utf-8 -*-
"""
Paper I, Fig. 8 -- Regimes of the cold gas across cosmic time, in the (z, M_h) plane,
for the inner (r = 0.3 R_v) and outer (r = 0.9 R_v) CGM. Three outputs:
  (a) fig_MHz_crit_map      : survival of cold structures (critical length scales)
  (b) fig_MHz_Re_map        : Reynolds number of the hot phase at the cold-structure scale
  (c) fig_MHz_continuum_map : Knudsen number of the hot phase (validity of the fluid description)
Dashed brown lines: Press-Schechter n-sigma halo mass growth.
Dark grey: no warm (~10^4 K) cold phase in pressure equilibrium with the hot gas
(P_hot above the maximum pressure of the warm equilibrium branch, see PT_eq).
The redshift range stops at Z_MAX = 5.5, within the range of the cooling tables (z <= 5).

Requires matplotlib-label-lines (pip install matplotlib-label-lines) for the in-line labels.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap
from labellines import labelLines

import halo_utils as hu
from halo_utils import Msol_cgs
from Press_Schechter_utils import halo_mass_evolution
from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import _fade_cmap, use_style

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
N_GRID = 180
HALO_MASSES = np.logspace(9, 15, N_GRID) * Msol_cgs   # [g]
Z_MAX = 5.5                  # upper redshift (cooling tables extend to z = 5)
REDSHIFTS = np.linspace(0, Z_MAX, N_GRID)
RADII = {0.3: "Inner Halo", 0.9: "Outer Halo"}        # r / R_v -> panel tag
VERTICAL = True              # True: panels stacked vertically

# Length scales computed on the (M_h, z) grid: (name, phase)
LENGTH_SCALES = [("L_jeans", "cold"), ("L_shatter", "cold"), ("L_crit", "cold"),
                 ("L_Field", "cold"), ("L_crit", "hot"), ("L_nu", "hot"), ("L_mfpi", "hot")]

# The model runs are cached; set RECOMPUTE = True after changing the physics or the grid
CACHE_PATH = Path(__file__).with_name("fig8_cache.npz")
RECOMPUTE = True

# Press-Schechter halo growth tracks
PS_SIGMAS = [2, 3, 5]
PS_COLOR = "#704E2E"
# Region without a warm equilibrium of the cold gas
NO_WARM_COLOR = "#989C94"
NO_WARM_HATCH_COLOR = "#131B23"   # light grey, visible on the dark fill


# ================================================================== #
# =========                  COMPUTING                     ========= #
# ================================================================== #
def compute_grid():
    """
    Run the model on the (M_h, z) grid at each radius.
    Returns lengths {"<name>_<phase>": array (N_r, N_M, N_z) [pc]}, Mach (N_r, N_M, N_z),
    R_v (N_M, N_z) [cm] and no_warm (N_r, N_M, N_z), True where the cold gas has no
    warm equilibrium (T_c = NaN from PT_eq).
    """
    shape = (len(RADII), HALO_MASSES.size, REDSHIFTS.size)
    lengths = {f"{name}_{phase}": np.empty(shape) for name, phase in LENGTH_SCALES}
    mach = np.empty(shape)
    no_warm = np.zeros(shape, dtype=bool)
    R_v = np.empty(shape[1:])

    for iz, z in enumerate(REDSHIFTS):
        print(f"Starting z = {z:.2f}")
        for ir, r_frac in enumerate(RADII):
            profile = hu.cgm_profiles(HALO_MASSES, z, r_frac)
            R_v[:, iz] = profile["R_v"]
            mach[ir, :, iz] = profile["Mach"]
            no_warm[ir, :, iz] = np.isnan(profile["T_c"])

            cfg = ModelConfig()
            cfg.z = z                    # redshift of the UV background (cooling tables)
            cfg.set("nH_c", profile["nH_c"])
            cfg.set("T_c", profile["T_c"])
            cfg.set("Chi", profile["Chi"])
            cfg.set("Mach", profile["Mach"])
            cfg.set("L_c", 0.1* profile["R_v"])  # not used
            result = MultiphaseModel(cfg).run()

            for key in lengths:
                lengths[key][ir, :, iz] = result["quantities"][key] / pc_cgs
    return lengths, mach, R_v, no_warm


if CACHE_PATH.exists() and not RECOMPUTE:
    with np.load(CACHE_PATH) as cache:
        lengths = {key: cache[key] for key in cache.files if key.startswith("L_")}
        mach, R_v, no_warm = cache["Mach"], cache["R_v"], cache["no_warm"]
    print(f"Loaded {CACHE_PATH.name}")
else:
    lengths, mach, R_v, no_warm = compute_grid()
    np.savez_compressed(CACHE_PATH, Mach=mach, R_v=R_v, no_warm=no_warm, **lengths)
    print(f"Saved {CACHE_PATH.name}")

# Press-Schechter tracks: (z, M_h [M_sun]) for each n-sigma peak
ps_tracks = {}
for n_sigma in PS_SIGMAS:
    track = halo_mass_evolution((0, Z_MAX), n_sigma=n_sigma, n_z=100)
    ps_tracks[n_sigma] = (track["z"], track["M"])

# Smallest scale a cold structure can have: max(shattering length, Field length)
l_min = np.maximum(lengths["L_shatter_cold"], lengths["L_Field_cold"])
r_over_Rv = np.array(list(RADII))[:, None, None]
z_grid, M_grid = REDSHIFTS, HALO_MASSES / Msol_cgs


# ================================================================== #
# =========               PLOTTING HELPERS                 ========= #
# ================================================================== #
def new_figure():
    n = len(RADII)
    if VERTICAL:
        fig, axs = plt.subplots(n, 1, figsize=(3.0, 3.0 * n), sharex=True, sharey=True)
    else:
        fig, axs = plt.subplots(1, n, figsize=(3.0 * n, 3.0), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9, wspace=0., hspace=0.)
    return fig, axs


def add_ps_tracks(ax, xvals):
    """Press-Schechter tracks, labelled in-line at the redshifts xvals."""
    for n_sigma, (z, M) in ps_tracks.items():
        ax.plot(z, M, color=PS_COLOR, label=rf"${n_sigma}\sigma$", linestyle="--", alpha=0.5)
    n_texts_before = len(ax.texts)
    labelLines(ax.get_lines(), align=True, fontsize=9, color=PS_COLOR, xvals=xvals,
               yoffsets=0.2, yoffset_logspace=True)
    for text in ax.texts[n_texts_before:]:   # thin outline instead of the labellines default
        text.set_path_effects([pe.withStroke(linewidth=.1, foreground="w")])


def shade(ax, Z, limit, extent, color, direction):
    """Colour gradient of log quantity Z between `limit` and `extent` (fading to white)."""
    levels = np.linspace(min(limit, extent), max(limit, extent), 5000)
    ax.contourf(z_grid, M_grid, Z, levels=levels, cmap=_fade_cmap(color, direction),
                antialiased=False)


def decade_levels(Z):
    """Integer decades spanned by the finite values of log quantity Z."""
    return np.unique(np.int64(Z[np.isfinite(Z)]))


def shade_no_cool(ax, ir):
    """Dark grey, hatched, where the cold gas has no cool equilibrium."""
    if not no_warm[ir].any():
        return
    # Grey fill, cell by cell (QuadMesh cannot draw hatches)
    ax.pcolormesh(z_grid, M_grid, np.ma.array(np.ones(no_warm[ir].shape), mask=~no_warm[ir]),
                  cmap=ListedColormap([NO_WARM_COLOR]), shading="nearest",
                  rasterized=True, zorder=1.5)
    # Hatching on top: a transparent filled contour of the same region
    hatched = ax.contourf(z_grid, M_grid, no_warm[ir].astype(float), levels=[0.5, 1.5],
                          colors=NO_WARM_COLOR, hatches=["//"], zorder=1.6)
    hatched.set_edgecolor(NO_WARM_HATCH_COLOR)   # the hatch takes the edge colour
    hatched.set_linewidth(0.1)                    # no outline around the region


def decade_contours(ax, Z, levels, unit=""):
    """Dotted contours at integer decades of Z, labelled 10^n."""
    if len(levels) == 0:
        return
    contours = ax.contour(z_grid, M_grid, Z, levels=levels, colors="k", alpha=0.6, linestyles=":")
    ax.clabel(contours, fontsize=6, colors="k", use_clabeltext=True,
              fmt={lvl: rf"$10^{{ {lvl} }}{unit}$" for lvl in levels})


def keyword(ax, text, x, y, color, rotation=0.):
    txt = ax.text(x, y, text, fontsize=10, color=color, rotation=rotation, rotation_mode="anchor",
                  ha="center", va="center", zorder=1000)
    txt.set_path_effects([pe.Stroke(linewidth=3, foreground="white"), pe.Normal()])


def finish_axes(ax, ir, tag):
    ax.text(0, 3e14, tag, fontsize=10, color="k", bbox=dict(boxstyle="square", ec="k", fc="w"))
    ax.set_yscale("log")
    ax.set_xlim(0, Z_MAX)
    ax.set_ylim(1.5e9, 1.1e15)
    shade_no_cool(ax, ir)
    M_label, z_label = r"$M_{\rm h}\,\, \rm [M_\odot]$", r"$z$"
    if VERTICAL:
        ax.set_ylabel(M_label, fontsize=8, fontfamily="DejaVu Sans")
        if ir == len(RADII) - 1:
            ax.set_xlabel(z_label, fontsize=8, fontfamily="DejaVu Sans")
    else:
        ax.set_xlabel(z_label, fontsize=8, fontfamily="DejaVu Sans")
        if ir == 0:
            ax.set_ylabel(M_label, fontsize=8, fontfamily="DejaVu Sans")


def save(fig, name):
    if not VERTICAL:
        name += "_horizontal"
    OUTPUT_DIR.mkdir(exist_ok=True)
    for fmt in ("pdf", "jpg"):
        fig.savefig(OUTPUT_DIR / f"{name}.{fmt}", bbox_inches="tight", dpi=900, format=fmt)


# ================================================================== #
# =========     (a) SURVIVAL OF COLD STRUCTURES            ========= #
# ================================================================== #
# Largest scale a cold structure can have: min(radius, Jeans length, l_crit,hot)
L_max = np.minimum(np.minimum(r_over_Rv * R_v / pc_cgs, lengths["L_jeans_cold"]),
                   lengths["L_crit_hot"])
l_crit = lengths["L_crit_cold"]
l_crit_M1 = l_crit / mach          # l_crit for a fixed M = 1 (l_crit is proportional to v_sh)
colors = ["#D64045", "#95B2B0", "#1D3354"]   # no viable, fragmented, condensation-supported

fig, axs = new_figure()
for ir, (ax, tag) in enumerate(zip(axs, RADII.values())):
    add_ps_tracks(ax, xvals=[0.8, 1.7, 2.6])

    # Minimum structure size [pc]
    log_l_min = np.log10(l_min[ir])
    decade_contours(ax, log_l_min, decade_levels(log_l_min), unit=r"\, \rm pc")

    # No viable cold structure: l_min > L_max
    Z = np.log10(l_min[ir] / L_max[ir])
    shade(ax, Z, 0, 2, colors[0], -1)
    if ir > 0:
        ax.contour(z_grid, M_grid, Z, levels=[0], colors="k", linewidths=1.2, linestyles="-")

    # Condensation-supported: l_crit < L_max
    Z = np.log10(np.maximum(l_min[ir], l_crit[ir]) / L_max[ir])
    shade(ax, Z, 0, -2, colors[2], 1)
    ax.contour(z_grid, M_grid, Z, levels=[0], colors="k", linewidths=1.2, linestyles="-")
    # Same boundary for M = 1
    Z_M1 = np.log10(np.maximum(l_min[ir], l_crit_M1[ir]) / L_max[ir])
    ax.contour(z_grid, M_grid, Z_M1, levels=[0], colors="k", linewidths=1.2, linestyles="--")

    # Fragmented: l_min < L_max < l_crit
    fragmented = (l_crit[ir] > L_max[ir]) & (L_max[ir] > l_min[ir])
    shade(ax, np.ma.array(Z, mask=~fragmented), 0, 2, colors[1], -1)

    keyword(ax, "Fragmented structures", 4, 2e13, "#576968")
    keyword(ax, "Condensation-supported", 3.7, 2e11, colors[2])
    if ir == 1:
        keyword(ax, r"\noindent No viable \\ cold-in-hot", 1.2, 4e9, colors[0])
    finish_axes(ax, ir, tag)

save(fig, "fig_MHz_crit_map")

# ================================================================== #
# =========     (b) REYNOLDS NUMBER OF THE HOT PHASE       ========= #
# ================================================================== #
# Re_hot at the smallest structure scale: l_min / l_nu,hot
colors = ["#3D2645", "#B86F52", "#053225"]   # viscous, laminar, turbulent

fig, axs = new_figure()
for ir, (ax, tag) in enumerate(zip(axs, RADII.values())):
    add_ps_tracks(ax, xvals=[1.5, 2., 2.5])

    Z = np.log10(l_min[ir] / lengths["L_nu_hot"][ir])
    levels = decade_levels(Z)
    decade_contours(ax, Z, levels[(levels != 0) & (levels != 3)])

    shade(ax, Z, 0, -3, colors[0], 1)   # viscous,   Re < 1
    shade(ax, Z, 3, 0, colors[1], 1)    # laminar,   1 < Re < 1e3
    shade(ax, Z, 3, 6, colors[2], -1)   # turbulent, Re > 1e3
    re_1 = ax.contour(z_grid, M_grid, Z, levels=[0], colors="k", linewidths=1.2, linestyles="-")
    re_3 = ax.contour(z_grid, M_grid, Z, levels=[3], colors="k", linewidths=1.2, linestyles="-")
    ax.clabel(re_1, fontsize=8, colors="k", use_clabeltext=True, fmt={0: r"$\mathrm{Re_{hot}}=1$"})
    ax.clabel(re_3, fontsize=8, colors="k", use_clabeltext=True, fmt={3: r"$\mathrm{Re_{hot}}=10^3$"},
              manual=[(1.8, 2e11)] if ir == 0 else False)

    keyword(ax, "Laminar flow", 3.6, 2e12, colors[1], rotation=-15)
    keyword(ax, "Turbulent flow", 1.5, 9e9, colors[2], rotation=-12)
    finish_axes(ax, ir, tag)

save(fig, "fig_MHz_Re_map")

# ================================================================== #
# =========     (c) KNUDSEN NUMBER OF THE HOT PHASE        ========= #
# ================================================================== #
# Kn_hot at the smallest structure scale: lambda_mfp,i,hot / l_min
colors = ["#4D9DE0", "#66101F"]   # valid continuum, uncertain continuum

fig, axs = new_figure()
for ir, (ax, tag) in enumerate(zip(axs, RADII.values())):
    add_ps_tracks(ax, xvals=[1., 1.8, 2.6])

    Z = np.log10(lengths["L_mfpi_hot"][ir] / l_min[ir])
    levels = decade_levels(Z)
    decade_contours(ax, Z, levels[levels > 0])
    shade(ax, Z, 0, -3, colors[0], 1)    # Kn < 1
    decade_contours(ax, Z, levels[levels < 0])
    shade(ax, Z, 0, 3, colors[1], -1)    # Kn > 1
    kn_1 = ax.contour(z_grid, M_grid, Z, levels=[0], colors="k", linewidths=1.2, linestyles="-")
    ax.clabel(kn_1, fontsize=8, colors="k", use_clabeltext=True, fmt={0: r"$\mathrm{Kn_{hot}}=1$"})

    keyword(ax, "Valid continuum", 3.1, 6e10, "#285478", rotation=-15)
    keyword(ax, "Uncertain continuum", 4.1, 5e12, colors[1], rotation=-12)
    finish_axes(ax, ir, tag)

save(fig, "fig_MHz_continuum_map")

plt.show()
