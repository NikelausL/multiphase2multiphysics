import warnings
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from .physics import constants as cst
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
from importlib.resources import files
from . import plotting_utils as u_plt

def _latex_works():
    """
    True if matplotlib can render text with LaTeX on this computer.

    Checking that a `latex` program exists is not enough: the fonts and
    packages matplotlib needs (e.g. cm-super) may be missing. A tiny test
    string is therefore rendered once (results are cached by matplotlib).
    """
    try:
        from matplotlib.texmanager import TexManager
        TexManager.get_text_width_height_descent(r"$x_{\rm c}$", 10)
        return True
    except Exception:
        return False


def use_style():
    """
    Apply the package plot style (presentation.mplstyle).

    Called automatically when astromultiphase.plotting is imported. Call it
    explicitly in scripts that draw with matplotlib without importing plotting.

    The style renders text with LaTeX. If LaTeX is not fully available,
    matplotlib's built-in maths rendering is used instead (same symbols,
    Computer Modern font), so plots work on any installation.
    """
    try:
        style_path = files("astromultiphase") / "presentation.mplstyle"
        plt.style.use(style_path)
    except Exception:
        # fallback if something goes wrong
        print(r'Can\'t apply matplotlib style')
        plt.style.use("default")
        return

    if matplotlib.rcParams["text.usetex"] and not _latex_works():
        matplotlib.rcParams["text.usetex"] = False
        warnings.warn(
            "LaTeX is not fully available: astromultiphase plots use "
            "matplotlib's built-in maths rendering instead (same symbols, "
            "slightly different typesetting).",
            stacklevel=3,
        )

def _fade_cmap(color,direction):
    """Colour map from white to `color` (direction 1) or from `color` to white (-1)."""
    if direction==1:
        return LinearSegmentedColormap.from_list("", ["white", color])
    else:
        return LinearSegmentedColormap.from_list("", [color,"white"])
def d_curvature(seg,idx,k,i_dir):
    # 4th order finited centred difference scheme
    """Fourth-order centred difference along a contour segment (used for label curvature)."""
    d_HO = -seg[idx+2*k,i_dir] + 8*seg[idx+k,i_dir] -8*seg[idx-k,i_dir] + seg[idx-2*k,i_dir]
    return d_HO / (12*k)

def check_valid_clabel(segments,xmin, xmax, ymin, ymax, margin=0.15):
    """
    Find a point on contour segments safely away from plot boundaries.
    """
    x_margin = margin * (xmax - xmin)
    y_margin = margin * (ymax - ymin)

    for seg in segments:
        mask = (
            (seg[:,0] > xmin + x_margin) &
            (seg[:,0] < xmax - x_margin) &
            (seg[:,1] > ymin + y_margin) &
            (seg[:,1] < ymax - y_margin)
        )

        valid = seg[mask]

        if len(valid) > 0:
            return True

    return False
        
def _plot_structure_contours(ax, L_c, x, y):
    """Dotted contours of L_c at integer decades in pc, with labels inside the axes."""
    L_pc = L_c / cst.kpc_cgs * 1000
    Z_struct = np.log10(L_pc)
    levels = np.unique(np.int64(Z_struct))
    fmt = {l: rf'$10^{{{l}}}\,\rm pc$' for l in levels}
    CS = ax.contour(x, y, Z_struct,
                    levels=levels,
                    colors='gray',
                    linestyles='dotted')
    
    # Ensure that the labels are in the plot:
    ymin, ymax = np.min(y), np.max(y)
    xmin, xmax = np.min(x), np.max(x)
    manual_location = []
    
    for level_idx, level in enumerate(levels):
        segments = CS.allsegs[level_idx]
        valid = check_valid_clabel(segments,xmin, xmax, ymin, ymax, margin=0.1)
        if valid:
            if len(segments) == 0:
                continue
            seg = max(segments, key=lambda s: s.shape[0])
            idx = len(seg)*2 // 3      
            manual_location.append(tuple(seg[idx]))
    ax.clabel(CS,inline=True,inline_spacing=3,fontsize=7,fmt=fmt,
      colors='gray',manual=manual_location)
    return
    

def plot_map(res, cfg,  *, plot_structure=True, fig=None, figsize=(4., 3.),ax=None):
    """
    Regime map: contour of each number of cfg.dim_to_plot at its limit, shaded
    on the side of its regime, with labels and keywords placed to avoid overlaps.

    res            result of MultiphaseModel(cfg).run(), on a 2D grid
    cfg            the same ModelConfig; cfg.get("x"), cfg.get("y") give the axes
    plot_structure draw contours of L_c (when neither axis is L_c)
    fig, ax        draw in an existing figure and axes (no axis labels are set,
                   and nothing is returned); otherwise a new figure of size figsize

    Returns (fig, ax) for a new figure, else None.
    """
    dim_to_plot = cfg.dim_to_plot
    grid = res['parameters']
    L_c = res['parameters']['L_c']
    dim = res['dimensionless']
    
    x = grid[cfg.get('x')]
    y = grid[cfg.get('y')]
    if cfg.params[cfg.get('x')].plot_fac: x = x/cfg.params[cfg.get('x')].plot_fac
    if cfg.params[cfg.get('y')].plot_fac: y = y/cfg.params[cfg.get('y')].plot_fac
    x = np.log10(x)
    y = np.log10(y)
    Is_fig = True
    if fig is None:
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9)
        Is_fig = False

    # ---------------------------------------------------
    # STRUCTURE CONTOURS
    # ---------------------------------------------------
    if plot_structure and L_c is not None and (cfg.get('x')!='L_c' and cfg.get('y')!='L_c'):
        _plot_structure_contours(ax, L_c, x, y)        

    # ---------------------------------------------------
    # DIMENSIONLESS NUMBERS
    # ---------------------------------------------------    
    CS={}
    for key in dim_to_plot:
        dim_meta = dim['meta'][key]      
        Z = np.log10(dim['value'][key])
        Z_lim = np.log10(dim_meta.lim)
        Z_low = Z_lim - 1.1*dim_meta.contour_dir
        color = dim_meta.color
        cmap = _fade_cmap(color,dim_meta.contour_dir)
        # ---- Gradient region
        ax.contourf(
            x, y, Z,
            levels=np.linspace(min(Z_low,Z_lim),max(Z_low,Z_lim), 100),
            cmap=cmap,
            alpha=0.5,
            antialiased=True,
        )

        # ---- Contour line at limit
        CS[key] = ax.contour(
            x, y, Z,
            levels=[Z_lim],
            colors=color,
            linewidths=1.2,
            linestyles=dim_meta.lstyle,
        )
        
    # Identify valid contours, e.g. contours within the plot bounds
    active_keys,inactive_keys = u_plt.active_keys(CS, dim_to_plot, min_segment_points=5)
    
    # Compute optimal label positions (all geometry in pixels, see plotting_utils)
    label_indices, best_order = u_plt.multi_pass_refinement(
        CS, active_keys, cfg.Fast_plot, fig, ax,
        max_passes=500, dim=dim, n_steps=200, base_lr=0.5,
        repulsion_a=4.0, curvature_strength=0.5, boundary_strength=10.0)

    # White outline drawn around labels and keywords for readability
    white_outline = [pe.Stroke(linewidth=u_plt.TEXT_STROKE_WIDTH, foreground='white'),
                     pe.Normal()]

    # Plot labels and keywords
    for k in best_order:
        dim_meta = dim['meta'][k]
        Z_lim = np.log10(dim_meta.lim)
        # Texts slightly darker than their contour line, for readability
        text_color = u_plt.darker_color(dim_meta.color)

        # Label position chosen by the optimiser, on the longest contour segment
        seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        idx = label_indices[k]
        x_label, y_label = seg[idx]

        # -------------------------
        # LABEL: drawn by clabel, which follows the contour line and its angle
        # -------------------------
        n_labels_before = len(CS[k].labelTexts)
        ax.clabel(
            CS[k],
            fmt={Z_lim: u_plt.contour_label_text(dim_meta)},
            fontsize=u_plt.LABEL_FONTSIZE,
            colors=[text_color],
            manual=[(x_label, y_label)],
        )
        new_labels = CS[k].labelTexts[n_labels_before:]
        for t in new_labels:
            t.set_path_effects(white_outline)

        # -------------------------
        # KEYWORD: parallel to the label as drawn, offset on the
        # side of the contour given by contour_dir
        # -------------------------
        if dim_meta.keyword and new_labels:
            (x_kw, y_kw), angle = u_plt.keyword_from_drawn_label(
                new_labels[-1], seg, idx, dim_meta, ax)

            txt = ax.text(
                x_kw, y_kw,
                dim_meta.keyword,
                fontsize=u_plt.KEYWORD_FONTSIZE,
                color=text_color,
                rotation=angle,
                rotation_mode='anchor',
                ha='center',
                va='center',
            )
            txt.set_path_effects(white_outline)

    # ---------------------------------------------------
    # AXES
    # ---------------------------------------------------
    if Is_fig is False:
        if cfg.params[cfg.get('x')].unit:
            xlabel = rf"$\log_{{10}}( {cfg.params[cfg.get('x')].label} \, \rm [{cfg.params[cfg.get('x')].unit}]  )$"
        else:
            xlabel = rf"$\log_{{10}}( {cfg.params[cfg.get('x')].label} )$"
        ax.set_xlabel(xlabel)
        if cfg.params[cfg.get('y')].unit:
            ylabel = rf"$\log_{{10}}( {cfg.params[cfg.get('y')].label} \, \rm [{cfg.params[cfg.get('y')].unit}]  )$"
        else:
            ylabel = rf"$\log_{{10}}( {cfg.params[cfg.get('y')].label}  )$"    
        ax.set_ylabel(ylabel)
        
        return fig, ax
    else:
        return

use_style()