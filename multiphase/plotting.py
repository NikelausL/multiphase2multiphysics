import numpy as np
import matplotlib.pyplot as plt
from .physics import constants as cst
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
from importlib.resources import files

def _apply_style():
    try:
        style_path = files("multiphase") / "presentation.mplstyle"
        plt.style.use(style_path)
    except Exception:
        # fallback if something goes wrong
        plt.style.use("default")

def _fade_cmap(color,direction):
    if direction==1:
        return LinearSegmentedColormap.from_list("", ["white", color])
    else:
        return LinearSegmentedColormap.from_list("", [color,"white"])
def d_curvature(seg,idx,k,i_dir):
    # 4th order finited centred difference scheme
    d_HO = -seg[idx+2*k,i_dir] + 8*seg[idx+k,i_dir] -8*seg[idx-k,i_dir] + seg[idx-2*k,i_dir]
    return d_HO / (12*k)
def _add_label_and_keywords(ax, CS, x, y, i_label_loc, N_keys, dim_meta, Z_lim, color):

    segs = CS.allsegs[0]

    if len(segs) > 0:

        seg = max(segs, key=lambda s: s.shape[0])

        if len(seg) > 0:

            frac = (i_label_loc + 1) / (N_keys + 1)
            idx = int(frac * (len(seg) - 1))
            x_label, y_label = seg[idx]

            # -------------------------
            # LABEL
            # -------------------------
            if Z_lim == 0:
                label = dim_meta.label + r'$=1$'
            else:
                label = dim_meta.label + rf'$=10^{{{int(Z_lim)}}}$'

            clabels_lim = ax.clabel(
                CS,
                fmt={Z_lim: label},
                fontsize=7,
                manual=[(x_label, y_label)]
            )

            for t in clabels_lim:
                t.set_path_effects([
                    pe.Stroke(linewidth=3, foreground='white'),
                    pe.Normal()
                ])

            # -------------------------
            # KEYWORD
            # -------------------------
            if dim_meta.keyword:
                # use geometric direction
                k = 4                
                i1 = max(idx - k, 0)
                i2 = min(idx + k, len(seg) - 1)                
                dx = seg[i2, 0] - seg[i1, 0]
                dy = seg[i2, 1] - seg[i1, 1]
                
                # convert to screen coordinates
                transform = ax.transData.transform
                p1 = transform((x_label, y_label))
                p2 = transform((x_label + dx, y_label + dy))                
                dx_screen = p2[0] - p1[0]
                dy_screen = p2[1] - p1[1]                
                angle = np.degrees(np.arctan2(dy_screen, dx_screen)) 
                
                # ---- keep text upright                
                if angle > 90:
                    angle -= 180
                elif angle < -90:
                    angle += 180

                # ---- normal vector
                norm = np.sqrt(dx**2 + dy**2)
                if norm == 0:
                    norm = 1.0

                nx = -dy / norm
                ny = dx / norm

                # ---- offset
                offset_scale = dim_meta.contour_dir * 0.065 * (np.max(y) - np.min(y))

                x_kw = x_label + nx * offset_scale
                y_kw = y_label + ny * offset_scale

                # ---- draw text
                txt = ax.text(
                    x_kw, y_kw,
                    dim_meta.keyword,
                    fontsize=8,
                    color=color,
                    rotation=angle,
                    rotation_mode='anchor',
                    ha='center',
                    va='center',
                )

                txt.set_path_effects([
                    pe.Stroke(linewidth=3, foreground='white'),
                    pe.Normal()
                ])

def _add_label_and_keywords1(ax,CS,x,y,i_label_loc,N_keys,dim_meta,Z_lim,color):    
        # ---- Contour label (robust non-overlapping version)
        segs = CS.allsegs[0]
        
        if len(segs) > 0:
        
            # Take longest segment
            seg = max(segs, key=lambda s: s.shape[0])
            
            if len(seg) > 0:
                # Choose label position along arc-length
                frac = (i_label_loc + 1) / (N_keys + 1)
            
                idx = int(frac * (len(seg) - 1))
                x_label, y_label = seg[idx]
            
                if Z_lim == 0:
                    label = dim_meta.label + r'$=1$'
                else:
                    label = dim_meta.label + rf'$=10^{{{int(Z_lim)}}}$'
            
                clabels_lim = ax.clabel(
                    CS,
                    fmt={Z_lim: label},
                    fontsize=7,
                    manual=[(x_label, y_label)]
                )
                
                for t in clabels_lim:
                    t.set_path_effects([
                        pe.Stroke(linewidth=3, foreground='white'),
                        pe.Normal()
                    ])
            # ---- Keyword placement
            if dim_meta.keyword:
            
                # --- Compute local angle of contour
                if len(seg) > 2 and idx > 0 and idx < len(seg) - 1:
                    dx = seg[idx + 1, 0] - seg[idx - 1, 0]
                    dy = seg[idx + 1, 1] - seg[idx - 1, 1]
                    angle = np.degrees(np.arctan2(dy, dx))
                else:
                    angle = 0.0
            
                # --- Offset position (perpendicular to contour)
                # normal vector = (-dy, dx)
                norm = np.sqrt(dx**2 + dy**2) if (dx != 0 or dy != 0) else 1.0
                nx = -dy / norm
                ny = dx / norm
            
                # scale offset with plot range (robust)
                offset_scale = dim_meta.contour_dir*0.05 * (np.max(y) - np.min(y))
            
                x_kw = x_label + nx * offset_scale
                y_kw = y_label + ny * offset_scale
            
                # --- Draw keyword
                txt = ax.text(
                    x_kw, y_kw,
                    dim_meta.keyword,
                    fontsize=8,
                    color=color,
                    rotation=angle,
                    rotation_mode='anchor',
                    ha='center',
                    va='center',
                )
            
                # --- White outline (your preferred style)
                txt.set_path_effects([
                    pe.Stroke(linewidth=3, foreground='white'),
                    pe.Normal()
                ])

def plot_map(grid, L_c, dim, cfg,  *, plot_structure=True):
    dim_to_plot = cfg.dim_to_plot
    nH = grid["nH_c"]
    T  = grid["T_c"]
    varied = grid["varied"]

    x = np.log10(nH)
    y = np.log10(T) if varied == "T" else np.log10(T * grid["Chi"])

    fig, ax = plt.subplots(figsize=(4.5, 3.))
    fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9)

    # ---------------------------------------------------
    # STRUCTURE CONTOURS
    # ---------------------------------------------------
    if plot_structure and L_c is not None:

        L_pc = L_c / cst.kpc_cgs * 1000
        Z_struct = np.log10(L_pc)

        levels = np.unique(np.int64(Z_struct))
        fmt = {l: rf'$10^{{{l}}}\,\rm pc$' for l in levels}

        CS = ax.contour(x, y, Z_struct,
                        levels=levels,
                        colors='gray',
                        linestyles='dotted')

        ax.clabel(CS, fontsize=7, fmt=fmt)

    # ---------------------------------------------------
    # DIMENSIONLESS NUMBERS
    # ---------------------------------------------------
    N_keys = len(dim_to_plot)
    i_label_loc = 0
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
        CS = ax.contour(
            x, y, Z,
            levels=[Z_lim],
            colors=color,
            linewidths=1.2,
        )
        
        
        # ---- Contour label and keywords
        _add_label_and_keywords(ax,CS,x,y,i_label_loc,N_keys,dim_meta,Z_lim,color)        
        i_label_loc += 1
            
    # ---------------------------------------------------
    # AXES
    # ---------------------------------------------------

    if varied == "T":
        ax.set_ylabel(r'$\log_{10}(T_{\rm c} \, \rm [K])$')
    else:
        ax.set_ylabel(r'$\log_{10}(T_{\rm h} \, \rm [K])$')

    ax.set_xlabel(r'$\log_{10}(n_{\rm H,c}\, \rm [cm^{-3}])$')
    

    return fig, ax