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
        

def plot_map(grid, L_c, dim, cfg,  *, plot_structure=True):
    dim_to_plot = cfg.dim_to_plot
    nH = grid["nH_c"]
    T  = grid["T_c"]
    varied = grid["varied"]

    x = np.log10(nH)
    y = np.log10(T) if varied == "T" else np.log10(T * grid["Chi"])

    fig, ax = plt.subplots(figsize=(6., 4.))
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
            #z_order=dim['z_order'][key]
        )

        # ---- Contour line at limit
        CS = ax.contour(
            x, y, Z,
            levels=[Z_lim],
            colors=color,
            linewidths=1.2
        )
        
        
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
                Z_kw = np.log10(dim_meta.keyword_loc * dim_meta.lim)            
                CS_kw = ax.contour(
                    x, y, Z,
                    levels=[Z_kw],
                    colors='none'
                )
                segs_kw = CS_kw.allsegs[0]
                # Take longest segment
                seg_kw = max(segs_kw, key=lambda s: s.shape[0])
                # check if line is in the plot
                if (len(segs_kw) > 0) and (len(seg_kw) > 0):                
                    clabels_kw = ax.clabel(
                        CS_kw,
                        fmt={Z_kw: dim_meta.keyword},
                        fontsize=7,
                        colors=color,
                        manual=[(x_label, y_label)]
                    )
                    for t in clabels_kw:
                        t.set_path_effects([
                            pe.Stroke(linewidth=3, foreground='white'),
                            pe.Normal()
                        ])
        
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