import numpy as np
import matplotlib.pyplot as plt
from .physics import constants as cst
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
from importlib.resources import files
from . import plotting_utils as u_plt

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
    

def plot_map(grid, L_c, dim, cfg,  *, plot_structure=True, fig=None, figsize=(4., 3.),ax=None):
    dim_to_plot = cfg.dim_to_plot
    
    x = grid[cfg.get('x')]
    y = grid[cfg.get('y')]
    if cfg.params[cfg.get('x')].plot_fac: x = x/cfg.params[cfg.get('x')].plot_fac
    if cfg.params[cfg.get('y')].plot_fac: y = y/cfg.params[cfg.get('y')].plot_fac
    x = np.log10(x)
    y = np.log10(y)

    if fig is None:
        fig, ax = plt.subplots(figsize=(4., 3.))
        fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9)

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
    
    # Compute optimal label positions
    label_indices, best_order = u_plt.multi_pass_refinement(
        CS, active_keys, cfg.Fast_plot,
        max_passes=500,dim=dim,fig=fig, n_steps=200,base_lr=0.5, 
        curvature_strength=10.0,curvature_dir_strength=2.5,repulsion_a=10.0)

    # Plot labels
    for k in best_order:        
        dim_meta = dim['meta'][k]      
        Z = np.log10(dim['value'][k])
        Z_lim = np.log10(dim_meta.lim)
        Z_low = Z_lim - 1.1*dim_meta.contour_dir
        color = dim_meta.color
        cmap = _fade_cmap(color,dim_meta.contour_dir)
        
        seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        idx = label_indices[k]
        x_label, y_label = seg[idx]
        label = rf"$\mathrm{{parameter\ }} i={k}$"        
        segs = CS[k].allsegs[0]

        if len(segs) > 0:

            seg = max(segs, key=lambda s: s.shape[0])

            if len(seg) > 0:
                # -------------------------
                # LABEL
                # -------------------------
                if Z_lim == 0:
                    label = dim_meta.label + r'$=1$'
                else:
                    label = dim_meta.label + rf'$=10^{{{int(Z_lim)}}}$'
                
                clabels_lim = ax.clabel(
                    CS[k],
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
                        fontsize=7,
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
            
    # ---------------------------------------------------
    # AXES
    # ---------------------------------------------------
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
        

    if fig is not None:
        return fig, ax
    else:
        return

def plot_map0(grid, L_c, dim, cfg,  *, plot_structure=True):
    dim_to_plot = cfg.dim_to_plot
    nH = grid["nH_c"]
    T  = grid["T_c"]
    varied = grid["varied"]

    x = np.log10(nH)
    y = np.log10(T) if varied == "T" else np.log10(T * grid["Chi"])

    fig, ax = plt.subplots(figsize=(4., 3.))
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

    # Compute optimal label positions
    label_indices, best_order = u_plt.multi_pass_refinement(
        CS, dim_to_plot, 
        max_passes=500,dim=dim,fig=fig, n_steps=200,base_lr=0.5, 
        curvature_strength=10.0,curvature_dir_strength=2.5,repulsion_a=10.0)

    # Plot labels
    for k in best_order:        
        dim_meta = dim['meta'][k]      
        Z = np.log10(dim['value'][k])
        Z_lim = np.log10(dim_meta.lim)
        Z_low = Z_lim - 1.1*dim_meta.contour_dir
        color = dim_meta.color
        cmap = _fade_cmap(color,dim_meta.contour_dir)
        
        seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        idx = label_indices[k]
        x_label, y_label = seg[idx]
        label = rf"$\mathrm{{parameter\ }} i={k}$"
        #ax.clabel(CS[k], fmt={0: label}, fontsize=7, manual=[(x_label, y_label)])
        
        segs = CS[k].allsegs[0]

        if len(segs) > 0:

            seg = max(segs, key=lambda s: s.shape[0])

            if len(seg) > 0:
                # -------------------------
                # LABEL
                # -------------------------
                if Z_lim == 0:
                    label = dim_meta.label + r'$=1$'
                else:
                    label = dim_meta.label + rf'$=10^{{{int(Z_lim)}}}$'
                
                clabels_lim = ax.clabel(
                    CS[k],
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
                        fontsize=7,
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
            
    # ---------------------------------------------------
    # AXES
    # ---------------------------------------------------

    if varied == "T":
        ax.set_ylabel(r'$\log_{10}(T_{\rm c} \, \rm [K])$')
    else:
        ax.set_ylabel(r'$\log_{10}(T_{\rm h} \, \rm [K])$')

    ax.set_xlabel(r'$\log_{10}(n_{\rm H,c}\, \rm [cm^{-3}])$')
    

    return fig, ax