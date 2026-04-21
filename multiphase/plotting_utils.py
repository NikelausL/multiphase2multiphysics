import numpy as np
import matplotlib.pyplot as plt
from itertools import permutations

# ==========================================================
# ------------------ Helper functions ---------------------
# ==========================================================
def initialize_greedy_positions(CS, dim_to_plot, restart_index=0):
    """
    Greedy initialization of label positions along contours.
    This function assigns initial positions to labels based on their arc-length parametrization.
    The initial positions are spread evenly along the contour but vary deterministically
    based on the contour index and a provided restart_index for slight randomness.

    Parameters
    ----------
    CS : dict
        Contour sets (each with a single level)
    dim_to_plot : list
        Keys of the contours to place labels
    restart_index : int, optional
        Used to slightly vary the initial positions (default is 0)

    Returns
    -------
    initial_positions : dict
        Dictionary of initial positions along the arc-length parameter (0-1) for each contour key
    """
    
    # Dictionary to store initial positions
    initial_positions = {}
    
    # Get the list of contour keys
    contour_keys = list(dim_to_plot)
    
    # Loop over the contour keys and initialize positions
    for i, key in enumerate(contour_keys):
        # Extract contour segments and compute arc-length parametrization
        segment = max(CS[key].allsegs[0], key=lambda s: s.shape[0])  # Choose the largest segment
        distances = np.sqrt(np.sum(np.diff(segment, axis=0)**2, axis=1))
        arc_length = np.concatenate([[0], np.cumsum(distances)])
        arc_length /= arc_length[-1] if arc_length[-1] != 0 else 1.0
        
        # Spread initial positions along the contour
        num_contours = len(contour_keys)
        spread_factor = (i + restart_index) % num_contours
        initial_positions[key] = 0.1 + 0.7 * (spread_factor) / max(num_contours - 1, 1)
    
    return initial_positions

def get_label_size(fig, text, fontsize=7):
    """
    Estimate the label size based on figure dimensions and font size.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure object to obtain the size and DPI information.
    text : str
        The text to be used for the label.
    fontsize : int
        The font size for the label.
    
    Returns
    -------
    label_size : float
        The estimated size of the label.
    """
    if fig:
        fig_width, fig_height = fig.get_size_inches()
    
        # Scale factor for text based on figure size (this is a heuristic)
        normalized_width = fig_width / 4.0  # Normalize width to 4 inches
        normalized_height = fig_height / 3.0  # Normalize height to 3 inches
    
        # Estimate the label size as a function of font size and figure size
        label_base_size = 0.05 + 0.01 * len(text) if len(text) > 0 else 0.1
    
        # Estimate the size by scaling with figure size and font size
        label_size = label_base_size * normalized_width * normalized_height * (fontsize / 7.0)
    else:
        # Estimate the label size as a function of font size and figure size
        label_size = 0.05 + 0.01 * len(text) if len(text) > 0 else 0.1

    return label_size

def compute_label_safety_distance(label_size, min_label_size=0.14, max_label_size=0.34):
    """
    Compute the safety distance factor for keeping labels within plot bounds, 
    adjusting based on the label size.
    """
    # Calculate factor `a` based on a linear relationship with label size
    a = 1.4 - (label_size - max_label_size) * (0.34 / (max_label_size - min_label_size))
    # Clamp the factor `a` to be within the desired range
    a = np.clip(a, 1., 1.9)
    
    return a

# ==========================================================
# ------------------ Force-based optimization -------------
# ==========================================================
def compute_label_indices(CS, dim_to_plot, dim=None, fig=None, s_pos_init=None,
                          n_steps=500, base_lr=0.05,
                          curvature_strength=1.6, curvature_dir_strength=0.8,
                          repulsion_a=5.0):
    """
    Force-based label placement along contours with optimization for repulsion and curvature.

    Parameters
    ----------
    CS : dict
        Contour sets (each with a single level)
    dim_to_plot : list
        Keys of the contours to place labels
    s_pos_init : dict or None
        Initial positions along contours (0-1). If None, greedy initialization used.
    n_steps : int
        Number of optimization steps
    base_lr : float
        Base learning rate for gradient updates
    curvature_strength : float
        Weight of curvature repulsion
    curvature_dir_strength : float
        Weight of directional curvature repulsion
    repulsion_a : float
        Parameter controlling steepness of sigmoid repulsion

    Returns
    -------
    label_indices : dict
        Index along each contour segment where label should be placed
    """
    # -----------------------------
    # Contour parametrization + label sizes
    # -----------------------------
    contours = {}
    label_sizes = {}
    
    for k in dim_to_plot:
        # Select the largest segment of the contour
        seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        ds = np.sqrt(np.sum(np.diff(seg, axis=0)**2, axis=1))
        arc = np.concatenate([[0], np.cumsum(ds)])
        arc /= arc[-1] if arc[-1] != 0 else 1.0
        contours[k] = (seg, arc)
        
        # Estimate label size based on the keyword length
        keyword = dim['meta'][k].keyword if dim else r"Long fiducial keyword sentence here"
        label_sizes[k] = get_label_size(fig, keyword, fontsize=7)

    # -----------------------------
    # Initialize positions
    # -----------------------------
    s_pos = s_pos_init.copy() if s_pos_init is not None else initialize_greedy_positions(CS, dim_to_plot, restart_index=0)
    
    keys = list(dim_to_plot)

    # -----------------------------
    # Optimization loop
    # -----------------------------
    for _ in range(n_steps):
        # Store geometry and forces
        positions, tangents, normals, curvatures, forces = {}, {}, {}, {}, {k: 0.0 for k in keys}

        # Compute geometry
        for k in keys:
            seg, arc = contours[k]
            s = s_pos[k]
            idx = np.searchsorted(arc, s)
            idx = np.clip(idx, 2, len(seg)-3)
            pos = seg[idx]

            # Tangent vector
            t = seg[idx+1] - seg[idx-1]
            t_norm = np.linalg.norm(t)
            t = t / t_norm if t_norm != 0 else t

            # Normal vector (2D assumption)
            n = np.array([-t[1], t[0]])

            # Curvature (second derivative) and directional curvature
            d2 = seg[idx+1] - 2*seg[idx] + seg[idx-1]
            curvature = np.linalg.norm(d2)
            d2_left = seg[idx] - seg[idx-1]
            d2_right = seg[idx+1] - seg[idx]
            curvature_dir = np.linalg.norm(d2_right) - np.linalg.norm(d2_left)
            
            positions[k], tangents[k], normals[k], curvatures[k] = pos, t, n, (curvature, curvature_dir)

        # Repulsion forces (sigmoid)
        for i, ki in enumerate(keys):
            for j, kj in enumerate(keys):
                if i >= j:
                    continue
                d = positions[ki] - positions[kj]
                dist = np.linalg.norm(d) + 1e-6
                min_dist = label_sizes[ki] + label_sizes[kj]
                if dist < min_dist:
                    f_mag = 1 / (1 + np.exp(min_dist*(dist - min_dist)))
                    f_vec = f_mag * d / dist
                    forces[ki] += np.dot(f_vec, tangents[ki]) + np.dot(f_vec, normals[ki])
                    forces[kj] -= np.dot(f_vec, tangents[kj]) + np.dot(f_vec, normals[kj])

        # Curvature-aware forces
        for k in keys:
            curvature, curvature_dir = curvatures[k]
            forces[k] -= curvature_strength * curvature
            forces[k] -= curvature_dir_strength * curvature_dir
            
        # Adaptive learning rate
        for k in keys:
            seg, arc = contours[k]
            lr = base_lr * (arc[-1] - arc[0])
            s_pos[k] += lr * forces[k]
            d_ = label_sizes[k] *  compute_label_safety_distance(label_sizes[k] )
            s_pos[k] = np.clip(s_pos[k], d_, 1.0 - d_)

        # Apply vertical shift (dy) to account for keyword text position
        for k in keys:
            if dim:
                dim_meta = dim['meta'][k]
                offset_scale = dim_meta.contour_dir * 0.025 * (np.max(seg[:, 1]) - np.min(seg[:, 1]))
            else:
                offset_scale = 0.
            dy = offset_scale            
            s_pos[k] += dy

    # Convert s_pos to indices
    label_indices = {k: np.clip(np.searchsorted(arc, s_pos[k]), 0, len(seg)-1) for k, (seg, arc) in contours.items()}

    return label_indices

# ==========================================================
# ------------------ Multi-pass refinement ----------------
# ==========================================================

def multi_pass_refinement0(CS, dim_to_plot, max_passes=1000, dim = None, fig=None, **kwargs):
    """
    Multi-pass label optimization using different label orders.
    
    Parameters
    ----------
    CS : dict
        Contour sets (each with a single level)
    dim_to_plot : list
        Keys of the contours to place labels
    max_passes : int
        Maximum number of passes (limits number of permutations)
    **kwargs : passed to compute_label_indices
    
    Returns
    -------
    best_label_indices : dict
        Optimal label indices along contour segments
    """
    best_label_indices = None
    best_order = None
    best_cost = np.inf

    # Generate all permutations of label orders
    label_orders = list(permutations(dim_to_plot))
    if len(label_orders) > max_passes:
        np.random.shuffle(label_orders)
        label_orders = label_orders[:max_passes]

    for order_idx, order in enumerate(label_orders):
        # Greedy initialization based on this order
        s_pos_init = initialize_greedy_positions(CS, order, restart_index=order_idx)
        label_indices = compute_label_indices(CS, order, dim=dim, fig=fig, s_pos_init=s_pos_init, **kwargs)

        # Evaluate cost (repulsion + curvature)
        cost = 0.0
        positions = {}
        label_sizes = {}
        for k in order: 
            seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
            idx = label_indices[k]
            positions[k] = seg[idx]
            
            keyword = dim['meta'][k].keyword if dim else r"Long fiducial keyword sentence here"
            label_sizes[k] = get_label_size(fig, keyword, fontsize=7)

        for i, ki in enumerate(order):
            for j, kj in enumerate(order):
                if i >= j:
                    continue
                d = np.linalg.norm(positions[ki] - positions[kj])
                min_dist = label_sizes[ki] + label_sizes[kj]
                if d < min_dist:
                    cost += (min_dist - d)**2

        if cost < best_cost:
            best_cost = cost
            best_label_indices = label_indices
            best_order = order

    return best_label_indices, best_order

def multi_pass_refinement(CS, dim_to_plot, max_passes=1000, dim=None, fig=None, **kwargs):
    """
    Multi-pass label optimization using different label orders, based on a cost function
    that incorporates both label repulsion and curvature.
    
    Parameters
    ----------
    CS : dict
        Contour sets (each with a single level)
    dim_to_plot : list
        Keys of the contours to place labels
    max_passes : int
        Maximum number of passes (limits number of permutations)
    **kwargs : passed to compute_label_indices
    
    Returns
    -------
    best_label_indices : dict
        Optimal label indices along contour segments
    best_order : list
        The best order of labels found
    """
    best_label_indices = None
    best_order = None
    best_cost = np.inf

    # Generate all permutations of label orders
    label_orders = list(permutations(dim_to_plot)) if len(dim_to_plot) <= 6 else [dim_to_plot]  # Avoid factorial blowup
    if len(label_orders) > max_passes:
        np.random.shuffle(label_orders)
        label_orders = label_orders[:max_passes]

    for order_index, order in enumerate(label_orders):
        # Initialize label positions greedily based on this order
        s_pos_init = initialize_greedy_positions(CS, order, restart_index=order_index)
        
        # Compute label indices for the current order
        label_indices = compute_label_indices(CS, order, dim=dim, fig=fig, s_pos_init=s_pos_init, **kwargs)

        # Evaluate the cost based on repulsion and curvature
        cost = 0.0
        positions = {}
        label_sizes = {}

        for k in order: 
            seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
            idx = label_indices[k]
            positions[k] = seg[idx]
            keyword = dim['meta'][k].keyword if dim else ""
            label_sizes[k] = get_label_size(fig, keyword, fontsize=7)

        # Compute the repulsion cost for label pairs
        for i, ki in enumerate(order):
            for j, kj in enumerate(order):
                if i >= j:
                    continue
                d = np.linalg.norm(positions[ki] - positions[kj])
                min_dist = label_sizes[ki] + label_sizes[kj]
                if d < min_dist:
                    cost += (min_dist - d) ** 2

        # Update best configuration if the current one has lower cost
        if cost < best_cost:
            best_cost = cost
            best_label_indices = label_indices
            best_order = order

    return best_label_indices, best_order

# ==========================================================
# ------------------ Example usage ------------------------
# ==========================================================

if __name__ == "__main__":
    # Build test data
    x = np.linspace(0, 5, 100)
    y = np.linspace(-3, 3, 100)
    Z = np.empty((5, 100, 100))
    Z[0, :, :] = x[None, :] - y[:, None]
    Z[1, :, :] = x[None, :] - y[:, None]**2
    Z[2, :, :] = x[None, :]**2 - y[:, None]**3
    Z[3, :, :] = x[None, :]**2 + y[:, None]**3
    Z[4, :, :] = x[None, :] + 2*y[:, None]**5

    # Plot contours
    CS = {}
    fig, ax = plt.subplots(figsize=(4., 3.))
    fig.subplots_adjust(bottom=0.2, top=0.85, left=0.2, right=0.9)
    for i in range(len(Z)):
        Z_lim = 0
        CS[f"{i}"] = ax.contour(x, y, Z[i], levels=[Z_lim], linewidths=1.2)

    # Compute optimal label positions
    keys = list(CS.keys())
    label_indices, best_order = multi_pass_refinement(
        CS, keys, max_passes=500,
        n_steps=200,
        base_lr=0.5,
        curvature_strength=10.0,
        curvature_dir_strength=2.5,
        repulsion_a=10.0
    )

    # Plot labels
    for k in best_order:
        seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        idx = label_indices[k]
        x_label, y_label = seg[idx]
        label = rf"$\mathrm{{parameter\ }} i={k}$"
        ax.clabel(CS[k], fmt={0: label}, fontsize=7, manual=[(x_label, y_label)])

    plt.show()