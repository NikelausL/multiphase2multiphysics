"""
Label and keyword placement on regime maps.

Each dimensionless-number contour (e.g. Da = 1) receives two pieces of text:

* the **label** (e.g. ``Da = 1``), drawn ON the contour line by ``ax.clabel``,
  which breaks the line beneath it and rotates the text along the line;
* the **keyword** (e.g. ``Condensation``), drawn parallel to the label and
  offset from the line, on the side selected by ``DimensionlessNumber.contour_dir``.

The position of each label along its contour is chosen by a force-based
optimiser that slides the labels along their contours to

1. avoid overlaps between labels and keywords of different contours,
2. avoid stretches where the contour bends under the text,
3. keep every label and keyword inside the axes.

Design rule: the optimiser models EXACTLY what is drawn.
--------------------------------------------------------
* the label text is the full text given to ``clabel`` (``Da$=1$``), at the
  font size used for drawing (``LABEL_FONTSIZE``);
* the label angle is computed with ``clabel``'s own rule (see
  ``clabel_angle``);
* the keyword is offset along the screen normal of that angle;
* all geometry is in display pixels, so the result does not depend on the
  axis ranges (e.g. 7 dex in x and 4 dex in y).

Units: every length in this module is in display PIXELS unless the variable
name says ``_data`` (data coordinates of the plot, here log10 values).
"""
import warnings
from dataclasses import dataclass
from itertools import permutations

import colorsys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from scipy.special import expit
from tqdm import tqdm

# ==========================================================
# ------------------ Drawing constants --------------------
# ==========================================================
# Shared by the optimiser and by `plot_map`: change them here only.
LABEL_FONTSIZE = 8.               # font size of the contour label (pt)
KEYWORD_FONTSIZE = 8.             # font size of the keyword (pt)
TEXT_STROKE_WIDTH = 3.0          # white outline drawn around both texts (pt)
TEXT_PADDING = 1.0               # extra clearance kept around each text (pt)
KEYWORD_OFFSET_FRACTION = 0.072  # label-keyword distance, as a fraction of the axes height
TEXT_DARKENING = 0.5             # text darkening: 0 = colour of the contour line, 1 = black


# ==========================================================
# ------------------ Text helpers -------------------------
# ==========================================================
def contour_label_text(dim_meta):
    """
    Return the label string drawn on a contour, e.g. ``Da$=1$`` or ``Re$=10^{3}$``.

    Used both to draw the label and to measure it in the optimiser,
    so that both always see the same text.
    """
    log_limit = np.log10(dim_meta.lim)
    if log_limit == 0:
        return dim_meta.label + r'$=1$'
    return dim_meta.label + rf'$=10^{{{int(log_limit)}}}$'


def text_extent_px(fig, renderer, text, fontsize, cache, *, padded=True):
    """
    Return the (width, height) in pixels of an UNROTATED text.

    padded=False : bare text width, as used by ``clabel`` to compute its angle.
    padded=True  : text + white outline + padding, used to detect overlaps.
    Results are cached because the same strings are measured many times.
    """
    if not text:
        return 0.0, 0.0

    key = (text, fontsize, padded, fig.dpi)
    if key not in cache:
        # Same font properties as clabel (size only, the rest from rcParams).
        artist = Text(0.0, 0.0, text, fontproperties=FontProperties(size=fontsize))
        artist.set_figure(fig)
        bbox = artist.get_window_extent(renderer=renderer)
        width_px, height_px = bbox.width, bbox.height

        if padded:
            points_to_px = fig.dpi / 72.0
            margin_px = (0.5 * TEXT_STROKE_WIDTH + TEXT_PADDING) * points_to_px
            width_px += 2.0 * margin_px
            height_px += 2.0 * margin_px

        cache[key] = (width_px, height_px)

    return cache[key]


def darker_color(color, darkening=TEXT_DARKENING):
    """
    Return a darker shade of `color`, for texts drawn next to their contour.

    darkening = 0 : same colour as the contour line,
    darkening = 1 : black,
    in between, the lightness decreases linearly towards black.

    The colour is converted to hue-lightness-saturation and only its
    lightness is reduced, so the hue is kept and the text stays visibly
    associated with its line.
    """
    darkening = float(np.clip(darkening, 0.0, 1.0))
    hue, lightness, saturation = colorsys.rgb_to_hls(*to_rgb(color))
    return colorsys.hls_to_rgb(hue, lightness * (1.0 - darkening), saturation)


def keyword_offset_px(dim_meta, ax):
    """
    Signed distance (pixels) between a label centre and its keyword centre.

    The magnitude is a fixed fraction of the axes height.  The sign is
    `contour_dir`: combined with the contour direction (see
    `keyword_position_px`) it puts the keyword on the shaded side of the
    contour.
    """
    return dim_meta.contour_dir * KEYWORD_OFFSET_FRACTION * ax.bbox.height


def upright_angle_deg(angle_rad):
    """Convert an angle to degrees in [-90, 90) so the text is never upside-down
    (same convention as clabel's `rightside_up`)."""
    return (np.degrees(angle_rad) + 90.0) % 180.0 - 90.0


def keyword_position_px(label_centre_px, contour_direction_px, offset_px):
    """
    Keyword centre (pixels), given the label centre and the unit direction of
    the contour at the label (works on single points or (N, 2) arrays).

    The contour direction follows the order in which matplotlib traced the
    contour.  Matplotlib traces contours in a consistent sense with respect
    to the field, so ``contour_dir x normal`` always points to the same side
    of the contour (the shaded side), whatever its orientation on screen.
    """
    normal_px = np.stack([-contour_direction_px[..., 1],
                          contour_direction_px[..., 0]], axis=-1)
    return label_centre_px + offset_px * normal_px


# ==========================================================
# ------------------ Contour geometry ---------------------
# ==========================================================
def contour_arclength(points_px):
    """Cumulative arc length (pixels) along a polyline given in pixels."""
    step_lengths = np.hypot(*np.diff(points_px, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(step_lengths)])


def point_at_arclength(arc_px, points_px, s_px):
    """Interpolate the polyline position(s) at arc length(s) `s_px`."""
    return np.stack([np.interp(s_px, arc_px, points_px[:, 0]),
                     np.interp(s_px, arc_px, points_px[:, 1])], axis=-1)


def clabel_angle(arc_px, points_px, s_px, label_width_px):
    """
    Direction of the label at arc length `s_px`, with clabel's own rule.

    ``ax.clabel`` takes the two points of the contour located half a label
    width before and after the label centre (along the contour, in pixels)
    and aligns the text with the chord joining them.

    Returns
    -------
    angle_rad : angle of the chord, oriented along the contour (radians).
    direction_px : unit vector of that chord, (N, 2).
    """
    start = point_at_arclength(arc_px, points_px, s_px - 0.5 * label_width_px)
    end = point_at_arclength(arc_px, points_px, s_px + 0.5 * label_width_px)
    chord = end - start
    chord_length = np.maximum(np.hypot(chord[..., 0], chord[..., 1]), 1e-12)
    direction_px = chord / chord_length[..., None]
    angle_rad = np.arctan2(direction_px[..., 1], direction_px[..., 0])
    return angle_rad, direction_px


def bending_under_text(arc_px, points_px, s_px, window_px):
    """
    How much the contour bends under a text of width `window_px` (radians).

    Measured as the angle between the chord of the first half of the
    window and the chord of the second half: 0 for a straight line,
    pi/2 for a right-angle corner.  Using chords (and not vertex angles)
    makes it insensitive to the small zig-zags of contour vertices.
    """
    half = 0.5 * window_px
    before = point_at_arclength(arc_px, points_px, s_px - half)
    centre = point_at_arclength(arc_px, points_px, s_px)
    after = point_at_arclength(arc_px, points_px, s_px + half)

    first = centre - before
    second = after - centre
    angle_first = np.arctan2(first[..., 1], first[..., 0])
    angle_second = np.arctan2(second[..., 1], second[..., 0])

    # wrap the difference to [-pi, pi] before taking its size
    return np.abs(np.angle(np.exp(1j * (angle_second - angle_first))))


def rectangle_corners(centre, width, height, angle_rad):
    """Corners (..., 4, 2) of rotated rectangles, all in pixels."""
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    half_w, half_h = 0.5 * width, 0.5 * height
    corners = []
    for sign_w, sign_h in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        dx, dy = sign_w * half_w, sign_h * half_h
        corners.append(np.stack([centre[..., 0] + dx * cos_a - dy * sin_a,
                                 centre[..., 1] + dx * sin_a + dy * cos_a], axis=-1))
    return np.stack(corners, axis=-2)


def axes_clearance(corners, axes_bbox):
    """
    Smallest distance (pixels) between the corners of a text box and the
    axes edges.  Negative when part of the text is outside the axes.
    """
    x, y = corners[..., 0], corners[..., 1]
    clearance = np.minimum.reduce([x - axes_bbox.x0, axes_bbox.x1 - x,
                                   y - axes_bbox.y0, axes_bbox.y1 - y])
    return clearance.min(axis=-1)


def boundary_energy(clearance_px, padding_px=2.0, tau_px=2.0):
    """
    Smooth penalty (pixels) for a text close to, or beyond, the axes edge:
    ~0 when the clearance exceeds `padding_px`, then grows linearly with the
    overflow (softplus of width `tau_px`).
    """
    return tau_px * np.logaddexp(0.0, (padding_px - clearance_px) / tau_px)


# ==========================================================
# ------------------ Static contour data ------------------
# ==========================================================
@dataclass
class ContourAnnotation:
    """
    Everything the optimiser needs about one contour, precomputed at every
    vertex of its longest segment (the candidate label positions).
    Arrays have one entry per vertex.
    """
    key: str
    segment_data: np.ndarray       # (N, 2) contour vertices, data coordinates
    arc_px: np.ndarray             # (N,)  arc length along the contour (pixels)
    label_centre_px: np.ndarray    # (N, 2) label centre if placed at each vertex
    keyword_centre_px: np.ndarray  # (N, 2) keyword centre
    direction_px: np.ndarray       # (N, 2) unit chord direction (along the contour)
    text_angle_rad: np.ndarray     # (N,)  angle of both texts on screen (upright)
    label_size_px: tuple           # (width, height) of the padded label
    keyword_size_px: tuple         # (width, height) of the padded keyword, (0, 0) if none
    bending_rad: np.ndarray        # (N,)  bending of the contour under the texts
    edge_energy_px: np.ndarray     # (N,)  boundary energy of label + keyword
    feasible: np.ndarray           # (N,)  bool, allowed label positions (see build_contour_annotation)
    keyword_inside: np.ndarray     # (N,)  bool, keyword entirely inside the axes
    padding_px: float              # safety margin included in the padded sizes

    @property
    def length_px(self):
        """Arc length of the segment [pixels]."""
        return self.arc_px[-1]

    @property
    def feasible_arc_px(self):
        """Arc lengths [pixels] of the vertices where a label fits."""
        return self.arc_px[self.feasible]

    def vertex_index(self, s_px):
        """Index of the vertex closest to arc length `s_px`."""
        return int(np.argmin(np.abs(self.arc_px - s_px)))


def build_contour_annotation(key, contour_set, dim, ax, fig, renderer, text_cache,
                             *, hard_padding_px=1.0):
    """
    Precompute the label/keyword geometry of one contour at all its vertices.

    Only the longest segment of the contour carries the label.
    """
    segment_data = max(contour_set.allsegs[0], key=lambda s: s.shape[0])

    # Drop repeated vertices (zero-length steps) so that the arc length is
    # strictly increasing (needed by np.interp / np.gradient).
    points_px = ax.transData.transform(segment_data)
    keep = np.concatenate([[True], np.hypot(*np.diff(points_px, axis=0).T) > 1e-9])
    segment_data, points_px = segment_data[keep], points_px[keep]
    arc_px = contour_arclength(points_px)

    # ---- Texts, exactly as drawn
    if dim is None:
        label_text, keyword_text, offset_px = "Fiducial label", "", 0.0
    else:
        dim_meta = dim["meta"][key]
        label_text = contour_label_text(dim_meta)
        keyword_text = dim_meta.keyword or ""
        offset_px = keyword_offset_px(dim_meta, ax)

    # bare width: what clabel uses for its angle
    clabel_width_px, _ = text_extent_px(fig, renderer, label_text, LABEL_FONTSIZE,
                                        text_cache, padded=False)
    # padded sizes: what must not overlap
    label_size_px = text_extent_px(fig, renderer, label_text, LABEL_FONTSIZE, text_cache)
    keyword_size_px = text_extent_px(fig, renderer, keyword_text, KEYWORD_FONTSIZE, text_cache)

    # ---- Label angle (clabel rule) and keyword position at every vertex
    angle_along_contour, direction_px = clabel_angle(arc_px, points_px, arc_px,
                                                     clabel_width_px)
    text_angle_rad = np.radians(upright_angle_deg(angle_along_contour))
    label_centre_px = points_px
    keyword_centre_px = keyword_position_px(label_centre_px, direction_px, offset_px)

    # ---- Bending of the line under the widest of the two texts
    window_px = max(label_size_px[0], keyword_size_px[0])
    bending_rad = bending_under_text(arc_px, points_px, arc_px, window_px)

    # ---- Axes boundary: smooth energy and hard feasibility
    label_corners = rectangle_corners(label_centre_px, *label_size_px, text_angle_rad)
    label_clearance_px = axes_clearance(label_corners, ax.bbox)
    edge_energy_px = boundary_energy(label_clearance_px)
    keyword_clearance_px = np.full_like(arc_px, np.inf)
    if keyword_text:
        keyword_corners = rectangle_corners(keyword_centre_px, *keyword_size_px, text_angle_rad)
        keyword_clearance_px = axes_clearance(keyword_corners, ax.bbox)
        edge_energy_px = edge_energy_px + boundary_energy(keyword_clearance_px)

    # The label must also sit on the line: its full width has to fit
    # within the contour (otherwise clabel squeezes it at the line end).
    is_closed = np.allclose(segment_data[0], segment_data[-1])
    if is_closed:
        fits_on_line = np.ones_like(arc_px, dtype=bool)
    else:
        fits_on_line = ((arc_px >= 0.5 * clabel_width_px)
                        & (arc_px <= arc_px[-1] - 0.5 * clabel_width_px))

    label_inside = label_clearance_px >= hard_padding_px
    keyword_inside = keyword_clearance_px >= hard_padding_px

    # Allowed label positions (hard rule): the label sits on the line, and
    # both the label and its keyword are entirely inside the axes.
    # The figure is never aborted: if no position satisfies the rule, the
    # least important requirement is dropped with a warning (keyword first,
    # then label), and the boundary energy keeps the texts as far inside the
    # axes as possible.
    feasible = label_inside & keyword_inside & fits_on_line
    if not feasible.any():
        feasible = label_inside & fits_on_line
        if feasible.any():
            warnings.warn(
                f"The keyword of {key!r} cannot fit inside the axes wherever its "
                "label is placed: it will cross the axes edge. Consider a shorter "
                "keyword, removing it (keyword=''), or a larger figure.",
                stacklevel=2)
        else:
            feasible = fits_on_line if fits_on_line.any() else np.ones_like(fits_on_line)
            warnings.warn(
                f"The label of {key!r} cannot fit inside the axes; it is "
                "placed as well as possible.", stacklevel=2)

    return ContourAnnotation(
        key=key, segment_data=segment_data, arc_px=arc_px,
        label_centre_px=label_centre_px, keyword_centre_px=keyword_centre_px,
        direction_px=direction_px, text_angle_rad=text_angle_rad,
        label_size_px=label_size_px, keyword_size_px=keyword_size_px,
        bending_rad=bending_rad, edge_energy_px=edge_energy_px, feasible=feasible,
        keyword_inside=keyword_inside,
        padding_px=TEXT_PADDING * fig.dpi / 72.0,
    )


# ==========================================================
# ------------------ Helper on contour sets ---------------
# ==========================================================
def active_keys(CS, dim_to_plot, min_segment_points=5):
    """
    Determine which contour labels are active, i.e.
    have a valid contour segment inside the plot domain.
    Parameters
    ----------
    CS : dict
        Dictionary of matplotlib contour sets.
    dim_to_plot : list
        List of contour keys to test.
    min_segment_points : int, optional
        Minimum number of points required for a contour
        segment to be considered valid.

    Returns
    -------
    active_keys : List of valid contour keys.
    inactive_keys : List of invalid contour keys.
    """
    active_keys = []
    inactive_keys = []
    for k in dim_to_plot:
        # No contour level found
        if len(CS[k].allsegs[0]) == 0:
            continue

        # Keep sufficiently large segments only
        valid_segments = [seg for seg in CS[k].allsegs[0] if len(seg) >= min_segment_points]

        if len(valid_segments) == 0:
            continue

        # Reject degenerate segments (remove point like contours or other artefacts)
        valid = False

        for seg in valid_segments:
            ds = np.linalg.norm(np.diff(seg, axis=0),axis=1)
            total_length = np.sum(ds)
            if total_length > 0:
                valid = True
                break
        if valid:
            active_keys.append(k)
        else:
            inactive_keys.append(k)

    return active_keys,inactive_keys


# ==========================================================
# ------------------ Layout energy ------------------------
# ==========================================================
# The optimiser minimises ONE energy (in pixels).  The forces are minus its
# derivative along each contour, and the best restart is the one with the
# lowest value of this same energy.
#
#   E = sum over pairs of texts of different contours  U_repulsion
#     + curvature_strength * label height * bending under the texts
#     + boundary_strength  * boundary energy
#
# Repulsion between two rotated text boxes i and j whose centres are a
# distance d apart:
#   d_min = separation_factor * (half-extent of box i + half-extent of box j,
#           both projected on the line joining the centres)
#           -> the boxes cannot overlap when d > d_min
#   U     = (d_min / a) * softplus(a * (1 - d / d_min))
#   force = -dU/dd = expit(a * (1 - d / d_min))   (between 0 and 1, 0.5 at d = d_min)
# with a = repulsion_a the steepness of the repulsion.

def _text_objects(annotations, indices):
    """
    Gather all texts (labels and keywords) at the given label positions
    into flat arrays, for vectorised pair computations.
    """
    centres, half_sizes, angles, owners, directions = [], [], [], [], []
    for owner, (ann, idx) in enumerate(zip(annotations, indices)):
        texts = [(ann.label_centre_px[idx], ann.label_size_px)]
        if ann.keyword_size_px[0] > 0.0:
            texts.append((ann.keyword_centre_px[idx], ann.keyword_size_px))
        for centre, (width, height) in texts:
            centres.append(centre)
            half_sizes.append((0.5 * width, 0.5 * height))
            angles.append(ann.text_angle_rad[idx])
            owners.append(owner)
            directions.append(ann.direction_px[idx])
    return (np.array(centres), np.array(half_sizes), np.array(angles),
            np.array(owners), np.array(directions))


def _pair_geometry(centres, half_sizes, angles, owners, separation_factor):
    """
    Distances, unit vectors and minimum separations between all pairs of
    texts.  Pairs belonging to the same contour are masked out (a label and
    its own keyword move together).
    """
    separation = centres[:, None, :] - centres[None, :, :]           # (M, M, 2)
    distance = np.hypot(separation[..., 0], separation[..., 1]) + 1e-9
    unit = separation / distance[..., None]

    # half-extent of each box projected on the line joining the two centres
    text_axis = np.stack([np.cos(angles), np.sin(angles)], axis=1)    # (M, 2)
    text_normal = np.stack([-text_axis[:, 1], text_axis[:, 0]], axis=1)
    extent = (half_sizes[:, None, 0] * np.abs(np.einsum("ijk,ik->ij", unit, text_axis))
              + half_sizes[:, None, 1] * np.abs(np.einsum("ijk,ik->ij", unit, text_normal)))
    min_distance = separation_factor * (extent + extent.T)

    different_contour = owners[:, None] != owners[None, :]
    # Pairs on the same contour (including a text with itself, where the
    # separation is zero) are masked out by the callers: avoid dividing by zero
    min_distance = np.where(different_contour, min_distance, 1.0)
    return distance, unit, min_distance, different_contour


def layout_energy(annotations, indices, *, repulsion_a, curvature_strength,
                  boundary_strength, separation_factor):
    """Total energy (pixels) of a layout; `indices` are vertex indices."""
    centres, half_sizes, angles, owners, _ = _text_objects(annotations, indices)
    distance, _, min_distance, different = _pair_geometry(
        centres, half_sizes, angles, owners, separation_factor)

    z = repulsion_a * (1.0 - distance / min_distance)
    pair_energy = (min_distance / repulsion_a) * np.logaddexp(0.0, z)
    repulsion = 0.5 * np.sum(pair_energy[different])   # each pair appears twice

    contour_terms = sum(
        curvature_strength * ann.label_size_px[1] * ann.bending_rad[idx]
        + boundary_strength * ann.edge_energy_px[idx]
        for ann, idx in zip(annotations, indices))

    return repulsion + contour_terms


def count_overlapping_texts(annotations, indices):
    """
    Number of pairs of texts (from different contours) whose rotated boxes
    overlap, with the exact separating-axis test.  This is what the reader
    sees, unlike the smooth repulsion energy used to move the labels.

    The boxes tested are the PAINTED texts (text + white outline): the extra
    safety margin `TEXT_PADDING` is removed, so two texts that only share
    their margins are not counted as overlapping.
    """
    centres, half_sizes, angles, owners, _ = _text_objects(annotations, indices)
    padding_px = annotations[0].padding_px if annotations else 0.0
    half_sizes = np.maximum(half_sizes - padding_px, 0.0)
    corners = rectangle_corners(centres, 2.0 * half_sizes[:, 0], 2.0 * half_sizes[:, 1], angles)
    # candidate separating axes: the two edge directions of each box
    axes = np.stack([np.stack([np.cos(angles), np.sin(angles)], axis=1),
                     np.stack([-np.sin(angles), np.cos(angles)], axis=1)], axis=1)  # (M, 2, 2)

    n_overlaps = 0
    n_texts = len(centres)
    for i in range(n_texts):
        for j in range(i + 1, n_texts):
            if owners[i] == owners[j]:
                continue
            separated = False
            for axis in np.concatenate([axes[i], axes[j]]):
                proj_i, proj_j = corners[i] @ axis, corners[j] @ axis
                if proj_i.max() < proj_j.min() or proj_j.max() < proj_i.min():
                    separated = True
                    break
            n_overlaps += not separated
    return n_overlaps


def layout_score(annotations, indices, energy):
    """
    Score used to pick the best restart, compared in this order:
    1. number of overlapping texts,
    2. number of keywords crossing the axes edge,
    3. layout energy (curvature, residual crowding, edge distance).
    """
    keywords_outside = sum(not ann.keyword_inside[idx]
                           for ann, idx in zip(annotations, indices))
    return (count_overlapping_texts(annotations, indices), keywords_outside, energy)


# ==========================================================
# ------------------ Force-based optimisation -------------
# ==========================================================
def _snap_to_feasible(ann, s_px):
    """
    Keep the label position continuous while it stays in a feasible stretch
    of the contour; if it enters an infeasible stretch (texts outside the
    axes, label beyond the line end), move it to the closest feasible vertex.

    Positions are NOT rounded to vertices: rounding would cancel any step
    shorter than half the vertex spacing and freeze the optimisation.
    """
    s_px = float(np.clip(s_px, ann.arc_px[0], ann.arc_px[-1]))
    if ann.feasible[ann.vertex_index(s_px)]:
        return s_px
    candidates = ann.feasible_arc_px
    return candidates[np.argmin(np.abs(candidates - s_px))]


def optimise_label_positions(annotations, s_init_px, *, n_steps=200, base_lr=0.5,
                             repulsion_a=4.0, curvature_strength=2.0,
                             boundary_strength=1.0, separation_factor=1.1,
                             tolerance_px=0.25):
    """
    Slide every label along its contour to minimise `layout_energy`.

    Parameters
    ----------
    annotations : list of ContourAnnotation
    s_init_px : list of float
        Initial arc length (pixels) of each label.
    n_steps : int
        Maximum number of steps (stops earlier once converged).
    base_lr : float
        Step size: a unit force moves a label by `base_lr` label heights.
    repulsion_a : float
        Steepness of the repulsion (larger = harder contact).
    curvature_strength : float
        Weight of the bending penalty (per radian, in units of label height).
    boundary_strength : float
        Weight of the axes-boundary penalty.
    separation_factor : float
        Required gap between texts, as a multiple of their touching distance.
    tolerance_px : float
        Convergence: stop when no label moved more than this for 5 steps.

    Returns
    -------
    indices : list of int, vertex index of each label.
    energy : float, layout energy at those positions.
    """
    s_px = [_snap_to_feasible(ann, s) for ann, s in zip(annotations, s_init_px)]

    # Derivatives along each contour of its own energy terms (bending +
    # boundary).  They do not depend on the other labels: compute once.
    contour_gradients = [
        np.gradient(curvature_strength * ann.label_size_px[1] * ann.bending_rad
                    + boundary_strength * ann.edge_energy_px, ann.arc_px)
        if len(ann.arc_px) > 1 else np.zeros(1)
        for ann in annotations]

    quiet_steps = 0
    for _ in range(n_steps):
        indices = [ann.vertex_index(s) for ann, s in zip(annotations, s_px)]

        # ---- repulsion forces, projected on each contour direction
        centres, half_sizes, angles, owners, directions = _text_objects(annotations, indices)
        distance, unit, min_distance, different = _pair_geometry(
            centres, half_sizes, angles, owners, separation_factor)
        push = expit(repulsion_a * (1.0 - distance / min_distance)) * different  # (M, M)
        # force on text i = sum_j push_ij * (unit_ij . direction of i's contour)
        along_contour = np.einsum("ij,ijk,ik->i", push, unit, directions)
        forces = np.bincount(owners, weights=along_contour, minlength=len(annotations))

        # ---- bending and boundary forces: minus the energy gradient
        for k, ann in enumerate(annotations):
            forces[k] -= np.interp(s_px[k], ann.arc_px, contour_gradients[k])

        # ---- move, then project back onto the feasible positions
        largest_move = 0.0
        for k, ann in enumerate(annotations):
            step_px = base_lr * ann.label_size_px[1] * forces[k]
            new_s = _snap_to_feasible(ann, s_px[k] + step_px)
            largest_move = max(largest_move, abs(new_s - s_px[k]))
            s_px[k] = new_s

        quiet_steps = quiet_steps + 1 if largest_move < tolerance_px else 0
        if quiet_steps >= 5:
            break

    indices = [ann.vertex_index(s) for ann, s in zip(annotations, s_px)]
    energy = layout_energy(annotations, indices, repulsion_a=repulsion_a,
                           curvature_strength=curvature_strength,
                           boundary_strength=boundary_strength,
                           separation_factor=separation_factor)
    return indices, energy


def make_label_orders(keys, max_passes, random_state=0):
    """Orders in which the labels are placed: all permutations (up to 6 labels), else random ones."""
    keys = tuple(keys)
    if len(keys) <= 6:
        orders = list(permutations(keys))
        rng = np.random.default_rng(random_state)
        rng.shuffle(orders)
        return orders[:max_passes]

    rng = np.random.default_rng(random_state)

    orders = [keys]
    seen = {keys}

    while len(orders) < max_passes:
        order = tuple(rng.permutation(keys))

        if order not in seen:
            seen.add(order)
            orders.append(order)

    return orders


def initial_positions(annotations, pass_index):
    """
    Starting arc lengths (pixels) for one restart.

    pass 0 : labels spread evenly along their contours (10% to 80%);
    later  : one random feasible position per label, reproducible
             (the random generator is seeded with the pass index).
    """
    if pass_index == 0:
        n = len(annotations)
        fractions = [0.1 + 0.7 * i / max(n - 1, 1) for i in range(n)]
        return [f * ann.length_px for f, ann in zip(fractions, annotations)]

    rng = np.random.default_rng(pass_index)
    return [rng.choice(ann.feasible_arc_px) for ann in annotations]


# ==========================================================
# ------------------ Multi-pass refinement ----------------
# ==========================================================
def multi_pass_refinement(CS, dim_to_plot, Fast_plot, fig, ax, max_passes=400,
                          dim=None, **kwargs):
    """
    Optimise label positions from several starting layouts and keep the best.

    Parameters
    ----------
    CS : dict
        Contour sets (each with a single level), keyed like `dim_to_plot`.
    dim_to_plot : list
        Keys of the contours to label.
    Fast_plot : bool
        If True, a single step per restart (quick preview).
    max_passes : int
        Maximum number of restarts.
    dim : dict or None
        `res['dimensionless']`, providing label, keyword and contour_dir.
    **kwargs :
        Passed to `optimise_label_positions` (n_steps, base_lr, repulsion_a,
        curvature_strength, boundary_strength, separation_factor).

    Returns
    -------
    best_label_indices : dict
        Vertex index of each label on the longest segment of its contour.
    best_order : tuple
        Order in which to draw the labels.
    """
    keys = list(dim_to_plot)
    if not keys:
        return {}, ()

    # The renderer is needed to measure texts in pixels: draw the figure once
    # so that the axes position and limits are final.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_cache = {}

    annotations_by_key = {
        k: build_contour_annotation(k, CS[k], dim, ax, fig, renderer, text_cache)
        for k in keys}

    run_kwargs = dict(kwargs)
    if Fast_plot:
        run_kwargs["n_steps"] = 1

    label_orders = make_label_orders(keys, max_passes=max_passes, random_state=0)

    best_label_indices, best_order, best_score = None, None, None
    for pass_index, order in tqdm(enumerate(label_orders), total=len(label_orders),
                                  desc="Keep calm, plotting in progress:"):
        annotations = [annotations_by_key[k] for k in order]
        indices, energy = optimise_label_positions(
            annotations, initial_positions(annotations, pass_index), **run_kwargs)
        if not np.isfinite(energy):
            energy = np.inf
        score = layout_score(annotations, indices, energy)

        # keep the first result in any case, then the best score
        if best_score is None or score < best_score:
            best_score = score
            best_order = order
            best_label_indices = {ann.key: idx for ann, idx in zip(annotations, indices)}

    # Indices refer to the segment without repeated vertices: convert them to
    # the index of the same point on the original longest segment.
    for k in keys:
        original = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        point = annotations_by_key[k].segment_data[best_label_indices[k]]
        best_label_indices[k] = int(np.argmin(np.hypot(*(original - point).T)))

    return best_label_indices, best_order


# ==========================================================
# ------------------ Keyword from the drawn label ---------
# ==========================================================
def keyword_from_drawn_label(label_artist, segment_data, label_index, dim_meta, ax):
    """
    Position (data coordinates) and rotation (degrees) of a keyword, computed
    from the label AS DRAWN by clabel, so that both texts share the same angle.

    Parameters
    ----------
    label_artist : matplotlib Text created by `ax.clabel`.
    segment_data : (N, 2) contour segment carrying the label (data coordinates).
    label_index : vertex index of the label on that segment.
    dim_meta : DimensionlessNumber (keyword offset and contour_dir).
    """
    label_centre_px = ax.transData.transform(label_artist.get_position())
    rotation_deg = upright_angle_deg(np.radians(label_artist.get_rotation()))
    text_axis_px = np.array([np.cos(np.radians(rotation_deg)),
                             np.sin(np.radians(rotation_deg))])

    # Orient the text axis along the contour (keeping the text upright may
    # have flipped it), so that contour_dir selects the same side of the
    # contour as in the optimiser.
    points_px = ax.transData.transform(segment_data)
    before = points_px[max(label_index - 1, 0)]
    after = points_px[min(label_index + 1, len(points_px) - 1)]
    if np.dot(after - before, text_axis_px) < 0:
        text_axis_px = -text_axis_px

    keyword_px = keyword_position_px(label_centre_px, text_axis_px,
                                     keyword_offset_px(dim_meta, ax))
    keyword_data = ax.transData.inverted().transform(keyword_px)
    return keyword_data, rotation_deg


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
        CS[f"{i}"] = ax.contour(x, y, Z[i], levels=[0], linewidths=1.2)

    # Compute optimal label positions
    keys = list(CS.keys())
    label_indices, best_order = multi_pass_refinement(
        CS, keys, Fast_plot=False, fig=fig, ax=ax, max_passes=50)

    # Plot labels
    for k in best_order:
        seg = max(CS[k].allsegs[0], key=lambda s: s.shape[0])
        x_label, y_label = seg[label_indices[k]]
        ax.clabel(CS[k], fmt={0: "Fiducial label"}, fontsize=LABEL_FONTSIZE,
                  manual=[(x_label, y_label)])

    plt.show()
