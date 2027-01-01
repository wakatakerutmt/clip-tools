"""CSP's フチ (layer effect "edge"): how far the border reaches around a
layer's drawn pixels, and drawing the layer over it."""

from __future__ import annotations

import cv2
import numpy as np

from clip_tools.composite.leaf import edge_effect, flag_on, keyframe_matrix
from clip_tools.constants import LayerComposite
from clip_tools.composite.placement import place_raster_on_canvas


# Coverage of CSP's フチ is ``width + reach - distance`` (clipped to 0-1), the
# distance from the nearest drawn pixel. Fitted on CSP's flattened export:
# - older CSP (#105): drawn pixels are alpha >= 0.5 and reach is 1.5, so width
#   3.0 covers 3 px fully and the 4th at half (mean difference 0.40 -> 0.004 /
#   255); only width 3.0 has been checked
# - ``LayerEffectEdgeNewRender`` = 1 (#112): the distance is from the nearest
#   pixel with any alpha, which reaches further the more opaque it is, and the
#   border fades out over 1 / 0.6 px: coverage is
#   ``0.6 * (width + 0.9 + 0.9 * that pixel's alpha - distance)``. Taking the
#   most coverage over all nearby pixels, or ignoring faint ones, fits worse.
#   Fitted on antialiased lines, whose nearest pixel is never opaque: next to
#   an opaque pixel (an aliased edge) the border fades twice as fast around
#   the same half-covered distance (#243, fitted on CSP's export; a mean
#   coverage error of 0.084 -> 0.070 there, the antialiased lines unchanged)
_EDGE_REACH = 1.5
EDGE_NEW_REACH = 0.9
EDGE_NEW_ALPHA_REACH = 0.9
EDGE_NEW_SLOPE = 0.6
EDGE_NEW_HARD_STEEPEN = 2.0


def edge_reach(new_render: bool) -> float:
    """How far past its width a フチ can reach."""
    return EDGE_NEW_REACH + EDGE_NEW_ALPHA_REACH if new_render else _EDGE_REACH


def edge_pad(layer, width: float, view_scale: float = 1.0) -> int:
    """Pixels of ``layer``'s own a フチ of ``width`` can reach past its drawn
    pixels, when the canvas shows it ``view_scale`` times larger."""
    new_render = flag_on(layer.metadata, "layer_effect_edge_new_render")
    return int(np.ceil((width + edge_reach(new_render)) / view_scale)) + 1


def edge_coverage(
    alpha: np.ndarray, width: float, new_render: bool = False, view_scale: float = 1.0
) -> np.ndarray:
    """Coverage (0-1) of a フチ of ``width`` px around the drawn pixels of
    ``alpha`` (H, W); 1 on the drawn pixels themselves.

    ``view_scale`` is how much larger the canvas shows ``alpha`` (a 2D camera
    zoomed in): CSP lays the border ``width`` canvas pixels wide, so the
    distances are measured in canvas pixels (#287)."""
    inside = alpha > 0 if new_render else alpha >= 0.5
    reach = edge_reach(new_render)
    cover = np.zeros(alpha.shape, dtype=np.float32)
    if not inside.any():
        return cover
    margin = int(np.ceil((width + reach) / view_scale)) + 1
    ys, xs = np.nonzero(inside)
    y0, y1 = max(0, ys.min() - margin), min(alpha.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(alpha.shape[1], xs.max() + margin + 1)
    outside = (~inside[y0:y1, x0:x1]).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist *= view_scale
    if not new_render:
        cover[y0:y1, x0:x1] = np.clip(width + reach - dist, 0.0, 1.0)
        return cover
    # the labelled transform only finds the nearest drawn pixel: it ignores
    # DIST_MASK_PRECISE, so the distance comes from the call above. Labels
    # number the drawn pixels from 1 in raster order
    _, label = cv2.distanceTransformWithLabels(
        outside, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.concatenate(([0.0], alpha[y0:y1, x0:x1][outside == 0]))[label]
    reach = EDGE_NEW_REACH + EDGE_NEW_ALPHA_REACH * nearest
    soft = EDGE_NEW_SLOPE * (width + reach - dist)
    hard = 0.5 + EDGE_NEW_HARD_STEEPEN * (soft - 0.5)
    cover[y0:y1, x0:x1] = np.clip(np.where(nearest >= 1.0, hard, soft), 0.0, 1.0)
    cover[y0:y1, x0:x1][outside == 0] = 1.0
    return cover


def edge_cover_on_canvas(
    raster: np.ndarray, layer, width: float, viewport=None, view_scale: float = 1.0
) -> np.ndarray:
    """フチ coverage of ``raster`` placed on the canvas as (H, W, 1), or on
    ``viewport`` (left, top, right, bottom) of it, which may reach past it.

    Computed on the whole raster, padded by the border's reach, before it is
    cropped: a border reaches into the canvas (and the viewport) from pixels
    drawn outside them."""
    alpha = raster[..., 3].astype(np.float32)
    if raster.dtype == np.uint8:
        alpha /= 255.0
    new_render = flag_on(layer.metadata, "layer_effect_edge_new_render")
    pad = edge_pad(layer, width, view_scale)
    cover = edge_coverage(np.pad(alpha, pad), width, new_render, view_scale)
    x, y = layer.bbox[:2]
    shape, left, top = layer._canvas_size, 0, 0
    if viewport is not None:
        left, top, right, bottom = viewport
        shape = (bottom - top, right - left)
    placed = place_raster_on_canvas(
        np.repeat(cover[..., None], 4, axis=2), shape, (x - pad - left, y - pad - top)
    )
    return placed[..., :1]


def under_edge(color, alpha, cover, edge_color):
    """``color``/``alpha`` drawn over a フチ of ``edge_color`` with ``cover``:
    CSP draws the border under the layer's own pixels."""
    rgb = np.asarray(edge_color, dtype=np.float32)
    edge_alpha = cover * (1.0 - alpha)
    out_alpha = alpha + edge_alpha
    safe = np.where(out_alpha > 0, out_alpha, 1.0)
    out_color = (color * alpha + rgb * edge_alpha) / safe
    return out_color.astype(np.float32), out_alpha.astype(np.float32)


def edge_folder(layer, edge, color, shape, alpha, view_scale: float = 1.0):
    """A folder's composited ``color``/``shape``/``alpha`` (H, W, 1) drawn
    over its フチ, measured from the folder's drawn pixels as a leaf's is from
    its own (#262): the border goes under everything drawn in the folder."""
    new_render = flag_on(layer.metadata, "layer_effect_edge_new_render")
    cover = edge_coverage(alpha[..., 0], edge.width, new_render, view_scale)[..., None]
    color, out_alpha = under_edge(color, alpha, cover, edge.color)
    return color, shape + cover * (1.0 - shape), out_alpha


def folder_edge(folder):
    """The フチ drawn on ``folder`` (#262): only on a folder merged as one
    image (not pass-through) that its keyframes do not move."""
    blend = int(getattr(folder.metadata, "layer_composite", 0) or 0)
    if blend == LayerComposite.PASS_THROUGH or keyframe_matrix(folder) is not None:
        return None
    return edge_effect(folder)
