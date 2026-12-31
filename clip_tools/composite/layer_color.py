"""Colours CSP gives a whole layer rather than its pixels: the layer color
(レイヤーカラー) and the paper layer's flat fill.

CSP's export does not tint a cel registered to a light table: a nested cel
folder that looks tinted is coloured by a layer clipped onto it (#237)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def layer_color_rgb(
    layer,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """CSP "layer color" (レイヤーカラー) of a painted layer, or ``None``.

    ``draw_color_enable == 1`` on a layer that is NOT the paper layer
    (``special_render_type != 20``) means the layer-color toggle is on. CSP
    then displays (and bakes into PSD export) the layer's pixels remapped
    between ``draw_color_main_*`` (dark side) and ``draw_color_sub_*`` (light
    side); alpha is kept. Returns ``(main_rgb, sub_rgb)`` in 0..1. A missing
    sub color defaults to white.

    Callers must only use this on layers that carry pixels: CSP also writes
    ``draw_color_enable`` on pixel-less layers to remember a paint color
    (see ``solid_fill_rgba``), which has no visible effect.
    """
    meta = getattr(layer, "metadata", None)
    if meta is None:
        return None
    if float(getattr(meta, "draw_color_enable", None) or 0.0) != 1.0:
        return None
    if float(getattr(meta, "special_render_type", None) or 0.0) == 20.0:
        return None
    scale = 1.0 / (2**32 - 1)

    def rgb(prefix: str, default: float) -> Tuple[float, float, float]:
        vals = [getattr(meta, prefix + c, None) for c in ("red", "green", "blue")]
        if any(v is None for v in vals):
            return (default, default, default)
        return (scale * float(vals[0]), scale * float(vals[1]), scale * float(vals[2]))

    return rgb("draw_color_main_", 0.0), rgb("draw_color_sub_", 1.0)


def apply_layer_color(layer, color: np.ndarray) -> np.ndarray:
    """Remap a leaf's RGB (0..1), or a folder's composited RGB, to its CSP
    layer color, if one is set.

    Each pixel's luminance picks a point between the layer color's main
    (luminance 0) and sub (luminance 1) colors, so black ink becomes the
    main color and white stays the sub color. The luminance weighs the
    channels as Rec. 601 does (0.299 R + 0.587 G + 0.114 B): a coloured
    paper under a layer color came out lighter in CSP's export than the
    RGB mean makes it (#276). Gray ink is the same either way.

    A monochrome layer (expression color ``LayerColorTypeIndex`` 1) that
    does not draw white (``LayerColorTypeWhiteChecked`` 0) has only black
    ink, so every pixel takes the main color: CSP drew light gray, orange
    and black strokes on such layers all in the main color.
    """
    lc = layer_color_rgb(layer)
    if lc is None:
        return color
    main, sub = lc
    meta = layer.metadata
    if (
        getattr(meta, "layer_color_type_index", None) == 1.0
        and getattr(meta, "layer_color_type_white_checked", None) == 0.0
    ):
        return np.broadcast_to(np.asarray(main, dtype=np.float32), color.shape).copy()
    lum = color @ _LUMA[:, None]
    main_a = np.asarray(main, dtype=np.float32)
    sub_a = np.asarray(sub, dtype=np.float32)
    return (main_a * (1.0 - lum) + sub_a * lum).astype(np.float32)


def paper_color_rgb(layer) -> Optional[Tuple[float, float, float]]:
    """The flat color (0..1 RGB) of a CSP paper ("用紙") layer, or ``None``
    when ``layer`` is not one (see ``solid_fill_rgba`` for the test).

    The one place that reads ``draw_color_main_*`` (scaled by 2**32-1) as a
    fill: the compositor and ``ClipLayer.composite`` both use it.
    """
    meta = layer.metadata
    if float(getattr(meta, "draw_color_enable", 0.0) or 0.0) != 1.0:
        return None
    if float(getattr(meta, "special_render_type", 0.0) or 0.0) != 20.0:
        return None
    scale = 1.0 / (2**32 - 1)
    return (
        scale * float(meta.draw_color_main_red or 0.0),
        scale * float(meta.draw_color_main_green or 0.0),
        scale * float(meta.draw_color_main_blue or 0.0),
    )


def solid_fill_rgba(
    layer, size: Optional[Tuple[int, int]] = None
) -> Optional[np.ndarray]:
    """Return float32 RGBA for a CSP paper ("用紙") solid-fill layer, of
    ``size`` (height, width) or else the canvas's size.

    CSP's paper layer has no raster entry; its content is a flat color
    stored in draw_color_main_red/green/blue scaled by 2**32-1.

    ``draw_color_enable == 1.0`` alone is NOT sufficient — a cel shading
    layer like ``水`` / ``ピンク`` also carries its selected paint color
    in the same fields even when it has no painted raster. For those, the
    intent is "this layer would paint in this color if you drew on it,"
    not "this layer fills the canvas with this color." Treating them as
    solid fills makes clip-tools paint the whole canvas with their saved
    color, which then overrides sibling layers (e.g., a paper layer
    under a ``GSA`` folder, reported downstream).

    The distinguishing marker is ``special_render_type == 20``, which CSP
    sets on the paper-layer type (observed on top-level ``用紙``). Regular
    pixel layers leave that field unset.
    """
    rgb = paper_color_rgb(layer)
    if rgb is None:
        return None
    h, w = layer._canvas_size if size is None else size
    # One pixel repeated: twice as fast as filling each channel (#213).
    return np.tile(np.array((*rgb, 1.0), dtype=np.float32), (h, w, 1))
