"""Colours CSP gives a whole layer rather than its pixels: the layer color
(レイヤーカラー), the light-table tint of a reference cel, and the paper
layer's flat fill."""

from __future__ import annotations

import re
from typing import Optional, Tuple

import numpy as np

from clip_tools.composite.leaf import is_group
from clip_tools.structs.blob_parsers import parse_light_table_info

_CEL_NAME_PREFIX = re.compile(r"^\d")


def _is_nested_cel_reference(layer) -> bool:
    """A CSP cel ("1", "9", "11a", etc.) nested INSIDE another cel is the
    CSP data shape for a light-table reference — an animation cel that
    displays the content of another cel for tracing. These are the layers
    CSP tints with the onion-skin color.

    Top-level cels (child of a letter group like ``A`` / ``B``) carry
    `light_table_info` too, but as *metadata about their own references*,
    not as content to be tinted. Those render normally.

    Heuristic: this layer is a folder, and both it and its parent have
    cel-style names (match ``_CEL_NAME_PREFIX`` = starts with a digit). A
    raster layer named like a cel inside a cel (a drawing copied in at a low
    opacity to trace over) is part of the cel's own drawing: CSP does not tint
    it (checked against CSP's export, #107).
    """
    if not is_group(layer):
        return False
    name = getattr(layer, "name", None)
    if not name or not _CEL_NAME_PREFIX.match(name):
        return False
    parent = getattr(layer, "parent", None)
    if parent is None:
        return False
    pname = getattr(parent, "name", None)
    if not pname or not _CEL_NAME_PREFIX.match(pname):
        return False
    return True


def is_light_table_reference(layer) -> bool:
    """True for a nested cel folder registered to a light table: it carries
    ``light_table_info`` that links to a reference layer. CSP also writes a
    light_table_info record on ordinary cels that are not registered to any
    light table: it then has no ``linklayerid``, so a non-empty blob is not
    enough."""
    lti_bytes = getattr(getattr(layer, "metadata", None), "light_table_info", None)
    if not lti_bytes:
        return False
    info = parse_light_table_info(lti_bytes)
    if info is None or not info.link_layer_id:
        return False
    return _is_nested_cel_reference(layer)


def onion_skin_tint(layer) -> Optional[Tuple[float, float, float]]:
    """Return the CSP onion-skin/light-table tint color for ``layer`` as
    float32 RGB (0..1), or ``None`` if no tint applies.

    Preconditions:
    - layer carries ``light_table_info`` metadata (CSP's marker for the
      light-table / onion-skin feature) that links to a reference layer
      (non-empty ``link_layer_id``)
    - the canvas has ``OnionSkinUseColor=1`` (feature left on by the user)
    - layer is a *nested cel reference* (see ``_is_nested_cel_reference``):
      a cel folder whose parent is also a cel. Top-level cels carry
      ``light_table_info`` too, but as config about their own references
      rather than content to be tinted — CSP does not tint those.

    The color is the canvas-level ``OnionSkinBehindColor*`` triple;
    Front/Behind differentiation would require timeline state clip-tools
    doesn't carry yet, so Behind — the color CSP shows for previous-frame
    references and the only one the Issue #61 regression exercises — is
    used as the default (Issue #61 Phase A).
    """
    if not is_light_table_reference(layer):
        return None
    canvas = getattr(layer, "_canvas_record", None)
    if canvas is None:
        return None
    if int(getattr(canvas, "onion_skin_use_color", 0) or 0) != 1:
        return None
    rgb = getattr(canvas, "onion_skin_behind_color", None)
    if not rgb or len(rgb) != 3:
        return None
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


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

    Each pixel's luminance (RGB mean) picks a point between the layer
    color's main (luminance 0) and sub (luminance 1) colors, so black ink
    becomes the main color and white stays the sub color.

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
    lum = color.mean(axis=-1, keepdims=True)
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
