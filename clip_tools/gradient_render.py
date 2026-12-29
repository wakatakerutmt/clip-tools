"""Draw gradient layers from their settings (#220).

A gradient layer (``Layer.GradationFillInfo``) holds no pixels: CSP draws it
from its colours and the line they lie along. What is drawn here was compared
with CSP's export, one setting changed at a time:

- the position ``t`` of a pixel's centre on the line from ``start`` (0) to
  ``end`` (1), clamped to the first and last stop;
- between two stops, the mix follows ``u - sin(2 pi u) / (4 pi)`` of the
  fraction ``u`` of the way (within 2 of 255 of CSP);
- colour and opacity mix premultiplied: a fully transparent stop adds nothing
  of its colour.

CSP mixes two different opaque colours in a way not worked out yet (darker
than this mix), so only gradients whose colour does not change are drawn: two
stops of one colour, or a fully transparent stop beside an opaque one. Others
(and other settings, see ``parse_gradation_fill_info``) stay unsupported.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from clip_tools.structs.blob_parsers import GradationFill, parse_gradation_fill_info
from clip_tools.text_render import cell
from clip_tools.types import LayerEntry

logger = logging.getLogger(__name__)


# where the gradient is placed: only a gradient left at the canvas's top-left
# was compared with CSP
_OFFSETS = (
    "LayerOffsetX",
    "LayerOffsetY",
    "LayerRenderOffscrOffsetX",
    "LayerRenderOffscrOffsetY",
)


def gradient_color(fill: GradationFill) -> Optional[Tuple[float, float, float]]:
    """The one colour ``fill`` draws in, or None when it is not drawn here:
    other than two stops, the same position twice, or two colours mixed."""
    if len(fill.stops) != 2:
        return None
    a, b = fill.stops
    if not a.position < b.position:
        return None
    if a.opacity == 0.0:
        return b.color
    if b.opacity == 0.0 or a.color == b.color:
        return a.color
    return None


def render_gradient(
    fill: GradationFill, canvas_size: Tuple[int, int]
) -> Optional[np.ndarray]:
    """``fill`` drawn over the canvas (``(height, width)``) as RGBA uint8;
    None when it is not drawn here (``gradient_color``) or its line has no
    length."""
    color = gradient_color(fill)
    (x0, y0), (x1, y1) = fill.start, fill.end
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    if color is None or not length2 > 0.0:
        return None
    a, b = fill.stops
    height, width = canvas_size
    # u (0 to 1 between the stops) is linear in x and y: per column plus per
    # row. One canvas-sized float32 array, worked on in place.
    span = (b.position - a.position) * length2
    ux = (np.arange(width, dtype=np.float64) + 0.5 - x0) * dx / span
    uy = (np.arange(height, dtype=np.float64) + 0.5 - y0) * dy / span
    u = (
        ux.astype(np.float32)[None, :]
        + (uy - a.position / (b.position - a.position)).astype(np.float32)[:, None]
    )
    np.clip(u, 0.0, 1.0, out=u)
    # opacity along the curve u - sin(2 pi u) / (4 pi), times 255
    s = np.sin(np.float32(2.0 * np.pi) * u)
    s *= np.float32(-1.0 / (4.0 * np.pi))
    s += u
    s *= np.float32((b.opacity - a.opacity) * 255.0)
    s += np.float32(a.opacity * 255.0)
    image = np.empty((height, width, 4), dtype=np.uint8)
    image[..., :3] = np.round(np.asarray(color) * 255.0).astype(np.uint8)
    image[..., 3] = np.rint(s, out=s)
    return image


def add_gradient_layers(raster, layer_df, canvas_size, touched_layer_ids=None) -> None:
    """Put a drawn image into ``raster`` for each gradient layer drawn here.

    Only a layer at offset 0: the line is in canvas pixels, and a moved
    gradient layer has not been compared with CSP. Layers outside
    ``touched_layer_ids`` (when given) are skipped, as
    :func:`clip_tools.processing.process_clip_data` skips their rasters.
    """
    if "GradationFillInfo" not in layer_df:
        return
    touched = set(touched_layer_ids) if touched_layer_ids is not None else None
    rows = layer_df[layer_df["GradationFillInfo"].notna()]
    for _, row in rows.iterrows():
        lid = int(row["MainId"])
        if lid in raster or (touched is not None and lid not in touched):
            continue
        if any(cell(row, c, 0) for c in _OFFSETS):
            continue
        fill = parse_gradation_fill_info(row["GradationFillInfo"])
        image = None if fill is None else render_gradient(fill, canvas_size)
        if image is not None:
            raster[lid] = LayerEntry(type="gradient", image=image)
