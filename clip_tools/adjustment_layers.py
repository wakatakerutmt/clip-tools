"""Colour-correction (adjustment) layers that clip-tools draws (#251).

Only 色相・彩度・明度 (hue, saturation, lightness). Clipped onto the layer
below, CSP corrects the colour of the layer it is clipped to, through the
correction layer's mask, and keeps that layer's alpha. Not clipped, it
corrects what is drawn under it in its folder, through its mask and by its
opacity (#274); in a pass-through folder it would correct what is under the
folder as well, which is not drawn (the compositor warns).
Compared with CSP's export with each setting alone on a photograph (the hue
to JPEG noise; the saturation and lightness only roughly, see
``clip_tools.composite.hsl``) and on real files.
Other kinds are not drawn: the compositor warns
(``clip_tools.composite.unsupported``).
"""

from __future__ import annotations

import struct
from typing import Optional, Tuple

import numpy as np

from clip_tools.constants import FilterLayerKind, LayerKind
from clip_tools.text_render import cell
from clip_tools.types import LayerEntry

Hsl = Tuple[int, int, int]


def parse_hsl(info) -> Optional[Hsl]:
    """(hue −180..180, saturation −100..100, lightness −100..100) from a
    ``FilterLayerInfo`` BLOB of the HSL kind: the kind, the length of the
    values (12), then the three values, big-endian i32. None otherwise."""
    if not isinstance(info, bytes) or len(info) != 20:
        return None
    kind, size, hue, saturation, lightness = struct.unpack(">5i", info)
    if kind != FilterLayerKind.HSL or size != 12:
        return None
    return hue, saturation, lightness


def add_adjustment_layers(raster, layer_df, touched_layer_ids=None) -> None:
    """Put an entry into ``raster`` for each HSL correction layer
    (``LayerEntry.hsl``), for its mask to be attached
    (``clip_tools.layer_masks.attach_masks``). Layers outside
    ``touched_layer_ids`` (when given) are skipped."""
    if "FilterLayerInfo" not in layer_df:
        return
    touched = set(touched_layer_ids) if touched_layer_ids is not None else None
    for _, row in layer_df[layer_df["FilterLayerInfo"].notna()].iterrows():
        lid = int(row["MainId"])
        if int(cell(row, "LayerType", 0)) & ~2 != LayerKind.FILTER or (
            touched is not None and lid not in touched
        ):
            continue
        hsl = parse_hsl(row["FilterLayerInfo"])
        if hsl is not None:
            raster[lid] = LayerEntry(
                type="adjustment", image=np.zeros((0, 0, 4), np.uint8), hsl=hsl
            )
