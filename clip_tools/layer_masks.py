"""Layer masks (#221).

A layer mask is an 8-bit plane in the layer's ``LayerLayerMaskMipmap``: 255
shows the layer, 0 hides it. The ``.clip`` stores only the blocks with
content, and CSP hides the layer where no block is stored (compared with
CSP's export, #221). The mask is on while bit 1 of ``LayerVisibility`` is set:
with it cleared, CSP draws the layer whole.

Only a leaf's mask is drawn, and only where it is not moved on the canvas:
every offset but the mask offscreen's is 0, or, on a layer whose image is
placed by its offsets (``DrawToRenderOffscreenType`` empty, ClipLayer.bbox),
the layer's offset (``LayerOffset*``) and the mask's (``LayerMaskOffset*``)
cancel out, as when the image was moved and the mask left where it was
(compared with CSP's export, #241). The mask plane starts at the mask
offscreen's offset (``LayerMaskOffscrOffsetX/Y``), as a layer image does at
``LayerRenderOffscrOffset*`` (#241). A folder's, and a mask moved on the
canvas, stay unsupported (not compared with CSP).
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from clip_tools.constants import LayerFolderBit, LayerVisibilityBit
from clip_tools.processing import mipmap_offscreen_ids
from clip_tools.structs.layer_blocks import process_layer_blocks
from clip_tools.text_render import cell

logger = logging.getLogger(__name__)

# the kinds of LayerEntry the compositor draws as a leaf (leaf_raster)
_LEAF_TYPES = ("raster", "vector", "text", "gradient")


def _still(row) -> bool:
    """Whether the mask of the Layer ``row`` is not moved on the canvas, in the
    cases compared with CSP (#241): every offset but the mask offscreen's 0, or
    on an image placed by its offsets, the layer's and the mask's cancelling."""
    columns = ("LayerOffset", "LayerRenderOffscrOffset", "LayerMaskOffset")
    if not any(int(cell(row, f"{c}{a}", 0)) for c in columns for a in "XY"):
        return True
    return cell(row, "DrawToRenderOffscreenType") is None and all(
        int(cell(row, f"LayerOffset{a}", 0)) + int(cell(row, f"LayerMaskOffset{a}", 0))
        == 0
        for a in "XY"
    )


def _drawn(row) -> bool:
    """Whether the mask of the Layer ``row`` is drawn: it is on, on a leaf,
    and not moved on the canvas (``_still``)."""
    return (
        bool(int(cell(row, "LayerVisibility", 0)) & LayerVisibilityBit.MASK_ON)
        and not int(cell(row, "LayerFolder", 0)) & LayerFolderBit.IS_FOLDER
        and _still(row)
    )


def _on_canvas(
    plane: np.ndarray, x: int, y: int, canvas_size: Tuple[int, int]
) -> Optional[np.ndarray]:
    """``plane`` placed with its top-left at canvas point (``x``, ``y``) and
    cut to the canvas; None unless it covers the whole canvas (some planes
    are padded to whole blocks; a smaller one stays unsupported)."""
    height, width = canvas_size
    if x > 0 or y > 0 or plane.shape[0] + y < height or plane.shape[1] + x < width:
        return None
    return plane[-y : height - y, -x : width - x]


def layer_masks(
    clip_data: dict,
    dfs: Dict[str, pd.DataFrame],
    touched_layer_ids: Optional[Iterable[int]] = None,
) -> Dict[int, np.ndarray]:
    """The plane (uint8, the size its offscreen gives) of each mask that is
    drawn (on, on a leaf, not moved on the canvas), by layer id. Takes every mask's
    blocks out of ``clip_data``, drawn or not: nothing else reads them.
    Layers outside ``touched_layer_ids`` (when given) are skipped."""
    offscreens = dfs.get("Offscreen")
    mask_ids = mipmap_offscreen_ids(dfs, "LayerLayerMaskMipmap")
    if offscreens is None or not mask_ids:
        return {}
    touched = set(touched_layer_ids) if touched_layer_ids is not None else None
    drawn = {int(row["MainId"]) for _, row in dfs["Layer"].iterrows() if _drawn(row)}
    masks: Dict[int, np.ndarray] = {}
    for _, offscreen in offscreens[offscreens["MainId"].isin(mask_ids)].iterrows():
        key = offscreen["BlockData"]
        if not isinstance(key, bytes):
            continue
        blocks = clip_data.pop(key.decode("ascii"), None)
        layer_id = int(offscreen["LayerId"])
        if (
            not isinstance(blocks, dict)
            or layer_id not in drawn
            or (touched is not None and layer_id not in touched)
        ):
            continue
        try:
            plane = process_layer_blocks(sorted(blocks.items()), offscreen, mask=True)
        except Exception:
            logger.exception(f"Error processing the mask of layer {layer_id}")
            continue
        if plane.ndim == 2 and plane.dtype == np.uint8:
            masks[layer_id] = plane
    return masks


def attach_masks(
    raster: dict,
    masks: Dict[int, np.ndarray],
    layer_df: pd.DataFrame,
    canvas_size: Tuple[int, int],
) -> None:
    """Set each mask that is on on its leaf's image in ``raster`` (layer id →
    LayerEntry). Only a mask not moved on the canvas, the cases compared with
    CSP: a moved one stays unsupported. The plane starts at the mask offscreen's offset and is cut
    to the canvas; one that does not cover the canvas stays unsupported."""
    rows = layer_df.set_index("MainId")
    for layer_id, plane in masks.items():
        entry = raster.get(layer_id)
        if entry is None or entry.type not in _LEAF_TYPES or layer_id not in rows.index:
            continue
        row = rows.loc[layer_id]
        if not _drawn(row):
            continue
        placed = _on_canvas(
            plane,
            int(cell(row, "LayerMaskOffscrOffsetX", 0)),
            int(cell(row, "LayerMaskOffscrOffsetY", 0)),
            canvas_size,
        )
        if placed is not None:
            raster[layer_id] = dataclasses.replace(entry, mask=placed)
