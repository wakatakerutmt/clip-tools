"""Layer masks (#221).

A layer mask is an 8-bit plane in the layer's ``LayerLayerMaskMipmap``: 255
shows the layer, 0 hides it. The ``.clip`` stores only the blocks with
content, and CSP hides the layer where no block is stored (compared with
CSP's export, #221). The mask is on while bit 1 of ``LayerVisibility`` is set:
with it cleared, CSP draws the layer whole.

A leaf's mask is drawn, and a folder's that is merged as one image (not
pass-through), has no フチ and is not moved by keyframes: it hides what the
folder's layers drew, as a leaf's hides its pixels (compared with CSP's
export, #273; ``clip_tools.composite.leaf.folder_mask``). The mask plane's top-left is on the canvas at
the sum of the layer's offset (``LayerOffset*``), the mask's
(``LayerMaskOffset*``) and the mask offscreen's (``LayerMaskOffscrOffset*``),
and CSP hides the layer where the plane does not reach (compared with CSP's
export of a mask left where it was when its image moved, of one moved on the
canvas, and of one moved only in its offscreen, #241). That is drawn on a
layer whose offscreen is not refreshed (``DrawToRenderOffscreenType``
empty), and on any layer with no offset but the mask offscreen's. A folder's
mask, a mask with offsets on a refreshed layer (its image is placed by its
offsets as well, ClipLayer.bbox #264, but no such mask has been compared with
CSP), a pass-through, bordered or moved folder's mask, and a mask that
shows the layer where no block is stored (white init colour) that does not
cover the canvas stay unsupported.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from clip_tools.constants import LayerVisibilityBit
from clip_tools.processing import mipmap_offscreen_ids
from clip_tools.structs.layer_blocks import process_layer_blocks, shows_unstored
from clip_tools.text_render import cell

logger = logging.getLogger(__name__)

# the kinds of LayerEntry the compositor draws as a leaf (leaf_raster), and
# a folder's (folder_mask)
_MASKED_TYPES = ("raster", "vector", "text", "gradient", "adjustment", "group")


def _placed(row) -> bool:
    """Whether the mask of the Layer ``row`` is placed as compared with CSP
    (#241): on a layer whose offscreen is not refreshed, or with no offset but
    the mask offscreen's."""
    columns = ("LayerOffset", "LayerRenderOffscrOffset", "LayerMaskOffset")
    return cell(row, "DrawToRenderOffscreenType") is None or not any(
        int(cell(row, f"{c}{a}", 0)) for c in columns for a in "XY"
    )


def _origin(row) -> Tuple[int, int]:
    """The canvas point (x, y) of the top-left of the mask plane of ``row``."""
    columns = ("LayerOffset", "LayerMaskOffset", "LayerMaskOffscrOffset")
    x, y = (sum(int(cell(row, f"{c}{a}", 0)) for c in columns) for a in "XY")
    return x, y


def _drawn(row) -> bool:
    """Whether the mask of the Layer ``row`` is read: it is on and placed
    as compared with CSP (``_placed``)."""
    return bool(
        int(cell(row, "LayerVisibility", 0)) & LayerVisibilityBit.MASK_ON
    ) and _placed(row)


def _on_canvas(
    plane: np.ndarray, x: int, y: int, canvas_size: Tuple[int, int]
) -> np.ndarray:
    """``plane`` placed with its top-left at canvas point (``x``, ``y``) and
    cut to the canvas; 0 (the layer hidden) where it does not reach."""
    height, width = canvas_size
    out = np.zeros((height, width), np.uint8)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + plane.shape[1], width), min(y + plane.shape[0], height)
    if x0 < x1 and y0 < y1:
        out[y0:y1, x0:x1] = plane[y0 - y : y1 - y, x0 - x : x1 - x]
    return out


def _covers(plane: np.ndarray, x: int, y: int, canvas_size: Tuple[int, int]) -> bool:
    height, width = canvas_size
    return (
        x <= 0
        and y <= 0
        and plane.shape[0] + y >= height
        and plane.shape[1] + x >= width
    )


def layer_masks(
    clip_data: dict,
    dfs: Dict[str, pd.DataFrame],
    touched_layer_ids: Optional[Iterable[int]] = None,
    canvas_size: Optional[Tuple[int, int]] = None,
) -> Dict[int, np.ndarray]:
    """The plane (uint8, the size its offscreen gives) of each mask that is
    drawn (on, not moved on the canvas), by layer id. Takes every mask's
    blocks out of ``clip_data``, drawn or not: nothing else reads them.
    Layers outside ``touched_layer_ids`` (when given) are skipped, and, with
    ``canvas_size``, a mask that shows the layer where no block is stored and
    does not cover the canvas (not compared with CSP)."""
    offscreens = dfs.get("Offscreen")
    mask_ids = mipmap_offscreen_ids(dfs, "LayerLayerMaskMipmap")
    if offscreens is None or not mask_ids:
        return {}
    touched = set(touched_layer_ids) if touched_layer_ids is not None else None
    drawn = {
        int(row["MainId"]): row for _, row in dfs["Layer"].iterrows() if _drawn(row)
    }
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
        if plane.ndim != 2 or plane.dtype != np.uint8:
            continue
        if (
            canvas_size is not None
            and shows_unstored(offscreen)
            and not _covers(plane, *_origin(drawn[layer_id]), canvas_size)
        ):
            continue
        masks[layer_id] = plane
    return masks


def attach_masks(
    raster: dict,
    masks: Dict[int, np.ndarray],
    layer_df: pd.DataFrame,
    canvas_size: Tuple[int, int],
) -> None:
    """Set each mask that is drawn (``_drawn``) on its leaf's or folder's
    entry in ``raster`` (layer id → LayerEntry), placed on the canvas
    (``_origin``)."""
    rows = layer_df.set_index("MainId")
    for layer_id, plane in masks.items():
        entry = raster.get(layer_id)
        if (
            entry is None
            or entry.type not in _MASKED_TYPES
            or layer_id not in rows.index
        ):
            continue
        row = rows.loc[layer_id]
        if not _drawn(row):
            continue
        placed = _on_canvas(plane, *_origin(row), canvas_size)
        raster[layer_id] = dataclasses.replace(entry, mask=placed)
