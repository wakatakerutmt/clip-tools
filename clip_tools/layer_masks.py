"""Layer masks (#221).

A layer mask is an 8-bit plane in the layer's ``LayerLayerMaskMipmap``: 255
shows the layer, 0 hides it. The ``.clip`` stores only the blocks with
content, and CSP hides the layer where no block is stored (compared with
CSP's export, #221). The mask is on while bit 1 of ``LayerVisibility`` is set:
with it cleared, CSP draws the layer whole.

Only a leaf's mask is drawn, and only with every offset 0; a folder's, and a
moved layer's or mask's, stay unsupported (not compared with CSP).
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
_OFFSETS = (
    "LayerOffsetX",
    "LayerOffsetY",
    "LayerRenderOffscrOffsetX",
    "LayerRenderOffscrOffsetY",
    "LayerMaskOffsetX",
    "LayerMaskOffsetY",
    "LayerMaskOffscrOffsetX",
    "LayerMaskOffscrOffsetY",
)


def _drawn(row) -> bool:
    """Whether the mask of the Layer ``row`` is drawn: it is on, on a leaf,
    and every offset is 0."""
    return (
        bool(int(cell(row, "LayerVisibility", 0)) & LayerVisibilityBit.MASK_ON)
        and not int(cell(row, "LayerFolder", 0)) & LayerFolderBit.IS_FOLDER
        and not any(cell(row, c, 0) for c in _OFFSETS)
    )


def layer_masks(
    clip_data: dict,
    dfs: Dict[str, pd.DataFrame],
    touched_layer_ids: Optional[Iterable[int]] = None,
) -> Dict[int, np.ndarray]:
    """The plane (uint8, the size its offscreen gives) of each mask that is
    drawn (on, on a leaf, every offset 0), by layer id. Takes every mask's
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
    LayerEntry). Only the mask of a layer with every offset 0, the case
    compared with CSP: a moved layer or mask stays unsupported. A mask stored
    at least the canvas's size (some are padded to whole blocks) is cut to
    the canvas from its top-left; a smaller one stays unsupported."""
    rows = layer_df.set_index("MainId")
    for layer_id, plane in masks.items():
        entry = raster.get(layer_id)
        if entry is None or entry.type not in _LEAF_TYPES or layer_id not in rows.index:
            continue
        row = rows.loc[layer_id]
        height, width = canvas_size
        if not _drawn(row) or plane.shape[0] < height or plane.shape[1] < width:
            continue
        # A mask may be stored padded to whole blocks: cut to the canvas
        raster[layer_id] = dataclasses.replace(entry, mask=plane[:height, :width])
