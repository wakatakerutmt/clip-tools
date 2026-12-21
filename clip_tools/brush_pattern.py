"""The brush pattern images (the tip shapes of shaped brushes): read from the
``BrushPatternImage`` → Mipmap → Offscreen chain, and which image a stamp uses.

Split out of ``rendering.py`` (ADR 0087 of the downstream project).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd

from clip_tools.structs import process_layer_blocks
from clip_tools.structs.brush_attributes import parse_brush_pattern_image_index


logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Brush pattern extraction: follows BrushPatternImage → Mipmap → Offscreen chain
# -----------------------------------------------------------------------------


def extract_brush_pattern_images(
    clip_data: Dict[str, Union[Dict[int, bytes], bytes, np.ndarray]],
    dfs: Dict[str, pd.DataFrame],
) -> Dict[int, np.ndarray]:
    """Return {BrushPatternImage.MainId: grayscale_mask [0..255]}.

    Chain: ``BrushPatternImage.Mipmap`` → ``Mipmap.BaseMipmapInfo``
        → ``MipmapInfo`` (linked list of mipmap levels)
        → ``Offscreen`` → ``BlockData`` → ``clip_data`` → ``process_layer_blocks``.
    """
    result: Dict[int, np.ndarray] = {}
    if "BrushPatternImage" not in dfs or "Mipmap" not in dfs:
        return result
    for _, bpi in dfs["BrushPatternImage"].iterrows():
        pattern_id = int(bpi["MainId"])
        mm_rows = dfs["Mipmap"][dfs["Mipmap"]["MainId"] == bpi["Mipmap"]]
        if len(mm_rows) == 0:
            continue
        mm = mm_rows.iloc[0]
        top_offscreen_id = None
        cur = mm["BaseMipmapInfo"]
        while cur != 0:
            mi_rows = dfs["MipmapInfo"][dfs["MipmapInfo"]["MainId"] == cur]
            if len(mi_rows) == 0:
                break
            mi = mi_rows.iloc[0]
            if mi["ThisScale"] == 100.0:
                top_offscreen_id = mi["Offscreen"]
                break
            cur = mi["NextIndex"]
        if top_offscreen_id is None:
            continue
        off_rows = dfs["Offscreen"][dfs["Offscreen"]["MainId"] == top_offscreen_id]
        if len(off_rows) == 0:
            continue
        off = off_rows.iloc[0]
        bd = off["BlockData"].decode("ascii")
        val = clip_data.get(bd)
        if not isinstance(val, dict) or not val:
            continue
        blocks = sorted(val.items(), key=lambda x: x[0])
        try:
            arr = process_layer_blocks(blocks, off)
        except Exception as e:
            logger.debug(f"Failed to decode brush pattern {pattern_id}: {e}")
            continue
        if arr.ndim == 3:
            arr = arr[..., 3] if arr.shape[-1] == 4 else arr[..., 0]
        result[pattern_id] = arr
    return result


def get_pattern_style_images(
    dfs: Dict[str, pd.DataFrame], pattern_style_id: int
) -> List[int]:
    """Resolve BrushPatternStyle.ImageIndex (packed uint32 array) to image ids."""
    if "BrushPatternStyle" not in dfs:
        return []
    rows = dfs["BrushPatternStyle"][
        dfs["BrushPatternStyle"]["MainId"] == pattern_style_id
    ]
    if len(rows) == 0:
        return []
    return parse_brush_pattern_image_index(rows.iloc[0]["ImageIndex"])


def get_pattern_style_order(
    dfs: Dict[str, pd.DataFrame], pattern_style_id: int
) -> Tuple[int, int]:
    """Return (OrderType, Reverse2) for a BrushPatternStyle row.

    ``OrderType`` is the 6-mode pattern-cycling dispatcher
    (0=cycle, 1=ping-pong, 2=clamp, 3=random, 4=once, 5=array).
    ``Reverse2`` is a bit field: bits 0/1/2 select X-axis flip behavior
    (always / random / ping-pong); bits 4/5/6 select Y-axis flip behavior.
    """
    if "BrushPatternStyle" not in dfs:
        return 0, 0
    rows = dfs["BrushPatternStyle"][
        dfs["BrushPatternStyle"]["MainId"] == pattern_style_id
    ]
    if len(rows) == 0:
        return 0, 0
    r = rows.iloc[0]
    return int(r.get("OrderType", 0) or 0), int(r.get("Reverse2", 0) or 0)


def pattern_index_for_counter(counter: int, n: int, order_type: int) -> int:
    """Map a stamp counter to a pattern-image index given the cycling mode."""
    if n <= 0:
        return 0
    if order_type == 0:  # cycle
        return counter % n
    if order_type == 1:  # ping-pong
        if n == 1:
            return 0
        period = 2 * n - 2
        idx = counter % period
        return idx if idx < n else period - idx
    if order_type == 2:  # clamp
        return min(counter, n - 1)
    if order_type == 4:  # play-once
        return counter if counter < n else -1
    return counter % n  # 3 (random) and 5 (array) handled at call site
