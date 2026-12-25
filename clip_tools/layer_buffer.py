"""The supersampled RGBA buffer one vector layer is drawn into, kept as
tiles that are made only where a stroke composites.

A full-canvas ``canvas * ss`` float32 RGBA buffer takes about 1 GiB on a
large page, while most layers ink only part of it. Every composite
(``stamp.composite_alpha_onto`` and the like) works pixel by pixel, so
running it tile by tile gives the same values as running it on one big
buffer; the tiles hold exactly what the big buffer would.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

TILE_CANVAS_PX = 64
"""Tile side in canvas pixels (``TILE_CANVAS_PX * ss`` in the buffer)."""


class TiledLayerBuffer:
    """``(canvas_h * ss, canvas_w * ss, 4)`` float32 zeros, made tile by tile.

    Tiles are ``ss``-aligned, so every output pixel reduces from one tile.
    """

    def __init__(self, canvas_shape: Tuple[int, int], ss: int) -> None:
        self.canvas_h, self.canvas_w = canvas_shape
        self.ss = ss
        self.tile_canvas = TILE_CANVAS_PX
        self.tile = self.tile_canvas * ss
        self.height, self.width = self.canvas_h * ss, self.canvas_w * ss
        self.tiles: Dict[Tuple[int, int], np.ndarray] = {}

    @property
    def shape(self) -> Tuple[int, int]:
        return self.height, self.width

    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tiles.values())

    def apply(
        self,
        x0: int,
        y0: int,
        alpha: np.ndarray,
        op: Callable[[np.ndarray, np.ndarray], None],
    ) -> None:
        """Run ``op(buffer_region, alpha_part)`` over the region of the buffer
        whose top-left is ``(x0, y0)`` and whose size is ``alpha``'s, one tile
        at a time. The region must lie inside the buffer. ``op`` may change
        ``alpha_part`` in place; the parts do not overlap."""
        h, w = alpha.shape[:2]
        t = self.tile
        for ty in range(y0 // t, (y0 + h - 1) // t + 1):
            r0, r1 = max(y0, ty * t), min(y0 + h, (ty + 1) * t)
            for tx in range(x0 // t, (x0 + w - 1) // t + 1):
                c0, c1 = max(x0, tx * t), min(x0 + w, (tx + 1) * t)
                tile = self.tiles.get((ty, tx))
                if tile is None:
                    th = min(t, self.height - ty * t)
                    tw = min(t, self.width - tx * t)
                    tile = self.tiles[(ty, tx)] = np.zeros(
                        (th, tw, 4), dtype=np.float32
                    )
                op(
                    tile[r0 - ty * t : r1 - ty * t, c0 - tx * t : c1 - tx * t],
                    alpha[r0 - y0 : r1 - y0, c0 - x0 : c1 - x0],
                )

    def dense(self) -> np.ndarray:
        """The whole buffer as one array (zeros where no tile was made)."""
        out = np.zeros((self.height, self.width, 4), dtype=np.float32)
        for (ty, tx), tile in self.tiles.items():
            y, x = ty * self.tile, tx * self.tile
            out[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
        return out

    def reduce_to_uint8(self) -> np.ndarray:
        """The canvas-sized uint8 RGBA layer.

        Each ``ss`` × ``ss`` block is averaged in premultiplied space and
        turned back to straight RGB: averaging straight RGB with unpainted
        (0, 0, 0, 0) neighbours darkens stroke edges. Coverage goes to 8 bits
        as ``min(255, floor(alpha * 256))``, CLIP's ``coverage >> 7``.
        Untouched tiles stay 0.
        """
        ss = self.ss
        rendered = np.zeros((self.canvas_h, self.canvas_w, 4), dtype=np.uint8)
        for (ty, tx), tile in self.tiles.items():
            th, tw = tile.shape[0] // ss, tile.shape[1] // ss
            if ss > 1:
                tile = tile.copy()
                tile[..., :3] *= tile[..., 3:4]  # straight -> premult
                reduced = np.einsum("hswSc->hwc", tile.reshape(th, ss, tw, ss, 4)) * (
                    1.0 / (ss * ss)
                )
                safe_a = np.where(reduced[..., 3:4] > 1e-6, reduced[..., 3:4], 1.0)
                reduced[..., :3] = reduced[..., :3] / safe_a  # premult -> straight
            else:
                reduced = tile
            y, x = ty * self.tile_canvas, tx * self.tile_canvas
            rendered[y : y + th, x : x + tw] = np.minimum(
                255, (reduced * 256).astype(np.int32)
            ).astype(np.uint8)
        return rendered
