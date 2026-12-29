"""A gray layer (表現色 グレー) stores each block as an alpha plane followed by
a gray plane. It decodes to RGBA like a colour layer, so it composites (#117).
"""

from __future__ import annotations

import struct

import numpy as np
import pandas as pd

from clip_tools.composite.placement import place_raster_on_canvas
from clip_tools.structs import process_layer_blocks

BLOCK = 4


def attribute(width, height, cols, rows, channels, init_color=None, extra=None):
    """An Offscreen.Attribute blob with the documented layout. ``init_color``
    (a packed u32) sets the InitColor flag; ``extra`` (4 u32) adds the
    payload after it, which the InitColor section of a layer mask lacks."""
    has_init, init = (0, 0) if init_color is None else (1, init_color)
    payload = b"" if extra is None else struct.pack(">4I", *extra)
    u = lambda *v: struct.pack(f">{len(v)}I", *v)  # noqa: E731
    return b"".join(
        [
            u(16, 102, 42 + len(payload), 12 + 4 * cols * rows),
            u(9),
            "Parameter".encode("utf-16be"),
            u(width, height, cols, rows),
            u(17, 1, channels, 2),
            u(BLOCK * BLOCK, 4, 1, 1),
            u(BLOCK, BLOCK * BLOCK, BLOCK, BLOCK),
            u(1, 1, 0, 0),
            u(9),
            "InitColor".encode("utf-16be"),
            u(20, has_init, init, channels, channels),
            payload,
            u(9),
            "BlockSize".encode("utf-16be"),
            u(12, cols * rows, channels),
            u(*([BLOCK * BLOCK * 2] * (cols * rows))),
        ]
    )


def gray_block(alpha, gray):
    return np.stack([alpha, gray]).astype(np.uint8).tobytes()


def test_gray_block_is_alpha_then_gray():
    alpha = np.zeros((BLOCK, BLOCK)); alpha[1:3, :] = 255  # fmt: skip
    gray = np.full((BLOCK, BLOCK), 151)
    off = pd.Series({"Attribute": attribute(BLOCK, BLOCK, 1, 1, 1)})

    rgba = process_layer_blocks([(0, gray_block(alpha, gray))], off)

    assert rgba.shape == (BLOCK, BLOCK, 4)
    np.testing.assert_array_equal(rgba[..., 3], alpha)
    np.testing.assert_array_equal(rgba[..., :3], np.full((BLOCK, BLOCK, 3), 151))


def test_gray_blocks_are_placed_on_the_grid_and_cropped():
    off = pd.Series({"Attribute": attribute(BLOCK + 2, BLOCK, 2, 1, 1)})
    left = gray_block(np.full((BLOCK, BLOCK), 255), np.full((BLOCK, BLOCK), 10))
    right = gray_block(np.full((BLOCK, BLOCK), 128), np.full((BLOCK, BLOCK), 20))

    rgba = process_layer_blocks([(0, left), (1, right)], off)

    assert rgba.shape == (BLOCK, BLOCK + 2, 4)
    assert rgba[0, 0].tolist() == [10, 10, 10, 255]
    assert rgba[0, BLOCK + 1].tolist() == [20, 20, 20, 128]


def test_a_gray_layer_can_be_placed_on_the_canvas():
    off = pd.Series({"Attribute": attribute(BLOCK, BLOCK, 1, 1, 1)})
    block = gray_block(np.full((BLOCK, BLOCK), 255), np.zeros((BLOCK, BLOCK)))
    rgba = process_layer_blocks([(0, block)], off)

    canvas = place_raster_on_canvas(rgba, (BLOCK, BLOCK), (0, 0))

    assert canvas.shape == (BLOCK, BLOCK, 4)
