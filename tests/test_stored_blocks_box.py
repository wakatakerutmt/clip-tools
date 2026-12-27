"""A ``.clip`` stores only the blocks of a layer image that have content, so
``drawn_box`` need only scan the box of the stored blocks (#212).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from clip_tools import ClipImage
from clip_tools.structs import process_layer_blocks, stored_blocks_box
from clip_tools.types import LayerEntry, drawn_box
from tests.test_gray_layer_blocks import BLOCK, attribute, gray_block


def stored(image, keep_empty=()):
    """The gray blocks a ``.clip`` would store for ``image``'s alpha: those
    with content, and the indices in ``keep_empty`` even when transparent."""
    height, width = image.shape
    cols, rows = -(-width // BLOCK), -(-height // BLOCK)
    padded = np.zeros((rows * BLOCK, cols * BLOCK), dtype=np.uint8)
    padded[:height, :width] = image
    blocks = []
    for idx in range(cols * rows):
        r, c = divmod(idx, cols)
        alpha = padded[r * BLOCK : (r + 1) * BLOCK, c * BLOCK : (c + 1) * BLOCK]
        if alpha.any() or idx in keep_empty:
            blocks.append((idx, gray_block(alpha, alpha)))
    off = pd.Series({"Attribute": attribute(width, height, cols, rows, 1)})
    return blocks, off


def test_the_box_covers_the_stored_blocks_cut_to_the_image():
    alpha = np.zeros((7, 10), dtype=np.uint8)
    alpha[5, 9] = 1  # block (1, 2), cut by the image's edge
    alpha[0, 4] = 1  # block (0, 1)
    blocks, off = stored(alpha)

    assert [i for i, _ in blocks] == [1, 5]
    assert stored_blocks_box((i for i, _ in blocks), off) == (0, 4, 7, 10)


def test_no_stored_blocks_is_an_empty_box():
    blocks, off = stored(np.zeros((7, 10), dtype=np.uint8))

    assert stored_blocks_box([], off) == (0, 0, 0, 0)
    image = process_layer_blocks(blocks, off)
    assert drawn_box(image, (0, 0, 0, 0)) == drawn_box(image) == (0, 0, 0, 0)


@pytest.mark.parametrize("seed", range(20))
def test_scanning_the_stored_box_finds_what_scanning_all_finds(seed):
    rng = np.random.default_rng(seed)
    height, width = rng.integers(1, 4 * BLOCK, size=2)
    alpha = np.zeros((height, width), dtype=np.uint8)
    for _ in range(rng.integers(0, 4)):
        alpha[rng.integers(height), rng.integers(width)] = rng.integers(1, 256)
    cols, rows = -(-width // BLOCK), -(-height // BLOCK)
    # A stored block may still be transparent.
    blocks, off = stored(alpha, keep_empty={int(rng.integers(cols * rows))})

    image = process_layer_blocks(blocks, off)
    box = stored_blocks_box((i for i, _ in blocks), off)

    assert drawn_box(image, box) == drawn_box(image)
    assert LayerEntry(type="raster", image=image, stored=box).drawn_box == (
        drawn_box(image)
    )


def test_a_layer_entry_scans_only_its_stored_box():
    image = np.zeros((8, 8, 4), dtype=np.uint8)
    image[1, 1, 3] = image[6, 6, 3] = 255

    entry = LayerEntry(type="raster", image=image, stored=(4, 4, 8, 8))

    assert entry.drawn_box == (6, 6, 7, 7)


def test_a_clip_file_records_the_stored_box_of_its_raster_layers(test000_clip_path):
    raster = ClipImage.open(str(test000_clip_path))._raster
    entries = [e for e in raster.values() if e.type == "raster"]

    assert entries and all(e.stored is not None for e in entries)
    for entry in entries:
        top, left, bottom, right = entry.stored
        outside = entry.image[..., 3].copy()
        outside[top:bottom, left:right] = 0
        assert not outside.any()
        assert entry.drawn_box == drawn_box(entry.image)
