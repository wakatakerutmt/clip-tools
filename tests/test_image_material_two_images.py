"""An image material can keep two full-scale images: the one CSP drew on the
canvas (LayerRenderMipmap) and the one at its original size
(ResizableOriginalMipmap). The drawn one is the layer's image (#121)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from clip_tools import processing
from clip_tools.processing import mipmap_offscreen_ids, process_clip_data
from clip_tools.types import ExternalIdEntry

LAYER = 45
RENDER, ORIGINAL = 80835, 80842  # Offscreen MainIds


def tables(test000_clip, render_mipmap=6976):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["MainId"] = LAYER
    row["LayerFolder"] = 0
    row["LayerRenderMipmap"] = render_mipmap
    row["ResizableOriginalMipmap"] = 6977
    layer_df = pd.DataFrame([row])
    dfs = {
        "Layer": layer_df,
        "Mipmap": pd.DataFrame(
            {"MainId": [6976, 6977], "LayerId": [LAYER] * 2, "BaseMipmapInfo": [1, 2]}
        ),
        "MipmapInfo": pd.DataFrame(
            {
                "MainId": [1, 2],
                "Offscreen": [RENDER, ORIGINAL],
                "ThisScale": [100.0] * 2,
            }
        ),
        "Offscreen": pd.DataFrame(
            {
                "MainId": [RENDER, ORIGINAL],
                "LayerId": [LAYER] * 2,
                "BlockData": [b"render", b"original"],
                "Attribute": [b"", b""],
            }
        ),
    }
    return dfs, layer_df


def read(test000_clip, monkeypatch, order, render_mipmap=6976):
    dfs, layer_df = tables(test000_clip, render_mipmap)
    return read_tables(dfs, layer_df, monkeypatch, order)


def read_tables(dfs, layer_df, monkeypatch, order):
    # each image decodes to an array filled with its Offscreen id's low byte
    monkeypatch.setattr(
        processing,
        "process_layer_blocks",
        lambda blocks, off: np.full((2, 2, 4), int(off["MainId"]) % 256, np.uint8),
    )
    monkeypatch.setattr(processing, "stored_blocks_box", lambda blocks, off: None)
    clip_data = {key: {0: b""} for key in order}
    id_map = {k: ExternalIdEntry("Offscreen", "BlockData", True) for k in order}
    raster, _ = process_clip_data("t", clip_data, dfs, layer_df, id_map)
    return raster


def test_mipmap_offscreen_ids(test000_clip):
    dfs, _ = tables(test000_clip)
    assert mipmap_offscreen_ids(dfs, "LayerRenderMipmap") == {RENDER}


@pytest.mark.parametrize("order", [["render", "original"], ["original", "render"]])
def test_the_drawn_image_wins_in_either_order(test000_clip, monkeypatch, order):
    raster = read(test000_clip, monkeypatch, order)
    assert raster[LAYER].image[0, 0, 0] == RENDER % 256


def test_two_images_and_neither_is_drawn_still_fail(test000_clip, monkeypatch):
    with pytest.raises(Exception, match="already processed"):
        read(test000_clip, monkeypatch, ["render", "original"], render_mipmap=0)


@pytest.mark.parametrize("order", [["render", "original"], ["original", "render"]])
def test_only_the_original_size_image_is_marked(test000_clip, monkeypatch, order):
    """The image material transform (#115) is for that image only: the one
    CSP drew is already placed, even when it has the original's size."""
    assert read(test000_clip, monkeypatch, order)[LAYER].original is False
    assert read(test000_clip, monkeypatch, ["original"])[LAYER].original is True


def test_a_layer_mask_is_never_the_layers_image(test000_clip, monkeypatch):
    dfs, layer_df = tables(test000_clip)
    # the second image is the layer's mask, and the layer's own image is empty
    dfs["Layer"]["LayerLayerMaskMipmap"] = 6977
    dfs["Layer"]["ResizableOriginalMipmap"] = 0
    dfs["Layer"]["LayerRenderMipmap"] = 0
    monkeypatch.setattr(
        processing,
        "process_layer_blocks",
        lambda blocks, off: np.full((2, 2, 4), int(off["MainId"]) % 256, np.uint8),
    )
    monkeypatch.setattr(processing, "stored_blocks_box", lambda blocks, off: None)
    id_map = {"original": ExternalIdEntry("Offscreen", "BlockData", True)}
    raster, _ = process_clip_data("t", {"original": {0: b""}}, dfs, layer_df, id_map)
    assert LAYER not in raster


def test_the_mask_before_keyframes_is_never_the_layers_image(test000_clip, monkeypatch):
    """A masked layer with keyframes keeps the mask it had before them
    (TimeLineOriginalMaskMipmap, #260): a mask, not the layer's image."""
    dfs, layer_df = tables(test000_clip, render_mipmap=0)
    dfs["Layer"]["ResizableOriginalMipmap"] = 0
    dfs["Layer"]["TimeLineOriginalMaskMipmap"] = 6977
    assert LAYER not in read_tables(dfs, layer_df, monkeypatch, ["original"])
