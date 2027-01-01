"""Layer masks are read and drawn (#221)."""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from clip_tools.composite.compositor import Compositor
from clip_tools.layer_masks import attach_masks, layer_masks
from clip_tools.types import LayerEntry
from tests.test_gray_layer_blocks import BLOCK, attribute

H, W = 3, 4


def mask_tables(
    layer_id=7, visibility=3, mask_x=0, mask_y=0, mipmap=50, init_color=None
):
    """The tables that tie a layer to its mask's offscreen (MainId 90), and
    its blocks: block 0 of a 2 x 1 grid stored, holding 200 at (0, 1)."""
    width, height = 2 * BLOCK, BLOCK
    dfs = {
        "Layer": pd.DataFrame(
            [
                {
                    "MainId": layer_id,
                    "LayerLayerMaskMipmap": mipmap,
                    "LayerVisibility": visibility,
                    "LayerMaskOffsetX": mask_x,
                    "LayerMaskOffsetY": mask_y,
                }
            ]
        ),
        "Mipmap": pd.DataFrame([{"MainId": 50, "BaseMipmapInfo": 60}]),
        "MipmapInfo": pd.DataFrame(
            [{"MainId": 60, "Offscreen": 90, "ThisScale": 100.0}]
        ),
        "Offscreen": pd.DataFrame(
            [
                {
                    "MainId": 90,
                    "LayerId": layer_id,
                    "BlockData": b"extrnlidMASK",
                    "Attribute": attribute(
                        width, height, 2, 1, 0, init_color=init_color
                    ),
                }
            ]
        ),
    }
    block = np.zeros((BLOCK, BLOCK), np.uint8)
    block[0, 1] = 200
    clip_data = {"extrnlidMASK": {0: block.tobytes()}, "other": {0: b""}}
    return dfs, clip_data


def test_a_mask_is_read_and_its_blocks_taken_out():
    dfs, clip_data = mask_tables()
    masks = layer_masks(clip_data, dfs)
    plane = masks[7]
    assert plane.shape == (BLOCK, 2 * BLOCK) and plane.dtype == np.uint8
    assert plane[0, 1] == 200 and plane.sum() == 200
    assert (plane[:, BLOCK:] == 0).all()  # no block stored: hidden
    assert list(clip_data) == ["other"]  # process_clip_data never sees it


def test_a_mask_with_a_white_init_colour_shows_where_no_block_is_stored():
    # CSP draws the layer where such a mask stores no block (GT, #233).
    dfs, clip_data = mask_tables(init_color=0xFFFFFFFF)
    plane = layer_masks(clip_data, dfs)[7]
    assert plane[0, 1] == 200 and plane[0, 0] == 0  # the stored block as is
    assert (plane[:, BLOCK:] == 255).all()


def test_an_untouched_layers_mask_is_not_read():
    dfs, clip_data = mask_tables()
    assert layer_masks(clip_data, dfs, touched_layer_ids={8}) == {}
    assert "extrnlidMASK" not in clip_data


@pytest.mark.parametrize(
    "tables",
    [{"visibility": 1}, {"mask_x": 4, "baked": 10}],
    ids=["mask off", "moved on an image with its offsets baked in"],
)
def test_a_mask_that_is_not_drawn_is_not_read(tables):
    baked = tables.pop("baked", None)
    dfs, clip_data = mask_tables(**tables)
    dfs["Layer"]["DrawToRenderOffscreenType"] = baked
    assert layer_masks(clip_data, dfs) == {}
    assert "extrnlidMASK" not in clip_data


def test_a_folders_mask_is_read():
    # drawn on the folder by the compositor (folder_mask, #273)
    dfs, clip_data = mask_tables()
    dfs["Layer"]["LayerFolder"] = 1
    assert list(layer_masks(clip_data, dfs)) == [7]


def test_a_mask_with_no_blocks_named_is_skipped():
    dfs, clip_data = mask_tables()
    dfs["Offscreen"]["BlockData"] = [float("nan")]
    assert layer_masks(clip_data, dfs) == {}


def test_no_mask_is_no_mask():
    dfs, clip_data = mask_tables(mipmap=None)
    assert layer_masks(clip_data, dfs) == {}


def leaf_raster(kind="raster"):
    return {7: LayerEntry(type=kind, image=np.zeros((H, W, 4), np.uint8))}


@pytest.mark.parametrize("kind", ["raster", "vector", "text", "gradient", "group"])
def test_a_mask_that_is_on_goes_on_its_leaf_or_folder(kind):
    dfs, _ = mask_tables()
    raster = leaf_raster(kind)
    plane = np.full((H, W), 255, np.uint8)
    attach_masks(raster, {7: plane}, dfs["Layer"], (H, W))
    assert np.array_equal(raster[7].mask, plane)


@pytest.mark.parametrize(
    ("tables", "raster", "plane_size"),
    [
        ({"visibility": 1}, leaf_raster(), (H, W)),  # bit 1 cleared: off
        ({}, leaf_raster("mipmap"), (H, W)),  # neither a leaf nor a folder
        ({}, {}, (H, W)),  # nothing drawn
    ],
)
def test_other_masks_go_nowhere(tables, raster, plane_size):
    dfs, _ = mask_tables(**tables)
    attach_masks(raster, {7: np.full(plane_size, 255, np.uint8)}, dfs["Layer"], (H, W))
    assert all(getattr(e, "mask", None) is None for e in raster.values())


def test_a_mask_padded_to_whole_blocks_is_cut_to_the_canvas():
    dfs, _ = mask_tables()
    raster = leaf_raster()
    plane = np.zeros((H + 2, W + 5), np.uint8)
    plane[:H, :W] = 255
    attach_masks(raster, {7: plane}, dfs["Layer"], (H, W))
    assert raster[7].mask.shape == (H, W) and (raster[7].mask == 255).all()


@pytest.mark.parametrize(
    ("column", "x", "y"),
    [
        ("LayerOffsetX", 2, 0),
        ("LayerMaskOffsetY", 0, 2),
        ("LayerMaskOffscrOffsetX", 2, 0),
    ],
)
def test_a_mask_moved_on_the_canvas_hides_the_layer_where_it_does_not_reach(
    column, x, y
):
    # The plane is at LayerOffset + LayerMaskOffset + LayerMaskOffscrOffset, and
    # CSP hides the layer outside it (CSP's export of a mask moved 200 px, #241)
    dfs, _ = mask_tables()
    dfs["Layer"][column] = 2
    raster = leaf_raster()
    attach_masks(raster, {7: np.full((H, W), 255, np.uint8)}, dfs["Layer"], (H, W))
    expected = np.zeros((H, W), np.uint8)
    expected[y:, x:] = 255
    assert np.array_equal(raster[7].mask, expected)


def test_a_mask_left_where_it_was_with_its_offscreen_moved_is_placed_by_all_three():
    # The image moved by (a, b), the mask by (-a - c, -b - d), its offscreen
    # by (c, d): the plane stays at the canvas origin (CSP's export, #241)
    dfs, _ = mask_tables()
    for column, value in {
        "LayerOffsetX": 5,
        "LayerMaskOffsetX": -7,
        "LayerMaskOffscrOffsetX": 2,
        "LayerOffsetY": 4,
        "LayerMaskOffsetY": -5,
        "LayerMaskOffscrOffsetY": 1,
    }.items():
        dfs["Layer"][column] = value
    plane = np.arange(H * W, dtype=np.uint8).reshape(H, W)
    raster = leaf_raster()
    attach_masks(raster, {7: plane}, dfs["Layer"], (H, W))
    assert np.array_equal(raster[7].mask, plane)


def test_offsets_on_an_image_with_its_offsets_baked_in_go_nowhere():
    # Its image is not placed by its offsets (ClipLayer.bbox): not compared with CSP
    dfs, _ = mask_tables()
    dfs["Layer"]["DrawToRenderOffscreenType"] = 10
    dfs["Layer"]["LayerOffsetX"] = -3
    dfs["Layer"]["LayerMaskOffsetX"] = 3
    raster = leaf_raster()
    attach_masks(raster, {7: np.full((H, W), 255, np.uint8)}, dfs["Layer"], (H, W))
    assert raster[7].mask is None


@pytest.mark.parametrize(
    "offsets",
    [
        {
            "LayerOffsetX": -3,
            "LayerOffsetY": -2,
            "LayerMaskOffsetX": 3,
            "LayerMaskOffsetY": 2,
        },
        {"LayerRenderOffscrOffsetX": -5, "LayerRenderOffscrOffsetY": -4},
    ],
    ids=["the image moved, the mask left", "the image stored off the canvas"],
)
def test_a_mask_left_where_it_was_is_drawn(offsets):
    # The layer's and the mask's offsets cancel: CSP keeps the mask still (#241)
    dfs, clip_data = mask_tables()
    for column, value in offsets.items():
        dfs["Layer"][column] = value
    assert 7 in layer_masks(clip_data, dfs)
    plane = np.arange(H * W, dtype=np.uint8).reshape(H, W)
    raster = leaf_raster()
    attach_masks(raster, {7: plane}, dfs["Layer"], (H, W))
    assert np.array_equal(raster[7].mask, plane)


def masked_leaf(mask):
    image = np.zeros((H, W, 4), np.uint8)
    image[..., 3] = 255
    return types.SimpleNamespace(
        layer_id=7,
        name="L",
        visible=True,
        metadata=types.SimpleNamespace(
            layer_folder=0, layer_clip=0, layer_composite=0, layer_opacity=256
        ),
        bbox=(0, 0, W, H),
        _raster={7: LayerEntry(type="raster", image=image, mask=mask)},
        _canvas_size=(H, W),
    )


@pytest.mark.parametrize("boxed", [False, True])
def test_the_compositor_draws_a_leaf_through_its_mask(boxed):
    mask = np.zeros((H, W), np.uint8)
    mask[1, 2] = 255
    mask[2, 3] = 51
    comp = Compositor((1, 0, W, H), None, None, isolated=True)  # from x = 1
    src = comp._get_source(masked_leaf(mask), boxed=boxed)
    top, left, bottom, right = src.box
    alpha = np.zeros((H, W - 1))
    alpha[top:bottom, left:right] = src.alpha[..., 0]
    expected = np.zeros((H, W - 1))
    expected[1, 1] = 1.0
    expected[2, 2] = 0.2
    assert np.allclose(alpha, expected)
    assert np.allclose(src.shape, src.alpha)


def masked_folder(mask, blend=0):
    """Root > folder 3 (its mask ``mask``, blend mode ``blend``) > an opaque
    leaf 7 covering the canvas."""
    leaf = masked_leaf(None)
    leaf._raster[3] = LayerEntry(type="group", image=None, mask=mask)
    folder = types.SimpleNamespace(
        layer_id=3,
        name="F",
        visible=True,
        metadata=types.SimpleNamespace(
            layer_folder=1, layer_clip=0, layer_composite=blend, layer_opacity=256
        ),
        bbox=(0, 0, W, H),
        _children=[leaf],
        _raster=leaf._raster,
        _canvas_size=(H, W),
    )
    return types.SimpleNamespace(
        layer_id=0,
        name="root",
        visible=True,
        metadata=types.SimpleNamespace(
            layer_folder=1, layer_clip=0, layer_composite=0, layer_opacity=256
        ),
        _children=[folder],
        _canvas_size=(H, W),
    )


def folder_mask_plane():
    mask = np.zeros((H, W), np.uint8)
    mask[:, :2] = 255
    mask[2, 3] = 51
    return mask


def test_a_folders_mask_hides_what_its_layers_drew():
    from clip_tools.composite.compositor import composite

    _, _, alpha = composite(masked_folder(folder_mask_plane()))
    assert np.allclose(alpha[..., 0], folder_mask_plane() / 255.0)


@pytest.mark.parametrize(
    "blend, edged", [(30, False), (0, True)], ids=["pass-through", "border"]
)
def test_a_folders_mask_not_compared_with_csp_is_left_out(monkeypatch, blend, edged):
    from clip_tools.composite import leaf as leaf_module
    from clip_tools.composite.compositor import composite
    from clip_tools.composite.leaf import folder_mask

    if edged:
        monkeypatch.setattr(leaf_module, "edge_effect", lambda layer: object())
    root = masked_folder(folder_mask_plane(), blend=blend)
    assert folder_mask(root._children[0]) is None
    if not edged:  # a bordered folder draws its border (no edge blob here)
        _, _, alpha = composite(root)
        assert np.allclose(alpha, 1.0)


def test_the_mask_hides_the_border_too(monkeypatch):
    # The フチ is drawn around the unmasked shape, then the mask hides both (#241)
    from clip_tools.composite import compositor

    monkeypatch.setattr(
        compositor,
        "edge_effect",
        lambda layer: types.SimpleNamespace(width=1.0, color=(1, 0, 0)),
    )
    monkeypatch.setattr(
        compositor,
        "edge_cover_on_canvas",
        lambda raster, layer, width, viewport, view_scale: np.ones(
            (H, W, 1), np.float32
        ),
    )
    layer = masked_leaf(np.zeros((H, W), np.uint8))
    layer._raster[7].image[..., 3] = 0  # only the border would show
    layer._raster[7].mask[:, :2] = 255
    src = Compositor((0, 0, W, H), None, None, isolated=True)._get_source(
        layer, boxed=False
    )
    top, left, bottom, right = src.box
    alpha = np.zeros((H, W))
    alpha[top:bottom, left:right] = src.alpha[..., 0]
    assert (alpha[:, :2] == 1.0).all() and (alpha[:, 2:] == 0.0).all()


def test_the_init_colour_payload_is_still_read_when_stored():
    from clip_tools.structs.offscreen_attributes import process_offscreen_attributes

    attrs = process_offscreen_attributes(
        attribute(BLOCK, BLOCK, 1, 1, 4, init_color=0xFFFFFFFF, extra=(1, 2, 3, 4))
    )
    assert attrs.init_color_extra_raw == (1, 2, 3, 4)
    assert attrs.block_sizes == [BLOCK * BLOCK * 2]


@pytest.mark.parametrize(
    "init_color, mask",
    [(0xFFFFFFFF, False), (0x000000FF, True)],
    ids=["not a mask", "not white"],
)
def test_unstored_blocks_stay_0(init_color, mask):
    # Only the white init colour of a mask was compared with CSP (#233).
    from clip_tools.structs import process_layer_blocks

    off = pd.Series(
        {"Attribute": attribute(2 * BLOCK, BLOCK, 2, 1, 0, init_color=init_color)}
    )
    plane = process_layer_blocks([], off, mask=mask)
    assert (plane == 0).all()


def test_a_mask_moved_only_in_its_offscreen_is_read():
    dfs, clip_data = mask_tables()
    dfs["Layer"]["LayerMaskOffscrOffsetY"] = -256
    assert 7 in layer_masks(clip_data, dfs)


def test_a_mask_starts_at_its_offscreen_offset():
    # The plane's top-left is at the offset on the canvas, as a layer image is
    # at LayerRenderOffscrOffset (CSP's export of one layer, #241)
    dfs, _ = mask_tables()
    dfs["Layer"]["LayerMaskOffscrOffsetX"] = -1
    dfs["Layer"]["LayerMaskOffscrOffsetY"] = -2
    plane = np.arange((H + 3) * (W + 2), dtype=np.uint8).reshape(H + 3, W + 2)
    raster = leaf_raster()
    attach_masks(raster, {7: plane}, dfs["Layer"], (H, W))
    assert np.array_equal(raster[7].mask, plane[2 : 2 + H, 1 : 1 + W])


@pytest.mark.parametrize(
    ("x", "y", "plane_size"),
    [(1, 0, (H, W + 1)), (0, -2, (H + 1, W))],
    ids=["starts inside the canvas", "ends inside the canvas"],
)
def test_a_mask_offscreen_that_does_not_cover_the_canvas_hides_the_rest(
    x, y, plane_size
):
    dfs, _ = mask_tables()
    dfs["Layer"]["LayerMaskOffscrOffsetX"] = x
    dfs["Layer"]["LayerMaskOffscrOffsetY"] = y
    raster = leaf_raster()
    attach_masks(raster, {7: np.full(plane_size, 255, np.uint8)}, dfs["Layer"], (H, W))
    mask = raster[7].mask
    assert mask.shape == (H, W)
    assert (mask[:, :x] == 0).all() and (mask[max(0, y + plane_size[0]) :] == 0).all()
    assert mask.sum() == 255 * (min(H, y + plane_size[0]) - max(0, y)) * (W - x)


@pytest.mark.parametrize(
    ("offset", "kept"), [(0, True), (1, False)], ids=["covers", "does not cover"]
)
def test_a_white_init_mask_that_does_not_cover_the_canvas_is_not_read(offset, kept):
    # Where such a mask's plane does not reach is not compared with CSP
    dfs, clip_data = mask_tables(init_color=0xFFFFFFFF)
    dfs["Layer"]["LayerMaskOffscrOffsetX"] = offset
    canvas = (BLOCK, 2 * BLOCK)
    assert (7 in layer_masks(clip_data, dfs, canvas_size=canvas)) is kept
