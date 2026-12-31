"""CSP layer color (レイヤーカラー) on raster layers.

With the layer-color toggle on, CSP shows a raster layer's pixels remapped
between the layer color's main (dark side) and sub (light side) colors, and
bakes the same result into PSD export. clip-tools used to composite the
original pixels, so e.g. red / cyan correction lines drawn in black on a
layer-colored layer came out black.
"""

from __future__ import annotations

import types

import numpy as np
import pandas as pd

from clip_tools.composite.compositor import Compositor
from clip_tools.composite.layer_color import apply_layer_color, layer_color_rgb
from clip_tools.types import LayerRecord

U32 = 2**32 - 1


def meta(**kw):
    base = dict(
        draw_color_enable=1.0,
        special_render_type=None,
        draw_color_main_red=float(U32),
        draw_color_main_green=0.0,
        draw_color_main_blue=0.0,
        draw_color_sub_red=float(U32),
        draw_color_sub_green=float(U32),
        draw_color_sub_blue=float(U32),
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_layer_color_rgb_reads_main_and_sub():
    layer = types.SimpleNamespace(metadata=meta(draw_color_sub_blue=0.0))
    main, sub = layer_color_rgb(layer)
    assert main == (1.0, 0.0, 0.0)
    assert sub == (1.0, 1.0, 0.0)


def test_layer_color_rgb_off_when_disabled_or_paper_layer():
    assert (
        layer_color_rgb(types.SimpleNamespace(metadata=meta(draw_color_enable=0.0)))
        is None
    )
    assert (
        layer_color_rgb(types.SimpleNamespace(metadata=meta(draw_color_enable=None)))
        is None
    )
    # The paper layer (special_render_type 20) uses the same fields as a fill.
    assert (
        layer_color_rgb(types.SimpleNamespace(metadata=meta(special_render_type=20.0)))
        is None
    )


def test_layer_color_rgb_missing_sub_defaults_to_white():
    m = meta(
        draw_color_sub_red=None, draw_color_sub_green=None, draw_color_sub_blue=None
    )
    _, sub = layer_color_rgb(types.SimpleNamespace(metadata=m))
    assert sub == (1.0, 1.0, 1.0)


def test_apply_layer_color_maps_black_to_main_white_to_sub():
    layer = types.SimpleNamespace(metadata=meta())
    color = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]], np.float32)
    out = apply_layer_color(layer, color)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(out[0, 1], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(out[0, 2], [1.0, 0.5, 0.5])


def test_a_coloured_pixel_takes_its_luminance_weighted_as_rec_601():
    # CSP's export of a colour paper (208, 255, 244) under a blue layer
    # color matched 0.299 R + 0.587 G + 0.114 B (0.940), not the mean (0.924)
    layer = types.SimpleNamespace(metadata=meta())
    color = np.array([[[208 / 255, 255 / 255, 244 / 255]]], np.float32)
    lum = (0.299 * 208 + 0.587 * 255 + 0.114 * 244) / 255
    out = apply_layer_color(layer, color)
    np.testing.assert_allclose(out[0, 0], [1.0, lum, lum], rtol=1e-6)


def test_a_monochrome_layer_without_white_paints_everything_main():
    # Expression color monochrome (type 1) with white off: CSP draws every
    # pixel in the main color, a light gray stroke too.
    layer = types.SimpleNamespace(
        metadata=meta(layer_color_type_index=1.0, layer_color_type_white_checked=0.0)
    )
    color = np.array(
        [[[0.0, 0.0, 0.0], [0.84, 0.84, 0.84], [1.0, 0.26, 0.0]]], np.float32
    )
    out = apply_layer_color(layer, color)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0], [[1.0, 0.0, 0.0]] * 3)


def test_a_monochrome_layer_drawing_white_still_blends():
    # White on: not checked against CSP yet, so the luminance blend stays.
    layer = types.SimpleNamespace(
        metadata=meta(layer_color_type_index=1.0, layer_color_type_white_checked=1.0)
    )
    color = np.array([[[0.5, 0.5, 0.5]]], np.float32)
    np.testing.assert_allclose(apply_layer_color(layer, color)[0, 0], [1.0, 0.5, 0.5])


def test_apply_layer_color_noop_without_layer_color():
    layer = types.SimpleNamespace(metadata=meta(draw_color_enable=0.0))
    color = np.zeros((1, 1, 3), np.float32)
    assert apply_layer_color(layer, color) is color


def leaf(metadata, rgba):
    entry = types.SimpleNamespace(type="raster", image=rgba)
    return types.SimpleNamespace(
        layer_id=7,
        metadata=metadata,
        _raster={7: entry},
        _canvas_size=rgba.shape[:2],
        bbox=(0, 0, rgba.shape[1], rgba.shape[0]),
    )


def test_compositor_leaf_uses_layer_color_and_keeps_alpha():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = (0, 0, 0, 255)  # black ink
    rgba[1, 1] = (0, 0, 0, 128)  # half-transparent ink
    comp = Compositor((0, 0, 2, 2), None, None, isolated=True)
    color, shape, alpha = comp._get_object(leaf(meta(), rgba))
    np.testing.assert_allclose(color[0, 0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(color[1, 1], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(alpha[..., 0], rgba[..., 3] / 255.0, atol=1e-6)
    np.testing.assert_allclose(shape, alpha)


def test_compositor_leaf_without_layer_color_unchanged():
    rgba = np.zeros((1, 1, 4), np.uint8)
    rgba[0, 0] = (10, 20, 30, 255)
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    color, _, _ = comp._get_object(leaf(meta(draw_color_enable=0.0), rgba))
    np.testing.assert_allclose(color[0, 0], np.array([10, 20, 30]) / 255.0, atol=1e-6)


def test_layer_record_reads_draw_color_sub(test000_clip):
    """DrawColorSub* reaches LayerRecord (it used to be an ignored column).

    test000.clip predates the column, so graft it onto a real row.
    """
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["DrawColorSubRed"] = 1.0
    row["DrawColorSubGreen"] = 2.0
    row["DrawColorSubBlue"] = 3.0
    rec = LayerRecord.from_row(row)
    assert (
        rec.draw_color_sub_red,
        rec.draw_color_sub_green,
        rec.draw_color_sub_blue,
    ) == (
        1.0,
        2.0,
        3.0,
    )
    # Absent column (older files): stays None, which layer_color_rgb reads as white.
    rec_old = LayerRecord.from_row(list(test000_clip)[0]._record.iloc[0])
    assert rec_old.draw_color_sub_red is None


def layer_shim(layer_id, folder, **kw):
    m = meta(
        layer_folder=1 if folder else 0,
        layer_clip=0,
        layer_composite=0,
        layer_opacity=256,
        layer_visibility=1,
    )
    for k, v in kw.items():
        setattr(m, k, v)
    return types.SimpleNamespace(
        layer_id=layer_id, metadata=m, visible=True, _canvas_size=(2, 2)
    )


def test_a_folder_s_layer_color_recolours_what_is_drawn_in_it():
    # CSP draws the black ink inside a folder with layer color in that color (#181)
    from clip_tools.composite.compositor import composite

    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = (0, 0, 0, 255)
    ink = layer_shim(1, False, draw_color_enable=0.0)
    ink.bbox = (0, 0, 2, 2)
    ink._raster = {1: types.SimpleNamespace(type="raster", image=rgba)}
    folder = layer_shim(2, True)  # layer color red, sub white
    folder._children = [ink]
    root = layer_shim(3, True, draw_color_enable=0.0)
    root._children = [folder]
    color, _, alpha = composite(root)
    np.testing.assert_allclose(color[0, 0], [1.0, 0.0, 0.0], atol=1e-6)
    assert alpha[0, 0, 0] == 1.0 and alpha[1, 1, 0] == 0.0
