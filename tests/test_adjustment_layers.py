"""色相・彩度・明度 correction layers clipped onto the layer below (#251)."""

from __future__ import annotations

import struct
import types

import numpy as np
import pandas as pd
import pytest

from clip_tools.adjustment_layers import add_adjustment_layers, parse_hsl
from clip_tools.composite.compositor import composite
from clip_tools.composite.hsl import hsl
from clip_tools.composite.unsupported import (
    Feature,
    collect_unsupported,
    warn_unsupported,
)

CANVAS = (20, 20)


def info(hue, saturation, lightness, kind=4, size=12):
    return struct.pack(">5i", kind, size, hue, saturation, lightness)


@pytest.mark.parametrize(
    "blob, expected",
    [
        (info(-9, 12, 1), (-9, 12, 1)),
        (info(30, 0, 0, kind=3), None),  # a tone curve
        (info(30, 0, 0, size=8), None),
        (info(30, 0, 0)[:16], None),
        (None, None),
    ],
)
def test_the_hsl_settings_are_read_from_their_blob(blob, expected):
    assert parse_hsl(blob) == expected


@pytest.mark.parametrize(
    "rgb, settings, expected",
    [
        ((1.0, 0.0, 0.0), (180, 0, 0), (0.0, 1.0, 1.0)),
        ((1.0, 0.0, 0.0), (-120, 0, 0), (0.0, 0.0, 1.0)),
        ((0.3, 0.5, 0.7), (0, 0, 0), (0.3, 0.5, 0.7)),
        # grey at the HLS lightness, (max + min) / 2
        ((1.0, 0.2, 0.0), (0, -100, 0), (0.5, 0.5, 0.5)),
        ((0.6, 0.4, 0.4), (0, -50, 0), (0.55, 0.45, 0.45)),
        # toward full saturation at the same hue and lightness
        ((0.6, 0.4, 0.4), (0, 100, 0), (1.0, 0.0, 0.0)),
        ((0.6, 0.4, 0.4), (0, 50, 0), (0.8, 0.2, 0.2)),
        # each channel toward white or black
        ((0.2, 0.4, 1.0), (0, 0, 50), (0.6, 0.7, 1.0)),
        ((0.2, 0.4, 1.0), (0, 0, -50), (0.1, 0.2, 0.5)),
        ((0.2, 0.4, 1.0), (0, 0, -100), (0.0, 0.0, 0.0)),
    ],
)
def test_the_correction_turns_the_hue_scales_the_saturation_and_moves_the_lightness(
    rgb, settings, expected
):
    out = hsl(np.array([[rgb]], np.float32), *settings)
    assert out[0, 0].tolist() == pytest.approx(expected, abs=1e-6)


def layer_rows(**columns):
    row = {
        "MainId": 5,
        "LayerType": 4098,
        "LayerClip": 1,
        "FilterLayerInfo": info(30, 0, 0),
        **columns,
    }
    return pd.DataFrame([row, {"MainId": 6, "LayerType": 1, "FilterLayerInfo": None}])


@pytest.mark.parametrize(
    "columns, touched, drawn",
    [
        ({}, None, True),
        ({"LayerType": 4096}, None, True),  # no mask
        ({"LayerClip": 0}, None, True),  # corrects everything below it (#274)
        ({"FilterLayerInfo": info(30, 0, 0, kind=3)}, None, False),
        ({}, {6}, False),
    ],
)
def test_only_an_hsl_correction_is_drawn(columns, touched, drawn):
    raster: dict = {}
    add_adjustment_layers(raster, layer_rows(**columns), touched)
    assert (5 in raster) == drawn
    if drawn:
        assert raster[5].type == "adjustment" and raster[5].hsl == (30, 0, 0)


def leaf(layer_id, image, clip=0, opacity=256):
    meta = types.SimpleNamespace(
        layer_folder=0,
        layer_clip=clip,
        layer_composite=0,
        layer_opacity=opacity,
        layer_visibility=1,
        layer_type=1,
    )
    entry = types.SimpleNamespace(type="raster", image=image, mask=None, original=False)
    return types.SimpleNamespace(
        layer_id=layer_id,
        name=f"layer {layer_id}",
        metadata=meta,
        visible=True,
        bbox=(0, 0, image.shape[1], image.shape[0]),
        _raster={layer_id: entry},
        _canvas_size=CANVAS,
    )


def correction(layer_id, settings, clip=1, mask=None, opacity=256):
    meta = types.SimpleNamespace(
        layer_folder=0,
        layer_clip=clip,
        layer_composite=0,
        layer_opacity=opacity,
        layer_visibility=3 if mask is not None else 1,
        layer_type=4098 if mask is not None else 4096,
        layer_layer_mask_mipmap=9 if mask is not None else None,
    )
    entry = types.SimpleNamespace(
        type="adjustment",
        image=np.zeros((0, 0, 4), np.uint8),
        hsl=settings,
        mask=mask,
        original=False,
    )
    return types.SimpleNamespace(
        layer_id=layer_id,
        name=f"correction {layer_id}",
        metadata=meta,
        visible=True,
        bbox=(0, 0, 0, 0),
        _raster={layer_id: entry},
        _canvas_size=CANVAS,
    )


def folder(*children):
    meta = types.SimpleNamespace(
        layer_folder=1,
        layer_clip=0,
        layer_composite=0,
        layer_opacity=256,
        layer_visibility=1,
    )
    group = types.SimpleNamespace(
        layer_id=100, metadata=meta, visible=True, _children=list(children)
    )
    group._canvas_size = CANVAS
    for c in children:
        c._raster.update({k: v for o in children for k, v in o._raster.items()})
    return group


def red_square(alpha=153, opacity=256):
    image = np.zeros((*CANVAS, 4), np.uint8)
    image[5:15, 5:15] = (255, 0, 0, alpha)
    return leaf(1, image, opacity=opacity)


def test_a_clipped_correction_recolours_the_layer_and_keeps_its_alpha():
    color, _shape, alpha = composite(folder(red_square(), correction(2, (120, 0, 0))))
    assert color[10, 10].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert alpha[0, 0, 0] == 0.0


def test_the_correction_shows_through_its_mask_and_its_opacity():
    mask = np.zeros(CANVAS, np.uint8)
    mask[:, 10:] = 255
    color, _s, _a = composite(
        folder(red_square(), correction(2, (0, 0, -100), mask=mask, opacity=129))
    )
    assert color[10, 6].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    # opacity 129 is drawn as 128/255 (#227): half way to black
    assert color[10, 12, 0] == pytest.approx(1 - 128 / 255, abs=1e-6)


def test_a_layer_drawn_below_full_opacity_is_corrected_too():
    color, _s, alpha = composite(
        folder(red_square(alpha=255, opacity=200), correction(2, (120, 0, 0)))
    )
    assert color[10, 10].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    assert alpha[10, 10, 0] == pytest.approx(199 / 255, abs=1e-6)


def test_a_drawn_correction_is_not_reported_but_one_left_out_is():
    with collect_unsupported() as found:
        composite(folder(red_square(), correction(2, (120, 0, 0))))
    assert found == []
    # a folder clipped in the chain takes the masked over-blend, which draws
    # no correction
    clipped_folder = folder(leaf(4, np.zeros((*CANVAS, 4), np.uint8)))
    clipped_folder.layer_id = 101
    clipped_folder.metadata.layer_clip = 1
    clipped_folder._raster = dict(clipped_folder._children[0]._raster)
    with collect_unsupported() as found:
        composite(folder(red_square(), clipped_folder, correction(3, (120, 0, 0))))
    assert [(f.layer_id, f.features) for f in found] == [(3, ["adjustment layer"])]


def test_a_correction_whose_mask_is_not_read_is_reported_and_not_drawn():
    c = correction(2, (120, 0, 0), mask=np.zeros(CANVAS, np.uint8))
    c._raster[2].mask = None
    with collect_unsupported() as found:
        color, _s, _a = composite(folder(red_square(), c))
    assert color[10, 10].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert [f.layer_id for f in found] == [2]


def test_a_correction_whose_mask_is_not_drawn_where_it_lies_is_left_out():
    # an image moved as an image material: leaf_mask leaves the mask out
    mask = np.full(CANVAS, 255, np.uint8)
    c = correction(2, (120, 0, 0), mask=mask)
    c._raster[2].original = True
    with collect_unsupported() as found:
        color, _s, _a = composite(folder(red_square(), c))
    assert color[10, 10].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert [f.layer_id for f in found] == [2]


def blue_square():
    image = np.zeros((*CANVAS, 4), np.uint8)
    image[0:5, 0:5] = (0, 0, 255, 255)
    return leaf(3, image)


def test_a_correction_not_clipped_corrects_everything_under_it_in_its_folder():
    root = folder(red_square(), blue_square(), correction(2, (120, 0, 0), clip=0))
    with collect_unsupported() as found:
        color, _s, alpha = composite(root)
    assert found == []
    assert color[10, 10].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)
    assert color[2, 2].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert alpha[0, 0, 0] == 1.0 and alpha[0, 10, 0] == 0.0


def test_a_correction_not_clipped_shows_through_its_mask_and_its_opacity():
    mask = np.zeros(CANVAS, np.uint8)
    mask[:, 10:] = 255
    c = correction(2, (0, 0, -100), clip=0, mask=mask, opacity=129)
    color, _s, _a = composite(folder(red_square(alpha=255), c))
    assert color[10, 6].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert color[10, 12, 0] == pytest.approx(1 - 128 / 255, abs=1e-6)


@pytest.mark.parametrize("blend, reported", [(0, False), (30, True)])
def test_a_correction_in_a_folder_leaves_what_is_under_the_folder(blend, reported):
    # in a pass-through folder CSP would correct it: not drawn, reported
    inner = folder(correction(2, (120, 0, 0), clip=0))
    inner.layer_id = 101
    inner._raster = dict(inner._children[0]._raster)
    inner.metadata.layer_composite = blend
    with collect_unsupported() as found:
        color, _s, _a = composite(folder(red_square(alpha=255), inner))
    assert color[10, 10].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert [f.layer_id for f in found] == ([2] if reported else [])


def test_a_feature_found_later_for_a_layer_already_reported_is_added():
    layer = types.SimpleNamespace(layer_id=7, name="correction 7")
    with collect_unsupported() as found:
        warn_unsupported(layer, also=(Feature.LAYER_MASK,))
        warn_unsupported(layer, also=(Feature.LAYER_MASK,))
        warn_unsupported(layer, also=(Feature.ADJUSTMENT_LAYER,))
    assert len(found) == 1
    assert found[0].features == [Feature.LAYER_MASK, Feature.ADJUSTMENT_LAYER]


def test_a_layer_clipped_onto_a_correction_not_clipped_is_reported():
    # how CSP clips onto a correction is not checked: not drawn, reported
    clipped = leaf(3, np.zeros((*CANVAS, 4), np.uint8))
    clipped.metadata.layer_clip = 1
    with collect_unsupported() as found:
        composite(folder(red_square(), correction(2, (120, 0, 0), clip=0), clipped))
    assert [f.layer_id for f in found] == [3]
