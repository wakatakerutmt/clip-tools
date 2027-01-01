"""A layer's opacity (``LayerOpacity``, 0..256) as CSP draws it (#227, #273).

CSP turns the opacity into an 8-bit alpha ``LayerOpacity - 1`` (0 stays 0)
and draws with that over 255. Measured with CSP's own export of a flat
(10, 10, 14) layer over white and of a flat (250, 255, 197) layer over white
at 22 and 18 opacities (compared after the same JPEG as CSP's): every one
matched; ``LayerOpacity / 256`` missed 6 and ``min(LayerOpacity, 255) / 255``
missed 20 of them. A MULTIPLY layer takes the same alpha: the flat
(250, 255, 197) paper at 179 as MULTIPLY on a transparent canvas came out in
CSP's export as at 178/255 (#273).
"""

import types

import numpy as np
import pytest

from clip_tools.composite.compositor import composite
from clip_tools.types import LayerEntry

H, W = 2, 2


def group_of(*children):
    return types.SimpleNamespace(
        layer_id=0,
        name="root",
        metadata=types.SimpleNamespace(
            layer_folder=1, layer_clip=0, layer_composite=0, layer_opacity=256
        ),
        visible=True,
        _children=list(children),
        _canvas_size=(H, W),
    )


def flat(layer_id, rgb, opacity):
    image = np.zeros((H, W, 4), np.uint8)
    image[..., :3] = rgb
    image[..., 3] = 255
    return types.SimpleNamespace(
        layer_id=layer_id,
        name=f"L{layer_id}",
        metadata=types.SimpleNamespace(
            layer_folder=0, layer_clip=0, layer_composite=0, layer_opacity=opacity
        ),
        visible=True,
        bbox=(0, 0, W, H),
        _raster={layer_id: LayerEntry(type="raster", image=image)},
        _canvas_size=(H, W),
    )


def over_white(rgb, opacity):
    color, _shape, _alpha = composite(
        group_of(flat(1, (255, 255, 255), 256), flat(2, rgb, opacity))
    )
    return np.floor(color[0, 0] * 255 + 0.5).astype(int).tolist()


@pytest.mark.parametrize(
    "opacity, blue",
    # CSP's export, before its JPEG: 214 at 180, 215 at 179 (alpha 178/255
    # puts it at 214.5); LayerOpacity / 255 would give 214 at both.
    [(256, 197), (180, 214), (179, 215), (178, 215), (128, 226), (64, 241)],
)
def test_opacity_is_one_less_out_of_255(opacity, blue):
    assert over_white((250, 255, 197), opacity)[2] == blue


@pytest.mark.parametrize("opacity", [0, 1])
def test_opacity_0_and_1_draw_nothing(opacity):
    assert over_white((0, 0, 0), opacity) == [255, 255, 255]


def test_opacity_256_draws_the_layer_fully():
    assert over_white((10, 10, 14), 256) == [10, 10, 14]


def multiply_paper(opacity=179):
    layer = flat(2, (250, 255, 197), opacity)
    layer.metadata.layer_composite = 2
    return layer


def test_a_multiply_layer_takes_one_less_too():
    _color, _shape, alpha = composite(group_of(multiply_paper()))
    assert alpha[0, 0, 0] == pytest.approx(178 / 255, abs=1e-6)
    color, _shape, _alpha = composite(
        group_of(flat(1, (255, 255, 255), 256), multiply_paper())
    )
    assert np.floor(color[0, 0, 2] * 255 + 0.5) == 215


def test_an_unknown_blend_mode_draws_as_normal_with_its_opacity():
    layer = flat(2, (0, 0, 0), 128)
    layer.metadata.layer_composite = None
    color, _shape, _alpha = composite(group_of(flat(1, (255, 255, 255), 256), layer))
    assert color[0, 0, 0] == pytest.approx(1 - 127 / 255, abs=1e-6)


@pytest.mark.parametrize("blend", [0, 30])
def test_a_normal_or_pass_through_folder_takes_one_less(blend):
    """Folders drawn this way came closer to CSP's export (#227)."""
    inner = group_of(flat(2, (0, 0, 0), 256))
    inner.layer_id = 3
    inner.metadata.layer_opacity = 128
    inner.metadata.layer_composite = blend
    color, _shape, _alpha = composite(group_of(flat(1, (255, 255, 255), 256), inner))
    assert color[0, 0, 0] == pytest.approx(1 - 127 / 255, abs=1e-6)


def pass_through_over(child_keyframes, opacity):
    inner = group_of(flat(2, (0, 0, 0), 256))
    inner.layer_id = 3
    inner.metadata.layer_composite = 30
    inner.metadata.layer_opacity = opacity
    inner._children[0].metadata.timeline_layer_keyframe_enabled = child_keyframes
    color, _shape, _alpha = composite(group_of(flat(1, (255, 255, 255), 256), inner))
    return color[0, 0, 0]


@pytest.mark.parametrize("opacity, drawn", [(60, 60), (113, 113), (200, 199)])
def test_a_pass_through_folder_over_keyframed_layers_rounds_to_255(opacity, drawn):
    """CSP's export of a pass-through folder holding a 2D camera (#288)."""
    assert pass_through_over(1.0, opacity) == pytest.approx(1 - drawn / 255, abs=1e-6)


def test_a_pass_through_folder_over_layers_without_keyframes_takes_one_less():
    # measured in CSP: 95 drawn as 94 over a folder without keyframes (#288)
    assert pass_through_over(None, 95) == pytest.approx(1 - 94 / 255, abs=1e-6)
    assert pass_through_over(0.0, 95) == pytest.approx(1 - 94 / 255, abs=1e-6)


def test_hidden_layers_without_keyframes_do_not_count():
    inner = group_of(flat(2, (0, 0, 0), 256), flat(4, (0, 0, 0), 256))
    inner.layer_id = 3
    inner.metadata.layer_composite = 30
    inner.metadata.layer_opacity = 113
    inner._children[0].metadata.timeline_layer_keyframe_enabled = 1.0
    inner._children[1].visible = False
    color, _shape, _alpha = composite(group_of(flat(1, (255, 255, 255), 256), inner))
    assert color[0, 0, 0] == pytest.approx(1 - 113 / 255, abs=1e-6)
