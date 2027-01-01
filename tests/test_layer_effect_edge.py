"""CSP's フチ (border) layer effect (#105).

``LayerEffectInfo`` holds the effect settings. clip-tools draws フチ on leaf
layers under the layer's own pixels, and still warns about the other effects.
"""

from __future__ import annotations

import struct
import types

import numpy as np
import pytest

from clip_tools.composite.compositor import Compositor
from clip_tools.composite.edge import edge_coverage
from clip_tools.composite.unsupported import unsupported_features
from clip_tools.structs.blob_parsers import EdgeEffect, parse_layer_effect_info

FULL = 0xFFFFFFFF


def _name(s: str) -> bytes:
    return struct.pack(">I", len(s)) + s.encode("utf-16-be")


def _sized(on: int, rest: bytes = b"") -> bytes:
    body = struct.pack(">I", on) + rest
    return struct.pack(">I", 4 + len(body)) + body


def effect_blob(
    edge_on=1,
    width=3.0,
    rgb=(FULL, 0x85448544, 0x85448544),
    tone_on=0,
    line_on=0,
    version=2,
    extra=b"",
    trailer=b"\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\xc8",
):
    """A ``LayerEffectInfo`` laid out as CSP writes it (version 2)."""
    body = (
        _name("EffectEdge")
        + struct.pack(">IdIII", edge_on, width, *rgb)
        + _name("EffectTone")
        + struct.pack(">I", tone_on)
        + bytes(72)
        + _name("EffectTextureMap")
        + _sized(0, b"\x00\x00\x00\x1e\x80\x80\x80\x80")
        + _name("EffectApplyOpacity")
        + _sized(1)
        + _name("EffectToneAreaColor")
        + _sized(0x6F, b"\x00\x00\x00\xd7\x00\x00\x00\xf1")
        + _name("EffectTonePosterize")
        + _sized(0, bytes(20))
        + _name("EffectWaterEdge")
        + _sized(0, bytes(36))
        + _name("EffectLine")
        + _sized(line_on, bytes(108))
        + extra
        + trailer
    )
    return struct.pack(">II", 8 + len(body), version) + body


def test_parse_reads_the_edge_width_and_colour():
    effects = parse_layer_effect_info(effect_blob())
    assert effects.others == ()
    assert effects.edge.width == 3.0
    r, g, b = effects.edge.color
    assert r == 1.0 and round(g * 255) == 133 and round(b * 255) == 133


def test_parse_lists_other_effects_that_are_on():
    assert parse_layer_effect_info(effect_blob(edge_on=0)).edge is None
    effects = parse_layer_effect_info(effect_blob(tone_on=1, line_on=1))
    assert effects.others == ("EffectTone", "EffectLine")


@pytest.mark.parametrize(
    "blob",
    [
        None,
        b"",
        effect_blob(version=3),
        effect_blob(extra=_name("EffectGlow") + _sized(1)),  # an effect not known
        effect_blob()[:-40],  # cut short: the total length does not match
        effect_blob(width=float("nan")),
        effect_blob(width=float("inf")),
        effect_blob(width=-3.0),
    ],
)
def test_parse_rejects_what_it_does_not_know(blob):
    assert parse_layer_effect_info(blob) is None


def test_edge_coverage_reaches_width_plus_reach():
    alpha = np.zeros((1, 20), np.float32)
    alpha[0, 5] = 1.0
    cover = edge_coverage(alpha, 3.0)
    # the drawn pixel and 3 px on each side are covered; the 4th at half
    assert cover[0, 2:9].tolist() == [1.0] * 7
    assert cover[0, 1] == pytest.approx(0.5)
    assert cover[0, 9] == pytest.approx(0.5)
    assert cover[0, 0] == 0.0 and cover[0, 10:].max() == 0.0
    assert edge_coverage(np.zeros((3, 3), np.float32), 3.0).max() == 0.0


def test_new_render_coverage_fades_from_every_pixel_with_alpha():
    """A newer CSP (``LayerEffectEdgeNewRender`` = 1, #112) measures from every
    pixel with any alpha, reaches further from opaque ones, and fades out over
    1 / 0.6 px: coverage is ``0.6 * (width + 0.9 + 0.9 * alpha - distance)``.
    Next to an opaque pixel it fades twice as fast around the same half (#243)."""
    # the opaque pixel comes first by rows, the faint one first by columns
    alpha = np.zeros((3, 30), np.float32)
    alpha[0, 20] = 1.0
    alpha[2, 5] = 0.1  # ignored by the older border (alpha < 0.5)
    cover = edge_coverage(alpha, 2.0, new_render=True)
    assert cover[0, 18:23].tolist() == [1.0] * 5  # 0.6 * (3.8 - 2) > 1
    # 3 px from the opaque pixel: 0.6 * 0.8 = 0.48, steepened around 0.5
    assert cover[0, 17] == pytest.approx(0.5 + 2 * (0.6 * 0.8 - 0.5))
    assert cover[0, 16] == 0.0
    assert cover[2, 4:7].tolist() == [1.0] * 3  # 0.6 * (2.99 - 1) > 1
    assert cover[2, 3] == pytest.approx(0.6 * 0.99)
    assert cover[2, 2] == 0.0
    assert edge_coverage(alpha, 2.0)[2, :12].max() == 0.0
    # a diagonal neighbour: the exact distance sqrt(5), not the 5x5 mask's 2.197
    assert cover[0, 4] == pytest.approx(0.6 * (2.99 - np.sqrt(5)), abs=1e-5)


def make_layer(blob, rgba, folder=0, new_render=None):
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=None,
        layer_effect_attached=1.0,
        layer_effect_info=blob,
        layer_effect_edge_new_render=new_render,
        layer_folder=folder,
        layer_composite=0,
        layer_color_type_index=None,
    )
    h, w = rgba.shape[:2]
    return types.SimpleNamespace(
        layer_id=9,
        name="L",
        visible=True,
        metadata=meta,
        _raster={9: types.SimpleNamespace(type="raster", image=rgba)},
        _canvas_size=(h, w),
        bbox=(0, 0, w, h),
    )


def red_dot(h=1, w=20, x=5):
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[0, x] = (255, 0, 0, 255)
    return rgba


def test_the_edge_is_drawn_under_the_layer():
    comp = Compositor((0, 0, 20, 1), None, None, isolated=True)
    color, shape, alpha = comp._get_object(make_layer(effect_blob(), red_dot()))
    assert color[0, 5].tolist() == [1.0, 0.0, 0.0]  # the layer itself stays on top
    assert alpha[0, 3, 0] == 1.0  # a border pixel
    assert color[0, 3].tolist() == pytest.approx([1.0, 133 / 255, 133 / 255], abs=1e-3)
    assert alpha[0, 15, 0] == 0.0
    assert shape.tolist() == alpha.tolist()


def test_the_edge_reaches_into_a_viewport_from_outside_it():
    # the drawn pixel is left of the viewport; its border still shows inside
    comp = Compositor((7, 0, 20, 1), None, None, isolated=True)
    _, _, alpha = comp._get_object(make_layer(effect_blob(), red_dot(x=5)))
    assert alpha[0, :4, 0].tolist() == [1.0, 1.0, 0.5, 0.0]  # x = 7, 8, 9, 10


def test_no_edge_without_effect_info_or_when_it_is_off():
    comp = Compositor((0, 0, 20, 1), None, None, isolated=True)
    for blob in (None, effect_blob(edge_on=0)):
        _, _, alpha = comp._get_object(make_layer(blob, red_dot()))
        assert alpha[0, :, 0].sum() == 1.0


def test_only_effects_not_drawn_are_reported():
    dot = red_dot()
    assert unsupported_features(make_layer(effect_blob(), dot)) == []
    assert unsupported_features(make_layer(effect_blob(edge_on=0), dot)) == []
    for blob in (effect_blob(tone_on=1), effect_blob(version=3), None):
        assert unsupported_features(make_layer(blob, dot)) == ["layer effects"]
    # a folder's border is drawn (#262), but not on a pass-through folder
    folder = make_layer(effect_blob(), dot, folder=1)
    assert unsupported_features(folder) == []
    folder.metadata.layer_composite = 30
    assert unsupported_features(folder) == ["layer effects"]


def test_a_border_reaches_the_canvas_from_pixels_drawn_off_it():
    # the raster starts 2 px left of the canvas; its only pixel is off-canvas
    layer = make_layer(effect_blob(), red_dot(w=10, x=0))
    layer._canvas_size = (1, 10)
    layer.bbox = (-2, 0, 8, 1)
    comp = Compositor((0, 0, 10, 1), None, None, isolated=True)
    _, _, alpha = comp._get_object(layer)
    assert alpha[0, :4, 0].tolist() == [1.0, 1.0, 0.5, 0.0]  # 2, 3, 4 px away


def test_a_border_spreads_past_a_raster_cropped_to_its_pixels():
    # CSP stores a layer's raster cropped to what is drawn: here 1 x 1 at x = 5
    layer = make_layer(effect_blob(), red_dot(w=1, x=0))
    layer._canvas_size = (1, 12)
    layer.bbox = (5, 0, 6, 1)
    comp = Compositor((0, 0, 12, 1), None, None, isolated=True)
    _, _, alpha = comp._get_object(layer)
    assert alpha[0, :, 0].tolist() == [0.0, 0.5] + [1.0] * 7 + [0.5, 0.0, 0.0]


def test_the_new_render_flag_picks_the_newer_border():
    comp = Compositor((0, 0, 20, 1), None, None, isolated=True)
    faint = red_dot()
    faint[0, 5, 3] = 100  # alpha < 0.5: the older border ignores the pixel
    old = comp._get_object(make_layer(effect_blob(), faint))[2][0, :, 0]
    new = comp._get_object(make_layer(effect_blob(), faint, new_render=1.0))[2][0, :, 0]
    assert old[4] == 0.0
    assert new[4] == 1.0


def test_a_newer_csp_longer_trailer_reads_the_same():
    """A layer marked LayerEffectHas1_0_19 (#133) ends in a 20-byte trailer
    (seen: 0 0 1 1 200 ... as below); the records before it read as before."""
    newer = effect_blob(
        trailer=bytes.fromhex("0000000100000001000000c80000000100000001")
    )
    assert parse_layer_effect_info(newer) == parse_layer_effect_info(effect_blob())


def test_a_new_render_border_fades_faster_next_to_an_opaque_pixel():
    # An aliased edge (#243): twice the slope around the same half-covered
    # distance; a pixel short of opaque keeps the soft border
    alpha = np.zeros((1, 30), np.float32)
    alpha[0, 5] = 1.0
    alpha[0, 25] = 0.999
    cover = edge_coverage(alpha, 2.0, new_render=True)
    assert cover[0, 8] == pytest.approx(0.5 + 2 * (0.6 * (3.8 - 3) - 0.5))
    assert cover[0, 22] == pytest.approx(0.6 * (2.9 + 0.9 * 0.999 - 3), abs=1e-5)


def edged_folder(blend=0, x=5, w=20):
    """A folder with a border holding two layers that each draw one pixel."""
    from clip_tools.types import LayerEntry

    def leaf(layer_id, at):
        rgba = np.zeros((1, w, 4), np.uint8)
        rgba[0, at] = (255, 0, 0, 255)
        return types.SimpleNamespace(
            layer_id=layer_id,
            name=f"L{layer_id}",
            metadata=types.SimpleNamespace(
                layer_folder=0, layer_clip=0, layer_composite=0, layer_opacity=256
            ),
            visible=True,
            bbox=(0, 0, w, 1),
            _raster={layer_id: LayerEntry(type="raster", image=rgba)},
            _canvas_size=(1, w),
        )

    folder = make_layer(effect_blob(), np.zeros((1, w, 4), np.uint8), folder=1)
    folder.layer_id = 3
    folder.metadata.layer_clip = 0
    folder.metadata.layer_opacity = 256
    folder.metadata.layer_composite = blend
    folder._children = [leaf(1, x), leaf(2, x + 10)]
    root = types.SimpleNamespace(
        layer_id=0,
        name="root",
        metadata=types.SimpleNamespace(
            layer_folder=1, layer_clip=0, layer_composite=0, layer_opacity=256
        ),
        visible=True,
        _children=[folder],
        _canvas_size=(1, w),
    )
    return root


def test_a_folders_border_goes_around_everything_drawn_in_it():
    from clip_tools.composite.compositor import composite

    _, _, alpha = composite(edged_folder())
    # 3 px full and a 4th at half around both pixels (x = 5, 15), as on a leaf
    around = [0.5] + [1.0] * 7 + [0.5]
    assert alpha[0, :, 0].tolist() == [0.0] + around + [0.0] + around


def test_a_pass_through_folder_draws_no_border():
    from clip_tools.composite.compositor import composite

    _, _, alpha = composite(edged_folder(blend=30))
    assert alpha[0, :, 0].sum() == 2.0


def test_a_folders_border_reaches_a_viewport_from_pixels_past_it():
    from clip_tools.composite.compositor import composite

    # the folder's only pixels are left of the viewport x = 8..20
    _, _, alpha = composite(edged_folder(x=5, w=20), viewport=(8, 0, 20, 1))
    assert alpha[0, :2, 0].tolist() == [1.0, 0.5]  # x = 8, 9: 5's border


def test_a_border_is_measured_in_canvas_pixels_when_the_canvas_shows_it_larger():
    # a 2D camera zoomed in twice: 3 px + 1.5 px of reach on the canvas are
    # 2.25 px of the layer's own, so the 4th canvas pixel is the 2nd own one
    alpha = np.zeros((1, 20), np.float32)
    alpha[0, 5] = 1.0
    cover = edge_coverage(alpha, 3.0, view_scale=2.0)
    assert cover[0, 2:9].tolist() == [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0]
    comp = Compositor((0, 0, 20, 1), None, None, isolated=True, view_scale=2.0)
    _, _, alpha = comp._get_object(make_layer(effect_blob(), red_dot()))
    assert alpha[0, 2:9, 0].tolist() == [0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.0]


def test_a_folders_border_is_measured_in_canvas_pixels_too():
    from clip_tools.composite.compositor import _run

    # enlarged twice: 2.25 of the folder's own pixels, the 4th at half
    comp = _run(edged_folder(), None, None, None, None, False, False, view_scale=2.0)
    _, _, alpha = comp.finish()
    around = [0.5, 1.0, 1.0, 1.0, 0.5]
    assert (
        alpha[0, :, 0].tolist() == [0.0] * 3 + around + [0.0] * 5 + around + [0.0] * 2
    )
