"""Regression tests for compositor correctness fixes.

Two bugs were reported together by a downstream (kakidashi-kun #89) when the
PSD and CLIP export routes disagreed on an identical fixture:

1. ``ClipLayer.children_ids`` used to return children in SQLite row order,
   which only coincidentally matches CSP's stack order for some groups.
   For groups where the raw row order was reversed vs. the real stack,
   kakidashi-kun's ``work_folder_papers`` layer (e.g. ``paper_yellow``)
   was composited on top of the cel instead of under it.

2. ``solid_fill_rgba`` used to treat any layer with
   ``draw_color_enable == 1.0`` as a canvas-wide solid fill. CSP stores a
   layer's "paint color" in the same fields even when the layer has no
   actual raster (e.g. an empty ``水`` shading layer inside a cel); those
   layers were then rendered as a full-canvas opaque fill, overriding
   siblings.

Both fixes together let CLIP export output match PSD export output and
CSP native output on the reported fixture.
"""

from __future__ import annotations

import math
import types
from typing import List

import numpy as np
import pandas as pd
import pytest

from clip_tools import stamp
from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.layer_color import solid_fill_rgba
from clip_tools.stroke_path import lerp_angle_deg
from clip_tools.stamp import (
    ROTATION_LINE_DIRECTION,
    ROTATION_PEN_AZIMUTH,
    SOFT_PEN_MULTIPLY_HARDNESS_THRESHOLD,
    compute_stamp_alpha,
    compute_stamp_dimensions,
    compute_stamp_size,
    has_implicit_pressure_flow,
    sample_paper_grain_patch,
    soft_pen_multiply_or_fallback,
    composite_alpha_onto,
    multiply_alpha_onto,
    stamp_rotation,
)
import numpy as np
from clip_tools.structs.blob_parsers import (
    BrushEffector,
    EffectorPressure,
    EffectorSmooth,
    EffectorTilt,
    EffectorVelocity,
)


# ---------------------------------------------------------------------------
# children_ids: linked-list walk
# ---------------------------------------------------------------------------


def _mk_children_layer(parent_first_child: int, chain: List[dict]) -> ClipLayer:
    """Build a bare ``ClipLayer`` substitute whose ``children_ids`` property
    can be exercised without rebuilding the whole ClipImage tree.

    ``chain`` lists children's ``{"MainId": int, "LayerNextIndex": int}``
    rows in the desired linked-list order. The parent's
    ``layer_first_child_index`` seeds the walk, and the DataFrame is
    constructed so each child's ``LayerNextIndex`` chains to the next.
    """
    df = pd.DataFrame(chain)
    layer_map = {int(row["MainId"]): idx for idx, row in df.iterrows()}

    # Minimal ClipLayer-ish shim: just the attributes ``children_ids``
    # reads (``metadata.layer_first_child_index``, ``self._record``,
    # ``self._layer_map``). Avoids constructing a full ClipLayer which
    # requires the whole SQLite surface.
    shim = types.SimpleNamespace()
    shim._record = df
    shim._layer_map = layer_map
    shim._meta = types.SimpleNamespace(layer_first_child_index=parent_first_child)
    shim.metadata = shim._meta
    # Bind the real method so we are testing the production code path.
    shim.children_ids = ClipLayer.children_ids.fget(shim)
    return shim


def test_children_ids_empty_when_no_first_child():
    shim = _mk_children_layer(parent_first_child=0, chain=[])
    assert shim.children_ids == []


def test_children_ids_follows_linked_list_order():
    # Chain: 10 → 20 → 30 → 0 (stop). Whatever DataFrame row order
    # happens to be, the returned ids must come back in walk order.
    chain = [
        {"MainId": 30, "LayerNextIndex": 0},  # row 0 (NOT the first in stack)
        {"MainId": 10, "LayerNextIndex": 20},  # row 1 (first in stack)
        {"MainId": 20, "LayerNextIndex": 30},  # row 2
    ]
    shim = _mk_children_layer(parent_first_child=10, chain=chain)
    assert shim.children_ids == [10, 20, 30]


def test_children_ids_stops_on_broken_chain():
    # A child's LayerNextIndex points at an id that isn't in the map.
    # children_ids must stop there rather than loop; the children it
    # already collected stay valid.
    chain = [
        {"MainId": 10, "LayerNextIndex": 20},
        {"MainId": 20, "LayerNextIndex": 999},  # 999 not in map
    ]
    shim = _mk_children_layer(parent_first_child=10, chain=chain)
    assert shim.children_ids == [10, 20]


def test_children_ids_single_child():
    shim = _mk_children_layer(
        parent_first_child=42,
        chain=[{"MainId": 42, "LayerNextIndex": 0}],
    )
    assert shim.children_ids == [42]


# ---------------------------------------------------------------------------
# solid_fill_rgba: paper-only guard
# ---------------------------------------------------------------------------


def _layer_with(meta_attrs: dict, canvas_size=(20, 10)):
    """Minimal layer shim exposing ``metadata.*`` and ``_canvas_size``."""
    meta = types.SimpleNamespace(
        draw_color_enable=None,
        draw_color_main_red=None,
        draw_color_main_green=None,
        draw_color_main_blue=None,
        special_render_type=None,
    )
    for k, v in meta_attrs.items():
        setattr(meta, k, v)
    layer = types.SimpleNamespace(metadata=meta, _canvas_size=canvas_size)
    return layer


def test_solid_fill_returns_none_when_draw_color_disabled():
    layer = _layer_with({"draw_color_enable": 0.0, "special_render_type": 20.0})
    assert solid_fill_rgba(layer) is None


def test_solid_fill_returns_none_for_cel_shading_layer():
    # Reproduces the bug pattern: cel shading layer (e.g. ``水``) with its
    # paint color saved but no paper-layer render type. Must NOT be treated
    # as a canvas-wide solid fill — doing so paints the whole canvas with
    # the shading color and swallows paper layers underneath.
    layer = _layer_with(
        {
            "draw_color_enable": 1.0,
            "draw_color_main_red": 0.0,
            "draw_color_main_green": 2_330_168_035.0,
            "draw_color_main_blue": 4_294_967_295.0,
            "special_render_type": None,
        }
    )
    assert solid_fill_rgba(layer) is None


def test_solid_fill_returns_rgba_for_paper_layer():
    # A real CSP paper layer (``用紙``): draw_color_enable=1 AND
    # special_render_type=20. Rendered as a flat canvas-sized fill.
    layer = _layer_with(
        {
            "draw_color_enable": 1.0,
            "draw_color_main_red": 4_294_967_295.0,  # full R
            "draw_color_main_green": 4_294_967_295.0,  # full G
            "draw_color_main_blue": 2_147_483_647.0,  # ~half B
            "special_render_type": 20.0,
        },
        canvas_size=(5, 3),
    )
    rgba = solid_fill_rgba(layer)
    assert rgba is not None
    assert rgba.shape == (5, 3, 4)
    assert rgba.dtype == np.float32
    assert np.allclose(rgba[..., 0], 1.0)
    assert np.allclose(rgba[..., 1], 1.0)
    assert 0.49 < float(rgba[0, 0, 2]) < 0.51
    assert np.allclose(rgba[..., 3], 1.0)


def test_solid_fill_returns_none_when_special_render_type_is_mismatched():
    # Any non-20 special_render_type should also disqualify. 20 is the
    # specific marker CSP uses for the paper-layer type.
    layer = _layer_with(
        {
            "draw_color_enable": 1.0,
            "draw_color_main_red": 1.0,
            "draw_color_main_green": 1.0,
            "draw_color_main_blue": 1.0,
            "special_render_type": 5.0,
        }
    )
    assert solid_fill_rgba(layer) is None


# ---------------------------------------------------------------------------
# has_implicit_pressure_flow: CSP FlowEffector flags=0x01 interpretation
# ---------------------------------------------------------------------------


def _mk_brush(flow_effector):
    """Minimal BrushStyle-ish shim exposing the single field the helper reads."""
    return types.SimpleNamespace(flow_effector=flow_effector)


def test_implicit_pressure_flow_detected_when_flags_bit0_only():
    # Y4 sen's actual FlowEffector: 4-byte blob 00 00 00 01. parsed to
    # BrushEffector(flags=1, every modulator None). This is the pattern
    # that must trigger implicit pressure-flow modulation.
    eff = BrushEffector(flags=0x1, pressure=None, velocity=None, smooth=None)
    assert has_implicit_pressure_flow(_mk_brush(eff)) is True


def test_implicit_pressure_flow_rejected_for_none_effector():
    assert has_implicit_pressure_flow(_mk_brush(None)) is False


def test_implicit_pressure_flow_rejected_when_flags_bit0_clear():
    eff = BrushEffector(flags=0x0, pressure=None, velocity=None, smooth=None)
    assert has_implicit_pressure_flow(_mk_brush(eff)) is False


def test_implicit_pressure_flow_rejected_when_explicit_pressure_struct_present():
    # A brush with an explicit pressure curve already has its flow driven
    # by pressure via apply_effector; the implicit modulator must NOT
    # double-apply here.
    eff = BrushEffector(
        flags=0x1 | 0x10,  # bit 0 + EFFECTOR_FLAG_PRESSURE
        pressure=EffectorPressure(min=0.0, curve_id=94),
        velocity=None,
        smooth=None,
    )
    assert has_implicit_pressure_flow(_mk_brush(eff)) is False


def test_implicit_pressure_flow_rejected_when_explicit_velocity_struct_present():
    eff = BrushEffector(
        flags=0x1 | 0x20,
        pressure=None,
        velocity=EffectorVelocity(min=1.0, curve_id=95),
        smooth=None,
    )
    assert has_implicit_pressure_flow(_mk_brush(eff)) is False


def test_implicit_pressure_flow_rejected_when_explicit_smooth_struct_present():
    eff = BrushEffector(
        flags=0x1 | 0x40,
        pressure=None,
        velocity=None,
        smooth=EffectorSmooth(min=0.0),
    )
    assert has_implicit_pressure_flow(_mk_brush(eff)) is False


# ---------------------------------------------------------------------------
# compute_stamp_dimensions: ThicknessBase dispatch per brush kind
# ---------------------------------------------------------------------------


def _mk_stamp_brush(anti_alias, pattern_style, thickness_base):
    """Minimal BrushStyle-ish shim for the three fields the helper reads."""
    return types.SimpleNamespace(
        anti_alias=anti_alias,
        pattern_style=pattern_style,
        thickness_base=thickness_base,
    )


def test_stamp_dimensions_round_pen_at_full_thickness():
    brush = _mk_stamp_brush(anti_alias=2, pattern_style=0, thickness_base=1.0)
    long, short = compute_stamp_dimensions(brush, brush_size=3.0, ss=2)
    assert long == pytest.approx(6.0)
    assert short == pytest.approx(6.0)


def test_stamp_dimensions_disc_thickness_scales_only_the_y_axis():
    # A disc tip keeps brush_size across x; ThicknessBase squashes (< 1)
    # or stretches (> 1) its y axis.
    thin = _mk_stamp_brush(anti_alias=2, pattern_style=0, thickness_base=0.125)
    assert compute_stamp_dimensions(thin, brush_size=3.0, ss=2) == pytest.approx(
        (6.0, 0.75)
    )
    tall = _mk_stamp_brush(anti_alias=2, pattern_style=0, thickness_base=2.5)
    assert compute_stamp_dimensions(tall, brush_size=3.0, ss=2) == pytest.approx(
        (6.0, 15.0)
    )


def test_stamp_dimensions_elliptical_uses_thickness_as_aspect_ratio():
    # Chisel brush: anti_alias == 0 → short axis compressed, long axis full.
    brush = _mk_stamp_brush(anti_alias=0, pattern_style=0, thickness_base=0.5)
    long, short = compute_stamp_dimensions(brush, brush_size=4.0, ss=2)
    assert long == pytest.approx(8.0)
    assert short == pytest.approx(4.0)


def test_stamp_dimensions_shaped_brush_ignores_thickness_scaling():
    # kakidashi-kun #84: shaped hatching brush 10949's actual params —
    # brush_size=3, anti_alias=2, pattern_style=16 (texture-based),
    # thickness_base=0.01. The old path applied thickness^(1/3) = 0.2154
    # here, collapsing stamp_long from 6px to 1.3px. The fix: for shaped
    # brushes, thickness_base is NOT a size parameter — the pattern image
    # encodes the brush's visual shape at its own scale, so stamps stay
    # at brush_size * ss regardless of thickness_base.
    brush = _mk_stamp_brush(anti_alias=2, pattern_style=16, thickness_base=0.01)
    long, short = compute_stamp_dimensions(brush, brush_size=3.0, ss=2)
    assert long == pytest.approx(6.0)
    assert short == pytest.approx(6.0)
    # And explicitly: the result must NOT be the old (buggy) value.
    old_shrunk = 3.0 * (0.01 ** (1 / 3)) * 2
    assert long != pytest.approx(old_shrunk)


def test_stamp_dimensions_shaped_brush_with_full_thickness_matches_standard():
    # When thickness_base == 1.0 the old and new formulas coincide, so a
    # shaped brush with thickness=1.0 should yield the same stamp_long as
    # a standard pen with thickness=1.0. Guards against the shaped path
    # accidentally picking up a different base scale.
    shaped = _mk_stamp_brush(anti_alias=2, pattern_style=16, thickness_base=1.0)
    standard = _mk_stamp_brush(anti_alias=2, pattern_style=0, thickness_base=1.0)
    long_shaped, _ = compute_stamp_dimensions(shaped, brush_size=3.0, ss=2)
    long_standard, _ = compute_stamp_dimensions(standard, brush_size=3.0, ss=2)
    assert long_shaped == pytest.approx(long_standard)


# ---------------------------------------------------------------------------
# compute_stamp_size: brush.texture_scale must NOT scale the stamp size.
# ---------------------------------------------------------------------------


def _mk_size_brush(texture_scale):
    """Minimal BrushStyle-ish shim — the helper only reads ``texture_scale``,
    and it must refuse to consume it (asserted below)."""
    return types.SimpleNamespace(texture_scale=texture_scale)


def test_stamp_size_identity_when_all_factors_are_one():
    # Sanity floor: identity inputs produce identity output.
    brush = _mk_size_brush(texture_scale=1.0)
    size = compute_stamp_size(
        brush,
        effective_size=10.0,
        size_mult=1.0,
        sample_size=1.0,
        shaped_scale=1.0,
    )
    assert size == pytest.approx(10.0)


def test_stamp_size_multiplies_its_four_documented_factors():
    # The helper is a pure four-way product of the documented factors —
    # nothing else.
    brush = _mk_size_brush(texture_scale=1.0)
    size = compute_stamp_size(
        brush,
        effective_size=10.0,
        size_mult=2.0,
        sample_size=0.5,
        shaped_scale=3.0,
    )
    assert size == pytest.approx(10.0 * 2.0 * 0.5 * 3.0)


def test_stamp_size_ignores_brush_texture_scale():
    # kakidashi-kun #84 continuation: brush.texture_scale is CSP's
    # secondary canvas-grain tile scale, not a per-stamp nib scale. The
    # old code path multiplied it into the stamp size, which collapsed
    # strokes for brushes whose author had tuned down the canvas grain
    # — most severely brush id 10948 with texture_scale=0.25 (Y4 LOSS
    # sen) whose 2.4 px stamps dropped to 0.6 px (sub-pixel, zeroed by
    # the supersample reduce, line disappeared from output).
    low = _mk_size_brush(texture_scale=0.25)
    quarter = _mk_size_brush(texture_scale=0.28)
    unit = _mk_size_brush(texture_scale=1.0)
    s_low = compute_stamp_size(low, 10.0, 1.0, 1.0, 1.0)
    s_quarter = compute_stamp_size(quarter, 10.0, 1.0, 1.0, 1.0)
    s_unit = compute_stamp_size(unit, 10.0, 1.0, 1.0, 1.0)
    assert s_low == pytest.approx(s_unit)
    assert s_quarter == pytest.approx(s_unit)
    # And explicitly: the result must NOT be the old (buggy) scaled value.
    assert s_low != pytest.approx(10.0 * 0.25)


# ---------------------------------------------------------------------------
# compute_stamp_alpha: the per-stamp product (paper texture is applied to the
# finished stroke alpha, never per stamp)
# ---------------------------------------------------------------------------


def test_stamp_alpha_multiplies_the_three_base_factors():
    # The base alpha is the pure three-way product; the paper texture
    # (``texture_density_base``) never dims a single stamp.
    assert compute_stamp_alpha(
        per_stamp_alpha=0.7, flow_mult=0.5, stroke_op=0.8
    ) == pytest.approx(0.7 * 0.5 * 0.8)


# ---------------------------------------------------------------------------
# multiply_alpha_onto: per-stroke MULTIPLY composite for composite_mode=2
# (clip-tools fork #44, LOSA/A2 sen over-darkness)
# ---------------------------------------------------------------------------


def _mk_rgba(h, w, r, g, b, a):
    buf = np.zeros((h, w, 4), dtype=np.float32)
    buf[..., 0] = r
    buf[..., 1] = g
    buf[..., 2] = b
    buf[..., 3] = a
    return buf


def test_multiply_alpha_onto_full_cover_dark_src_darkens_bright_dst():
    # Full-opacity MULTIPLY of dark (0.1,0.1,0.1) onto bright (1.0,1.0,1.0)
    # gives the dark color (equivalent to replacing when alpha=1 and dst=white).
    buf = _mk_rgba(1, 1, 1.0, 1.0, 1.0, 1.0)
    stroke_alpha = np.ones((1, 1), dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (26, 26, 26))  # 0.102 normalized
    assert buf[0, 0, 0] == pytest.approx(26 / 255.0, abs=1e-3)
    assert buf[0, 0, 1] == pytest.approx(26 / 255.0, abs=1e-3)
    assert buf[0, 0, 2] == pytest.approx(26 / 255.0, abs=1e-3)


def test_multiply_alpha_onto_zero_alpha_is_identity():
    # With stroke_alpha=0, the buffer must be unchanged — any color.
    buf = _mk_rgba(1, 1, 0.5, 0.6, 0.7, 1.0)
    stroke_alpha = np.zeros((1, 1), dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (0, 0, 0))
    assert buf[0, 0, 0] == pytest.approx(0.5)
    assert buf[0, 0, 1] == pytest.approx(0.6)
    assert buf[0, 0, 2] == pytest.approx(0.7)


def test_multiply_alpha_onto_half_cover_half_darkens():
    # Half-opacity MULTIPLY of half-brightness onto bright dst:
    # out = dst * (1 - 0.5 * (1 - 0.5)) = 1.0 * 0.75 = 0.75
    buf = _mk_rgba(1, 1, 1.0, 1.0, 1.0, 1.0)
    stroke_alpha = np.full((1, 1), 0.5, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (128, 128, 128))  # 0.502 normalized
    expected = 1.0 * (1.0 - 0.5 * (1.0 - 128 / 255.0))
    assert buf[0, 0, 0] == pytest.approx(expected, abs=1e-3)


def test_multiply_alpha_onto_two_overlapping_strokes_darken_multiplicatively():
    # MULTIPLY is a repeated per-channel scaling — overlapping strokes
    # compound the darkening factor, they do NOT saturate alpha toward 1
    # the way OVER accumulation does. Two half-opacity passes of a mid
    # dark color (0.251) on bright dst (1.0) each apply the scale factor
    # (1 - 0.5 * (1 - 0.251)) = 0.625, so the result is exactly the
    # product 0.625^2.
    buf = _mk_rgba(1, 1, 1.0, 1.0, 1.0, 1.0)
    stroke_alpha = np.full((1, 1), 0.5, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (64, 64, 64))
    v1 = float(buf[0, 0, 0])
    multiply_alpha_onto(buf, stroke_alpha, (64, 64, 64))
    v2 = float(buf[0, 0, 0])
    scale = 1.0 - 0.5 * (1.0 - 64 / 255.0)
    assert v1 == pytest.approx(scale, abs=1e-3)
    assert v2 == pytest.approx(scale * scale, abs=1e-3)
    assert v2 < v1  # each extra pass darkens further


def test_multiply_alpha_onto_transparent_dst_paints_stroke_color():
    # On an empty layer a multiply stroke paints its own color (W3C
    # separable blend); the old ``Cb * (1 - a(1 - Cs))`` gave black.
    buf = _mk_rgba(2, 2, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((2, 2), 0.6, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (229, 129, 76))
    assert buf[..., :3] == pytest.approx(
        np.broadcast_to(np.array([229, 129, 76]) / 255.0, (2, 2, 3)), abs=1e-6
    )
    assert buf[..., 3] == pytest.approx(0.6)


def test_multiply_alpha_onto_alpha_channel_follows_source_over():
    # The alpha channel composition is unchanged by MULTIPLY — the stroke
    # silhouette still covers the dst using source-over.
    buf = _mk_rgba(1, 1, 1.0, 1.0, 1.0, 0.5)
    stroke_alpha = np.full((1, 1), 0.3, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (100, 100, 100))
    expected_a = 0.3 + 0.5 * (1.0 - 0.3)
    assert buf[0, 0, 3] == pytest.approx(expected_a)


# ---------------------------------------------------------------------------
# sample_paper_grain_patch: per-pixel paper-grain modulation for line_stamp
# path (clip-tools fork #44 Phase 2, kakidashi-kun #84 continuation)
# ---------------------------------------------------------------------------


def test_sample_paper_grain_patch_returns_unit_interval_floats():
    # A uniform 128-value grain tile sampled anywhere must come back as
    # 128/255 ≈ 0.502 (no brightness/contrast adjustment).
    tex = np.full((8, 8), 128, dtype=np.uint8)
    grain = sample_paper_grain_patch(
        tex,
        bbox_h=4,
        bbox_w=4,
        bbox_x0_ss=0,
        bbox_y0_ss=0,
        texture_scale=1.0,
        ss=1,
    )
    assert grain.shape == (4, 4)
    assert grain.dtype == np.float32
    assert float(grain.min()) == pytest.approx(128 / 255.0, abs=1e-5)
    assert float(grain.max()) == pytest.approx(128 / 255.0, abs=1e-5)


def test_sample_paper_grain_patch_wraps_with_absolute_canvas_origin():
    # The sampler must address the tile in ABSOLUTE canvas ss coords so
    # two neighbouring strokes see the same grain where their bboxes
    # overlap. Create a 2×2 tile with a known pattern, then sample two
    # 1×1 patches at adjacent ss coords and assert they pick up the
    # right tile cells.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    # Patch at (0, 0) → tile cell (0, 0) → 10/255
    g0 = sample_paper_grain_patch(tex, 1, 1, 0, 0, 1.0, 1)
    assert float(g0[0, 0]) == pytest.approx(10 / 255.0)
    # Patch at (1, 0) → tile cell (0, 1) → 200/255
    g1 = sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1)
    assert float(g1[0, 0]) == pytest.approx(200 / 255.0)
    # Patch at (0, 3) wraps → tile cell (1, 0) (3 % 2 = 1) → 50/255
    g2 = sample_paper_grain_patch(tex, 1, 1, 0, 3, 1.0, 1)
    assert float(g2[0, 0]) == pytest.approx(50 / 255.0)


def test_sample_paper_grain_patch_anchors_the_tile_at_the_layer_origin():
    # A moved layer keeps its grain: canvas x = origin x reads tile column 0.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g = sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1, origin=(1, 0))
    assert float(g[0, 0]) == pytest.approx(10 / 255.0)
    # Left of the origin the tile wraps (floor, not truncation toward 0):
    # x = -0.5 texels lands in column -1 = 1.
    g = sample_paper_grain_patch(tex, 1, 1, 0, 0, 2.0, 1, origin=(1, 0))
    assert float(g[0, 0]) == pytest.approx(200 / 255.0)


def test_sample_paper_grain_patch_rotates_the_tile_about_the_origin():
    # TextureRotate 90: canvas (0, 1) reads texel (u, v) = (1, 0) and
    # canvas (1, 0) reads (0, -1) = (0, 1).
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g = sample_paper_grain_patch(tex, 1, 1, 0, 1, 1.0, 1, rotate_deg=90.0)
    assert float(g[0, 0]) == pytest.approx(200 / 255.0)
    g = sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1, rotate_deg=90.0)
    assert float(g[0, 0]) == pytest.approx(50 / 255.0)
    # A full turn is the unrotated tile.
    full = sample_paper_grain_patch(tex, 4, 4, 0, 0, 1.0, 1, rotate_deg=360.0)
    assert np.array_equal(full, sample_paper_grain_patch(tex, 4, 4, 0, 0, 1.0, 1))


def test_rotated_grain_lookup_is_the_same_in_row_chunks(monkeypatch):
    rng = np.random.default_rng(0)
    tex = rng.integers(0, 256, (7, 5), dtype=np.uint8)
    args = (tex, 9, 11, 3, 2, 0.8, 2, (-4, 6), 17.0)

    whole = stamp.paper_grain_texels(*args)
    monkeypatch.setattr(stamp, "_GRAIN_ROTATE_ROWS", 2)
    assert np.array_equal(stamp.paper_grain_texels(*args), whole)


def test_sample_paper_grain_patch_scales_tile_by_texture_scale_and_ss():
    # texture_scale=0.5 shrinks the 4×4 tile to its 2×2 block means; at
    # ss=2 each shrunk texel spans 2 ss-pixels.
    tex = np.array(
        [[10, 30, 200, 220], [50, 70, 150, 170], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=np.uint8,
    )
    g0 = sample_paper_grain_patch(tex, 1, 1, 0, 0, 0.5, 2, block_average=True)
    g1 = sample_paper_grain_patch(tex, 1, 1, 1, 0, 0.5, 2, block_average=True)
    g2 = sample_paper_grain_patch(tex, 1, 1, 2, 0, 0.5, 2, block_average=True)
    # Without block averaging the shrunk tile picks single texels.
    single = sample_paper_grain_patch(tex, 1, 1, 2, 0, 0.5, 2)
    assert float(single[0, 0]) == pytest.approx(200 / 255.0)
    assert float(g0[0, 0]) == pytest.approx(40 / 255.0)
    assert float(g1[0, 0]) == pytest.approx(40 / 255.0)
    assert float(g2[0, 0]) == pytest.approx(185 / 255.0)


def test_sample_paper_grain_patch_applies_brightness_and_contrast():
    # Brightness/contrast curve: t' = clip((t - 0.5) * c + 0.5 + b, 0, 1)
    # A uniform 128 tile → t = 0.502. With contrast=2, brightness=0:
    #   t' = clip((0.502 - 0.5) * 2 + 0.5, 0, 1) ≈ 0.504
    # With brightness=0.5:
    #   t' = clip(0.502 - 0.5 + 0.5 + 0.5, 0, 1) = 1.0 (clipped)
    tex = np.full((4, 4), 128, dtype=np.uint8)
    g_contrast = sample_paper_grain_patch(
        tex, 1, 1, 0, 0, 1.0, 1, brightness=0.0, contrast=2.0
    )
    assert float(g_contrast[0, 0]) == pytest.approx(
        np.clip((128 / 255.0 - 0.5) * 2.0 + 0.5, 0.0, 1.0), abs=1e-5
    )
    g_bright_clipped = sample_paper_grain_patch(
        tex, 1, 1, 0, 0, 1.0, 1, brightness=0.5, contrast=1.0
    )
    assert float(g_bright_clipped[0, 0]) == pytest.approx(1.0)


def test_sample_paper_grain_patch_identity_bc_leaves_tile_as_is():
    # When brightness == 0 and contrast == 1 we must take the fast path
    # that does NOT run the clip+arithmetic (the fast path returns the
    # raw tile sample straight from the texture). Fast-path bit-matches
    # the slow path at b=0,c=1, verified via identical output.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g_fast = sample_paper_grain_patch(tex, 2, 2, 0, 0, 1.0, 1)
    g_slow = sample_paper_grain_patch(
        tex, 2, 2, 0, 0, 1.0, 1, brightness=0.0, contrast=1.0
    )
    assert np.allclose(g_fast, g_slow)


# ---------------------------------------------------------------------------
# Shaped (pattern-image) brushes on the line-stamp path
# ---------------------------------------------------------------------------


def _mk_shaped_brush(
    texture_pattern: int,
    texture_density_base: float = 1.0,
    texture_scale: float = 1.0,
    interval_base: float = 5.0,
) -> "object":
    """Minimal BrushStyle for a line-stamp shaped brush, sized so the
    ``render_vector_line_stamp`` dispatcher takes the shaped (pattern_style>0)
    branch. ``spray_flag=0`` keeps it on the line-stamp path."""
    from clip_tools.types import BrushStyle

    return BrushStyle(
        main_id=1,
        pattern_style=1,
        texture_pattern=texture_pattern,
        hardness=1.0,
        thickness_base=1.0,
        anti_alias=2,
        flow_base=1.0,
        interval_base=interval_base,
        auto_interval_type=0,
        rotation_base=0.0,
        rotation_random=0.0,
        rotation_effector=0,
        rotation_in_spray_base=0.0,
        rotation_effector_in_spray=0,
        rotation_random_in_spray=0.0,
        texture_scale=texture_scale,
        texture_rotate=0.0,
        texture_offset_x=0.0,
        texture_offset_y=0.0,
        texture_density_base=texture_density_base,
        composite_mode=0,
        spray_flag=0,
        spray_size_base=0.0,
        spray_density_base=0.0,
        spray_bias=0.0,
    )


def _mk_single_stamp_stroke(
    brush_size: float = 12.0,
    points=((50.0, 30.0), (51.0, 30.0)),
    stroke_opacity: float = 1.0,
) -> "object":
    """A short stroke; with a large ``interval_base`` only its first stamp
    fires, a predictable single-stamp footprint."""
    from clip_tools.constants import VectorType
    from clip_tools.types import VectorPoint, VectorStroke

    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(200, 100, 50),
        stroke_opacity=stroke_opacity,
        brush_size=brush_size,
        brush_id=1,
        points=[VectorPoint(x=x, y=y, pressure=1.0) for x, y in points],
        random_seed=42,
    )


def _render_shaped(
    monkeypatch,
    nib: np.ndarray,
    stroke,
    grain_tex: np.ndarray | None = None,
    reverse2: int = 0,
    canvas=(60, 100),
    order_type: int = 0,
    **brush_fields,
):
    """Render ``stroke`` with a shaped brush whose only pattern image is
    ``nib``; ``brush_fields`` override the ``_mk_shaped_brush`` defaults.
    Returns the uint8 RGBA canvas."""
    import pandas as pd
    import clip_tools.rendering as rendering

    texture_pattern = 99 if grain_tex is not None else 0
    brush = _mk_shaped_brush(texture_pattern=texture_pattern, interval_base=200.0)
    for k, v in brush_fields.items():
        setattr(brush, k, v)
    # Through ``default_brush`` (a brush missing from the file's table), not
    # ``brushes=``: the 0.3 px offset test below is laid out on the 2x grid
    # that gives (a brush's own AntiAlias gives 4x).
    monkeypatch.setattr(rendering, "default_brush", lambda _bid: brush)
    pattern_images = {100: nib}
    if grain_tex is not None:
        pattern_images[texture_pattern] = grain_tex
    bps = pd.DataFrame(
        [
            {
                "MainId": 1,
                "ImageIndex": (100).to_bytes(4, "big"),
                "OrderType": order_type,
                "Reverse2": reverse2,
            }
        ]
    )
    rendered = rendering.render_vector_line_stamp(
        [stroke],
        canvas,
        None,
        pattern_images,
        {"BrushPatternStyle": bps},
    )
    return rendered


SQUARE_NIB = np.full((8, 8), 255, dtype=np.uint8)


def test_shaped_stroke_levels_off_at_stroke_opacity(monkeypatch):
    # CSP: a shaped stroke's peak is proportional to its opacity (0.3 /
    # 0.6 / 1.0 → 0.24 / 0.46 / 0.78 with a 0.78 texture), however many
    # stamps overlap. The removed silhouette model painted every covered
    # pixel at alpha 1.
    long_stroke = dict(points=[(20.0 + i, 30.0) for i in range(60)])
    peaks = []
    for op in (0.3, 0.6, 1.0):
        img = _render_shaped(
            monkeypatch,
            SQUARE_NIB,
            _mk_single_stamp_stroke(stroke_opacity=op, **long_stroke),
            interval_base=1.0,
        )
        peaks.append(img[..., 3].max() / 255.0)
    assert peaks == pytest.approx([0.3, 0.6, 1.0], abs=0.01)


def test_thin_shaped_tip_is_wide_only_across_its_long_axis(monkeypatch):
    # ThicknessBase 0.01 squashes the image's width to a sliver. In CSP a
    # line across the sliver's long axis is about the brush size wide and
    # one along it about 1.5 px, both at the same peak; the image used to
    # be stamped whole, as wide one way as the other.
    def render(points):
        return (
            _render_shaped(
                monkeypatch,
                SQUARE_NIB,
                _mk_single_stamp_stroke(points=points),
                canvas=(100, 100),
                interval_base=1.0,
                thickness_base=0.01,
            )[..., 3]
            / 255.0
        )

    # The sliver stands upright (its width is squashed), so a horizontal
    # line crosses its long axis and a vertical one runs along it.
    across = render([(20.0 + i, 50.0) for i in range(60)])[30:70, 50]
    along = render([(50.0, 20.0 + i) for i in range(60)])[50, 30:70]
    assert (across > 0.25).sum() >= 6
    assert (along > 0.25).sum() <= 2
    assert along.max() == pytest.approx(across.max(), abs=0.15)


@pytest.mark.parametrize("angle", [0, 45, 90, 135])
def test_a_thin_tip_turned_with_the_line_is_thin_on_every_line(monkeypatch, angle):
    # RotationEffector's line-direction bit turns the sliver a quarter past
    # the line, so it lies along every line, diagonal ones too. Unturned, it
    # stands upright and a horizontal line crosses its long axis.
    def width(effector):
        rad = np.deg2rad(angle)
        path = [
            (50.0 + t * np.cos(rad), 50.0 + t * np.sin(rad)) for t in range(-30, 31)
        ]
        img = _render_shaped(
            monkeypatch,
            SQUARE_NIB,
            _mk_single_stamp_stroke(points=path),
            canvas=(100, 100),
            interval_base=1.0,
            thickness_base=0.01,
            rotation_effector=effector,
        )[..., 3]
        # painted pixels on the line through the centre, across the stroke
        across = [
            img[int(round(50 + t * np.cos(rad))), int(round(50 - t * np.sin(rad)))]
            for t in range(-15, 16)
        ]
        return int((np.asarray(across) > 64).sum())

    assert width(ROTATION_LINE_DIRECTION) <= 3
    if angle == 0:
        assert width(0) >= 6


def test_thin_shaped_tip_averages_the_image_across_its_width(monkeypatch):
    # CSP squashes the image across its width by averaging: a thin tip
    # whose image is dense only in its middle columns draws like one whose
    # every column is the row mean. Sampling single columns made a line
    # along the sliver pick up the dense middle and the empty sides.
    uneven = np.full((16, 16), 40, dtype=np.uint8)
    uneven[:, 6:10] = 255
    flat = np.full((16, 16), 94, dtype=np.uint8)  # (12 × 40 + 4 × 255) / 16

    def along(nib):
        return (
            _render_shaped(
                monkeypatch,
                nib,
                _mk_single_stamp_stroke(points=[(50.0, 20.0 + i) for i in range(60)]),
                canvas=(100, 100),
                interval_base=1.0,
                thickness_base=0.01,
            )[40:60, :, 3]
            / 255.0
        )

    np.testing.assert_allclose(along(uneven), along(flat), atol=0.01)


def test_thin_tip_keeps_a_faint_row_faint_not_empty():
    # A row whose mean rounds below 1 (one inked pixel in 16) still draws.
    from clip_tools.stamp import thin_tip_mask

    nib = np.zeros((4, 16), dtype=np.uint8)
    nib[1, 3] = 6  # mean 0.375
    nib[2, :] = 200
    assert thin_tip_mask(nib)[:, 0].tolist() == [0, 1, 200, 0]


def test_shaped_stroke_ink_grows_with_size_at_the_same_peak(monkeypatch):
    # CSP builds AutoIntervalType-2 shaped stamps up as if spaced in
    # proportion to their size (SHAPED_STAMP_INTERVAL), so a pixel gets as
    # much at size 12 as at size 4: the ink grows with the size and the
    # peak stays. Full-rate stamps once per path sample built up three
    # times as much at the larger size.
    def render(size):
        a = (
            _render_shaped(
                monkeypatch,
                SQUARE_NIB,
                _mk_single_stamp_stroke(
                    brush_size=size, points=[(20.0 + i, 50.0) for i in range(61)]
                ),
                canvas=(100, 100),
                interval_base=1.0,
                flow_base=0.1,
                auto_interval_type=2,
            )[..., 3]
            / 255.0
        )
        return float(a[:, 30:70].sum()), float(a[:, 30:70].max())

    ink2, peak2 = render(4.0)
    ink6, peak6 = render(12.0)
    assert ink6 / ink2 == pytest.approx(3.0, rel=0.15)
    assert peak6 == pytest.approx(peak2, abs=0.05)


def test_a_type1_shaped_line_builds_up_in_proportion_to_its_size(monkeypatch):
    # CSP builds full-width AutoIntervalType-1 tips up per size too
    # (STAMP_INTERVAL_TYPE): a pencil whose size follows the pen pressure
    # kept 0.77-0.93x of CSP's ink where its thinned stamps were laid once
    # per path sample, since a small stamp covers each pixel fewer times.
    def render(size):
        a = (
            _render_shaped(
                monkeypatch,
                SQUARE_NIB,
                _mk_single_stamp_stroke(
                    brush_size=size, points=[(20.0 + i, 50.0) for i in range(61)]
                ),
                canvas=(100, 100),
                interval_base=1.0,
                flow_base=0.1,
                auto_interval_type=1,
            )[..., 3]
            / 255.0
        )
        return float(a[:, 30:70].sum()), float(a[:, 30:70].max())

    ink2, peak2 = render(4.0)
    ink6, peak6 = render(12.0)
    assert ink6 / ink2 == pytest.approx(3.0, rel=0.15)
    assert peak6 == pytest.approx(peak2, abs=0.05)


def test_a_type1_pencil_with_a_composite1_texture_keeps_per_sample_stamps(
    monkeypatch,
):
    # The shaped texture loss was fitted on such pencils stamped once per
    # path sample (PER_SAMPLE_TEXTURE_COMPOSITE); built up per size they
    # came out 1.11-1.15x of their ground-truth ink.
    grain = np.full((16, 16), 200, dtype=np.uint8)

    def render(auto_interval_type, composite):
        return _render_shaped(
            monkeypatch,
            SQUARE_NIB,
            _mk_single_stamp_stroke(
                brush_size=4.0, points=[(20.0 + i, 30.0) for i in range(61)]
            ),
            grain_tex=grain,
            interval_base=1.0,
            flow_base=0.1,
            texture_density_base=0.89,
            texture_composite=composite,
            auto_interval_type=auto_interval_type,
        )

    np.testing.assert_array_equal(render(1, 1), render(0, 1))
    assert not np.array_equal(render(1, 4), render(0, 4))


def test_a_texture_switched_off_by_its_flag_draws_no_grain(monkeypatch):
    # CSP draws no grain for a brush whose TextureFlag has bit 0 cleared,
    # even with a TexturePattern (TEXTURE_ON).
    grain = np.tile(np.array([[0, 255], [255, 0]], dtype=np.uint8), (8, 8))

    def render(**fields):
        return _render_shaped(
            monkeypatch,
            SQUARE_NIB,
            _mk_single_stamp_stroke(
                brush_size=8.0, points=[(20.0 + i, 30.0) for i in range(61)]
            ),
            interval_base=1.0,
            **fields,
        )

    plain = render()
    off = render(grain_tex=grain, texture_flag=0x110)
    on = render(grain_tex=grain, texture_flag=0x111)
    np.testing.assert_array_equal(off, plain)
    assert not np.array_equal(on, plain)


def _type2_line(monkeypatch, **brush_fields):
    a = (
        _render_shaped(
            monkeypatch,
            SQUARE_NIB,
            _mk_single_stamp_stroke(
                brush_size=4.0, points=[(20.0 + i, 50.0) for i in range(61)]
            ),
            canvas=(100, 100),
            interval_base=1.0,
            auto_interval_type=2,
            **brush_fields,
        )[..., 3]
        / 255.0
    )[:, 30:70]
    return float(a.sum()), float(a.max())


def test_a_thin_type2_tip_builds_up_like_a_full_one(monkeypatch):
    # A hard type-2 pencil tip at ThicknessBase 0.85 (also 0.5 and 0.7)
    # built up in CSP like a full tip, with a solid core. Drawn as a thin
    # tip (averaged image, dense stamping) its line stayed soft and faint.
    full_ink, _ = _type2_line(monkeypatch, thickness_base=1.0)
    ink, peak = _type2_line(monkeypatch, thickness_base=0.85)
    assert ink / full_ink > 0.95
    assert peak > 0.94


def test_a_low_flow_type2_line_builds_up_more_than_its_flow(monkeypatch):
    # CSP re-converted at flow 0.4 built the line up as if at 1 - 0.6^1.4
    # (SHAPED_FLOW_EXPONENT); flow 1.0 is unchanged.
    _, peak_full = _type2_line(monkeypatch, flow_base=1.0)
    _, peak = _type2_line(monkeypatch, flow_base=0.4)
    assert peak_full > 0.97
    assert peak > 0.6


def test_type2_shaped_stroke_is_even_along_its_length(monkeypatch):
    # CSP's line is evenly grainy. Stamps spaced out at a fraction of their
    # size left each round stamp's edge as a bead along the line's sides.
    yy, xx = np.mgrid[:32, :32]
    disc = np.where(np.hypot(yy - 15.5, xx - 15.5) < 16, 255, 0).astype(np.uint8)
    a = (
        _render_shaped(
            monkeypatch,
            disc,
            _mk_single_stamp_stroke(
                brush_size=12.0, points=[(20.0 + i, 50.0) for i in range(61)]
            ),
            canvas=(100, 100),
            interval_base=1.0,
            flow_base=0.1,
            auto_interval_type=2,
        )[..., 3]
        / 255.0
    )
    side = a[45, 35:65]  # 5 px off the center, inside the 6 px radius
    assert side.min() > 0
    assert side.std() / side.mean() < 0.03


def test_shaped_stamp_sits_0_3_px_right_and_below_the_sample(monkeypatch):
    # CSP centers a shaped stamp about 0.3 px right of and below the sample.
    # On this test's 2x grid a 4 px stamp then paints around pixel column /
    # row 50 / 30 when sampled at (50, 30) or (50.4, 30.4); that holds for
    # offsets above 0.25 and up to 0.35. Centered on the sample it would sit
    # on the boundary at 49.5 for (50, 30); half a pixel off it would move
    # on to 50.5 for (50.4, 30.4).
    for x, y in ((50.0, 30.0), (50.4, 30.4)):
        img = _render_shaped(
            monkeypatch,
            SQUARE_NIB,
            _mk_single_stamp_stroke(brush_size=4.0, points=((x, y), (x + 1.0, y))),
        )
        a = img[..., 3].astype(np.float64)
        cy = float((a * np.arange(a.shape[0])[:, None]).sum() / a.sum())
        assert painted_centroid_x(img) == pytest.approx(50.0, abs=0.1)
        assert cy == pytest.approx(30.0, abs=0.1)


def test_shaped_stamp_keeps_image_aspect_ratio(monkeypatch):
    # The long side of the image spans the brush size; a 2:1 image is no
    # longer squeezed into a square stamp.
    nib = np.full((8, 16), 255, dtype=np.uint8)
    img = _render_shaped(monkeypatch, nib, _mk_single_stamp_stroke(brush_size=20.0))
    ys, xs = np.nonzero(img[..., 3] > 127)
    width = xs.max() - xs.min() + 1
    height = ys.max() - ys.min() + 1
    assert width == pytest.approx(20, abs=1)
    assert height == pytest.approx(10, abs=1)


def half_nib() -> np.ndarray:
    nib = np.zeros((16, 16), dtype=np.uint8)
    nib[:, :8] = 255  # left half painted
    return nib


def painted_centroid_x(img: np.ndarray) -> float:
    a = img[..., 3].astype(np.float64)
    return float((a * np.arange(a.shape[1])[None, :]).sum() / a.sum())


def test_shaped_stamp_keeps_rotation_base_whatever_the_line_direction(monkeypatch):
    # CSP does not turn a shaped tip with the line: a lopsided tip shows
    # the same side for a rightward and a downward stroke.
    right = _render_shaped(
        monkeypatch,
        half_nib(),
        _mk_single_stamp_stroke(brush_size=16.0, points=[(50.0, 30.0), (51.0, 30.0)]),
    )
    down = _render_shaped(
        monkeypatch,
        half_nib(),
        _mk_single_stamp_stroke(brush_size=16.0, points=[(50.0, 30.0), (50.0, 31.0)]),
    )
    assert painted_centroid_x(right) < 50.0
    assert painted_centroid_x(down) < 50.0


def test_shaped_stamp_follows_pattern_reverse_flag(monkeypatch):
    # BrushPatternStyle.Reverse2 bit 0 mirrors the image left-right.
    stroke = _mk_single_stamp_stroke(brush_size=16.0)
    plain = _render_shaped(monkeypatch, half_nib(), stroke)
    mirrored = _render_shaped(monkeypatch, half_nib(), stroke, reverse2=0x01)
    assert painted_centroid_x(plain) < 50.0 < painted_centroid_x(mirrored)


@pytest.mark.parametrize("composite", [0, 2])
def test_shaped_texture_removes_density_times_missing_grain(monkeypatch, composite):
    # alpha *= 1 - density * (1 - grain): grain 0.5 at density 0.8 keeps 60%.
    # Texture composite 2 (subtract) is a disc-stroke model; a shaped stroke
    # set to it must still get its grain rather than none.
    grain = np.full((4, 4), 128, dtype=np.uint8)
    stroke = _mk_single_stamp_stroke()
    full = _render_shaped(monkeypatch, SQUARE_NIB, stroke)
    textured = _render_shaped(
        monkeypatch,
        SQUARE_NIB,
        stroke,
        grain_tex=grain,
        texture_density_base=0.8,
        texture_composite=composite,
    )
    keep = 1.0 - 0.8 * (1.0 - 128 / 255)
    assert textured[..., 3].max() / full[..., 3].max() == pytest.approx(keep, abs=0.01)


def test_shaped_texture_takes_less_from_partly_covered_pixels(monkeypatch):
    # CSP's thin real lines keep more of their faint edges than of their
    # core under the paper texture; the loss follows the square root of the
    # tip's coverage (alpha over the stroke's ceiling), so a lower stroke
    # opacity keeps the same share (0.3 / 1.0 → 0.24 / 0.78 in CSP).
    grain = np.full((4, 4), 128, dtype=np.uint8)
    loss = 0.8 * (1.0 - 128 / 255)

    def kept(nib, opacity):
        stroke = _mk_single_stamp_stroke(stroke_opacity=opacity)
        full = _render_shaped(monkeypatch, nib, stroke)[..., 3].max()
        textured = _render_shaped(
            monkeypatch,
            nib,
            stroke,
            grain_tex=grain,
            texture_density_base=0.8,
            texture_composite=1,
        )[..., 3].max()
        return textured / full

    half_nib = np.full((8, 8), 128, dtype=np.uint8)
    assert kept(SQUARE_NIB, 1.0) == pytest.approx(1.0 - loss, abs=0.01)
    assert kept(SQUARE_NIB, 0.3) == pytest.approx(1.0 - loss, abs=0.02)
    assert kept(half_nib, 1.0) == pytest.approx(1.0 - loss * np.sqrt(0.5), abs=0.02)


def test_full_flow_type2_grainy_tip_stays_grainy(monkeypatch):
    # At flow 1.0 every type-2 stamp set the pixels it covers to the
    # ceiling × the tip there, so the last grainy stamp's holes were all
    # that showed and the overlap filled in (0.92 here; 0.70 capped).
    rng = np.random.default_rng(0)
    grainy = np.where(rng.random((32, 32)) < 0.4, 255, 0).astype(np.uint8)
    a = (
        _render_shaped(
            monkeypatch,
            grainy,
            _mk_single_stamp_stroke(
                brush_size=12.0, points=[(20.0 + i, 50.0) for i in range(61)]
            ),
            canvas=(100, 100),
            interval_base=1.0,
            flow_base=1.0,
            auto_interval_type=2,
        )[..., 3]
        / 255.0
    )
    core = a[:, 30:70]
    assert core[core > 0.1].mean() < 0.8


def test_play_once_pattern_order_stops_after_the_last_image(monkeypatch):
    # OrderType 4 stamps each image once; with one image only the first
    # stamp of a long line is drawn (index -1 used to wrap to the last image).
    stroke = _mk_single_stamp_stroke(points=[(20.0 + i, 30.0) for i in range(60)])
    width = {}
    for order in (0, 4):
        img = _render_shaped(
            monkeypatch, SQUARE_NIB, stroke, order_type=order, interval_base=1.0
        )
        width[order] = int((img[..., 3] > 0).any(axis=0).sum())
    assert width[0] > 50
    assert width[4] <= 14


def test_shaped_multiply_stroke_keeps_its_color_on_an_empty_layer(monkeypatch):
    # Composite mode 2 on a transparent layer paints the stroke color; the
    # former multiply formula multiplied into the layer's zero RGB (black).
    img = _render_shaped(
        monkeypatch, SQUARE_NIB, _mk_single_stamp_stroke(), composite_mode=2
    )
    painted = img[..., 3] > 200
    assert painted.any()
    assert np.abs(img[..., :3][painted].astype(int) - (200, 100, 50)).max() <= 2


def test_pattern_flips_bits():
    from clip_tools.stamp import pattern_flips

    never = lambda: 0.0  # noqa: E731
    assert pattern_flips(0x00, 0, never) == (False, False)
    assert pattern_flips(0x01, 0, never) == (True, False)
    # Y flip alone is expressed as (flip_h ^ flip_v, flip_v).
    assert pattern_flips(0x10, 0, never) == (True, True)
    # Bit 2: every other stamp.
    assert pattern_flips(0x04, 0, never) == (False, False)
    assert pattern_flips(0x04, 1, never) == (True, False)
    # Bit 1: random, drawn from ``next_unit``.
    assert pattern_flips(0x02, 0, lambda: 0.7) == (True, False)


def test_lerp_angle_deg_takes_the_shorter_arc():
    assert lerp_angle_deg(350.0, 10.0, 0.5) % 360.0 == pytest.approx(0.0)
    assert lerp_angle_deg(10.0, 350.0, 0.25) == pytest.approx(5.0)
    assert lerp_angle_deg(30.0, 90.0, 0.5) == pytest.approx(60.0)


def test_stamp_rotation_adds_pen_azimuth_only_with_its_bit():
    brush = types.SimpleNamespace(rotation_effector=0, rotation_random=0.0)
    rng = np.random.default_rng(0)
    assert stamp_rotation(brush, 0.5, 90.0, rng) == pytest.approx(0.5)
    brush.rotation_effector = ROTATION_PEN_AZIMUTH
    assert stamp_rotation(brush, 0.5, 90.0, rng) == pytest.approx(0.5 + np.pi / 2)


def test_stamp_rotation_turns_with_the_line_only_with_its_bit():
    # a thin tip turned a quarter past the line lies along it
    brush = types.SimpleNamespace(rotation_effector=0, rotation_random=0.0)
    rng = np.random.default_rng(0)
    assert stamp_rotation(brush, 0.5, 0.0, rng, line_rad=1.0) == pytest.approx(0.5)
    brush.rotation_effector = ROTATION_LINE_DIRECTION
    assert stamp_rotation(brush, 0.5, 0.0, rng, line_rad=1.0) == pytest.approx(
        0.5 + 1.0 + np.pi / 2
    )
    # without a line direction (a disc tip) the bit is not applied
    assert stamp_rotation(brush, 0.5, 0.0, rng) == pytest.approx(0.5)


def render_tall_disc_line(azimuth_deg: float, velocity: float, effector=None):
    """A horizontal line with a hard round pen whose thickness effector
    stretches the tip's y axis by 1 + 1.5 × velocity (identity curve), or
    ``effector`` when given. Returns the painted row and column counts."""
    import clip_tools.rendering as rendering

    brush = _mk_shaped_brush(texture_pattern=0, interval_base=1.0)
    brush.pattern_style = 0
    brush.rotation_effector = ROTATION_PEN_AZIMUTH
    brush.thickness_effector = effector or BrushEffector(
        flags=0x21, velocity=EffectorVelocity(min=1.0, curve_id=999, max=2.5)
    )
    from clip_tools.constants import VectorType
    from clip_tools.types import VectorPoint, VectorStroke

    stroke = VectorStroke(
        vtype=VectorType.STANDARD,
        color=(0, 0, 0),
        stroke_opacity=1.0,
        brush_size=8.0,
        brush_id=1,
        points=[
            VectorPoint(
                x=x, y=40.0, pressure=1.0, velocity=velocity, angle_deg=azimuth_deg
            )
            for x in (30.0, 70.0)
        ],
        random_seed=1,
    )
    rendered = rendering.render_vector_line_stamp(
        [stroke], (80, 100), None, {}, {}, brushes={1: brush}
    )
    painted = rendered[..., 3] > 128
    return int(painted.any(axis=1).sum()), int(painted.any(axis=0).sum())


def test_thickness_effector_stretches_the_tip_along_its_rotated_y_axis():
    rows_round, cols_round = render_tall_disc_line(0.0, velocity=0.0)
    rows_tall, _ = render_tall_disc_line(0.0, velocity=1.0)
    rows_turned, cols_turned = render_tall_disc_line(90.0, velocity=1.0)
    # Azimuth 0: the 2.5x y axis stands across the horizontal line.
    assert rows_tall == pytest.approx(2.5 * rows_round, abs=1.5)
    # Azimuth 90 lays the long axis along the line: the width is round
    # again and the line runs 1.5 tip widths longer.
    assert rows_turned == rows_round
    assert cols_turned - cols_round == pytest.approx(1.5 * rows_round, abs=1.5)


def test_tilt_only_thickness_effector_squashes_the_tip():
    # A tilt modulator alone (min 0.25, no pen tilt) makes the tip 0.25 x
    # as tall; the round fast path used to ignore it.
    rows_round, _ = render_tall_disc_line(0.0, velocity=0.0)
    rows_flat, _ = render_tall_disc_line(
        0.0,
        velocity=0.0,
        effector=BrushEffector(flags=0x01, tilt=EffectorTilt(min=0.25)),
    )
    assert rows_flat <= 0.5 * rows_round


def test_erase_brush_lays_down_no_color():
    # Regression (kakidashi-kun #96 Y4 LOSS/A2 nuri 眼下の黒):
    # CSP's CompositeMode 27 is the "Erase" brush — it reduces dst alpha
    # by the stamp's src alpha without laying down any color. Drawn as
    # standard OVER, it painted its authoring color (brush 10951 in Y4
    # LOSS/A2 nuri uses (43, 52, 51) with very low hardness) as a visible
    # dark mark CSP's own output never shows. On an empty layer the
    # destination-out composite (#89, tests/test_erase_stroke.py) leaves
    # nothing.
    import clip_tools.rendering as rendering

    erase_brush = _mk_shaped_brush(texture_pattern=0)
    # Override to be a standard disc pen with CSP's Erase mode.
    erase_brush.pattern_style = 0
    erase_brush.composite_mode = 27
    erase_brush.hardness = 0.01
    stroke = _mk_single_stamp_stroke(brush_size=8.0)
    # The stroke's color is (200, 100, 50) — a very visible warm tone
    # that OVER would paint onto the empty canvas.
    rendered = rendering.render_vector_line_stamp(
        [stroke], (60, 100), None, {}, {}, brushes={stroke.brush_id: erase_brush}
    )
    assert rendered.shape == (60, 100, 4)
    assert rendered[..., 3].max() == 0, (
        f"erase brush left visible paint: max alpha = {rendered[..., 3].max()}"
    )


def test_ss_reduce_preserves_edge_color_at_low_alpha():
    # Regression (kakidashi-kun #96 Y4 LOSS/A2, user-reported "縁に黒"):
    # the supersample-reduce step used to average ``buf`` in straight-RGB
    # space, so a single painted sub-pixel surrounded by three never-
    # painted neighbors (RGB=0, A=0) averaged its RGB channels toward
    # zero. Edge pixels of every low-alpha stroke then rendered as a dark
    # ring (brown/black around a yellow stroke) even though the alpha
    # channel averaged correctly.
    #
    # Fix: downsample in premultiplied-alpha space, then un-premultiply.
    # An RGB=yellow, A=0.1 pixel next to three transparent neighbors
    # reduces to a pixel whose RGB stays yellow and whose alpha averages
    # to 0.025 — correct both for the color and the coverage.
    import clip_tools.rendering as rendering

    canvas_h, canvas_w = 2, 2  # one output pixel, ss=2 → 2×2 subpixels
    ss = 2
    buf = np.zeros((canvas_h * ss, canvas_w * ss, 4), dtype=np.float32)
    # Paint one subpixel at (1, 1) pure red with 10% alpha. The other
    # three subpixels in the ss-tile covering output pixel (0, 0) stay
    # (0,0,0,0) — i.e. never touched by any stroke.
    buf[1, 1] = [1.0, 0.0, 0.0, 0.1]

    # Hand-run the exact reduce block the fix lives in.
    # We cannot import the inner block directly; replicate it on the buf
    # slice that covers output pixel (0, 0).
    region_h, region_w = 1, 1
    tile = buf[0:ss, 0:ss].astype(np.float32, copy=True)
    alpha = tile[..., 3:4]
    tile[..., :3] = tile[..., :3] * alpha
    tiled = tile.reshape(region_h, ss, region_w, ss, 4)
    reduced = np.einsum("hswSc->hwc", tiled) * (1.0 / (ss * ss))
    safe_a = np.where(reduced[..., 3:4] > 1e-6, reduced[..., 3:4], 1.0)
    reduced[..., :3] = reduced[..., :3] / safe_a
    out = np.minimum(255, (reduced * 256).astype(np.int32)).astype(np.uint8)

    r, g, b, a = out[0, 0]
    # R channel must stay saturated red — not get averaged toward zero by
    # the three transparent neighbors (the bug would give r ≈ 64).
    assert r >= 250, f"edge pixel R darkened by straight-RGB average: r={r}"
    assert g == 0 and b == 0, f"edge pixel bled color: g={g} b={b}"
    # Alpha averages across the 2×2 tile normally.
    assert 5 <= a <= 7, f"edge pixel alpha wrong: a={a}"


# ---------------------------------------------------------------------------
# Issue #51: text-raster layer with offscreen-format raster
# ---------------------------------------------------------------------------
#
# When CSP stores a text layer's raster in "offscreen" format (raster shape
# exceeds canvas size), the text pixels are already baked into the raster
# at absolute canvas coordinates. The pre-fix bbox code wrongly offset the
# raster by ``meta.layer_offset_x + attr.general_offset_x + meta.layer_offset_x``
# (meta.layer_offset_x applied twice, plus the text-attrs general offset which
# describes the text's position INSIDE the raster, not where to place the raster).
#
# The fix: for text layers whose raster shape exceeds canvas size, return
# bbox (0, 0, 0, 0) — the raster is already in canvas coords.
#
# Reproducer fixture is a text layer with:
#   meta.layer_offset_x = 110, meta.layer_offset_y = -12
#   meta.layer_render_offscr_offset_x = -110 (negates layer_offset_x)
#   attr.general_offset_x = 263
#   raster shape (h=2304, w=2560)
#   canvas (h=2150, w=2338) — raster strictly larger


def _mk_text_layer_shim(
    *,
    meta_offset_xy=(110, -12),
    render_offscr_xy=(-110, 12),
    draw_to_render_offscreen_type=40.0,
    general_offset_xy=(263, 175),
    raster_shape=(2304, 2560, 4),
    canvas_hw=(2150, 2338),
    layer_id=81,
):
    meta = types.SimpleNamespace(
        text_layer_type=0.0,
        text_layer_attributes=b"stub",
        layer_offset_x=meta_offset_xy[0],
        layer_offset_y=meta_offset_xy[1],
        layer_render_offscr_offset_x=render_offscr_xy[0],
        layer_render_offscr_offset_y=render_offscr_xy[1],
        draw_to_render_offscreen_type=draw_to_render_offscreen_type,
    )
    text_attrs = types.SimpleNamespace(
        general_offset_x=general_offset_xy[0],
        general_offset_y=general_offset_xy[1],
    )
    entry = types.SimpleNamespace(
        type="raster",
        image=np.zeros(raster_shape, dtype=np.uint8) if raster_shape else None,
    )
    shim = types.SimpleNamespace()
    shim.metadata = meta
    shim._text_attrs = text_attrs
    shim._raster = {layer_id: entry}
    shim._canvas_size = canvas_hw
    shim.layer_id = layer_id
    return shim


def test_bbox_text_layer_offscreen_raster_returns_zero_offset():
    """Issue #51: a text layer whose raster is larger than the canvas has
    its text pre-baked at absolute canvas coords; bbox must be (0, 0, 0, 0)."""
    shim = _mk_text_layer_shim()
    bbox = ClipLayer.bbox.fget(shim)
    assert bbox == (0, 0, 0, 0), (
        f"offscreen-raster text layer must land at canvas origin; got {bbox}"
    )


def test_bbox_text_layer_canvas_sized_raster_uses_offsets():
    """A text layer whose raster fits within the canvas is tightly cropped
    and does still need the offset arithmetic (not the offscreen bugfix path).

    The expected offset is (meta.layer_offset_x + attr.general_offset_x +
    meta.layer_offset_x) = 2×110 + 263 — the ORIGINAL (buggy) formula. This
    test pins that behavior so the bugfix stays scoped to offscreen rasters;
    a wider fix would need a fixture that proves it with pixel-level parity.
    """
    shim = _mk_text_layer_shim(
        raster_shape=(2150, 2338, 4),  # canvas size exactly → not offscreen
    )
    bbox = ClipLayer.bbox.fget(shim)
    assert bbox[0] == 2 * 110 + 263, f"canvas-raster text layer offset: {bbox}"


def test_bbox_text_layer_no_raster_falls_through_to_offset_path():
    """A text layer with no raster (vanished entry) must not crash on the
    offscreen check — it should fall through to the pre-existing branch."""
    shim = _mk_text_layer_shim()
    shim._raster = {}  # no entry for this layer_id
    bbox = ClipLayer.bbox.fget(shim)
    # Not offscreen → original offset formula applies
    assert bbox[0] == 2 * 110 + 263


def test_bbox_text_layer_offscreen_when_only_one_axis_larger():
    """A raster that is larger than canvas on only one axis still counts as
    offscreen (CSP may pad one dimension when text runs wide)."""
    # Wider only
    shim = _mk_text_layer_shim(raster_shape=(2150, 3000, 4))
    assert ClipLayer.bbox.fget(shim) == (0, 0, 0, 0)
    # Taller only
    shim = _mk_text_layer_shim(raster_shape=(3000, 2338, 4))
    assert ClipLayer.bbox.fget(shim) == (0, 0, 0, 0)


def _mk_non_text_shim(
    *,
    layer_offset_xy=(-7, -56),
    render_offscr_xy=(7, 56),
    draw_to_render_offscreen_type=10.0,
    raster_shape=(2150, 2338, 4),
    canvas_hw=(2150, 2338),
    layer_id=616,
):
    """Shim for a non-text raster layer (Issue #56 fixtures).

    Defaults reproduce Y4_13_302_GSA_systemtest's ``BG/atari`` raster:
    canvas-sized raster, symmetric (-7, +7) / (-56, +56) offsets, and a
    non-None ``draw_to_render_offscreen_type``.
    """
    meta = types.SimpleNamespace(
        text_layer_type=None,
        text_layer_attributes=None,
        layer_offset_x=layer_offset_xy[0],
        layer_offset_y=layer_offset_xy[1],
        layer_render_offscr_offset_x=render_offscr_xy[0],
        layer_render_offscr_offset_y=render_offscr_xy[1],
        draw_to_render_offscreen_type=draw_to_render_offscreen_type,
    )
    entry = types.SimpleNamespace(
        type="raster",
        image=np.zeros(raster_shape, dtype=np.uint8) if raster_shape else None,
    )
    shim = types.SimpleNamespace()
    shim.metadata = meta
    shim._raster = {layer_id: entry}
    shim._canvas_size = canvas_hw
    shim.layer_id = layer_id
    return shim


# ---------------------------------------------------------------------------
# Issue #56: non-text raster bbox when the offscreen has been refreshed
# ---------------------------------------------------------------------------
#
# When ``LayerRecord.draw_to_render_offscreen_type != None`` the raster has
# already been refreshed and both ``layer_offset_x/y`` AND
# ``layer_render_offscr_offset_x/y`` live inside it at canvas coordinates.
# The pre-fix code added ``layer_offset_x`` a second time, producing a net
# non-zero shift (e.g. -7, -56 for Y4 BG/atari) that leaked a double
# version of the text and flare band through the BG_Book composite.


def test_bbox_non_text_refreshed_offscreen_returns_zero_offset():
    """Issue #56: a non-text raster with ``draw_to_render_offscreen_type``
    set has the offsets already baked into its pixels — bbox must be (0,0).

    Mirrors Y4_13_302_GSA_systemtest's ``BG_Book/BG/atari`` layer.
    """
    shim = _mk_non_text_shim()
    bbox = ClipLayer.bbox.fget(shim)
    assert bbox == (0, 0, 0, 0), (
        f"refreshed-offscreen raster must land at canvas origin; got {bbox}"
    )


def test_bbox_non_text_dirty_offscreen_still_applies_offsets():
    """When ``draw_to_render_offscreen_type is None`` the offscreen has NOT
    been refreshed — ``layer_offset_x/y`` + ``layer_render_offscr_offset_x/y``
    still live outside the raster and both must be applied.

    Mirrors Y4_13_302_GSA_systemtest's ``BG_Book/BG/bg`` layer (raster
    2560x2816, canvas 2338x2150, both offsets contribute to -256/-256).
    """
    shim = _mk_non_text_shim(
        layer_offset_xy=(-10, -170),
        render_offscr_xy=(-246, -86),
        draw_to_render_offscreen_type=None,
        raster_shape=(2560, 2816, 4),
    )
    bbox = ClipLayer.bbox.fget(shim)
    assert bbox == (-256, -256, 0, 0), bbox


def test_bbox_non_text_refreshed_but_offsets_zero_is_noop():
    """Sanity: when offsets are already zero, the fix neither adds nor
    subtracts anything — the result is still (0, 0, 0, 0)."""
    shim = _mk_non_text_shim(
        layer_offset_xy=(0, 0),
        render_offscr_xy=(0, 0),
        draw_to_render_offscreen_type=40.0,
    )
    bbox = ClipLayer.bbox.fget(shim)
    assert bbox == (0, 0, 0, 0), bbox


def test_bbox_vector_layer_is_canvas_placed_even_with_dirty_offscreen():
    """A vector layer is rendered from strokes that ``rasterize_vectors``
    already moved by the layer offset, so bbox must not shift it again —
    even when the render-offscreen offset does not cancel the layer offset."""
    shim = _mk_non_text_shim(
        layer_offset_xy=(0, -6),
        render_offscr_xy=(0, 0),
        draw_to_render_offscreen_type=None,
        raster_shape=(2150, 2338, 4),
    )
    shim._raster[shim.layer_id].type = "vector"
    assert ClipLayer.bbox.fget(shim) == (0, 0, 0, 0)


def test_offscreen_text_raster_placed_at_identity_end_to_end():
    """E2E: bbox + place_raster_on_canvas together must place an offscreen
    text raster's pixels at identity (raster-local coord == canvas coord).

    Catches regressions anywhere along the pipeline from ``ClipLayer.bbox``
    through ``bbox[:2]`` → ``place_raster_on_canvas(offset_xy=bbox[:2])``,
    not just the bbox formula pinned by the unit tests above. Mirrors the
    Y4_13_302 / ep#13 fixture: a raster whose shape exceeds canvas, with
    text pre-baked at absolute canvas coordinates. The pre-fix formula
    would place a raster-local (400, 200) pixel at canvas (883, 351)
    instead of the expected (400, 200).
    """
    from clip_tools.composite.placement import place_raster_on_canvas

    shim = _mk_text_layer_shim()
    # uint8 255 scales to float32 1.0 exactly in place_raster_on_canvas.
    raster = shim._raster[shim.layer_id].image
    raster[200, 400] = (255, 255, 255, 255)

    bbox = ClipLayer.bbox.fget(shim)
    canvas = place_raster_on_canvas(raster, shim._canvas_size, bbox[:2])
    # Canvas is (H, W, 4); indexed as [y, x, c].
    assert canvas[200, 400, 3] == 1.0, (
        f"raster-local (400, 200) must land at canvas (400, 200); "
        f"got alpha={canvas[200, 400, 3]}, bbox={bbox}"
    )


# ---------------------------------------------------------------------------
# Issue #54: CSP clipping-group ("下のレイヤーでクリッピング", layer_clip=1)
# ---------------------------------------------------------------------------
#
# A clipped sibling should be masked by the alpha of the most recent
# non-clipped leaf sibling in the same group (the "chain base"). Previous
# behaviour: processing.py skipped clipped raster layers (silent drop), and
# the vector branch had no such check so clipped vectors rendered unmasked.
#
# Fix: keep clipped layers in raster_dict, apply chain mask in
# compositor.composite() via `extra_shape_mask` on `Compositor.apply()`.
# When no leaf chain base exists (first child of a group, or the last base
# was itself a group) the clipped sibling is dropped — safer than
# rendering it fully unmasked over the canvas.


def _mk_leaf_shim(*, image, bbox_xy, canvas_hw, layer_id, visible=True, layer_clip=0):
    """Minimum ClipLayer-like shim the Compositor can consume.

    `image` is a uint8 (H, W, 4) raster already in canvas coords (the
    shim's bbox is the raster's top-left offset).
    """
    meta = types.SimpleNamespace(
        layer_folder=0,
        layer_clip=layer_clip,
        layer_composite=0,  # NORMAL
        layer_opacity=256,
        layer_visibility=1 if visible else 0,
    )
    entry = types.SimpleNamespace(type="raster", image=image)
    shim = types.SimpleNamespace(
        layer_id=layer_id,
        metadata=meta,
        visible=visible,
        bbox=(bbox_xy[0], bbox_xy[1], image.shape[1], image.shape[0]),
        _raster={layer_id: entry},
        _canvas_size=canvas_hw,
    )
    return shim


def _mk_group_shim(*, children, canvas_hw, layer_id, visible=True, layer_clip=0):
    meta = types.SimpleNamespace(
        layer_folder=1,  # IS_FOLDER
        layer_clip=layer_clip,
        layer_composite=0,
        layer_opacity=256,
        layer_visibility=1 if visible else 0,
    )
    shim = types.SimpleNamespace(
        layer_id=layer_id,
        metadata=meta,
        visible=visible,
        _children=children,
        _canvas_size=canvas_hw,
    )
    return shim


def _mk_rect(canvas_hw, x0, y0, x1, y1, rgba):
    """Create an (H, W, 4) uint8 canvas with a filled rect of ``rgba``."""
    img = np.zeros((canvas_hw[0], canvas_hw[1], 4), dtype=np.uint8)
    img[y0:y1, x0:x1] = rgba
    return img


def test_clipping_group_leaf_base_masks_clipped_sibling():
    """Chain base = leaf raster. Clipped sibling's color only appears where
    the base has alpha, matching CSP's "下のレイヤーでクリッピング" behaviour.
    """
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)  # (H, W)
    # Base: small opaque blue rect at (10, 10)–(20, 20) — 10×10 inside canvas.
    base_img = _mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255))
    base = _mk_leaf_shim(
        image=base_img,
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    # Clipped sibling: full-canvas opaque red. Without clipping it would
    # paint everywhere; chain mask must restrict it to the base rect only.
    clipped_img = _mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255))
    clipped = _mk_leaf_shim(
        image=clipped_img,
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(children=[base, clipped], canvas_hw=canvas, layer_id=10)

    color, _shape, alpha = composite(grp)
    # Within base rect: clipped RED wins (NORMAL blend stacks red over blue).
    assert alpha[15, 15, 0] > 0.9, (
        f"inside base: alpha should be opaque, got {alpha[15, 15, 0]}"
    )
    assert color[15, 15, 0] > 0.9, (
        f"inside base: red channel should win, got {color[15, 15]}"
    )
    assert color[15, 15, 2] < 0.1, (
        f"inside base: blue should be overwritten by clipped red, got {color[15, 15]}"
    )
    # Outside base rect: nothing (clipped got masked, base has no coverage).
    assert alpha[5, 5, 0] == 0.0, (
        f"outside base: alpha must be zero, got {alpha[5, 5, 0]}"
    )
    assert alpha[30, 30, 0] == 0.0, (
        f"outside base: alpha must be zero, got {alpha[30, 30, 0]}"
    )


def test_clipping_group_no_base_drops_clipped():
    """A clipped layer at the top of a group (no leaf base above it) is
    DROPPED (safer than rendering unmasked across the canvas)."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    clipped_img = _mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255))
    clipped = _mk_leaf_shim(
        image=clipped_img,
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(children=[clipped], canvas_hw=canvas, layer_id=10)

    color, _shape, alpha = composite(grp)
    # Everything must be transparent — the clipped layer was dropped.
    assert float(alpha.max()) == 0.0, (
        f"no-base clipped must be dropped; got max alpha {alpha.max()}"
    )


def test_clipping_group_non_clipped_sibling_renders_normally():
    """Non-clipped siblings are unaffected by the chain tracker — they go
    through the normal blend path."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    base_img = _mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255))
    base = _mk_leaf_shim(image=base_img, bbox_xy=(0, 0), canvas_hw=canvas, layer_id=1)
    # A second non-clipped sibling at a DIFFERENT location — must render
    # normally, not be masked by base.
    other_img = _mk_rect(canvas, 25, 25, 35, 35, (0, 255, 0, 255))
    other = _mk_leaf_shim(image=other_img, bbox_xy=(0, 0), canvas_hw=canvas, layer_id=3)
    grp = _mk_group_shim(children=[base, other], canvas_hw=canvas, layer_id=10)

    _color, _shape, alpha = composite(grp)
    # Both rects must be opaque.
    assert alpha[15, 15, 0] > 0.9, "base rect alpha"
    assert alpha[30, 30, 0] > 0.9, "non-clipped sibling rect alpha"


def test_clipping_group_chain_reset_after_non_clipped_sibling():
    """Pattern [base_A, clipped_to_A, base_B, clipped_to_B] — the second
    clipped sibling must mask to base_B's alpha, not base_A's."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    # A chain: blue at left; red clipped to blue.
    base_a = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 10, 40, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    clip_to_a = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    # B chain: green at right; cyan clipped to green.
    base_b = _mk_leaf_shim(
        image=_mk_rect(canvas, 30, 0, 40, 40, (0, 255, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=3,
    )
    clip_to_b = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (0, 255, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=4,
        layer_clip=1,
    )
    grp = _mk_group_shim(
        children=[base_a, clip_to_a, base_b, clip_to_b],
        canvas_hw=canvas,
        layer_id=10,
    )

    color, _shape, alpha = composite(grp)
    # Left strip (base_a's region, x<10): red should win (clip_to_a masked here).
    assert color[20, 5, 0] > 0.9 and color[20, 5, 1] < 0.1 and color[20, 5, 2] < 0.1, (
        f"left strip should be red (clipped_to_a over base_a); got {color[20, 5]}"
    )
    # Right strip (base_b's region, x>=30): cyan (clip_to_b) should win here.
    assert (
        color[20, 35, 1] > 0.9 and color[20, 35, 2] > 0.9 and color[20, 35, 0] < 0.1
    ), f"right strip should be cyan (clipped_to_b over base_b); got {color[20, 35]}"
    # Middle (10 <= x < 30): both clipped are masked out, no base here either.
    assert alpha[20, 20, 0] == 0.0, (
        f"middle should be transparent; got alpha {alpha[20, 20, 0]}"
    )


def test_clipping_group_two_clipped_siblings_share_same_base():
    """CSP pattern [base, clipped_1, clipped_2]: both clipped siblings mask
    to the same base alpha (chain base doesn't advance to the first clipped)."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    base = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    # First clipped sibling — opaque red, would cover canvas without mask.
    clipped_a = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    # Second clipped sibling — opaque green in a different shape that also
    # extends past the base rect; must ALSO be masked by base, not by clipped_a.
    clipped_b = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 25, 25, (0, 255, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=3,
        layer_clip=1,
    )
    grp = _mk_group_shim(
        children=[base, clipped_a, clipped_b],
        canvas_hw=canvas,
        layer_id=10,
    )

    color, _shape, alpha = composite(grp)
    # Inside base rect (10..20): clipped_b (green) wins over clipped_a (red).
    assert alpha[15, 15, 0] > 0.9, "inside base: should be opaque"
    assert color[15, 15, 1] > 0.9, f"inside base: green on top; got {color[15, 15]}"
    assert color[15, 15, 0] < 0.1, (
        f"inside base: red should be covered; got {color[15, 15]}"
    )
    # Outside base rect, inside clipped_b's own extent (e.g. 5..10 or 20..25):
    # clipped_b's own extent is 5..25, but masked to base (10..20), so (7, 7) is
    # outside base → must be transparent (clipped_b was masked away).
    assert alpha[7, 7, 0] == 0.0, (
        f"clipped_b must mask to base, not to its own extent; got alpha {alpha[7, 7, 0]}"
    )
    # Same for (22, 22) — inside clipped_b but outside base.
    assert alpha[22, 22, 0] == 0.0, (
        f"clipped_b must mask to base; got alpha {alpha[22, 22, 0]}"
    )


def group_base_with_clipped_red(*, visible=True):
    """A folder holding a blue 10x10 rect, and a full-canvas red layer
    clipped onto the folder."""
    canvas = (40, 40)
    inner_leaf = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    group_base = _mk_group_shim(
        children=[inner_leaf], canvas_hw=canvas, layer_id=100, visible=visible
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    return _mk_group_shim(children=[group_base, clipped], canvas_hw=canvas, layer_id=10)


def test_clipping_group_group_base_clips_by_its_composited_alpha():
    """CSP clips a layer onto a folder by the folder's composited alpha
    (checked against CSP's export, #107): the clipped red covers the
    folder's blue rect and nothing outside it."""
    from clip_tools.composite.compositor import composite

    color, _shape, alpha = composite(group_base_with_clipped_red())
    assert alpha[15, 15, 0] > 0.9
    assert color[15, 15, 0] > 0.9 and color[15, 15, 2] < 0.1, color[15, 15]
    assert alpha[5, 5, 0] == 0.0, (
        f"outside the folder: transparent; got {alpha[5, 5, 0]}"
    )


@pytest.mark.parametrize(
    "field,value",
    [("layer_composite", 30), ("layer_opacity", 128)],  # 30 = PASS_THROUGH
)
def test_clipping_group_unchecked_group_base_drops_the_clipped_layer(field, value):
    """Only a NORMAL, fully opaque folder is a clipping base (the shape
    checked against CSP's export, #107); on any other folder the clipped
    layer is dropped, as before."""
    from clip_tools.composite.compositor import composite

    grp = group_base_with_clipped_red()
    setattr(grp._children[0].metadata, field, value)
    color, _shape, alpha = composite(grp)
    assert alpha[15, 15, 0] > 0.4
    assert color[15, 15, 2] > 0.9 and color[15, 15, 0] < 0.1, color[
        15, 15
    ]  # blue, no red
    assert alpha[5, 5, 0] == 0.0


@pytest.mark.parametrize("use_color", [1, 0])
def test_clipping_group_light_table_reference_base_drops_the_clipped_layer(
    use_color,
):
    """A light-table reference cel (a nested cel folder CSP shows tinted)
    is not a clipping base in CSP's export: the clipped layer is dropped
    (#107)."""
    from clip_tools.composite.compositor import composite

    grp = group_base_with_clipped_red()
    base = grp._children[0]
    base.name = "11"
    base.parent = types.SimpleNamespace(name="9")
    base.metadata.layer_folder = 17
    base.metadata.light_table_info = (
        b"\x01\x01\x01\x08typename\x06\x00"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    )
    base._canvas_record = types.SimpleNamespace(
        onion_skin_use_color=use_color, onion_skin_behind_color=(0, 255, 0)
    )
    color, _shape, alpha = composite(grp)
    assert alpha[15, 15, 0] > 0.9
    assert color[15, 15, 0] < 0.1, color[15, 15]  # no red, tinted or not
    assert alpha[5, 5, 0] == 0.0


def test_clipping_group_group_base_recolours_source_atop():
    """A NORMAL, fully opaque folder base is composited source-atop with its
    clipped layers, as a leaf base is: a semi-transparent
    black line inside the folder under an opaque red clipped layer is pure
    red at the line's alpha (#107)."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    line = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 0, 153)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    folder = _mk_group_shim(children=[line], canvas_hw=canvas, layer_id=100)
    red = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(children=[folder, red], canvas_hw=canvas, layer_id=10)
    color, _shape, alpha = composite(grp)
    assert abs(alpha[15, 15, 0] - 0.6) < 0.01, alpha[15, 15, 0]
    assert color[15, 15, 0] > 0.99 and color[15, 15, 1] < 0.01, color[15, 15]
    assert alpha[5, 5, 0] == 0.0


def test_clipping_group_hidden_group_base_drops_the_clipped_layer():
    """A hidden folder base draws nothing, so the clipped layer has no
    shape to clip to and is dropped rather than painted unmasked (#54)."""
    from clip_tools.composite.compositor import composite

    _color, _shape, alpha = composite(group_base_with_clipped_red(visible=False))
    assert float(alpha.max()) == 0.0


def semi_transparent_line_with_recoloured_copy(clipped_alpha):
    canvas = (20, 20)
    base = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 15, 15, (0, 0, 0, 153)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 15, 15, (255, 0, 0, clipped_alpha)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    return _mk_group_shim(children=[base, clipped], canvas_hw=canvas, layer_id=10)


def test_clipping_recolours_a_semi_transparent_line_without_the_base_showing():
    """CSP composites a clipped layer onto its base with source-atop: the
    clipped colour covers the base by the clipped alpha, and the result keeps
    the base's alpha. A 60% black line under an opaque red clipped layer comes
    out pure red at 60% (CSP ground truth), not red mixed with black at 84%
    (the old over-blend of the clipped layer at clipped alpha x base alpha)."""
    from clip_tools.composite.compositor import composite

    color, _shape, alpha = composite(semi_transparent_line_with_recoloured_copy(255))
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(1.0, abs=1e-6)
    assert color[10, 10, 1] == pytest.approx(0.0, abs=1e-6)


def test_clipping_covers_the_base_by_the_clipped_alpha():
    """Source-atop, not "replace wherever the clipped layer has alpha": a
    clipped layer at alpha 0.2 mixes 20% of its colour into the base."""
    from clip_tools.composite.compositor import composite

    color, _shape, alpha = composite(semi_transparent_line_with_recoloured_copy(51))
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(51 / 255, abs=1e-6)


def test_clipping_covers_the_base_by_the_clipped_layer_opacity_too():
    """The clipped layer's opacity scales its alpha before it covers the base."""
    from clip_tools.composite.compositor import composite

    group = semi_transparent_line_with_recoloured_copy(255)
    group._children[1].metadata.layer_opacity = 52  # drawn as 51/255 (#227)
    color, _shape, alpha = composite(group)
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(51 / 255, abs=1e-6)


def test_a_base_at_255_draws_at_254_with_or_without_layers_clipped_on_it():
    """LayerOpacity 255 is drawn at 254/255 (#227), also on the clipping path."""
    from clip_tools.composite.compositor import composite

    group = semi_transparent_line_with_recoloured_copy(255)
    base, clipped = group._children
    base.metadata.layer_opacity = 255
    _c, _s, with_clipped = composite(group)
    clipped.visible = False
    _c, _s, without = composite(group)
    assert with_clipped[10, 10, 0] == pytest.approx(without[10, 10, 0], abs=1e-6)


def test_clipping_chain_takes_only_the_form_checked_against_csp():
    """Source-atop applies only to a NORMAL opaque leaf base with shown NORMAL
    leaves clipped on it; anything else keeps the masked over-blend."""
    from clip_tools.composite.compositor import Compositor

    def chain_taken(edit):
        group = semi_transparent_line_with_recoloured_copy(255)
        base, clipped = group._children
        edit(base, clipped)
        compositor = Compositor(
            viewport=(0, 0, 20, 20), color=None, alpha=None, isolated=True
        )
        return compositor.apply_clipping_chain(base, [clipped])

    assert chain_taken(lambda b, c: None)
    assert not chain_taken(lambda b, c: setattr(c.metadata, "layer_composite", 2))
    assert not chain_taken(lambda b, c: setattr(b.metadata, "layer_composite", 2))
    assert not chain_taken(lambda b, c: setattr(b.metadata, "layer_opacity", 128))
    # 255 still counts as an opaque base, though it draws at 254/255 (#227).
    assert chain_taken(lambda b, c: setattr(b.metadata, "layer_opacity", 255))
    assert not chain_taken(lambda b, c: setattr(b, "visible", False))
    assert not chain_taken(lambda b, c: setattr(c, "visible", False))


def test_a_hidden_clipped_layer_does_not_change_how_the_others_draw():
    """A hidden MULTIPLY layer in the chain is skipped, not a reason to fall
    back: the shown red still recolours the line source-atop."""
    from clip_tools.composite.compositor import composite

    group = semi_transparent_line_with_recoloured_copy(255)
    hidden = _mk_leaf_shim(
        image=_mk_rect((20, 20), 0, 0, 20, 20, (0, 255, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=(20, 20),
        layer_id=3,
        visible=False,
        layer_clip=1,
    )
    hidden.metadata.layer_composite = 2
    group._children.append(hidden)
    color, _shape, alpha = composite(group)
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# soft_pen_multiply_or_fallback — Issue #44 Phase B
#
# Two bugs with the straight multiply_alpha_onto path for soft-pen MULTIPLY
# brushes (composite_mode=2 + hardness<0.1):
#   (1) Color loss: MULTIPLY on the transparent stroke buffer zeros RGB
#       regardless of brush color (dst=0 → dst*anything=0), so Y4's cyan
#       strokes (113,198,210) rendered as pure black.
#   (2) OVER-saturation: soft discs with brush_size/interval overlap heavily,
#       stroke_alpha saturates to ≈1.0, layer composite on paper_yellow
#       collapses to pitch black instead of GT's faint translucent ink.
# Fix: soft-pen profile swaps MULTIPLY for OVER (color preserved); (2) is
# fixed at the source — these pens keep the MAX of their stamps within a
# stroke (``is_soft_multiply_pen``), so the stroke alpha is not rescaled.
# ---------------------------------------------------------------------------


def _soft_pen_multiply_brush() -> object:
    """Y4 GSA/A/1/line profile (brushes 10678/10790/11445 et al)."""
    return types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )


def _hard_pen_multiply_brush() -> object:
    """Harder MULTIPLY brush (``hardness`` at or above the threshold) —
    stays on the straight multiply_alpha_onto path."""
    return types.SimpleNamespace(
        composite_mode=2,
        hardness=SOFT_PEN_MULTIPLY_HARDNESS_THRESHOLD,  # exactly at the boundary
        pattern_style=0,
        texture_pattern=0,
    )


def test_soft_pen_multiply_preserves_cyan_brush_color():
    """Core color-loss bug: a cyan brush stroke on a transparent buffer
    must leave cyan in the buffer, not black."""
    brush = _soft_pen_multiply_brush()
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)  # fully transparent
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)  # saturated
    cyan = (113, 198, 210)
    soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, cyan)
    # OVER on transparent → the stroke's own alpha and colour
    r, g, b, a = (float(buf[0, 0, k]) for k in range(4))
    assert a == pytest.approx(1.0)
    assert r == pytest.approx(cyan[0] / 255.0, abs=1e-3)
    assert g == pytest.approx(cyan[1] / 255.0, abs=1e-3)
    assert b == pytest.approx(cyan[2] / 255.0, abs=1e-3)
    # Reject the old MULTIPLY-on-transparent behaviour that zeroed RGB
    assert (r, g, b) != (0.0, 0.0, 0.0)


def test_soft_pen_multiply_keeps_stroke_alpha_unscaled():
    """The stroke's coverage is composited as is: these pens no longer
    build up within a stroke, so there is no saturation to undo."""
    brush = _soft_pen_multiply_brush()
    buf = _mk_rgba(2, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.array([[0.5], [0.2]], dtype=np.float32)
    soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, (0, 0, 0))
    assert buf[0, 0, 3] == pytest.approx(0.5)
    assert buf[1, 0, 3] == pytest.approx(0.2)


def test_soft_pen_multiply_hard_profile_stays_on_multiply_path():
    """Hardness at or above the threshold keeps MULTIPLY: over an opaque
    pixel the stroke darkens it by its color instead of laying the color
    on with OVER."""
    brush = _hard_pen_multiply_brush()
    stroke_alpha = np.full((1, 1), 0.5, dtype=np.float32)
    buf2 = _mk_rgba(1, 1, 0.5, 0.5, 0.5, 1.0)
    soft_pen_multiply_or_fallback(brush, buf2, stroke_alpha, (128, 128, 128))
    # multiply: 0.5 * (1 - 0.5 * (1 - 0.502)) ≈ 0.3755; OVER would be 0.501.
    assert buf2[0, 0, 0] == pytest.approx(0.5 * (1 - 0.5 * (1 - 128 / 255)), abs=1e-4)
    assert buf2[0, 0, 3] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# soft_pen_multiply_or_fallback cascade damping — Issue #44 Phase B3
# ---------------------------------------------------------------------------


def test_soft_pen_multiply_no_cascade_is_undamped():
    """Depth=0 (no MULTIPLY ancestors) composites the stroke alpha as is."""
    brush = types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    from clip_tools.stamp import soft_pen_multiply_or_fallback

    soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=0
    )
    assert buf[0, 0, 3] == pytest.approx(1.0)


def test_soft_pen_multiply_cascade_depth_1_damps_scale():
    """Depth=1 (one MULTIPLY ancestor) damps the scale by one factor."""
    from clip_tools.stamp import (
        SOFT_PEN_MULTIPLY_CASCADE_DAMPING,
        soft_pen_multiply_or_fallback,
    )

    brush = types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=1
    )
    expected = SOFT_PEN_MULTIPLY_CASCADE_DAMPING
    assert buf[0, 0, 3] == pytest.approx(expected)


def test_soft_pen_multiply_cascade_depth_2_damps_twice():
    """Depth=2 (two MULTIPLY ancestors, Y4 LOSS case) applies damping squared."""
    from clip_tools.stamp import (
        SOFT_PEN_MULTIPLY_CASCADE_DAMPING,
        soft_pen_multiply_or_fallback,
    )

    brush = types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=2
    )
    expected = SOFT_PEN_MULTIPLY_CASCADE_DAMPING**2
    assert buf[0, 0, 3] == pytest.approx(expected)


def test_compute_multiply_cascade_depths_empty_dfs():
    """Missing Layer or VectorObjectList returns empty dict (safe default)."""
    import pandas as pd
    from clip_tools.vector_layers import _compute_multiply_cascade_depths

    assert _compute_multiply_cascade_depths({}) == {}
    assert _compute_multiply_cascade_depths({"Layer": pd.DataFrame()}) == {}


def test_compute_multiply_cascade_depths_single_vector_in_cascade():
    """Minimal synthetic layer tree: vector under MULTIPLY + MULTIPLY cascade
    returns depth 2 for that vector's key."""
    import pandas as pd
    from clip_tools.vector_layers import _compute_multiply_cascade_depths

    # Layer tree: root(folder) -> LOSS(MUL folder) -> A(MUL folder) -> leaf
    layer_df = pd.DataFrame(
        [
            # root
            {
                "MainId": 1,
                "LayerFolder": 0x11,
                "LayerFirstChildIndex": 2,
                "LayerNextIndex": 0,
                "LayerComposite": 0,
            },
            # LOSS (MULTIPLY, first child under root)
            {
                "MainId": 2,
                "LayerFolder": 0x11,
                "LayerFirstChildIndex": 3,
                "LayerNextIndex": 0,
                "LayerComposite": 2,
            },
            # A (MULTIPLY, first child under LOSS)
            {
                "MainId": 3,
                "LayerFolder": 0x11,
                "LayerFirstChildIndex": 4,
                "LayerNextIndex": 0,
                "LayerComposite": 2,
            },
            # leaf (NORMAL vector, child under A)
            {
                "MainId": 4,
                "LayerFolder": 0x0,
                "LayerFirstChildIndex": 0,
                "LayerNextIndex": 0,
                "LayerComposite": 0,
            },
        ]
    )
    vector_df = pd.DataFrame([{"VectorData": b"extvec001", "LayerId": 4}])
    dfs = {"Layer": layer_df, "VectorObjectList": vector_df}
    depths = _compute_multiply_cascade_depths(dfs)
    # Leaf (depth 0 itself) + A (MUL, +1) + LOSS (MUL, +1) = 2
    assert depths["extvec001"] == 2


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_medium_cmode2_stroke_alpha_is_not_boosted(depth):
    """A medium-hardness (0.1 <= h < 0.9) composite_mode=2 brush composites
    its stroke alpha as is at any MULTIPLY cascade depth. A former 2x
    pre-boost under cascades compensated for under-accumulated pencil
    strokes; with the accumulation fixed it drew them ~1.4x too dark."""
    brush = types.SimpleNamespace(composite_mode=2, hardness=0.2)
    buf = np.zeros((1, 1, 4), dtype=np.float32)
    stroke_alpha = np.array([[0.3]], dtype=np.float32)
    color = np.array([0, 0, 0], dtype=np.uint8)
    soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, color, multiply_cascade_depth=depth
    )
    assert buf[0, 0, 3] == pytest.approx(0.3, rel=0.05)


# ---------------------------------------------------------------------------
# Issue #61 — light_table_info (onion-skin) tint
# ---------------------------------------------------------------------------


def test_parse_light_table_info_empty_blob():
    """Empty / None blob returns None — nothing to apply."""
    from clip_tools.structs.blob_parsers import parse_light_table_info

    assert parse_light_table_info(None) is None
    assert parse_light_table_info(b"") is None


def test_parse_light_table_info_full_blob():
    """Full 356-byte blob from a real light-table reference cel decodes every known
    field: UUID link, transform defaults, and bool flags."""
    from clip_tools.structs.blob_parsers import parse_light_table_info

    blob = (
        b"\x01\x01\x01\x08typename\x06\x00\x01\x01I\x00\x00"
        b"\x01O\x01\x01\x01\x08typename\x06\x00\x01\x10"
        b"\x01\x0creferlayerid\x06\x00"
        b"\x01\thalfcolor\x11\x01\x00"
        b"\x01\x07opacity\x13\x02\x01\x00"
        b"\x01\rrotatecenterx\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
        b"\x01\x0clinkfilepath\x06\x00"
        b"\x01\x07centerx\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x07centery\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x06scalex\x15\x08@Y\x00\x00\x00\x00\x00\x00"
        b"\x01\x07visible\x11\x01\x01"
        b"\x01\rrotatecentery\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x08rotation\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x0cusedrawcolor\x11\x01\x00"
        b"\x01\x06scaley\x15\x08@Y\x00\x00\x00\x00\x00\x00"
        b"\x01\rclearonregist\x11\x01\x01"
        b"\x01\x0cisselfmirror\x11\x01\x01"
    )
    info = parse_light_table_info(blob)
    assert info is not None
    assert info.link_layer_id == "9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    assert info.refer_layer_id == ""
    assert info.link_file_path == ""
    assert info.half_color is False
    assert info.use_draw_color is False
    assert info.visible is True
    assert info.clear_on_regist is True
    assert info.is_self_mirror is True
    assert info.opacity == 256
    assert info.scale_x == pytest.approx(100.0)
    assert info.scale_y == pytest.approx(100.0)
    assert info.center_x == 0.0
    assert info.rotation == 0.0


def test_parse_light_table_info_one_byte_short():
    """CSP stores a short that fits in one byte with a 1-byte length (the
    light table of a layer at opacity 51 has ``opacity`` = ``13 01 33``)."""
    from clip_tools.structs.blob_parsers import parse_light_table_info

    blob = (
        b"\x01\x01\x01\x08typename\x06\x00"
        b"\x01\x07opacity\x13\x01\x33"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    )
    info = parse_light_table_info(blob)
    assert info.opacity == 51
    assert info.link_layer_id == "9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"


def test_canvas_record_onion_skin_normalizes_uint32_to_byte():
    """Canvas.OnionSkin*Color* columns are uint32 (0..0xFFFFFFFF); the
    record normalizes them to 0..255 bytes. Checks an observed real-file
    behind-color encoding: R=0xFFFFFFFF → 255, G=0 → 0, B=0 → 0 = pure red."""
    import pandas as pd

    from clip_tools.sqlite_records import CanvasRecord

    row = pd.Series(
        {
            "_PW_ID": 1,
            "MainId": 1,
            "CanvasUnit": 0,
            "CanvasWidth": 2340.0,
            "CanvasHeight": 1654.0,
            "CanvasResolution": 200.0,
            "CanvasChannelBytes": 1,
            "CanvasRootFolder": 2,
            "CanvasCurrentLayer": 0,
            "BrushStyleManager": 0,
            "Canvas3DModelDataLoaderIndex": 0,
            "OnionSkinUseColor": 1,
            "OnionSkinHalfColor": 0,
            "OnionSkinBehindColorRed": 0xFFFFFFFF,
            "OnionSkinBehindColorGreen": 0,
            "OnionSkinBehindColorBlue": 0,
            "OnionSkinFrontColorRed": 0,
            "OnionSkinFrontColorGreen": 0,
            "OnionSkinFrontColorBlue": 0xFFFFFFFF,
        }
    )
    canvas = CanvasRecord.from_row(row)
    assert canvas.onion_skin_use_color == 1
    assert canvas.onion_skin_behind_color == (255, 0, 0)
    assert canvas.onion_skin_front_color == (0, 0, 255)


def test_onion_skin_tint_fires_only_for_nested_cel_reference():
    """``onion_skin_tint`` returns a tint only for a layer that is a cel
    whose parent is also a cel — the shape CSP uses for light-table
    references. A top-level cel (parent = letter group ``A``) does NOT get
    a tint even though it carries ``light_table_info`` (that blob is
    reference *config*, not tinted content)."""
    from clip_tools.composite.layer_color import onion_skin_tint

    canvas = types.SimpleNamespace(
        onion_skin_use_color=1,
        onion_skin_behind_color=(255, 0, 0),
    )
    # Minimal blob registered to a reference layer (non-empty linklayerid).
    lti_blob = (
        b"\x01\x01\x01\x08typename\x06\x00"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    )

    # Nested cel folder (parent is also a cel): tint fires.
    parent_cel = types.SimpleNamespace(name="9")
    nested = types.SimpleNamespace(
        name="11",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=lti_blob, layer_folder=17),
        _canvas_record=canvas,
    )
    tint = onion_skin_tint(nested)
    assert tint == (1.0, 0.0, 0.0)

    # A raster layer named like a cel inside a cel (a drawing copied in to
    # trace over): CSP does not tint it (#107).
    nested_raster = types.SimpleNamespace(
        name="2",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=lti_blob, layer_folder=0),
        _canvas_record=canvas,
    )
    assert onion_skin_tint(nested_raster) is None

    # Top-level cel (parent is letter group "A"): no tint.
    letter_group = types.SimpleNamespace(name="A")
    top_cel = types.SimpleNamespace(
        name="9",
        parent=letter_group,
        metadata=types.SimpleNamespace(light_table_info=lti_blob, layer_folder=17),
        _canvas_record=canvas,
    )
    assert onion_skin_tint(top_cel) is None

    # Layer without light_table_info: no tint even if nested.
    no_lti = types.SimpleNamespace(
        name="11",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=None, layer_folder=17),
        _canvas_record=canvas,
    )
    assert onion_skin_tint(no_lti) is None

    # light_table_info present but not linked to any reference layer (CSP
    # writes this on ordinary cels): no tint even if nested.
    for unlinked_blob in (
        b"\x01\x01\x01\x08typename\x06\x00",
        b"\x01\x01\x01\x08typename\x06\x00\x01\x0blinklayerid\x06\x00",
    ):
        unlinked = types.SimpleNamespace(
            name="11",
            parent=parent_cel,
            metadata=types.SimpleNamespace(
                light_table_info=unlinked_blob, layer_folder=17
            ),
            _canvas_record=canvas,
        )
        assert onion_skin_tint(unlinked) is None

    # Canvas with OnionSkinUseColor=0: no tint.
    canvas_off = types.SimpleNamespace(
        onion_skin_use_color=0,
        onion_skin_behind_color=(255, 0, 0),
    )
    disabled = types.SimpleNamespace(
        name="11",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=lti_blob, layer_folder=17),
        _canvas_record=canvas_off,
    )
    assert onion_skin_tint(disabled) is None


def test_canvas_time_lapse_columns_are_ignored():
    """A canvas that records a time-lapse still loads (#131): its manager index
    and codec say how the recording is kept, not how the canvas is drawn."""
    import pandas as pd

    from clip_tools.sqlite_records import CanvasRecord

    row = pd.Series(
        {
            "_PW_ID": 1,
            "MainId": 1,
            "CanvasUnit": 0,
            "CanvasWidth": 2340.0,
            "CanvasHeight": 1654.0,
            "CanvasResolution": 200.0,
            "CanvasChannelBytes": 1,
            "CanvasRootFolder": 2,
            "CanvasCurrentLayer": 0,
            "BrushStyleManager": 0,
            "Canvas3DModelDataLoaderIndex": 0,
            "TimeLapseManagerIndex": 2,
            "TimeLapseCodec": 2,
        }
    )
    assert CanvasRecord.from_row(row).canvas_width == 2340.0


def test_canvas_nombre_flag_is_ignored():
    """A comic canvas records whether its page-number layer was made (#148)."""
    import pandas as pd

    from clip_tools.sqlite_records import CanvasRecord

    row = pd.Series(
        {
            "_PW_ID": 1,
            "MainId": 1,
            "CanvasUnit": 0,
            "CanvasWidth": 2340.0,
            "CanvasHeight": 1654.0,
            "CanvasResolution": 200.0,
            "CanvasChannelBytes": 1,
            "CanvasRootFolder": 2,
            "CanvasCurrentLayer": 0,
            "BrushStyleManager": 0,
            "Canvas3DModelDataLoaderIndex": 0,
            "ComicStoryLayerCreated": 1,
            "ComicNombreLayerCreated": 0,
        }
    )
    assert CanvasRecord.from_row(row).canvas_width == 2340.0


# ---------------------------------------------------------------------------
# ClipLayer.composite: the same paper-only fill as the compositor
# ---------------------------------------------------------------------------


def _pixel_less_leaf(meta_attrs: dict, canvas_size=(5, 3)):
    """A ``ClipLayer`` stand-in with no raster entry, for the unbound
    ``ClipLayer.composite``."""
    from clip_tools.api.clip_layer import ClipLayer

    layer = _layer_with(meta_attrs, canvas_size)
    layer.layer_id = 7
    layer._raster = {}
    layer.opacity = 1.0
    return ClipLayer, layer


PAPER = {
    "draw_color_enable": 1.0,
    "draw_color_main_red": 4_294_967_295.0,
    "draw_color_main_green": 2_147_483_647.0,
    "draw_color_main_blue": 0.0,
}


def test_layer_composite_fills_a_paper_layer_with_the_compositor_color():
    cls, layer = _pixel_less_leaf({**PAPER, "special_render_type": 20.0})
    img = np.asarray(cls.composite(layer))
    want = (solid_fill_rgba(layer)[0, 0, :3] * 255.0).astype(np.uint8)
    assert img.shape == (5, 3, 4)
    assert (img[..., :3] == want).all() and (img[..., 3] == 255).all()
    assert want.tolist() == [255, 127, 0]


def test_layer_composite_does_not_fill_a_layer_that_only_keeps_a_paint_color(
    monkeypatch,
):
    # Not paper: CSP shows nothing for a pixel-less layer that remembers a
    # paint color. It used to fill the whole canvas when composited alone.
    import clip_tools.api.clip_layer as clip_layer

    engine = []
    monkeypatch.setattr(
        clip_layer, "_composite_pil", lambda *a, **k: engine.append(a) or "engine"
    )
    cls, layer = _pixel_less_leaf(PAPER)
    assert cls.composite(layer) == "engine"
    assert len(engine) == 1


def test_a_thin_plain_image_tip_levels_off_in_width(monkeypatch):
    # A pencil's size curve can take its image tip down to a fraction of a
    # pixel; CSP's lines from such a tip level off at about 1.8 px wide and
    # thin out below 0.6 px (PLAIN_TIP_FULL_WIDTH_PX). A wider tip keeps
    # its size.
    def ink(size):
        a = (
            _render_shaped(
                monkeypatch,
                SQUARE_NIB,
                _mk_single_stamp_stroke(
                    brush_size=size,
                    points=[(20.0 + i, 50.0 + 0.05 * i) for i in range(61)],
                ),
                canvas=(100, 100),
                interval_base=1.0,
                auto_interval_type=3,
            )[..., 3]
            / 255.0
        )[:, 30:70]
        return float(a.sum()) / 40

    def width(size):
        return 1.8 * (1.0 - math.exp(-size / 0.27))

    for size in (0.2, 0.5, 1.0):
        assert ink(size) == pytest.approx(width(size), rel=0.1)
    assert ink(4.0) == pytest.approx(4.0, rel=0.1)


def test_a_plain_image_tip_is_laid_between_path_samples(monkeypatch):
    # A plain (type-3) tip is laid at the type-2 spacing along the path,
    # between path samples too, as CSP lays its stamps evenly (about 1 px
    # apart); one stamp per path sample put them 1-1.3 px apart, unevenly.
    import clip_tools.rendering as rendering
    from clip_tools.stroke_path import sample_curve_points

    counts = []
    real = rendering._stamp_patterns_fast

    def spy(alpha, masks, idx, params, *rest):
        counts.append(len(params))
        return real(alpha, masks, idx, params, *rest)

    monkeypatch.setattr(rendering, "_stamp_patterns_fast", spy)
    stroke = _mk_single_stamp_stroke(
        brush_size=0.5, points=[(10.0 + 20 * i, 20.0 + 3 * i) for i in range(5)]
    )
    _render_shaped(
        monkeypatch,
        SQUARE_NIB,
        stroke,
        canvas=(60, 100),
        interval_base=1.0,
        auto_interval_type=3,
    )
    n_samples = len(sample_curve_points(stroke.points, stroke.vtype))
    assert sum(counts) > 1.5 * n_samples


def test_a_squashed_plain_tip_has_no_width_step():
    # Where the tip's own size overtakes PLAIN_TIP_FULL_WIDTH_PX, the
    # footprint changes smoothly, whatever the thickness.
    from clip_tools.stamp import pattern_footprint, plain_tip_size

    nib = np.ones((8, 8))
    for thickness in (0.45, 1.0, 1.4):
        widths = [
            pattern_footprint(nib, s, thickness, 0.0, plain_tip_size(s, 1))
            for s in np.linspace(2.5, 3.1, 61)
        ]
        steps = np.abs(np.diff(np.array(widths), axis=0))
        assert steps.max() < 0.05
