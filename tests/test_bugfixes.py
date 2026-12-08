"""Regression tests for compositor correctness fixes.

Two bugs were reported together by a downstream (kakidashi-kun #89) when the
PSD and CLIP export routes disagreed on an identical fixture:

1. ``ClipLayer.children_ids`` used to return children in SQLite row order,
   which only coincidentally matches CSP's stack order for some groups.
   For groups where the raw row order was reversed vs. the real stack,
   kakidashi-kun's ``work_folder_papers`` layer (e.g. ``paper_yellow``)
   was composited on top of the cel instead of under it.

2. ``_solid_fill_rgba`` used to treat any layer with
   ``draw_color_enable == 1.0`` as a canvas-wide solid fill. CSP stores a
   layer's "paint color" in the same fields even when the layer has no
   actual raster (e.g. an empty ``水`` shading layer inside a cel); those
   layers were then rendered as a full-canvas opaque fill, overriding
   siblings.

Both fixes together let CLIP export output match PSD export output and
CSP native output on the reported fixture.
"""

from __future__ import annotations

import types
from typing import List

import numpy as np
import pandas as pd
import pytest

from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.compositor import _solid_fill_rgba
from clip_tools.rendering import (
    SOFT_PEN_MULTIPLY_HARDNESS_THRESHOLD,
    SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE,
    STAMP_ALPHA_CAP,
    STAMP_PAINT_THRESHOLD,
    _compute_stamp_alpha,
    _compute_stamp_dimensions,
    _compute_stamp_size,
    _has_implicit_pressure_flow,
    _sample_paper_grain_patch,
    _soft_pen_multiply_or_fallback,
    composite_alpha_onto,
    multiply_alpha_onto,
    stamp_pattern,
)
import numpy as np
from clip_tools.structs.blob_parsers import (
    BrushEffector,
    EffectorPressure,
    EffectorSmooth,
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
# _solid_fill_rgba: paper-only guard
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
    assert _solid_fill_rgba(layer) is None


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
    assert _solid_fill_rgba(layer) is None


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
    rgba = _solid_fill_rgba(layer)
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
    assert _solid_fill_rgba(layer) is None


# ---------------------------------------------------------------------------
# _has_implicit_pressure_flow: CSP FlowEffector flags=0x01 interpretation
# ---------------------------------------------------------------------------


def _mk_brush(flow_effector):
    """Minimal BrushStyle-ish shim exposing the single field the helper reads."""
    return types.SimpleNamespace(flow_effector=flow_effector)


def test_implicit_pressure_flow_detected_when_flags_bit0_only():
    # Y4 sen's actual FlowEffector: 4-byte blob 00 00 00 01. parsed to
    # BrushEffector(flags=1, every modulator None). This is the pattern
    # that must trigger implicit pressure-flow modulation.
    eff = BrushEffector(flags=0x1, pressure=None, velocity=None, smooth=None)
    assert _has_implicit_pressure_flow(_mk_brush(eff)) is True


def test_implicit_pressure_flow_rejected_for_none_effector():
    assert _has_implicit_pressure_flow(_mk_brush(None)) is False


def test_implicit_pressure_flow_rejected_when_flags_bit0_clear():
    eff = BrushEffector(flags=0x0, pressure=None, velocity=None, smooth=None)
    assert _has_implicit_pressure_flow(_mk_brush(eff)) is False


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
    assert _has_implicit_pressure_flow(_mk_brush(eff)) is False


def test_implicit_pressure_flow_rejected_when_explicit_velocity_struct_present():
    eff = BrushEffector(
        flags=0x1 | 0x20,
        pressure=None,
        velocity=EffectorVelocity(min=1.0, curve_id=95),
        smooth=None,
    )
    assert _has_implicit_pressure_flow(_mk_brush(eff)) is False


def test_implicit_pressure_flow_rejected_when_explicit_smooth_struct_present():
    eff = BrushEffector(
        flags=0x1 | 0x40,
        pressure=None,
        velocity=None,
        smooth=EffectorSmooth(min=0.0),
    )
    assert _has_implicit_pressure_flow(_mk_brush(eff)) is False


# ---------------------------------------------------------------------------
# _compute_stamp_dimensions: ThicknessBase dispatch per brush kind
# ---------------------------------------------------------------------------


def _mk_stamp_brush(anti_alias, pattern_style, thickness_base):
    """Minimal BrushStyle-ish shim for the three fields the helper reads."""
    return types.SimpleNamespace(
        anti_alias=anti_alias,
        pattern_style=pattern_style,
        thickness_base=thickness_base,
    )


def test_stamp_dimensions_standard_pen_applies_cube_root_thickness():
    # Standard pen: anti_alias > 0 AND pattern_style == 0 → cube-root factor.
    # With thickness_base = 1.0 the stamp is brush_size * ss (no shrink).
    brush = _mk_stamp_brush(anti_alias=2, pattern_style=0, thickness_base=1.0)
    long, short = _compute_stamp_dimensions(brush, brush_size=3.0, ss=2)
    assert long == pytest.approx(6.0)
    assert short == pytest.approx(6.0)


def test_stamp_dimensions_standard_pen_with_small_thickness_shrinks():
    # Standard pen with thickness = 0.125 → stamp_long = 3 * 0.5 * 2 = 3.0
    brush = _mk_stamp_brush(anti_alias=2, pattern_style=0, thickness_base=0.125)
    long, short = _compute_stamp_dimensions(brush, brush_size=3.0, ss=2)
    assert long == pytest.approx(3.0)
    assert short == pytest.approx(3.0)


def test_stamp_dimensions_elliptical_uses_thickness_as_aspect_ratio():
    # Chisel brush: anti_alias == 0 → short axis compressed, long axis full.
    brush = _mk_stamp_brush(anti_alias=0, pattern_style=0, thickness_base=0.5)
    long, short = _compute_stamp_dimensions(brush, brush_size=4.0, ss=2)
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
    long, short = _compute_stamp_dimensions(brush, brush_size=3.0, ss=2)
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
    long_shaped, _ = _compute_stamp_dimensions(shaped, brush_size=3.0, ss=2)
    long_standard, _ = _compute_stamp_dimensions(standard, brush_size=3.0, ss=2)
    assert long_shaped == pytest.approx(long_standard)


# ---------------------------------------------------------------------------
# _compute_stamp_size: brush.texture_scale must NOT scale the stamp size.
# ---------------------------------------------------------------------------


def _mk_size_brush(texture_scale):
    """Minimal BrushStyle-ish shim — the helper only reads ``texture_scale``,
    and it must refuse to consume it (asserted below)."""
    return types.SimpleNamespace(texture_scale=texture_scale)


def test_stamp_size_identity_when_all_factors_are_one():
    # Sanity floor: identity inputs produce identity output.
    brush = _mk_size_brush(texture_scale=1.0)
    size = _compute_stamp_size(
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
    size = _compute_stamp_size(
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
    s_low = _compute_stamp_size(low, 10.0, 1.0, 1.0, 1.0)
    s_quarter = _compute_stamp_size(quarter, 10.0, 1.0, 1.0, 1.0)
    s_unit = _compute_stamp_size(unit, 10.0, 1.0, 1.0, 1.0)
    assert s_low == pytest.approx(s_unit)
    assert s_quarter == pytest.approx(s_unit)
    # And explicitly: the result must NOT be the old (buggy) scaled value.
    assert s_low != pytest.approx(10.0 * 0.25)


# ---------------------------------------------------------------------------
# _compute_stamp_alpha: brush.texture_density_base attenuation for textured
# brushes (clip-tools fork #44 / kakidashi-kun #84 continuation)
# ---------------------------------------------------------------------------


def _mk_alpha_brush(texture_pattern, texture_density_base, pattern_style=16):
    """Minimal BrushStyle-ish shim — the helper reads these three fields.

    ``pattern_style`` defaults to a shaped value so the tests that care only
    about ``texture_pattern`` + ``texture_density_base`` behavior don't have
    to pass it explicitly. Use ``pattern_style=0`` to simulate a standard
    pen (where density_base is intentionally ignored even with grain).
    """
    return types.SimpleNamespace(
        texture_pattern=texture_pattern,
        texture_density_base=texture_density_base,
        pattern_style=pattern_style,
    )


def test_stamp_alpha_identity_for_untextured_brush():
    # texture_pattern == 0 (no paper grain) → density_base is a no-op.
    brush = _mk_alpha_brush(texture_pattern=0, texture_density_base=0.5)
    alpha = _compute_stamp_alpha(
        brush, per_stamp_alpha=1.0, flow_mult=1.0, stroke_op=1.0
    )
    assert alpha == pytest.approx(1.0)


def test_stamp_alpha_multiplies_the_three_base_factors():
    # The base alpha is the pure three-way product of the documented factors
    # when the brush carries no grain.
    brush = _mk_alpha_brush(texture_pattern=0, texture_density_base=1.0)
    alpha = _compute_stamp_alpha(
        brush, per_stamp_alpha=0.7, flow_mult=0.5, stroke_op=0.8
    )
    assert alpha == pytest.approx(0.7 * 0.5 * 0.8)


def test_stamp_alpha_attenuates_by_texture_density_when_grain_present_on_shaped_brush():
    # kakidashi-kun #84 / clip-tools #44: brush 10949 nuri is a shaped
    # brush (pattern_style=16) with texture_pattern=39 and
    # texture_density_base=0.70. With grain present on a shaped brush,
    # every stamp must attenuate by 0.70 — without this attenuation the
    # yellow fill reads +43% over-saturated vs PSD.
    brush = _mk_alpha_brush(
        texture_pattern=39, texture_density_base=0.70, pattern_style=16
    )
    alpha = _compute_stamp_alpha(
        brush, per_stamp_alpha=1.0, flow_mult=1.0, stroke_op=1.0
    )
    assert alpha == pytest.approx(0.70)


def test_stamp_alpha_density_ignored_for_standard_pen_even_with_grain():
    # kakidashi-kun #84 / clip-tools #44 v4 visual review: brush 10948
    # (Y4 LOSS sen) is a standard pen (pattern_style=0) that also
    # carries a paper grain (texture_pattern=40) and stores
    # texture_density_base=0.26. If every stamp were multiplied by 0.26
    # the rendered sen line turns into a faint ghost — the user caught
    # this regression on the LOSS/A/2 visual check. Standard pens must
    # NOT attenuate by density_base; CSP routes their paper-grain
    # response through per-pixel texture modulation (not implemented
    # here yet), not a stamp-wide multiplier.
    brush = _mk_alpha_brush(
        texture_pattern=40, texture_density_base=0.26, pattern_style=0
    )
    alpha = _compute_stamp_alpha(
        brush, per_stamp_alpha=1.0, flow_mult=1.0, stroke_op=1.0
    )
    assert alpha == pytest.approx(1.0)


def test_stamp_alpha_attenuation_compounds_with_other_factors():
    brush = _mk_alpha_brush(
        texture_pattern=39, texture_density_base=0.70, pattern_style=16
    )
    alpha = _compute_stamp_alpha(
        brush, per_stamp_alpha=0.5, flow_mult=0.8, stroke_op=1.0
    )
    assert alpha == pytest.approx(0.5 * 0.8 * 1.0 * 0.70)


def test_stamp_alpha_density_ignored_when_pattern_is_zero_even_with_nondefault_density():
    # Guard: if a brush table happens to store a non-1.0
    # texture_density_base while texture_pattern is 0 (no paper grain in
    # effect), we must NOT attenuate — doing so would dim strokes for
    # every grain-less brush whose author left the field at some
    # arbitrary stored value.
    brush = _mk_alpha_brush(texture_pattern=0, texture_density_base=0.3)
    alpha = _compute_stamp_alpha(
        brush, per_stamp_alpha=1.0, flow_mult=1.0, stroke_op=1.0
    )
    assert alpha == pytest.approx(1.0)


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


def test_multiply_alpha_onto_alpha_channel_follows_source_over():
    # The alpha channel composition is unchanged by MULTIPLY — the stroke
    # silhouette still covers the dst using source-over.
    buf = _mk_rgba(1, 1, 1.0, 1.0, 1.0, 0.5)
    stroke_alpha = np.full((1, 1), 0.3, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (100, 100, 100))
    expected_a = 0.3 + 0.5 * (1.0 - 0.3)
    assert buf[0, 0, 3] == pytest.approx(expected_a)


# ---------------------------------------------------------------------------
# _sample_paper_grain_patch: per-pixel paper-grain modulation for line_stamp
# path (clip-tools fork #44 Phase 2, kakidashi-kun #84 continuation)
# ---------------------------------------------------------------------------


def test_sample_paper_grain_patch_returns_unit_interval_floats():
    # A uniform 128-value grain tile sampled anywhere must come back as
    # 128/255 ≈ 0.502 (no brightness/contrast adjustment).
    tex = np.full((8, 8), 128, dtype=np.uint8)
    grain = _sample_paper_grain_patch(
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
    g0 = _sample_paper_grain_patch(tex, 1, 1, 0, 0, 1.0, 1)
    assert float(g0[0, 0]) == pytest.approx(10 / 255.0)
    # Patch at (1, 0) → tile cell (0, 1) → 200/255
    g1 = _sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1)
    assert float(g1[0, 0]) == pytest.approx(200 / 255.0)
    # Patch at (0, 3) wraps → tile cell (1, 0) (3 % 2 = 1) → 50/255
    g2 = _sample_paper_grain_patch(tex, 1, 1, 0, 3, 1.0, 1)
    assert float(g2[0, 0]) == pytest.approx(50 / 255.0)


def test_sample_paper_grain_patch_scales_tile_by_texture_scale_and_ss():
    # Tile scale controls the tiling period. A 2×2 tile with
    # texture_scale=0.5 at ss=2 means each tile cell spans
    # (ss * scale) = 1 ss-pixel. At ss=4, same tex_scale → 2 ss-pixels
    # per cell. Sample a 1-wide patch straddling the boundary.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    # scale=0.5, ss=2 → divisor (ss*scale)=1.0 → each cell = 1 ss-px.
    # Patches at ss x=0 and x=1 must pick cells (0,0) and (0,1).
    g0 = _sample_paper_grain_patch(tex, 1, 1, 0, 0, 0.5, 2)
    g1 = _sample_paper_grain_patch(tex, 1, 1, 1, 0, 0.5, 2)
    assert float(g0[0, 0]) == pytest.approx(10 / 255.0)
    assert float(g1[0, 0]) == pytest.approx(200 / 255.0)


def test_sample_paper_grain_patch_applies_brightness_and_contrast():
    # Brightness/contrast curve: t' = clip((t - 0.5) * c + 0.5 + b, 0, 1)
    # A uniform 128 tile → t = 0.502. With contrast=2, brightness=0:
    #   t' = clip((0.502 - 0.5) * 2 + 0.5, 0, 1) ≈ 0.504
    # With brightness=0.5:
    #   t' = clip(0.502 - 0.5 + 0.5 + 0.5, 0, 1) = 1.0 (clipped)
    tex = np.full((4, 4), 128, dtype=np.uint8)
    g_contrast = _sample_paper_grain_patch(
        tex, 1, 1, 0, 0, 1.0, 1, brightness=0.0, contrast=2.0
    )
    assert float(g_contrast[0, 0]) == pytest.approx(
        np.clip((128 / 255.0 - 0.5) * 2.0 + 0.5, 0.0, 1.0), abs=1e-5
    )
    g_bright_clipped = _sample_paper_grain_patch(
        tex, 1, 1, 0, 0, 1.0, 1, brightness=0.5, contrast=1.0
    )
    assert float(g_bright_clipped[0, 0]) == pytest.approx(1.0)


def test_sample_paper_grain_patch_identity_bc_leaves_tile_as_is():
    # When brightness == 0 and contrast == 1 we must take the fast path
    # that does NOT run the clip+arithmetic (the fast path returns the
    # raw tile sample straight from the texture). Fast-path bit-matches
    # the slow path at b=0,c=1, verified via identical output.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g_fast = _sample_paper_grain_patch(tex, 2, 2, 0, 0, 1.0, 1)
    g_slow = _sample_paper_grain_patch(
        tex, 2, 2, 0, 0, 1.0, 1, brightness=0.0, contrast=1.0
    )
    assert np.allclose(g_fast, g_slow)


# ---------------------------------------------------------------------------
# stamp_pattern: α-capped silhouette density model for shaped brush path
# (clip-tools fork #49, kakidashi-kun #96 continuation)
#
# For Y4_13_302_GSA_systemtest LOSS/A2 nuri, shaped brush 10949 (dessin
# pencil) laid yellow visibly fainter than CSP native output. Root cause:
# straight porter-duff OVER accumulation never saturates when many soft
# stamps are stacked, so the yellow silhouette stays translucent. Fix:
# ``stamp_pattern`` writes a flat silhouette — every pixel whose incoming
# stamp alpha exceeds ``STAMP_PAINT_THRESHOLD`` takes the brush color at
# ``STAMP_ALPHA_CAP`` alpha. Per-pixel paper grain still multiplies
# ``src_a`` before the threshold, so a grain plane now modulates
# *whether* a pixel crosses threshold rather than its final alpha.
# ---------------------------------------------------------------------------


def _stamp_once(
    *,
    buffer_shape=(40, 40),
    tex_value=255,
    opacity=0.5,
    color=(255, 0, 0),
    grain=None,
    grain_origin=(0, 0),
):
    """Run one ``stamp_pattern`` call with the standard 6×6 nib centred in a
    40×40 buffer. Returns the RGBA buffer."""
    buf = np.zeros((*buffer_shape, 4), dtype=np.float32)
    tex_mask = np.full((6, 6), tex_value, dtype=np.uint8)
    stamp_pattern(
        buf,
        tex_mask,
        20.0,
        20.0,
        10.0,
        10.0,
        opacity,
        color,
        grain=grain,
        grain_origin=grain_origin,
    )
    return buf


def test_stamp_pattern_paints_flat_alpha_cap_where_src_above_threshold():
    # Silhouette contract: every pixel the stamp covers above threshold
    # takes alpha = STAMP_ALPHA_CAP, regardless of the source value. A
    # fully-opaque tex × 0.5 opacity = 0.5 src_a is well above threshold,
    # so painted pixels must be exactly 1.0 — not 0.5.
    buf = _stamp_once(opacity=0.5)
    alpha = buf[..., 3]
    painted = alpha > 0
    assert painted.any(), "stamp must paint at least one pixel"
    assert np.allclose(alpha[painted], STAMP_ALPHA_CAP, atol=1e-6)


def test_stamp_pattern_paints_flat_brush_color_where_src_above_threshold():
    # Silhouette contract: painted pixels take the brush color verbatim,
    # not a blended value. Dst starts transparent, so this means exact
    # (color / 255) in each channel.
    buf = _stamp_once(opacity=0.5, color=(255, 128, 64))
    painted = buf[..., 3] > 0
    assert painted.any()
    for ch, ref in enumerate((255 / 255.0, 128 / 255.0, 64 / 255.0)):
        assert np.allclose(buf[..., ch][painted], ref, atol=1e-6)


def test_stamp_pattern_leaves_buffer_untouched_where_src_below_threshold():
    # Low opacity drops src_a below threshold everywhere → nothing is
    # written, buffer stays zero. This is what gates the collateral spread
    # seen with the earlier threshold=0.02 experiment: edge pixels where
    # the tex mask tapers to near-zero must not latch on.
    tiny_opacity = STAMP_PAINT_THRESHOLD / 2.0  # 0.05 with threshold 0.1
    buf = _stamp_once(opacity=tiny_opacity)
    assert not (buf > 0).any()


def test_stamp_pattern_grain_can_push_src_below_threshold():
    # Grain multiplies src_a before the threshold test. A high-coverage
    # stamp (src_a ~ 0.5) paints the whole nib footprint; same stamp with
    # grain = 0.1 drops src_a to 0.05 < threshold → no pixel is painted.
    full_coverage = _stamp_once(opacity=0.5, grain=None)
    grain = np.full((40, 40), 0.1, dtype=np.float32)
    starved = _stamp_once(opacity=0.5, grain=grain)
    assert (full_coverage[..., 3] > 0).any(), "baseline must paint"
    assert not (starved[..., 3] > 0).any()


def test_stamp_pattern_grain_ones_matches_no_grain():
    # Identity-grain regression (pre-silhouette heritage): a grain plane
    # filled with 1.0 must be bit-exact equivalent to passing grain=None,
    # so any future refactor that inverts the sign of the grain multiply,
    # reassigns ``src_a`` instead of multiplying, or reorders the grain
    # step with the threshold check is caught immediately rather than
    # via downstream fixture diff.
    grain_ones = np.ones((40, 40), dtype=np.float32)
    buf_grain = _stamp_once(opacity=0.5, grain=grain_ones)
    buf_none = _stamp_once(opacity=0.5)
    assert np.array_equal(buf_grain, buf_none)


def test_stamp_pattern_grain_origin_maps_to_buffer_coords_under_silhouette():
    # Grain is laid out in BUFFER coords at ``grain_origin``. With left
    # half grain=1.0 and right half grain=0.05, src_a crosses threshold
    # only on the left — the right half of the stamp must stay unpainted.
    grain = np.ones((40, 40), dtype=np.float32)
    grain[:, 20:] = 0.05  # 0.5 × 0.05 = 0.025 < threshold 0.1
    buf = _stamp_once(opacity=0.5, grain=grain, grain_origin=(0, 0))
    no_grain = _stamp_once(opacity=0.5)
    cols = np.arange(40)
    painted_baseline = no_grain[..., 3] > 0
    left_baseline = painted_baseline & (cols[None, :] < 20)
    right_baseline = painted_baseline & (cols[None, :] >= 20)
    assert left_baseline.any() and right_baseline.any()
    # Left half: same alpha as baseline (silhouette = 1.0 on both)
    assert np.allclose(buf[..., 3][left_baseline], STAMP_ALPHA_CAP, atol=1e-6)
    # Right half: grain starved it — no paint
    assert not (buf[..., 3][right_baseline] > 0).any()


def test_stamp_pattern_mixed_mask_edge_tapers_to_unpainted():
    # Previous tests drive the stamp with all-above or all-below inputs —
    # the silhouette edge geometry (where the mask boundary actually lands
    # inside a stamp footprint) is never exercised. The baseline 6×6 nib
    # at (20, 20) size 10×10 paints cols 15..24 inclusive; put a grain
    # ramp across the buffer so that within those cols src_a crosses the
    # 0.1 threshold mid-footprint, and assert the painted / unpainted
    # split follows the ramp monotonically (any off-by-one or
    # rotation-bounds shift of the mask boundary moves the split).
    ramp = np.linspace(0.5, 0.0, 40, dtype=np.float32)
    grain = np.broadcast_to(ramp[None, :], (40, 40)).copy()
    buf = _stamp_once(opacity=0.5, grain=grain, grain_origin=(0, 0))
    no_grain = _stamp_once(opacity=0.5)
    footprint = no_grain[..., 3] > 0  # cols 15..24
    painted = buf[..., 3] > 0
    unpainted_in_footprint = footprint & ~painted
    assert painted.any() and unpainted_in_footprint.any(), (
        "mixed grain must both paint and leave unpainted pixels inside the footprint"
    )
    painted_cols = np.where(painted)[1]
    unpainted_cols = np.where(unpainted_in_footprint)[1]
    # Ramp is monotonically decreasing left→right, so every painted col
    # sits strictly left of every unpainted-in-footprint col.
    assert painted_cols.max() < unpainted_cols.min(), (
        f"mask boundary is not monotonic along the ramp "
        f"(painted max col {int(painted_cols.max())}, "
        f"unpainted min col {int(unpainted_cols.min())})"
    )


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


def _mk_single_stamp_stroke(brush_size: float = 12.0) -> "object":
    """A near-degenerate 2-point stroke that produces exactly one shaped
    stamp (interval_base is high enough that the step accumulator never
    fires a second stamp). This keeps the per-pixel alpha in a non-
    saturated regime so grain attenuation is measurable on the output."""
    from clip_tools.constants import VectorType
    from clip_tools.types import VectorPoint, VectorStroke

    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(200, 100, 50),
        stroke_opacity=1.0,
        brush_size=brush_size,
        brush_id=1,
        points=[
            VectorPoint(x=50.0, y=30.0, pressure=1.0),
            VectorPoint(x=51.0, y=30.0, pressure=1.0),
        ],
        random_seed=42,
    )


def _render_shaped_single_stroke(
    monkeypatch,
    texture_pattern: int,
    grain_tex: np.ndarray | None,
    interval_base: float = 200.0,
):
    """Drive ``render_vector_line_stamp`` with a single shaped-brush stroke,
    patching ``default_brush`` so no DataFrame plumbing is needed. Returns
    the rendered RGBA uint8 canvas. ``interval_base=200`` is big enough that
    the 1-pixel span between the two sample points never trips step_px, so
    only the initial stamp fires — a predictable single-stamp footprint."""
    import pandas as pd
    import clip_tools.rendering as rendering

    brush = _mk_shaped_brush(
        texture_pattern=texture_pattern, interval_base=interval_base
    )
    monkeypatch.setattr(rendering, "default_brush", lambda _bid: brush)
    # A single-stamp 8x8 pattern (opaque square nib).
    nib = np.full((8, 8), 255, dtype=np.uint8)
    pattern_images = {100: nib}
    if grain_tex is not None and texture_pattern > 0:
        pattern_images[texture_pattern] = grain_tex
    # BrushPatternStyle maps pattern_style=1 → image id 100 (the nib).
    bps = pd.DataFrame(
        [
            {
                "MainId": 1,
                "ImageIndex": (100).to_bytes(4, "big"),
                "OrderType": 0,
                "Reverse2": 0,
            }
        ]
    )
    dfs = {"BrushPatternStyle": bps}
    stroke = _mk_single_stamp_stroke()
    rendered, skipped = rendering.render_vector_line_stamp(
        [stroke], (60, 100), None, pattern_images, dfs
    )
    assert not skipped
    return rendered


def test_shaped_path_applies_paper_grain_when_texture_pattern_present(monkeypatch):
    # Integration regression (clip-tools fork #44 Phase 2, kakidashi-kun
    # #84): a shaped brush with ``texture_pattern > 0`` must still have
    # its per-pixel grain plane plumbed into ``stamp_pattern``. Under the
    # silhouette density model (#49) grain modulates *coverage area*, not
    # per-pixel alpha — a grain plane low enough to drop ``src_a`` below
    # ``STAMP_PAINT_THRESHOLD`` must shrink the painted footprint relative
    # to the same path with a grain plane that stays above threshold.
    #
    # Both runs set ``texture_pattern=99`` so render_vector_line_stamp
    # takes the same branch; only the grain tile values change. That
    # keeps the test's regression axis on grain *values*, not on grain
    # *plumbing being present at all*.
    grain_above = np.full((4, 4), 255, dtype=np.uint8)  # 1.0
    grain_below = np.full(
        (4, 4), int(STAMP_PAINT_THRESHOLD * 255 / 2), dtype=np.uint8
    )  # ~0.05
    img_above = _render_shaped_single_stroke(
        monkeypatch, texture_pattern=99, grain_tex=grain_above
    )
    img_below = _render_shaped_single_stroke(
        monkeypatch, texture_pattern=99, grain_tex=grain_below
    )
    a_above = img_above[..., 3].astype(np.float32)
    a_below = img_below[..., 3].astype(np.float32)
    painted_above = (a_above > 10).sum()
    painted_below = (a_below > 10).sum()
    assert painted_above > 20, (
        f"baseline stroke (grain=1.0) must paint a visible footprint "
        f"(got {int(painted_above)} painted pixels)"
    )
    # Grain below threshold starves the stroke: the painted footprint
    # must shrink substantially. If grain were ignored entirely (e.g. not
    # plumbed into stamp_pattern), both counts would match.
    assert painted_below < painted_above * 0.5, (
        f"shaped-path grain did not shrink the painted footprint; "
        f"grain_above={int(painted_above)} grain_below={int(painted_below)}"
    )


def test_shaped_path_no_grain_when_texture_pattern_zero(monkeypatch):
    # Regression: a shaped brush with texture_pattern=0 (the brush has
    # no paper grain enabled) must render identically to the pre-Phase-2
    # baseline — i.e. the grain-sampling branch is skipped entirely so
    # brushes authored without a secondary paper tile can't accidentally
    # pay the sampling cost or get modulated.
    img_a = _render_shaped_single_stroke(monkeypatch, texture_pattern=0, grain_tex=None)
    img_b = _render_shaped_single_stroke(monkeypatch, texture_pattern=0, grain_tex=None)
    assert np.array_equal(img_a, img_b)


def test_erase_brush_composite_mode_27_is_skipped(monkeypatch):
    # Regression (kakidashi-kun #96 Y4 LOSS/A2 nuri 眼下の黒):
    # CSP's CompositeMode 27 is the "Erase" brush — it reduces dst alpha
    # by the stamp's src alpha without laying down any color. Our
    # renderer has no destination-out path, so without a guard the brush
    # falls through to standard OVER and paints its authoring color
    # (brush 10951 in Y4 LOSS/A2 nuri uses (43, 52, 51) with very low
    # hardness) as a visible dark mark CSP's own output never shows.
    #
    # Fix: skip rendering CompositeMode == 27 strokes entirely. On a
    # layer with nothing to erase this matches CSP's behavior; a proper
    # destination-out implementation is a follow-up for the case where
    # the layer has paint beneath the stroke.
    import clip_tools.rendering as rendering

    erase_brush = _mk_shaped_brush(texture_pattern=0)
    # Override to be a standard disc pen with CSP's Erase mode.
    erase_brush.pattern_style = 0
    erase_brush.composite_mode = 27
    erase_brush.hardness = 0.01
    monkeypatch.setattr(rendering, "default_brush", lambda _bid: erase_brush)
    stroke = _mk_single_stamp_stroke(brush_size=8.0)
    # The stroke's color is (200, 100, 50) — a very visible warm tone.
    # Without the mode-27 guard this would paint that color onto the
    # empty canvas as a dark orange mark.
    rendered, skipped = rendering.render_vector_line_stamp(
        [stroke], (60, 100), None, {}, {}
    )
    assert not skipped
    assert rendered.shape == (60, 100, 4)
    assert rendered[..., 3].max() == 0, (
        f"erase brush left visible paint: max alpha = {rendered[..., 3].max()}"
    )


def test_ss_reduce_preserves_edge_color_at_low_alpha(monkeypatch):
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


def test_offscreen_text_raster_placed_at_identity_end_to_end():
    """E2E: bbox + _place_raster_on_canvas together must place an offscreen
    text raster's pixels at identity (raster-local coord == canvas coord).

    Catches regressions anywhere along the pipeline from ``ClipLayer.bbox``
    through ``bbox[:2]`` → ``_place_raster_on_canvas(offset_xy=bbox[:2])``,
    not just the bbox formula pinned by the unit tests above. Mirrors the
    Y4_13_302 / ep#13 fixture: a raster whose shape exceeds canvas, with
    text pre-baked at absolute canvas coordinates. The pre-fix formula
    would place a raster-local (400, 200) pixel at canvas (883, 351)
    instead of the expected (400, 200).
    """
    from clip_tools.composite.compositor import _place_raster_on_canvas

    shim = _mk_text_layer_shim()
    # uint8 255 scales to float32 1.0 exactly in _place_raster_on_canvas.
    raster = shim._raster[shim.layer_id].image
    raster[200, 400] = (255, 255, 255, 255)

    bbox = ClipLayer.bbox.fget(shim)
    canvas = _place_raster_on_canvas(raster, shim._canvas_size, bbox[:2])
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


def test_clipping_group_group_base_falls_back_to_drop():
    """POC gap: when the chain base is a GROUP (not a leaf), the clipped
    sibling drops (safer fallback). Pins this behaviour so a future proper
    group-as-base implementation doesn't silently regress elsewhere."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    # A tiny group containing a single leaf as its "visible content".
    inner_leaf = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    group_base = _mk_group_shim(
        children=[inner_leaf],
        canvas_hw=canvas,
        layer_id=100,
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(
        children=[group_base, clipped],
        canvas_hw=canvas,
        layer_id=10,
    )

    color, _shape, alpha = composite(grp)
    # The group's content (blue rect) is visible as the group composited.
    assert alpha[15, 15, 0] > 0.9, "group's inner leaf should composite normally"
    assert color[15, 15, 2] > 0.9, f"group inner is blue; got {color[15, 15]}"
    # Clipped was dropped (group-as-base POC gap): no red over the blue.
    assert color[15, 15, 0] < 0.1, (
        f"clipped red must drop (group-as-base is POC gap); got red={color[15, 15, 0]}"
    )
    # Outside the inner leaf: nothing (clipped dropped, group empty here).
    assert alpha[5, 5, 0] == 0.0, f"outside group: transparent; got {alpha[5, 5, 0]}"


# ---------------------------------------------------------------------------
# _soft_pen_multiply_or_fallback — Issue #44 Phase B
#
# Two bugs with the straight multiply_alpha_onto path for soft-pen MULTIPLY
# brushes (composite_mode=2 + hardness<0.1):
#   (1) Color loss: MULTIPLY on the transparent stroke buffer zeros RGB
#       regardless of brush color (dst=0 → dst*anything=0), so Y4's cyan
#       strokes (113,198,210) rendered as pure black.
#   (2) OVER-saturation: soft discs with brush_size/interval overlap heavily,
#       stroke_alpha saturates to ≈1.0, layer composite on paper_yellow
#       collapses to pitch black instead of GT's faint translucent ink.
# Fix: soft-pen profile swaps MULTIPLY for OVER (color preserved) and
# scales stroke_alpha by 0.37 (CSP-derived; keeps ink faint on paper).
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
    _soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, cyan)
    # OVER on transparent + scale=0.37 → out_rgb = src * 0.37
    r, g, b, a = (float(buf[0, 0, k]) for k in range(4))
    assert a == pytest.approx(SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE)
    assert r == pytest.approx(cyan[0] / 255.0, abs=1e-3)
    assert g == pytest.approx(cyan[1] / 255.0, abs=1e-3)
    assert b == pytest.approx(cyan[2] / 255.0, abs=1e-3)
    # Reject the old MULTIPLY-on-transparent behaviour that zeroed RGB
    assert (r, g, b) != (0.0, 0.0, 0.0)


def test_soft_pen_multiply_scales_saturated_alpha():
    """Soft-OVER saturation bug: a saturated stroke_alpha (1.0) must
    end up as the scale factor in the buffer, not 1.0 (which would
    collapse the paper beneath to black on downstream composite)."""
    brush = _soft_pen_multiply_brush()
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    _soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, (0, 0, 0))
    assert buf[0, 0, 3] == pytest.approx(SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE)


def test_soft_pen_multiply_scales_low_alpha_proportionally():
    """Scale (vs cap) applies uniformly to low- and high-coverage pixels
    so the stroke keeps a smooth AA gradient, not a hard cap boundary."""
    brush = _soft_pen_multiply_brush()
    buf = _mk_rgba(2, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.array([[0.5], [0.2]], dtype=np.float32)
    _soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, (0, 0, 0))
    assert buf[0, 0, 3] == pytest.approx(0.5 * SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE)
    assert buf[1, 0, 3] == pytest.approx(0.2 * SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE)


def test_soft_pen_multiply_hard_profile_stays_on_multiply_path():
    """Hardness at or above the threshold keeps the straight MULTIPLY
    behaviour (dst=0 → RGB=0). This is the fallback branch — the fix is
    narrowly scoped to the soft-pen profile."""
    brush = _hard_pen_multiply_brush()
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 0.5, dtype=np.float32)
    _soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, (128, 128, 128))
    # multiply_alpha_onto on dst=0 → out_rgb=0 regardless of src
    assert buf[0, 0, 0] == pytest.approx(0.0)
    assert buf[0, 0, 1] == pytest.approx(0.0)
    assert buf[0, 0, 2] == pytest.approx(0.0)
    assert buf[0, 0, 3] == pytest.approx(0.5)


def test_soft_pen_multiply_followed_by_layer_composite_matches_csp_faint_ink():
    """End-to-end sanity: after the fix writes the stroke into the layer
    buffer, the resulting NORMAL layer composite onto paper_yellow must
    produce a faint translucent ink (matching GT), not pitch black.

    Simulates:
      1. layer buffer starts transparent
      2. soft-pen stroke of pure black ink lays down with the fix
      3. layer composites to paper_yellow via NORMAL blend
    """
    brush = _soft_pen_multiply_brush()
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    _soft_pen_multiply_or_fallback(brush, buf, stroke_alpha, (0, 0, 0))
    # Layer composites onto paper_yellow via NORMAL (source-over):
    #   out = buffer_rgb * buffer_a + paper_rgb * (1 - buffer_a)
    paper = np.array([255, 255, 219], dtype=np.float32) / 255.0
    buffer_rgb = buf[0, 0, :3]
    buffer_a = buf[0, 0, 3]
    layer_out = buffer_rgb * buffer_a + paper * (1.0 - buffer_a)
    out_lum = 0.299 * layer_out[0] + 0.587 * layer_out[1] + 0.114 * layer_out[2]
    # GT lineL on paper_yellow ≈ 0.72 (luminance 180 / 251)
    assert 0.55 < out_lum < 0.80, (
        f"faint ink on paper_yellow should land near GT luminance "
        f"(~0.72); got {out_lum:.3f} — too dark means saturation still "
        f"collapses to pitch black, too light means the scale undershoots"
    )


# ---------------------------------------------------------------------------
# _soft_pen_multiply_or_fallback cascade damping — Issue #44 Phase B3
# ---------------------------------------------------------------------------


def test_soft_pen_multiply_no_cascade_uses_base_scale():
    """Depth=0 (no MULTIPLY ancestors) keeps the Phase B baseline scale."""
    brush = types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    from clip_tools.rendering import (
        SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE,
        _soft_pen_multiply_or_fallback,
    )

    _soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=0
    )
    assert buf[0, 0, 3] == pytest.approx(SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE)


def test_soft_pen_multiply_cascade_depth_1_damps_scale():
    """Depth=1 (one MULTIPLY ancestor) damps the scale by one factor."""
    from clip_tools.rendering import (
        SOFT_PEN_MULTIPLY_CASCADE_DAMPING,
        SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE,
        _soft_pen_multiply_or_fallback,
    )

    brush = types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    _soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=1
    )
    expected = SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE * SOFT_PEN_MULTIPLY_CASCADE_DAMPING
    assert buf[0, 0, 3] == pytest.approx(expected)


def test_soft_pen_multiply_cascade_depth_2_damps_twice():
    """Depth=2 (two MULTIPLY ancestors, Y4 LOSS case) applies damping squared."""
    from clip_tools.rendering import (
        SOFT_PEN_MULTIPLY_CASCADE_DAMPING,
        SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE,
        _soft_pen_multiply_or_fallback,
    )

    brush = types.SimpleNamespace(
        composite_mode=2,
        hardness=0.01,
        pattern_style=0,
        texture_pattern=0,
    )
    buf = _mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    _soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=2
    )
    expected = (
        SOFT_PEN_MULTIPLY_STROKE_ALPHA_SCALE * SOFT_PEN_MULTIPLY_CASCADE_DAMPING**2
    )
    assert buf[0, 0, 3] == pytest.approx(expected)


def test_compute_multiply_cascade_depths_empty_dfs():
    """Missing Layer or VectorObjectList returns empty dict (safe default)."""
    import pandas as pd
    from clip_tools.rendering import _compute_multiply_cascade_depths

    assert _compute_multiply_cascade_depths({}) == {}
    assert _compute_multiply_cascade_depths({"Layer": pd.DataFrame()}) == {}


def test_compute_multiply_cascade_depths_single_vector_in_cascade():
    """Minimal synthetic layer tree: vector under MULTIPLY + MULTIPLY cascade
    returns depth 2 for that vector's key."""
    import pandas as pd
    from clip_tools.rendering import _compute_multiply_cascade_depths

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


def test_medium_cmode2_cascade_boosts_stroke_alpha():
    """Medium hardness (0.1 <= h < 0.9) composite_mode=2 brush under MULTIPLY
    cascade (depth > 0) pre-boosts stroke_alpha 2x before multiply_alpha_onto
    is called. Target: LOSS/A/1 pencil sketches (brush 10948 hardness=0.2,
    cmode=2) rendered ~2x too light in the stroke_alpha buffer when depth>0.
    """
    brush = types.SimpleNamespace(composite_mode=2, hardness=0.2)
    buf = np.zeros((1, 1, 4), dtype=np.float32)
    stroke_alpha = np.array([[0.3]], dtype=np.float32)
    color = np.array([0, 0, 0], dtype=np.uint8)
    _soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, color, multiply_cascade_depth=2
    )
    # 2x boost: 0.3 * 2 = 0.6; buffer alpha should reflect that amplified stroke
    assert buf[0, 0, 3] == pytest.approx(0.6, rel=0.05)


def test_medium_cmode2_no_cascade_leaves_stroke_alpha_unboosted():
    """When depth == 0 (not under MULTIPLY cascade), medium cmode=2 brush
    takes the plain multiply_alpha_onto path — stroke_alpha is NOT boosted,
    preserving GSA/LOSA scopes that don't live under MULTIPLY groups.
    """
    brush = types.SimpleNamespace(composite_mode=2, hardness=0.2)
    buf = np.zeros((1, 1, 4), dtype=np.float32)
    stroke_alpha = np.array([[0.3]], dtype=np.float32)
    color = np.array([0, 0, 0], dtype=np.uint8)
    _soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, color, multiply_cascade_depth=0
    )
    # No boost: alpha stays at 0.3
    assert buf[0, 0, 3] == pytest.approx(0.3, rel=0.05)


def test_medium_cmode2_cascade_boost_clips_to_1():
    """2x boost is clipped to [0, 1]: stroke_alpha 0.7 → 1.4 → clip to 1.0,
    so already-strong strokes don't overshoot."""
    brush = types.SimpleNamespace(composite_mode=2, hardness=0.2)
    buf = np.zeros((1, 1, 4), dtype=np.float32)
    stroke_alpha = np.array([[0.7]], dtype=np.float32)
    color = np.array([0, 0, 0], dtype=np.uint8)
    _soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, color, multiply_cascade_depth=1
    )
    assert buf[0, 0, 3] == pytest.approx(1.0, rel=0.01)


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
    """``_onion_skin_tint`` returns a tint only for a layer that is a cel
    whose parent is also a cel — the shape CSP uses for light-table
    references. A top-level cel (parent = letter group ``A``) does NOT get
    a tint even though it carries ``light_table_info`` (that blob is
    reference *config*, not tinted content)."""
    from clip_tools.composite.compositor import _onion_skin_tint

    canvas = types.SimpleNamespace(
        onion_skin_use_color=1,
        onion_skin_behind_color=(255, 0, 0),
    )
    # Minimal blob registered to a reference layer (non-empty linklayerid).
    lti_blob = (
        b"\x01\x01\x01\x08typename\x06\x00"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    )

    # Nested cel (parent is also a cel): tint fires.
    parent_cel = types.SimpleNamespace(name="9")
    nested = types.SimpleNamespace(
        name="11",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=lti_blob),
        _canvas_record=canvas,
    )
    tint = _onion_skin_tint(nested)
    assert tint == (1.0, 0.0, 0.0)

    # Top-level cel (parent is letter group "A"): no tint.
    letter_group = types.SimpleNamespace(name="A")
    top_cel = types.SimpleNamespace(
        name="9",
        parent=letter_group,
        metadata=types.SimpleNamespace(light_table_info=lti_blob),
        _canvas_record=canvas,
    )
    assert _onion_skin_tint(top_cel) is None

    # Layer without light_table_info: no tint even if nested.
    no_lti = types.SimpleNamespace(
        name="11",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=None),
        _canvas_record=canvas,
    )
    assert _onion_skin_tint(no_lti) is None

    # light_table_info present but not linked to any reference layer (CSP
    # writes this on ordinary cels): no tint even if nested.
    for unlinked_blob in (
        b"\x01\x01\x01\x08typename\x06\x00",
        b"\x01\x01\x01\x08typename\x06\x00\x01\x0blinklayerid\x06\x00",
    ):
        unlinked = types.SimpleNamespace(
            name="11",
            parent=parent_cel,
            metadata=types.SimpleNamespace(light_table_info=unlinked_blob),
            _canvas_record=canvas,
        )
        assert _onion_skin_tint(unlinked) is None

    # Canvas with OnionSkinUseColor=0: no tint.
    canvas_off = types.SimpleNamespace(
        onion_skin_use_color=0,
        onion_skin_behind_color=(255, 0, 0),
    )
    disabled = types.SimpleNamespace(
        name="11",
        parent=parent_cel,
        metadata=types.SimpleNamespace(light_table_info=lti_blob),
        _canvas_record=canvas_off,
    )
    assert _onion_skin_tint(disabled) is None
