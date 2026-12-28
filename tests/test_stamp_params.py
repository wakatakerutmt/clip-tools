"""Per-stamp parameters: pressure flow, stamp size and alpha, MULTIPLY stamps."""

from __future__ import annotations

import types

import numpy as np
import pytest

from clip_tools.stamp import (
    compute_stamp_alpha,
    compute_stamp_dimensions,
    compute_stamp_size,
    has_implicit_pressure_flow,
    multiply_alpha_onto,
)
from clip_tools.structs.blob_parsers import (
    BrushEffector,
    EffectorPressure,
    EffectorSmooth,
    EffectorVelocity,
)
from tests.builders import mk_rgba

# ---------------------------------------------------------------------------
# has_implicit_pressure_flow: CSP FlowEffector flags=0x01 interpretation
# ---------------------------------------------------------------------------


def _mk_brush(flow_effector):
    """Minimal BrushStyle-ish shim exposing the single field the helper reads."""
    return types.SimpleNamespace(flow_effector=flow_effector)


def test_implicit_pressure_flow_detected_when_flags_bit0_only():
    # A downstream line brush's actual FlowEffector: 4-byte blob 00 00 00 01. parsed to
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
    # A downstream shaped hatching brush's actual params —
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
    # brush.texture_scale is CSP's
    # secondary canvas-grain tile scale, not a per-stamp nib scale. The
    # old code path multiplied it into the stamp size, which collapsed
    # strokes for brushes whose author had tuned down the canvas grain
    # — most severely a brush with texture_scale=0.25 (a LOSS
    # line) whose 2.4 px stamps dropped to 0.6 px (sub-pixel, zeroed by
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
# (clip-tools fork #44, line-layer over-darkness)
# ---------------------------------------------------------------------------


def test_multiply_alpha_onto_full_cover_dark_src_darkens_bright_dst():
    # Full-opacity MULTIPLY of dark (0.1,0.1,0.1) onto bright (1.0,1.0,1.0)
    # gives the dark color (equivalent to replacing when alpha=1 and dst=white).
    buf = mk_rgba(1, 1, 1.0, 1.0, 1.0, 1.0)
    stroke_alpha = np.ones((1, 1), dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (26, 26, 26))  # 0.102 normalized
    assert buf[0, 0, 0] == pytest.approx(26 / 255.0, abs=1e-3)
    assert buf[0, 0, 1] == pytest.approx(26 / 255.0, abs=1e-3)
    assert buf[0, 0, 2] == pytest.approx(26 / 255.0, abs=1e-3)


def test_multiply_alpha_onto_zero_alpha_is_identity():
    # With stroke_alpha=0, the buffer must be unchanged — any color.
    buf = mk_rgba(1, 1, 0.5, 0.6, 0.7, 1.0)
    stroke_alpha = np.zeros((1, 1), dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (0, 0, 0))
    assert buf[0, 0, 0] == pytest.approx(0.5)
    assert buf[0, 0, 1] == pytest.approx(0.6)
    assert buf[0, 0, 2] == pytest.approx(0.7)


def test_multiply_alpha_onto_half_cover_half_darkens():
    # Half-opacity MULTIPLY of half-brightness onto bright dst:
    # out = dst * (1 - 0.5 * (1 - 0.5)) = 1.0 * 0.75 = 0.75
    buf = mk_rgba(1, 1, 1.0, 1.0, 1.0, 1.0)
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
    buf = mk_rgba(1, 1, 1.0, 1.0, 1.0, 1.0)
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
    buf = mk_rgba(2, 2, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((2, 2), 0.6, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (229, 129, 76))
    assert buf[..., :3] == pytest.approx(
        np.broadcast_to(np.array([229, 129, 76]) / 255.0, (2, 2, 3)), abs=1e-6
    )
    assert buf[..., 3] == pytest.approx(0.6)


def test_multiply_alpha_onto_alpha_channel_follows_source_over():
    # The alpha channel composition is unchanged by MULTIPLY — the stroke
    # silhouette still covers the dst using source-over.
    buf = mk_rgba(1, 1, 1.0, 1.0, 1.0, 0.5)
    stroke_alpha = np.full((1, 1), 0.3, dtype=np.float32)
    multiply_alpha_onto(buf, stroke_alpha, (100, 100, 100))
    expected_a = 0.3 + 0.5 * (1.0 - 0.3)
    assert buf[0, 0, 3] == pytest.approx(expected_a)
