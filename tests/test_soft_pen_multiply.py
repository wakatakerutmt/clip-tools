"""Soft MULTIPLY pens and their cascade damping."""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from clip_tools.stamp import (
    SOFT_PEN_MULTIPLY_HARDNESS_THRESHOLD,
    soft_pen_multiply_or_fallback,
)
from tests.builders import mk_rgba

# ---------------------------------------------------------------------------
# soft_pen_multiply_or_fallback — Issue #44 Phase B
#
# Two bugs with the straight multiply_alpha_onto path for soft-pen MULTIPLY
# brushes (composite_mode=2 + hardness<0.1):
#   (1) Color loss: MULTIPLY on the transparent stroke buffer zeros RGB
#       regardless of brush color (dst=0 → dst*anything=0), so cyan
#       strokes (113,198,210) rendered as pure black.
#   (2) OVER-saturation: soft discs with brush_size/interval overlap heavily,
#       stroke_alpha saturates to ≈1.0, layer composite on a paper layer
#       collapses to pitch black instead of GT's faint translucent ink.
# Fix: soft-pen profile swaps MULTIPLY for OVER (color preserved); (2) is
# fixed at the source — these pens keep the MAX of their stamps within a
# stroke (``is_soft_multiply_pen``), so the stroke alpha is not rescaled.
# ---------------------------------------------------------------------------


def _soft_pen_multiply_brush() -> object:
    """A downstream GSA line soft-pen profile."""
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
    buf = mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)  # fully transparent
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
    buf = mk_rgba(2, 1, 0.0, 0.0, 0.0, 0.0)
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
    buf2 = mk_rgba(1, 1, 0.5, 0.5, 0.5, 1.0)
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
    buf = mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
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
    buf = mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=1
    )
    expected = SOFT_PEN_MULTIPLY_CASCADE_DAMPING
    assert buf[0, 0, 3] == pytest.approx(expected)


def test_soft_pen_multiply_cascade_depth_2_damps_twice():
    """Depth=2 (two MULTIPLY ancestors, as under LOSS/A) applies damping squared."""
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
    buf = mk_rgba(1, 1, 0.0, 0.0, 0.0, 0.0)
    stroke_alpha = np.full((1, 1), 1.0, dtype=np.float32)
    soft_pen_multiply_or_fallback(
        brush, buf, stroke_alpha, (0, 0, 0), multiply_cascade_depth=2
    )
    expected = SOFT_PEN_MULTIPLY_CASCADE_DAMPING**2
    assert buf[0, 0, 3] == pytest.approx(expected)


def test_compute_multiply_cascade_depths_empty_dfs():
    """Missing Layer or VectorObjectList returns empty dict (safe default)."""
    from clip_tools.vector_layers import _compute_multiply_cascade_depths

    assert _compute_multiply_cascade_depths({}) == {}
    assert _compute_multiply_cascade_depths({"Layer": pd.DataFrame()}) == {}


def test_compute_multiply_cascade_depths_single_vector_in_cascade():
    """Minimal synthetic layer tree: vector under MULTIPLY + MULTIPLY cascade
    returns depth 2 for that vector's key."""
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
