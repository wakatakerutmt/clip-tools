"""Pressure-driven stamp size / opacity for line-stamp vector strokes.

Two CSP behaviours, both measured against CSP's own renders of strokes whose
pressure was overwritten in the .clip:

1. Per-control lock_size: ``size`` already holds the evaluated size-effector
   output and replaces it. It used to be multiplied in a second time, so a
   locked control with size 0.3 drew a 0.09× stamp and the line vanished.
2. A brush whose OpacityEffector has an explicit pressure curve drives
   per-stamp opacity with that curve in place of the implicit linear
   pressure-flow modulation (``alpha *= pressure``). Applying the implicit
   factor instead rendered ~2.4× too much ink at mid pressures.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from clip_tools.brush_dynamics import CurvePoint
from clip_tools.constants import VectorType
from clip_tools.rendering import (
    default_brush,
    render_vector_line_stamp,
)
from clip_tools.stamp import (
    has_pressure_opacity_curve,
    pressure_alpha_factor,
    sample_size_factor,
)
from clip_tools.structs.blob_parsers import BrushEffector, EffectorPressure
from clip_tools.types import VectorPoint, VectorSample, VectorStroke

LOCK_SIZE = 0x1000
# Opacity curve: (0,0) → (0.8, 0.2) → (1,1); clearly different from y = x.
CURVES = {7: [(0.0, 0.0), (0.8, 0.2), (1.0, 1.0)]}


def brush_with(**kw):
    return dataclasses.replace(default_brush(1), **kw)


OPACITY_CURVE = BrushEffector(
    flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=7)
)
IMPLICIT_FLOW = BrushEffector(flags=0x1)


def test_sample_size_factor_ignores_size_on_locked_samples():
    assert (
        sample_size_factor(
            VectorSample(x=0, y=0, pressure=1, size=0.3, flags=LOCK_SIZE)
        )
        == 1.0
    )
    assert sample_size_factor(VectorSample(x=0, y=0, pressure=1, size=1.1)) == 1.1


def test_has_pressure_opacity_curve():
    assert has_pressure_opacity_curve(brush_with(opacity_effector=OPACITY_CURVE))
    assert not has_pressure_opacity_curve(brush_with(opacity_effector=IMPLICIT_FLOW))
    assert not has_pressure_opacity_curve(brush_with(opacity_effector=None))


@pytest.mark.parametrize("p", [0.3, 0.6, 0.9])
def test_pressure_alpha_factor_prefers_opacity_curve(p):
    cp = CurvePoint(pressure=p)
    curved = brush_with(opacity_effector=OPACITY_CURVE, flow_effector=IMPLICIT_FLOW)
    from clip_tools.brush_dynamics import eval_curve_graph

    expected = eval_curve_graph(CURVES[7], p)
    assert pressure_alpha_factor(curved, cp, CURVES, True) == pytest.approx(expected)
    assert expected != pytest.approx(p)  # the curve really differs from implicit
    # No opacity curve: implicit linear pressure, or nothing.
    plain = brush_with(flow_effector=IMPLICIT_FLOW)
    assert pressure_alpha_factor(plain, cp, CURVES, True) == p
    assert pressure_alpha_factor(plain, cp, CURVES, False) == 1.0


def line_stroke(size: float, flags: int) -> VectorStroke:
    pts = [
        VectorPoint(x=float(x), y=20.0, pressure=1.0, size=size, flags=flags)
        for x in (10, 30, 50, 70, 90)
    ]
    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(0, 0, 0),
        stroke_opacity=1.0,
        brush_size=12.0,
        brush_id=1,
        points=pts,
    )


def ink(stroke: VectorStroke) -> float:
    rendered, skipped = render_vector_line_stamp([stroke], (40, 100), None, {}, {})
    assert not skipped
    return float(rendered[..., 3].astype(np.float64).sum())


def test_locked_size_scales_stamp_once():
    """A locked control with size s draws the same line as an unlocked
    control whose effector output is s — width ∝ s, not s²."""
    full = ink(line_stroke(1.0, 0))
    half_locked = ink(line_stroke(0.5, LOCK_SIZE))
    half_unlocked = ink(line_stroke(0.5, 0))  # size multiplier × 1.0 effector
    assert half_locked == pytest.approx(half_unlocked, rel=0.02)
    # ~0.5 nominally; CSP draws thin hard lines with proportionally less
    # ink (``hard_disc_render_diameter``), which lands it near 0.4. A
    # double-applied size would give 0.25.
    assert 0.33 < half_locked / full < 0.6


def test_render_uses_opacity_curve_instead_of_implicit_pressure(monkeypatch):
    """End to end through render_vector_line_stamp: at pressure 0.4 the
    implicit factor is 0.4 (overlapping stamps build a solid line), while
    the brush's opacity curve maps 0.4 to ~0.01 — the rendered line must
    follow the curve and come out nearly empty."""
    import struct

    import pandas as pd

    import clip_tools.rendering as R

    pts = [(0.0, 0.0), (0.8, 0.02), (1.0, 1.0)]
    graph = pd.DataFrame(
        [
            {
                "_PW_ID": 1,
                "MainId": 7,
                "CanvasId": 1,
                "NextIndex": 0,
                "ControlNumber": len(pts),
                "ControlDataSize": 16,
                "ControlPoints": b"".join(struct.pack(">dd", x, y) for x, y in pts),
            }
        ]
    )

    def ink_with(brush) -> float:
        monkeypatch.setattr(R, "default_brush", lambda bid: brush)
        s = line_stroke(1.0, 0)
        for p in s.points:
            p.pressure = 0.4
        rendered, _ = render_vector_line_stamp(
            [s], (40, 100), None, {}, {"BrushEffectorGraphData": graph}
        )
        return float(rendered[..., 3].astype(np.float64).sum())

    implicit = ink_with(brush_with(flow_effector=IMPLICIT_FLOW))
    curved = ink_with(
        brush_with(flow_effector=IMPLICIT_FLOW, opacity_effector=OPACITY_CURVE)
    )
    assert implicit > 0
    assert curved < implicit * 0.3
