"""Closed vector strokes: header flag 0x100.

CSP marks a closed path with bit 0x100 in the per-stroke header u32 that
follows the control-point count (0x2081 on an open stroke, 0x2181 on a
closed one). A closed stroke runs on from its last point back to its
first, so the gap between them is inked.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from clip_tools.constants import VectorType
from clip_tools.rendering import sample_curve_points
from clip_tools.structs.vector import STROKE_CLOSED_FLAG, parse_vector_binary

from test_vector_header import stroke_blob

SQUARE = ((10.0, 10.0, 1.0), (50.0, 10.0, 1.0), (50.0, 50.0, 1.0), (10.0, 50.0, 1.0))


def test_closed_flag_is_read_from_the_stroke_header():
    open_, closed = parse_vector_binary(
        stroke_blob(88, points=SQUARE, flags=0x2081)
        + stroke_blob(88, points=SQUARE, flags=0x2081 | STROKE_CLOSED_FLAG)
    )
    assert not open_.closed
    assert closed.closed


def closing_gap_samples(samples):
    """Samples near the left edge x=10, between the last and first point
    (the spline bulges a few pixels on this sparse square)."""
    return [s for s in samples if abs(s.x - 10.0) < 5.0 and 15.0 < s.y < 45.0]


def test_closed_stroke_samples_run_back_to_the_first_point():
    pts = parse_vector_binary(stroke_blob(88, points=SQUARE))[0].points
    open_ = sample_curve_points(pts, VectorType.STANDARD, aa_on=False)
    closed = sample_curve_points(pts, VectorType.STANDARD, aa_on=False, closed=True)

    assert closing_gap_samples(open_) == []
    gap = closing_gap_samples(closed)
    assert len(gap) > 20
    # The closing segment ends where the stroke began.
    assert np.hypot(closed[-1].x - closed[0].x, closed[-1].y - closed[0].y) < 1.0


def test_closing_segment_blends_pressure_from_last_to_first_point():
    pts = parse_vector_binary(
        stroke_blob(
            88, points=((10.0, 10.0, 0.2), (50.0, 10.0, 0.5), (50.0, 50.0, 0.8))
        )
    )[0].points
    closed = sample_curve_points(pts, VectorType.STANDARD, aa_on=False, closed=True)
    tail = [s for s in closed if s.segment == 2]
    assert abs(tail[0].pressure - 0.8) < 1e-6
    assert abs(tail[-1].pressure - 0.2) < 1e-6


def test_closed_stroke_renders_ink_across_the_gap(monkeypatch):
    from test_erase_stroke import PEN, make_stroke, render

    # A "U" open at the top: start (20, 10), end (80, 10).
    u = ((20.0, 10.0), (20.0, 50.0), (80.0, 50.0), (80.0, 10.0))
    open_ = make_stroke(PEN, u, 4.0)
    closed = dataclasses.replace(open_, closed=True)

    # Column x=50 above the U's bottom: crossed only by the segment from
    # the end back to the start (the spline bows it a few pixels upward).
    gap = (slice(0, 25), 50, 3)
    assert render(monkeypatch, [open_])[gap].max() == 0
    assert render(monkeypatch, [closed])[gap].max() > 200
