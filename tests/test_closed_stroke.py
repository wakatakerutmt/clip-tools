"""Closed vector strokes: header flag 0x100.

CSP marks a closed path with bit 0x100 in the per-stroke header u32 that
follows the control-point count (0x2081 on an open stroke, 0x2181 on a
closed one). A closed stroke runs on from its last point back to its
first, so the gap between them is inked.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from clip_tools import stamp
from clip_tools.constants import VectorType
from clip_tools.stroke_path import sample_curve_points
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


def test_closing_segment_is_skipped_when_the_ends_already_meet():
    pts = parse_vector_binary(stroke_blob(88, points=SQUARE + (SQUARE[0],)))[0].points
    open_ = sample_curve_points(pts, VectorType.STANDARD, aa_on=False)
    closed = sample_curve_points(pts, VectorType.STANDARD, aa_on=False, closed=True)
    assert len(closed) == len(open_)


def test_closing_segment_of_a_curve_stroke_is_straight():
    # The first point's handle sits far off; the closing segment ignores it.
    pts = parse_vector_binary(stroke_blob(88, VectorType.CURVE, points=SQUARE))[
        0
    ].points
    pts[0] = dataclasses.replace(pts[0], curve=(500.0, 500.0))
    closed = sample_curve_points(pts, VectorType.CURVE, aa_on=False, closed=True)
    closing = [s for s in closed if s.segment == len(pts) - 1]
    assert max(abs(s.x - 10.0) for s in closing) < 1.0


def test_phased_stamps_of_a_closed_stroke_do_not_double_up():
    from test_csp_stroke_model import points_at

    import clip_tools.rendering as R

    # An "L": (10,30) -> (30,30) -> (30,50), closed back to (10,30).
    pts = points_at([10, 30], phases=[0.0, 0.0]) + [
        dataclasses.replace(points_at([30], y=50.0)[0])
    ]
    samples = sample_curve_points(pts, VectorType.STANDARD, closed=True)
    xy = [
        (round(s.x, 6), round(s.y, 6))
        for s, _ in stamp.phased_stamp_samples(samples, pts, closed=True)
    ]
    assert len(xy) == len(set(xy))


def test_fallback_rasterizer_closes_the_stroke():
    from clip_tools.structs.vector import rasterize_polylines
    from test_erase_stroke import PEN, make_stroke

    u = ((20.0, 10.0), (20.0, 50.0), (80.0, 50.0), (80.0, 10.0))
    st = dataclasses.replace(make_stroke(PEN, u, 4.0), closed=True)
    out = rasterize_polylines([st], (60, 100), None)
    assert out[10, 50, 3] > 0
    assert (
        rasterize_polylines([dataclasses.replace(st, closed=False)], (60, 100), None)[
            10, 50, 3
        ]
        == 0
    )
