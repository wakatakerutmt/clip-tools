"""The path a vector stroke follows: CSP's curve between stored points
(standard spline or quadratic Bezier) sampled into ``VectorSample`` objects, and
interpolation between samples. Pure geometry: no brush state."""

from __future__ import annotations

import dataclasses
from typing import List, Tuple

import numpy as np

from clip_tools.constants import VectorType
from clip_tools.types import VectorPoint, VectorSample


CLIP_SUBPIXEL_OFFSET_AA_ON = (-0.001, -0.001)
CLIP_SUBPIXEL_OFFSET_AA_OFF = (-0.001, -0.001)
"""Sub-pixel offsets applied to vertex coordinates before rasterization.

Both are essentially zero: a tiny nudge avoids exact-boundary numerical
edge cases while preserving sub-pixel precision on stroke edges. AA-off
was (0.499, -0.501), a half-pixel shift in x that no CSP render supported:
on a red pen layer of hard anti-aliasing-off discs, CSP's pixels sat where
the unshifted strokes fall (mean difference 0.05 against 0.17 shifted,
with ``stamp.alias_off_edges``)."""


def standard_spline_point(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    p4: Tuple[float, float],
    p5: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    """One point on the STANDARD vector spline's segment from p2 → p3.

    6-point local interpolating spline with piecewise-quadratic basis
    weights split at t = 0.5. Interpolates p2 at t=0 and p3 at t=1; the
    outer four points only shape the curve. Divisor 99 normalizes the
    weight sum.
    """
    if t >= 0.5:
        w0 = 2 * t * t - 6 * t + 4
        w1 = -16 * t * t + 44 * t - 28
        w2 = 96 * t * t - 260 * t + 164
        w3 = -164 * t * t + 328 * t - 65
        w4 = 96 * t * t - 124 * t + 28
        w5 = -14 * t * t + 18 * t - 4
    else:
        w0 = -14 * t * t + 10 * t
        w1 = 96 * t * t - 68 * t
        w2 = -164 * t * t + 99
        w3 = 96 * t * t + 68 * t
        w4 = -16 * t * t - 12 * t
        w5 = 2 * t * t + 2 * t
    inv = 1.0 / 99.0
    x = (
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0] + w4 * p4[0] + w5 * p5[0]
    ) * inv
    y = (
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1] + w4 * p4[1] + w5 * p5[1]
    ) * inv
    return x, y


CORNER_POINT_FLAG = 0x1
"""A point flag that marks a corner: CSP's line turns sharply there, so the
spline on either side does not reach past it. A line drawn as one stroke
with corners overshot each corner by up to 45 px when the window ran past
it, and matched CSP's export once it stopped there."""


STANDARD_WINDOW_REACH = 3.0
"""How far, in lengths of the segment being drawn, each outer point of the
STANDARD window may lie from its neighbour. The outer weights are small
but negative, so a point far past a short segment pulled the curve back
past its end: a 34 px segment next to a 730 px one hooked 49 px behind
the stroke's first point, where CSP's line starts at the point. Moving
such points in along the same direction removes the hook; 2-4 matched
CSP's export equally well, and 1 bent ordinary pen strokes away from it."""


def standard_window(
    pts: List[VectorPoint], i: int
) -> Tuple[
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
]:
    """6-point window for the segment from pts[i] → pts[i+1].

    Endpoints are duplicated when the window walks off either end of the
    polyline (the only convention compatible with the formula's
    "interpolates p2 and p3" behavior), or past a corner point
    (``CORNER_POINT_FLAG``) on either side of the segment. Outer points
    further than ``STANDARD_WINDOW_REACH`` segment lengths from their
    neighbour are moved in toward it.
    """
    n = len(pts)
    lo = next((j for j in range(i, -1, -1) if pts[j].flags & CORNER_POINT_FLAG), 0)
    hi = next((j for j in range(i + 1, n) if pts[j].flags & CORNER_POINT_FLAG), n - 1)
    p = lambda j: (pts[max(lo, min(hi, j))].x, pts[max(lo, min(hi, j))].y)
    p0, p1, p2, p3, p4, p5 = p(i - 2), p(i - 1), p(i), p(i + 1), p(i + 2), p(i + 3)
    reach = STANDARD_WINDOW_REACH * float(np.hypot(p3[0] - p2[0], p3[1] - p2[1]))
    p1 = _within(p2, p1, reach)
    p0 = _within(p1, p0, reach)
    p4 = _within(p3, p4, reach)
    p5 = _within(p4, p5, reach)
    return p0, p1, p2, p3, p4, p5


def _within(
    anchor: Tuple[float, float], point: Tuple[float, float], reach: float
) -> Tuple[float, float]:
    """``point`` moved toward ``anchor`` until it is at most ``reach`` away."""
    d = float(np.hypot(point[0] - anchor[0], point[1] - anchor[1]))
    if d <= reach:
        return point
    f = reach / d
    return (
        anchor[0] + (point[0] - anchor[0]) * f,
        anchor[1] + (point[1] - anchor[1]) * f,
    )


def quadratic_bezier_point(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    u = 1.0 - t
    return (
        u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
        u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1],
    )


def sample_curve_points(
    pts: List[VectorPoint],
    vtype: VectorType,
    aa_on: bool = True,
    closed: bool = False,
) -> List[VectorSample]:
    """Walk a parsed stroke's points and return densely-interpolated samples.

    Applies the sub-pixel offset used by CLIP's vector-fill rasterizer.

    - STANDARD: 6-point local piecewise-quadratic spline (see
      `standard_spline_point`).
    - CURVE: quadratic Bezier chain. A point's "curve" handle shapes the
      segment leaving it: control[i] → control[i+1] uses
      `(control[i], control[i].curve, control[i+1])`. The handles lie
      between the two points, and CSP's lines follow this reading (the
      last point's handle shapes no segment).
    - BEZIER: should be a cubic Bezier chain, but the parser currently
      captures handles only at controls i=1, i=N-2, i=N-1 (over-fit to
      3-/4-control samples). Until handle parsing is generalized for 5+
      control strokes, fall back to the STANDARD spline so paths still
      come out smooth.

    ``closed`` (a stroke with the header flag ``STROKE_CLOSED_FLAG``) adds
    one more segment, from the last point back to the first, unless they
    already coincide. On a CURVE stroke that segment is straight: no
    fixture has a closed CURVE stroke to show whether CSP uses the last
    point's handle for it.
    """
    dx, dy = CLIP_SUBPIXEL_OFFSET_AA_ON if aa_on else CLIP_SUBPIXEL_OFFSET_AA_OFF
    out: List[VectorSample] = []
    if len(pts) < 2:
        return out

    use_spline = vtype in (VectorType.STANDARD, VectorType.BEZIER)
    if closed and (pts[-1].x, pts[-1].y) != (pts[0].x, pts[0].y):
        # A wrap-around spline window matched CSP no better than this.
        pts = [*pts[:-1], dataclasses.replace(pts[-1], curve=None), pts[0]]

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg_len = max(1, int(np.hypot(p1.x - p0.x, p1.y - p0.y)))
        n = max(2, seg_len)

        window = standard_window(pts, i) if use_spline else None

        for s in range(n):
            t = s / (n - 1)
            if vtype == VectorType.CURVE and p0.curve is not None:
                x, y = quadratic_bezier_point((p0.x, p0.y), p0.curve, (p1.x, p1.y), t)
            elif window is not None:
                x, y = standard_spline_point(*window, t)
            else:
                x = p0.x + t * (p1.x - p0.x)
                y = p0.y + t * (p1.y - p0.y)
            press = p0.pressure + t * (p1.pressure - p0.pressure)
            vel = p0.velocity + t * (p1.velocity - p0.velocity)
            smo = p0.smooth + t * (p1.smooth - p0.smooth)
            tx = p0.tilt_x + t * (p1.tilt_x - p0.tilt_x)
            ang = lerp_angle_deg(p0.angle_deg, p1.angle_deg, t)
            sz = p0.size + t * (p1.size - p0.size)
            fl = p0.flow + t * (p1.flow - p0.flow)
            sop = p0.stroke_opacity + t * (p1.stroke_opacity - p0.stroke_opacity)
            # Lock bits: take the endpoint's flags directly when sampled
            # near it (lock bits don't lerp — an interior sample with a
            # locked endpoint inherits that endpoint's literal value
            # downstream).
            flags = p0.flags if t < 0.5 else p1.flags
            out.append(
                VectorSample(
                    x=x + dx,
                    y=y + dy,
                    pressure=press,
                    velocity=vel,
                    smooth=smo,
                    tilt_x=tx,
                    angle_deg=ang,
                    size=sz,
                    flow=fl,
                    stroke_opacity=sop,
                    flags=flags,
                    segment=i,
                )
            )
    return out


def lerp_angle_deg(a: float, b: float, t: float) -> float:
    """Interpolate an angle along the shorter arc (359° → 1° passes 0°)."""
    return a + t * ((b - a + 180.0) % 360.0 - 180.0)


def lerp_sample(a: VectorSample, b: VectorSample, t: float) -> VectorSample:
    """Sample at fraction ``t`` of the way from ``a`` to ``b``."""
    u = 1.0 - t
    return VectorSample(
        x=a.x * u + b.x * t,
        y=a.y * u + b.y * t,
        pressure=a.pressure * u + b.pressure * t,
        velocity=a.velocity * u + b.velocity * t,
        smooth=a.smooth * u + b.smooth * t,
        tilt_x=a.tilt_x * u + b.tilt_x * t,
        angle_deg=lerp_angle_deg(a.angle_deg, b.angle_deg, t),
        size=a.size * u + b.size * t,
        flow=a.flow * u + b.flow * t,
        stroke_opacity=a.stroke_opacity * u + b.stroke_opacity * t,
        flags=b.flags if t >= 0.5 else a.flags,
        segment=a.segment,
    )
