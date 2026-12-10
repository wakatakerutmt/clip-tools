"""Per-stamp brush parameter modulation.

Implements the three pieces needed to turn a base brush parameter (e.g.
``BrushSize = 10.0``) into a per-stamp effected value:

1. ``eval_curve_graph(points, x)`` — evaluate a control polyline at
   ``x ∈ [0, 1]`` as CSP does: a clamped uniform quadratic B-spline over
   the control points (n=2 → linear, n=3 → one quadratic Bezier).
2. ``apply_effector(eff, base, curve_point, rng_state, curves)`` — chain
   the five modulators in flag-bit order: Pressure → Velocity → Smooth →
   Random → Tilt. Each contributes a multiplier.
3. ``MsvcRandom`` — the standard Microsoft Visual C++ ``rand()`` LCG used
   for per-stamp randomization.

The renderer assembles ``CurvePoint`` instances per polyline sample
(pressure / velocity / smooth / tilt all in [0, 1]) and calls
``apply_effector`` for each base parameter (size, flow, rotation, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from clip_tools.structs.blob_parsers import BrushEffector


# ---------------------------------------------------------------------------
# Per-stamp curve-point: aggregated input axes for the effector chain
# ---------------------------------------------------------------------------


@dataclass
class CurvePoint:
    """Input axes for the effector chain at one polyline sample.

    All fields are [0, 1] by convention (the effector chain assumes this).
    Renderers map raw pen state into this normalized form.
    """

    pressure: float = 1.0
    velocity: float = 0.0
    smooth: float = 0.0
    tilt: float = 0.0


# ---------------------------------------------------------------------------
# Curve graph evaluator (BrushEffectorGraphData.control_points → output)
# ---------------------------------------------------------------------------


def eval_curve_graph(points: List[Tuple[float, float]], x: float) -> float:
    """Evaluate a brush-settings effector curve at input ``x``.

    CSP draws the curve as a clamped, uniform quadratic B-spline whose
    control polygon is the stored points (sorted by x): it starts at the
    first point, ends at the last, and between them only touches the
    midpoints of the inner control-polygon edges, so it does not pass
    through the interior points. Equivalently, a chain of quadratic
    Beziers ``(start, P[j+1], end)`` where ``start``/``end`` are the
    first/last point or the midpoint of the neighbouring edge. Two points
    reduce to a straight line, three points to a single quadratic Bezier.

    Measured, not guessed: synthetic files whose size/opacity curves were
    rewritten (3-, 4- and 5-point shapes) and whose pressure was pinned
    per file were converted by CSP; the effective curve value recovered
    from each render matched this model to within 0.02, against 0.05-0.1
    for linear interpolation, cubic/natural splines and Bezier-through-
    points. ``x`` outside ``[P[0].x, P[-1].x]`` clamps to the end values;
    fewer than two points evaluate to 0.0.
    """
    n = len(points)
    if n < 2:
        return 0.0
    pts = sorted(points, key=lambda p: p[0])
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    if n == 2:
        (x0, y0), (x1, y1) = pts
        return y0 + (x - x0) * (y1 - y0) / (x1 - x0)

    for j in range(n - 2):
        c = pts[j + 1]
        s = pts[0] if j == 0 else curve_midpoint(pts[j], c)
        e = pts[-1] if j == n - 3 else curve_midpoint(c, pts[j + 2])
        if x <= e[0]:
            break
    t = solve_quadratic_bezier_t(s[0], c[0], e[0], x)
    u = 1.0 - t
    return u * u * s[1] + 2.0 * u * t * c[1] + t * t * e[1]


def curve_midpoint(
    p: Tuple[float, float], q: Tuple[float, float]
) -> Tuple[float, float]:
    return ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)


def solve_quadratic_bezier_t(s: float, c: float, e: float, x: float) -> float:
    """``t`` in [0, 1] with ``(1-t)^2 s + 2t(1-t) c + t^2 e == x``.

    Monotone in ``t`` because ``s <= c <= e`` (sorted control points).
    """
    a = s - 2.0 * c + e
    b = 2.0 * (c - s)
    k = s - x
    if abs(a) < 1e-12:
        t = -k / b if b != 0.0 else 0.0
    else:
        disc = max(b * b - 4.0 * a * k, 0.0)
        # Numerically stable root of a t^2 + b t + k = 0 lying in [0, 1].
        t = (2.0 * -k) / (b + disc**0.5) if b + disc**0.5 != 0.0 else 0.0
    return min(1.0, max(0.0, t))


# ---------------------------------------------------------------------------
# MSVC LCG random — per-stamp RNG used by the renderer
# ---------------------------------------------------------------------------


class MsvcRandom:
    """The Microsoft Visual C++ ``rand()`` linear-congruential generator.

    Used for per-stamp randomization (rotation jitter, Random-flag effector
    modulation, …). State is a 32-bit unsigned integer; each call to
    ``next15`` advances it by ``state = state * 0x41C64E6D + 0x12D687``
    and returns ``(state >> 16) & 0x7FFF`` (a 15-bit value, like
    ``rand()``).
    """

    __slots__ = ("state",)
    MULTIPLIER = 0x41C64E6D
    INCREMENT = 0x12D687
    MASK_32 = 0xFFFFFFFF
    MASK_15 = 0x7FFF

    def __init__(self, seed: int = 0) -> None:
        self.state = seed & self.MASK_32

    def next15(self) -> int:
        """Advance and return a 15-bit pseudorandom integer in [0, 0x7FFF]."""
        self.state = (self.state * self.MULTIPLIER + self.INCREMENT) & self.MASK_32
        return (self.state >> 16) & self.MASK_15

    def next_unit(self) -> float:
        """Pseudorandom float in [0, 1)."""
        return self.next15() / 32768.0


# ---------------------------------------------------------------------------
# Effector chain
# ---------------------------------------------------------------------------


def apply_effector(
    eff: Optional[BrushEffector],
    base: float,
    cp: CurvePoint,
    curves: Optional[Dict[int, List[Tuple[float, float]]]] = None,
    rng: Optional[MsvcRandom] = None,
    use_random: bool = False,
) -> float:
    """Apply the effector chain to a base parameter value.

    Each enabled modulator multiplies the running ``out`` by its factor.
    Disabled (``None``) modulators are skipped. ``curves`` maps a curve id
    (foreign key into ``BrushEffectorGraphData.MainId``) to its decoded
    ``control_points`` list; missing IDs fall back to identity linear
    ``[(0,0), (1,1)]``.

    ``use_random`` gates the Random modulator. The line-stamp size and
    flow paths run with ``use_random=False`` (the random flag bit is
    ignored for those parameters); spray / ribbon paths set it to True.
    The ``rng`` is consumed only when ``use_random`` is True AND the
    Random flag is set.
    """
    if eff is None:
        return base
    out = base

    if eff.pressure is not None:
        cid = eff.pressure.curve_id
        pts = (curves or {}).get(cid, [(0.0, 0.0), (1.0, 1.0)])
        cy = eval_curve_graph(pts, cp.pressure)
        out *= cy * (1.0 - eff.pressure.min) + eff.pressure.min

    if eff.velocity is not None:
        cid = eff.velocity.curve_id
        pts = (curves or {}).get(cid, [(0.0, 0.0), (1.0, 1.0)])
        cy = eval_curve_graph(pts, cp.velocity)
        out *= cy * (eff.velocity.max - eff.velocity.min) + eff.velocity.min

    if eff.smooth is not None:
        out *= (1.0 - cp.smooth) * (1.0 - eff.smooth.min) + eff.smooth.min

    if use_random and eff.random is not None and rng is not None:
        r = rng.next_unit()
        out *= r * (1.0 - eff.random.min) + eff.random.min

    if eff.tilt is not None:
        out *= cp.tilt * (1.0 - eff.tilt.min) + eff.tilt.min

    return out


def build_effector_curves(
    effector_graph_records,
) -> Dict[int, List[Tuple[float, float]]]:
    """Materialize a `{MainId: control_points}` map from a list of
    `BrushEffectorGraphDataRecord`. Pass directly to `apply_effector`.
    """
    return {r.main_id: list(r.control_points) for r in effector_graph_records}
