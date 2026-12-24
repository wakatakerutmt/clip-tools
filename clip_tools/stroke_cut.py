"""Stroke ends CSP has cut flat (vector eraser, line split): finding the
cut, where its corners settle, and clipping the drawn stamps to it. Pure
geometry on ``VectorPoint``: no brush state."""

from __future__ import annotations

import dataclasses
import math
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from clip_tools.types import VectorPoint


# Point flags of a stroke end that CSP has cut flat (vector eraser, line
# split): 0x10 on a first point / 0x20 on a last point marks it as the
# end of a cut; 0x40 on the point next to it marks that point as carrying
# the offset to a corner of the cut. See ``split_cut_ends``.
CUT_START_FLAG = 0x10
CUT_END_FLAG = 0x20
CUT_OUTLINE_FLAG = 0x40


class CutEdge(NamedTuple):
    """The flat end of a cut stroke: its corners, in canvas pixels of the
    stored points (without the stamps' sub-pixel offset)."""

    a: Tuple[float, float]
    b: Tuple[float, float]
    at_start: bool
    # A point on the side the stroke keeps; set by ``settle_cut_edges``
    # unless the cut itself fixes it.
    inside: Optional[Tuple[float, float]] = None
    # The path end was moved onto the edge's middle (``split_cut_ends``),
    # rather than left on the stored end point.
    moved: bool = True

    @property
    def length(self) -> float:
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])

    @property
    def middle(self) -> Tuple[float, float]:
        return (self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2


def is_cut_outline_point(c: VectorPoint) -> bool:
    """Whether ``c``, the point next to a cut end, records the cut's
    outline (see ``split_cut_ends``)."""
    return bool(c.flags & CUT_OUTLINE_FLAG and c.stroke_opacity > 0)


def fade_square_cut_ends(points: List[VectorPoint]) -> List[VectorPoint]:
    """``points`` with flow 0 at each cut end that has no outline point.

    CSP draws such a square cut end with no ink: the ink fades out over
    the segment that reaches it, as if the end point stored flow 0. A
    two-point piece cut square at both ends draws nothing, and a longer
    piece between two such cuts stays faint (measured on synthetic
    strokes exported by CSP).
    """
    if len(points) < 2:
        return points
    pts = points
    for i, j, flag in ((0, 1, CUT_START_FLAG), (-1, -2, CUT_END_FLAG)):
        if points[i].flags & flag and not is_cut_outline_point(points[j]):
            if pts is points:
                pts = list(points)
            pts[i] = dataclasses.replace(points[i], flow=0.0)
    return pts


def split_cut_ends(
    points: List[VectorPoint], width: float
) -> Tuple[List[VectorPoint], List[CutEdge]]:
    """The path and flat edges of a stroke's cut ends.

    CSP stores a cut end in one of three ways:

    - The point next to the end is flagged ``CUT_OUTLINE_FLAG``: the
      centerline stops there, its ``stroke_opacity`` times
      (``outline_dx``, ``outline_dy``) reaches one corner of the flat
      end, and the end point (``CUT_START_FLAG`` / ``CUT_END_FLAG``) is
      the other corner. Drawn as a path point, that corner bent the
      stroke sideways into a round blob CSP does not draw; the path now
      ends on the edge's middle instead.
    - A 3-point stroke cut at both ends, its middle point flagged
      ``CUT_OUTLINE_FLAG``: a sliver between two cuts that meet at the
      offset corner. Each end point is the other corner of its cut, and
      the sliver keeps the side of its middle point.
    - No outline point: the end point lies on the centerline, and the
      cut runs square across the drawn path there, ``width`` long. Its
      ink also fades out (``fade_square_cut_ends``).

    ``points`` itself is returned when the stroke has no cut end.
    """
    n = len(points)
    if n < 2:
        return points, []
    start = bool(points[0].flags & CUT_START_FLAG)
    end = bool(points[-1].flags & CUT_END_FLAG)
    if not (start or end):
        return points, []

    def offset_corner(c: VectorPoint) -> Tuple[float, float]:
        return (
            c.x + c.stroke_opacity * c.outline_dx,
            c.y + c.stroke_opacity * c.outline_dy,
        )

    def middle_point(c: VectorPoint, e: CutEdge) -> VectorPoint:
        # A straight segment between the middle and ``c``: a CURVE handle
        # shapes the segment leaving its point, so the start's middle
        # takes none, and ``c`` loses its own at the end.
        return dataclasses.replace(c, x=e.middle[0], y=e.middle[1], curve=None)

    # Assumed: a 3-point stroke cut at both ends with an outlined middle is
    # always a sliver, as every one looked at in the fixtures was; one
    # outlined cut and one square cut on 3 points has not been seen.
    if n == 3 and start and end and is_cut_outline_point(points[1]):
        c = points[1]
        a = offset_corner(c)
        inside = (c.x, c.y)
        e0 = CutEdge(a, (points[0].x, points[0].y), True, inside)
        e2 = CutEdge(a, (points[2].x, points[2].y), False, inside)
        straight = dataclasses.replace(c, curve=None)
        return [middle_point(c, e0), straight, middle_point(c, e2)], [e0, e2]

    pts = list(points)
    edges: List[CutEdge] = []
    for at_start, cut in ((True, start), (False, end)):
        if not cut:
            continue
        i, j = (0, 1) if at_start else (-1, -2)
        corner, c = points[i], points[j]
        if is_cut_outline_point(c):
            e = CutEdge(offset_corner(c), (corner.x, corner.y), at_start)
            edges.append(e)
            # The middle takes the corner's place, and its flow: ``c`` is
            # the other end of a two-point stroke, faded if cut square.
            pts[i] = dataclasses.replace(middle_point(c, e), flow=corner.flow)
            if not at_start:
                pts[j] = dataclasses.replace(c, curve=None)
            continue
        if width <= 0:
            continue
        # Square across the drawn path's end: ``settle_cut_edges`` turns
        # this ``width``-long edge to the path's direction there.
        edges.append(
            CutEdge(
                (corner.x, corner.y - width / 2),
                (corner.x, corner.y + width / 2),
                at_start,
                moved=False,
            )
        )
    if not edges:
        return points, []
    return pts, edges


def settle_cut_edges(
    edges: List[CutEdge], xs: np.ndarray, ys: np.ndarray, half_width: float
) -> List[CutEdge]:
    """Keep the edges the drawn path (``xs``, ``ys``) can be cut along.

    The path is in the edges' coordinates (without the samples' sub-pixel
    offset); ``half_width`` bounds half the stroke's width anywhere along
    it. A square edge is turned to the path's direction at its end.

    An edge is dropped (that end is drawn round instead) when no path
    point stands clear of the edge's line, so the side to keep is
    unknown, or when the stroke comes back near its own end: cutting
    would cut that other pass too. Kept edges get their ``inside``.
    """
    kept: List[CutEdge] = []
    for e in edges:
        length = e.length
        if length < 1e-6:
            continue
        if e.inside is not None:
            kept.append(e)
            continue
        px, py = (xs, ys) if e.at_start else (xs[::-1], ys[::-1])
        arc = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))))
        if not e.moved:
            back = min(int(np.searchsorted(arc, 2.0)), len(px) - 1)
            ux, uy = px[0] - px[back], py[0] - py[back]
            dist = math.hypot(ux, uy)
            if dist < 1e-6:
                continue
            hx, hy = -uy / dist * length / 2, ux / dist * length / 2
            corner = e.middle
            e = e._replace(
                a=(corner[0] + hx, corner[1] + hy), b=(corner[0] - hx, corner[1] - hy)
            )
        nx, ny = (e.b[1] - e.a[1]) / length, -(e.b[0] - e.a[0]) / length
        clear = np.nonzero(
            np.abs((px - e.a[0]) * nx + (py - e.a[1]) * ny) > length / 2
        )[0]
        if not len(clear):
            continue
        # Another pass of the stroke reaches ``half_width`` beyond its
        # centerline, into the cut zone of 1.5 lengths around the middle.
        # Along the path, the stroke itself leaves that reach after 1.5
        # times it.
        reach = 1.5 * length + half_width
        far = arc > 1.5 * reach
        mx, my = e.middle
        if np.any(np.hypot(px[far] - mx, py[far] - my) < reach):
            continue
        kept.append(e._replace(inside=(float(px[clear[0]]), float(py[clear[0]]))))
    return kept


def drop_cut_middles(
    points: List[VectorPoint], edges: List[CutEdge], kept: List[CutEdge]
) -> List[VectorPoint]:
    """The path of ``split_cut_ends`` without the middles of the edges
    ``settle_cut_edges`` dropped: those ends stop at the centerline."""
    dropped = {e.at_start for e in edges if e.moved} - {e.at_start for e in kept}
    lo = 1 if True in dropped else 0
    hi = len(points) - 1 if False in dropped else len(points)
    return points[lo:hi]


def clip_to_cut_edges(
    stroke_alpha: np.ndarray,
    origin: Tuple[int, int],
    ss: int,
    edges: List[CutEdge],
    offset: Tuple[float, float],
    anti_alias: bool,
) -> None:
    """Cut ``stroke_alpha`` flat along each cut edge, near that edge only.

    Pixels within 1.5 edge lengths of the edge's middle and beyond its
    line are cleared (fading over one supersampled pixel when
    ``anti_alias``); farther parts of the stroke may lie beyond the line
    and keep their alpha. ``offset`` is the shift, in canvas pixels, the
    stamps were placed with.
    """
    h, w = stroke_alpha.shape
    ox, oy = origin
    for e in edges:
        length = e.length
        nx, ny = (e.b[1] - e.a[1]) / length, -(e.b[0] - e.a[0]) / length
        kx, ky = e.inside
        if (kx - e.a[0]) * nx + (ky - e.a[1]) * ny < 0:
            nx, ny = -nx, -ny
        ax, ay = (e.a[0] + offset[0]) * ss, (e.a[1] + offset[1]) * ss
        mx = (e.middle[0] + offset[0]) * ss
        my = (e.middle[1] + offset[1]) * ss
        r = 1.5 * length * ss
        x0 = max(0, int(math.floor(mx - r)) - ox)
        x1 = min(w, int(math.ceil(mx + r)) + 1 - ox)
        y0 = max(0, int(math.floor(my - r)) - oy)
        y1 = min(h, int(math.ceil(my + r)) + 1 - oy)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = (np.arange(x0, x1, dtype=np.float32) + ox + 0.5)[None, :]
        ys = (np.arange(y0, y1, dtype=np.float32) + oy + 0.5)[:, None]
        d = (xs - ax) * nx + (ys - ay) * ny
        keep = np.clip(d + 0.5, 0.0, 1.0) if anti_alias else (d >= 0).astype(np.float32)
        near = (xs - mx) ** 2 + (ys - my) ** 2 < r * r
        stroke_alpha[y0:y1, x0:x1] *= np.where(near, keep, 1.0)
