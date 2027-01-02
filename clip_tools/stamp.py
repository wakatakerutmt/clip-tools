"""One stamp of a vector stroke: its size and alpha (with the pressure and
effector factors), its rotation, the disc and pattern tips (float and q15),
the paper grain under it, how many stamps a stroke places, and how a
stroke's alpha is composited onto the buffer (over, multiply, erase).

Split out of ``rendering.py`` (ADR 0087 of the downstream project); the
stroke loop that calls these stays in ``rendering.render_vector_line_stamp``.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from clip_tools._extensions import missing_extension_message
from clip_tools.brush_dynamics import CurvePoint, apply_effector
from clip_tools.structs.blob_parsers import BrushEffector
from clip_tools.stroke_path import lerp_sample
from clip_tools.types import BrushStyle, VectorPoint, VectorSample

# Required Cython kernel (see ``rendering``): the Porter-Duff alpha-over of a
# stroke's accumulated alpha plane onto the supersampled buffer.
try:
    from clip_tools._rendering_fast import (
        composite_alpha_onto as _composite_alpha_onto_fast,
    )
except ImportError as e:
    raise ImportError(missing_extension_message("clip_tools._rendering_fast", e)) from e


# -----------------------------------------------------------------------------
# Stamp primitives
# -----------------------------------------------------------------------------


def disc_alpha_into(
    alpha_buf: np.ndarray,
    cx: float,
    cy: float,
    radius_x: float,
    radius_y: float,
    hardness: float,
    rotation_rad: float,
    opacity: float,
    accumulate: bool = False,
    cap: float = 1.0,
    cut: Optional[Tuple[np.ndarray, float]] = None,
) -> Optional[Tuple[slice, slice]]:
    """Accumulate an analytic elliptical soft stamp into an alpha buffer using
    MAX (not over-composite), or with ``accumulate`` toward ``cap``. Returns
    the (rows, columns) box it wrote, or None when the stamp is off the buffer.

    Separate x/y radii + rotation support chisel / brush-tip brushes where
    ``ThicknessBase`` is an aspect ratio (short-axis / long-axis) and
    ``RotationBase`` sets the ellipse orientation. For round brushes, pass
    ``radius_x == radius_y`` and ``rotation_rad = 0``.

    Within a single stroke, stamps merge via MAX so overlapping AA bands
    aren't over-composited into each other (would cause periodic beading).
    """
    rx = max(0.5, radius_x)
    ry = max(0.5, radius_y)
    outer = max(rx, ry) + 2  # AA bleed + rotation slack
    x0 = int(np.floor(cx - outer))
    y0 = int(np.floor(cy - outer))
    x1 = int(np.ceil(cx + outer))
    y1 = int(np.ceil(cy + outer))
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(alpha_buf.shape[1], x1)
    dy1 = min(alpha_buf.shape[0], y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return None
    # World-coords relative to stamp center.
    yy = np.arange(dy0, dy1) + 0.5 - cy
    xx = np.arange(dx0, dx1) + 0.5 - cx
    if rx == ry:
        # Circular stamp — rotation preserves distance, so skip the matrix
        # multiply. This is the common hot path (round pens): avoiding the
        # four broadcast ops that build ``lx`` and ``ly`` saves ~10-20 µs
        # per call before the rest of the kernel runs.
        dist = np.sqrt(xx[None, :] ** 2 + yy[:, None] ** 2)
        if hardness >= 1.0:
            src_a = np.clip(rx + 0.5 - dist, 0.0, 1.0) * opacity
        else:
            inner_r = max(0.0, hardness) * rx
            src_a = (
                np.where(
                    dist <= inner_r,
                    1.0,
                    np.clip((rx - dist) / max(1e-3, rx - inner_r), 0, 1),
                )
                * opacity
            ).astype(np.float32)
    else:
        # Elliptical stamp. Rotate into ellipse-local frame and use
        # normalized ellipse distance (=1 on the boundary). AA band width =
        # 1 normalized unit / min(rx, ry), so it corresponds to ~1 pixel
        # along the ellipse's shorter axis.
        cos_r = float(np.cos(rotation_rad))
        sin_r = float(np.sin(rotation_rad))
        lx = xx[None, :] * cos_r + yy[:, None] * sin_r
        ly = -xx[None, :] * sin_r + yy[:, None] * cos_r
        norm_dist = np.sqrt((lx / rx) ** 2 + (ly / ry) ** 2)
        aa_half = 0.5 / min(rx, ry)
        if hardness >= 1.0:
            src_a = (
                np.clip((1.0 + aa_half - norm_dist) / (2 * aa_half), 0.0, 1.0) * opacity
            )
        else:
            inner = max(0.0, hardness)
            src_a = (
                np.where(
                    norm_dist <= inner,
                    1.0,
                    np.clip((1.0 - norm_dist) / max(1e-3, 1.0 - inner), 0, 1),
                )
                * opacity
            ).astype(np.float32)
    if cut is not None:
        # The stamp loses ``k × plane`` before it is laid (``STAMP_SUBTRACT_GAIN``).
        plane, k = cut
        src_a = np.maximum(src_a - k * plane[dy0:dy1, dx0:dx1], 0.0).astype(np.float32)
    region = alpha_buf[dy0:dy1, dx0:dx1]
    if accumulate:
        # Each stamp moves the region toward ``cap`` at rate ``src_a``
        # (coverage × flow); ``cap == 1`` is Porter-Duff OVER.
        region[...] = np.where(region < cap, region + src_a * (cap - region), region)
    else:
        # Hard brushes: overlapping stamps form a single silhouette via MAX
        # (avoids per-stamp AA boundaries in the interior).
        np.maximum(region, src_a, out=region)
    return slice(dy0, dy1), slice(dx0, dx1)


def compute_stamp_dimensions(
    brush: BrushStyle, brush_size: float, ss: int
) -> Tuple[float, float]:
    """Compute the per-stamp (x_axis, y_axis) tip diameters in supersampled px.

    - **Disc brushes** (``pattern_style == 0``): an ellipse whose local x
      axis is ``brush_size`` and whose local y axis is ``brush_size ×
      ThicknessBase`` (the thickness effector scales it further per stamp,
      see ``render_vector_line_stamp``). Re-converting straight lines in CSP
      with ThicknessBase 0.4 measured 0.38× the round tip's extent across y
      and 1.0× across x; a thickness of 2.5 measured 2.47× and 1.06×.

    - **Shaped / pattern-based** (``pattern_style > 0``): ``brush_size * ss``
      on both axes here. ``ThicknessBase`` squashes only the image's width,
      per stamp (see ``pattern_alpha_into``): CSP draws a 0.01-thickness
      hatching brush as an upright sliver, as wide as the brush across a
      horizontal line and about 1.5 px across a vertical one.
    """
    stamp_x = brush_size * ss
    if brush.pattern_style > 0:
        return stamp_x, stamp_x
    return stamp_x, stamp_x * brush.thickness_base


def compute_stamp_size(
    brush: BrushStyle,
    effective_size: float,
    size_mult: float,
    sample_size: float,
    shaped_scale: float,
) -> float:
    """Final per-stamp long axis for the rasterizer's draw loop.

    Factors:
    - ``effective_size``: brush-level stamp long axis from
      ``compute_stamp_dimensions``.
    - ``size_mult``: per-sample size-effector output or the ``lock_size``
      override value.
    - ``sample_size``: the sample's recorded size.
    - ``shaped_scale``: per-stroke shaped-brush scale constant.

    ``brush.texture_scale`` is deliberately NOT a factor here. It is CSP's
    *secondary canvas-grain tile* scale — the rate at which the paper
    texture tiles across the canvas, applied inside this same renderer
    when the secondary grain is composited (see the
    ``secondary_tex is not None`` branch). Historically it was multiplied
    into stamp size as if it were a nib scale, which collapsed the
    rendered stroke for any brush that the artist had tuned down the
    canvas grain on:

    - Shaped hatching brushes with ``texture_scale=0.28`` had their 6px
      stamp drop to ~1.7px (a LOSS paint layer's over-collapse
      masked by compensating errors).
    - A standard pen whose brush carried any canvas texture (e.g. one with
      ``texture_scale=0.25``) had 2.4px stamps drop to 0.6px
      sub-pixel, which the supersample reduce then zeroed — the line
      disappeared entirely from the rendered output.

    The ``brush`` argument stays in the signature so regression tests
    can assert this invariant by varying ``texture_scale``.
    """
    del brush  # texture_scale deliberately not consumed; see docstring.
    return effective_size * size_mult * sample_size * shaped_scale


def compute_stamp_alpha(
    per_stamp_alpha: float,
    flow_mult: float,
    stroke_op: float,
) -> float:
    """Final per-stamp opacity of a disc stamp.

    ``per_stamp_alpha`` is the brush's ``flow_base``, ``flow_mult`` the
    per-sample flow-effector output (or the ``lock_flow`` override), and
    ``stroke_op`` the stroke's overall opacity. The paper texture
    (``texture_density_base``) is applied to the finished stroke alpha, not
    per stamp.
    """
    return per_stamp_alpha * flow_mult * stroke_op


# Rows per pass of the rotated grain lookup: bounds its float64 / int64
# temporaries on a canvas-sized supersampled bbox.
_GRAIN_ROTATE_ROWS = 256


def paper_grain_texels(
    tile: np.ndarray,
    bbox_h: int,
    bbox_w: int,
    bbox_x0_ss: int,
    bbox_y0_ss: int,
    scale: float,
    ss: int,
    origin: Tuple[int, int] = (0, 0),
    rotate_deg: float = 0.0,
) -> np.ndarray:
    """The ``tile`` texels under a ``(bbox_h, bbox_w)`` box of ss pixels.

    The tile repeats from ``origin`` (canvas pixels) at ``scale`` canvas
    pixels per texel, turned by ``rotate_deg`` about ``origin``; see
    ``sample_paper_grain_patch``. Unrotated tiles keep the separable
    lookup.
    """
    th, tw = tile.shape
    ox, oy = origin
    ys = np.arange(bbox_y0_ss, bbox_y0_ss + bbox_h) / ss - oy
    xs = np.arange(bbox_x0_ss, bbox_x0_ss + bbox_w) / ss - ox
    if rotate_deg % 360.0 == 0.0:
        v_idx = np.floor(ys / scale).astype(np.int64) % th
        u_idx = np.floor(xs / scale).astype(np.int64) % tw
        return tile[v_idx[:, None], u_idx[None, :]]
    theta = np.deg2rad(rotate_deg)
    c, s = np.cos(theta), np.sin(theta)
    out = np.empty((bbox_h, bbox_w), dtype=tile.dtype)
    x = xs[None, :]
    for r0 in range(0, bbox_h, _GRAIN_ROTATE_ROWS):
        y = ys[r0 : r0 + _GRAIN_ROTATE_ROWS, None]
        u_idx = np.floor((c * x + s * y) / scale).astype(np.int64) % tw
        v_idx = np.floor((c * y - s * x) / scale).astype(np.int64) % th
        out[r0 : r0 + _GRAIN_ROTATE_ROWS] = tile[v_idx, u_idx]
    return out


def sample_paper_grain_patch(
    texture: np.ndarray,
    bbox_h: int,
    bbox_w: int,
    bbox_x0_ss: int,
    bbox_y0_ss: int,
    texture_scale: float,
    ss: int,
    brightness: float = 0.0,
    contrast: float = 1.0,
    block_average: bool = False,
    origin: Tuple[int, int] = (0, 0),
    rotate_deg: float = 0.0,
) -> np.ndarray:
    """Sample a paper-grain texture at canvas coordinates for a stroke bbox.

    Returns a ``(bbox_h, bbox_w)`` float32 array in ``[0, 1]``: the
    per-pixel multiplier to apply to the stroke's alpha plane before
    compositing. Reads the same texels as the spray path
    (``paper_grain_texels``) but on a stroke-local bbox (so vector-heavy
    files do not pay for the full-canvas grain each stroke).

    The tile is addressed in **absolute canvas ss coords** (not bbox-
    local), so the grain pattern stays aligned across overlapping
    strokes exactly as CSP does — two neighbouring strokes see the
    same grain where they share pixels.

    Brightness / contrast are preprocessed as
    ``t' = clip((t - 0.5) * contrast + 0.5 + brightness, 0, 1)``
    as in the spray path (and the CSP brush authoring UI's
    TextureBrightness / TextureContrast sliders). Both default to
    identity when the brush has no explicit values.

    The tile is anchored at ``origin``, the stroke layer's offset in canvas
    pixels, and turned by ``rotate_deg`` (``TextureRotate``) about it: CSP
    keeps the grain fixed to a vector layer when the layer is moved, and
    rotates it with the brush's texture angle. Fitted on CSP renders of
    moved and unmoved layers whose brushes carry 0.4-39 degrees of
    TextureRotate (rotating about the canvas origin or centre, or before
    the shift, matched worse).
    """
    scale = max(0.001, texture_scale)
    tile = texture
    k = int(round(1.0 / scale))
    if block_average and scale < 1.0 and abs(k * scale - 1.0) < 1e-6:
        # A shrunk tile averages each k × k block of texels (CSP's subtract
        # texture at scale 0.25 follows the block means, not single texels).
        th, tw = texture.shape
        if th % k == 0 and tw % k == 0:
            tile = texture.reshape(th // k, k, tw // k, k).mean(axis=(1, 3))
            scale = 1.0
    grain = (
        paper_grain_texels(
            tile, bbox_h, bbox_w, bbox_x0_ss, bbox_y0_ss, scale, ss, origin, rotate_deg
        ).astype(np.float32)
        / 255.0
    )
    if brightness != 0.0 or contrast != 1.0:
        grain = np.clip((grain - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    return grain


def has_implicit_pressure_flow(brush: BrushStyle) -> bool:
    """Whether ``brush``'s ``FlowEffector`` encodes implicit linear
    pressure-flow modulation.

    CSP stores ``FlowEffector`` as a 4-byte flags-only blob (bytes:
    ``00 00 00 01``) when the brush enables pressure-driven flow but
    leaves the explicit curve / min / velocity-max slots at their
    defaults. Our ``parse_brush_effector`` returns a ``BrushEffector``
    with ``flags == 0x1`` and every modulator slot ``None``. In that
    state, CSP's own renderer still applies ``alpha *= pressure`` per
    stamp (and transitions the stroke-local accumulator to OVER so
    overlapping sub-unity stamps build up alpha gradually). Without
    this treatment, a hard pen with low-pressure samples (typical
    artist input ~0.2-0.5) renders as a fully-opaque silhouette
    (a downstream line layer had about 100 times as many alpha=255 pixels as
    the matching PSD raster — PSD matches CSP output).

    Returns True only when the FlowEffector has flags bit 0 set AND no
    explicit pressure / velocity / smooth modulator struct was decoded.
    A brush that also has an explicit pressure struct is already
    handled by ``apply_effector`` (via the pressure curve lookup) and
    must not be double-modulated here.
    """
    eff = brush.flow_effector
    return (
        eff is not None
        and bool(eff.flags & 0x1)
        and eff.pressure is None
        and eff.velocity is None
        and eff.smooth is None
    )


def has_pressure_opacity_curve(brush: BrushStyle) -> bool:
    """Whether ``brush``'s ``OpacityEffector`` maps pen pressure through an
    explicit curve (a decoded pressure modulator struct).

    For such brushes CSP drives each stamp's opacity with that curve
    *instead of* the implicit linear pressure-flow modulation (see
    ``has_implicit_pressure_flow``). Measured on CSP renders of strokes
    whose pressure was overwritten with a constant (0.6 … 1.0): with the
    implicit ``alpha *= pressure`` the rendered ink was 2.4× CSP at
    pressure 0.6 and converged to 1× only at pressure 1.0; using the
    opacity curve in its place kept it within 0.78–1.09× across the sweep.
    """
    eff = brush.opacity_effector
    return eff is not None and eff.pressure is not None


def pressure_alpha_factor(
    brush: BrushStyle,
    cp: CurvePoint,
    effector_curves: Dict[int, List[Tuple[float, float]]],
    implicit_pressure_flow: bool,
) -> float:
    """Per-stamp opacity factor that comes from pen pressure.

    An explicit pressure-driven opacity curve wins; otherwise the implicit
    linear pressure-flow modulation applies when the brush carries it;
    otherwise pressure does not touch opacity.
    """
    if has_pressure_opacity_curve(brush):
        return apply_effector(brush.opacity_effector, 1.0, cp, effector_curves)
    if implicit_pressure_flow:
        return cp.pressure
    return 1.0


HARD_DISC_STAMP_INTERVAL_PX = 0.85
"""Stamp interval (canvas px) of accumulating hard anti-aliased disc brushes.

Measured by re-converting straight lines with every point's stored phase
(``VectorPoint.pattern_cache_lo``) set to 0.1 … 0.99: the line start moved
by 0.85 × the phase at brush sizes 6, 10 and 16 alike, so the interval
does not follow the size for these brushes (``AutoIntervalType`` 2,
``IntervalBase`` 1.0, the only setting seen; other settings keep one stamp
per path sample)."""


HARD_DISC_STAMP_RATE = 0.65
"""Share of an accumulating hard disc stamp's flow that one stamp lays.

With stamps ``HARD_DISC_STAMP_INTERVAL_PX`` apart at full flow, thin
lines build up past CSP's peak (a pixel collects more AA coverage than
CSP's stamps give it). 0.65 with ``ACCUMULATING_HARD_DISC_RENDER_DIAMETERS``
puts the line peak on CSP's for straight lines at pressures 0.5–1.0 and
for the strokes of a real file redrawn at a fixed pressure (0.358 vs
0.359 at 0.7, measured with the table's earlier 6.3 px and wider
entries; those entries now take ``HARD_DISC_RENDER_DIAMETERS``' values,
which widen the line, and were checked against CSP's exports at this
rate); 0.5 matches the ink better but drops the peak to 0.33."""


def phased_stamp_samples(
    samples: List[VectorSample],
    points: List[VectorPoint],
    interval: float = HARD_DISC_STAMP_INTERVAL_PX,
    closed: bool = False,
) -> List[Tuple[VectorSample, float]]:
    """Where CSP lays a hard disc stroke's stamps, with each stamp's tangent.

    CSP splits each segment between control points into the whole number
    of equal steps closest to ``interval`` and lays its first stamp that
    segment's stored phase (``pattern_cache_lo`` of the starting point, a
    fraction of the step) past the start. A phase of 0 reaches the
    segment's end, which only the last segment of an open stroke keeps
    (it is the next segment's first stamp otherwise, and a closed stroke's
    last segment ends on its first stamp).

    Stamping every path sample instead (``int(length)`` samples per
    segment) made the stamp density follow how far apart the control
    points are, from one stamp per px on long segments to one per 2–3 px
    on short ones; thin accumulating lines peak higher the denser their
    stamps, so drawn strokes came out up to 10% darker than CSP's. It also
    hit every interior control point, where a pressure peak always sits
    (pressure is linear between points), while CSP's random phase (0 only
    on the first point) seldom does.
    """
    out: List[Tuple[VectorSample, float]] = []
    # From the samples, not ``points``: a closed stroke has one segment more.
    last_segment = samples[-1].segment if samples else -1
    end_segment = -1 if closed else last_segment
    for seg, group in itertools.groupby(samples, key=lambda s: s.segment):
        run = list(group)
        if len(run) < 2:
            continue
        xs = np.array([p.x for p in run])
        ys = np.array([p.y for p in run])
        steps = np.hypot(np.diff(xs), np.diff(ys))
        arc = np.concatenate(([0.0], np.cumsum(steps)))
        length = float(arc[-1])
        if length <= 0.0:
            if seg == last_segment and not out:
                out.append((run[0], 0.0))
            continue
        count = max(1, round(length / interval))
        step = length / count
        phase = float(points[seg].pattern_cache_lo)
        # The stroke's first stamp sits on its start, also when the first
        # segments have no length (a repeated pen-down point).
        if not out or not math.isfinite(phase):
            phase = 0.0
        phase = min(max(phase, 0.0), 1.0) % 1.0
        # Stamps m = 0 … count - 1 fall inside the segment; phase 0 on the
        # last segment also reaches its end.
        n = count + 1 if phase == 0.0 and seg == end_segment else count
        pos = (phase + np.arange(n)) * step
        ks = np.clip(np.searchsorted(arc, pos, side="right") - 1, 0, len(run) - 2)
        for p, k in zip(pos.tolist(), ks.tolist()):
            dk = float(steps[k])
            t = min((p - float(arc[k])) / dk, 1.0) if dk > 0 else 0.0
            tangent = (
                math.atan2(float(ys[k + 1] - ys[k]), float(xs[k + 1] - xs[k]))
                if dk > 0
                else math.atan2(float(ys[-1] - ys[0]), float(xs[-1] - xs[0]))
            )
            out.append((lerp_sample(run[k], run[k + 1], t), tangent))
    return out


OPACITY_CEILING_GAIN = 1.5
"""CSP's accumulating disc strokes level off at 1.5 × (stroke opacity ×
opacity-curve value), clamped to 1. Measured by re-converting a file with
the opacity curve flattened to 0.1 / 0.25 / 0.5 / 0.75 and the stroke
opacity at 0.8 and 1.0: the rendered line peak was 1.49 × the product in
every case (0.118 / 0.298 / 0.596 / 0.894 at 0.8; 0.745 for 0.5 at 1.0),
with and without the paper texture. Those were brushes with a pressure
opacity curve. A hard pen without one (hardness 1.0, its opacity the stroke
opacity alone) peaked at the stroke opacity itself, 127 / 255 at opacity
0.5, so a hard disc (``HARD_CEILING_MIN_HARDNESS`` or more) without the
curve gets no gain. A soft one without the curve (hardness 0.6, stroke
opacity 0.7) kept the gain: its light lines matched CSP's own layer pixels
with it and nearly vanished without."""

HARD_CEILING_MIN_HARDNESS = 0.9
"""Hardness from which a disc without a pressure opacity curve levels off
at the stroke opacity (see ``OPACITY_CEILING_GAIN``); the same line between
hard and soft discs as the renderer's."""

SHAPED_OPACITY_CEILING_GAIN = 1.0
"""Shaped (pattern-image) strokes level off at the stroke opacity × the
opacity-curve value itself. Re-converting a file with a shaped brush's
stroke opacity at 0.3 / 0.6 / 1.0 gave line peaks of 0.24 / 0.46 / 0.78,
proportional to the opacity (the 0.78 is its paper texture), however many
stamps overlapped; color and composite mode left the alpha unchanged.

Type-2 strokes (``AUTO_INTERVAL_SIZE``) build up toward full alpha and are
clipped at the ceiling afterwards, so a stroke opacity below 1 lowers only
the pixels that would pass it. Brushes whose opacity follows the pen
pressure, whose ceiling changes along the stroke, still build toward each
stamp's ceiling (not measured in CSP; no such type-2 brush in the files
seen). Building toward the ceiling (every stamp
moving a pixel ``rate × (ceiling − alpha)``) scaled the whole line: the
pencil strokes at stroke opacity 0.9 in one key-animation layer carried
0.80x of CSP's own layer pixels against 0.98x for opacity 1.0, and
1.00x / 0.97x clamped."""

PLAIN_TIP_INTERVAL_TYPE = 3
PLAIN_TIP_FULL_WIDTH_PX = 1.8
PLAIN_TIP_SATURATION_PX = 0.27
"""An image tip of ``AutoIntervalType`` 3 (not squashed thin) is drawn at
least ``PLAIN_TIP_FULL_WIDTH_PX × (1 − exp(−size / PLAIN_TIP_SATURATION_PX))``
across, unsquashed (see ``plain_tip_size``). Below about 1.8 px this floor
is what is drawn; above it the tip's own size and thickness take over
without a step, as the floor levels off. No CSP line wider than 2 px was
measured with such a tip.

The width was 2.8 while these tips were stamped once per path sample.
Laid between path samples too (see ``render_vector_line_stamp``), 1.8
put the ink of eight pencil layers at 0.94-1.03× CSP's (1.03-1.16×
before) and their mean difference from CSP's pixels at 0.13-0.15
(0.15-0.18 before); 1.9 and 2.0 were within 2% of it, 1.6 8% worse.

Measured on a pencil whose size curve takes the tip to 0.05-2 px, over
about 9,000 cross-sections of its lines in CSP's export: the ink across
the line levels off at about 1.55 above 0.6 px and falls off below it,
as ``1.55 × (1 − exp(−size / 0.27))``. The tip's thickness (0.68-1.36
there) did not show in CSP's lines. Drawn this way the ink is 0.93-1.08×
CSP's from 0.15 px up (0.73× below). Drawn at its own size the tip gave
0.53× CSP's ink; at least 1 px and 1 px wider, 1.6× on the lightest
strokes and 0.74× at 0.6-1 px. Type 1 tips are left at their size: grown,
lines of 3-8 px drawn with them came out wider and darker than CSP's."""


def plain_tip_size(size: float, ss: int) -> float:
    """Size, in supersampled px, a plain image tip of ``size`` is drawn at
    (see ``PLAIN_TIP_FULL_WIDTH_PX``)."""
    return (
        PLAIN_TIP_FULL_WIDTH_PX
        * (1.0 - math.exp(-size / ss / PLAIN_TIP_SATURATION_PX))
        * ss
    )


PLAIN_TIP_SCALE = 0.62
PLAIN_TIP_THIN_SCALE = 0.75
PLAIN_TIP_THIN_MAX_PX = 8.0
"""A plain image tip (``AutoIntervalType`` 3) is drawn at
``PLAIN_TIP_SCALE`` of the size its painted stripe would give, and at
``PLAIN_TIP_THIN_SCALE`` for brushes of ``PLAIN_TIP_THIN_MAX_PX`` px and
less (see ``plain_tip_scale``). The floor ``plain_tip_size`` is taken from
the size before this scale.

Measured against the layer images CSP stores next to the vector data, on
three pencils of three files (8-100 px): drawn at full size their lines
were about 1.4x CSP's width, and the mean difference from CSP's pixels was
smallest at 0.6-0.65 (0.00123 / 0.00069 / 0.0090 per pixel at 1.0, 0.00044
/ 0.00046 / 0.0040 at 0.65). On layers of 6 px pencils of two files, 0.75
was nearer than 0.62 on all three sets (and 0.9 on two of them), and 1.0
farthest."""


def plain_tip_scale(brush_size: float) -> float:
    """Scale on a plain image tip of a ``brush_size`` px brush (see
    ``PLAIN_TIP_SCALE``)."""
    if brush_size <= PLAIN_TIP_THIN_MAX_PX:
        return PLAIN_TIP_THIN_SCALE
    return PLAIN_TIP_SCALE


ROTATION_PEN_AZIMUTH = 0x10
"""``BrushStyle.RotationEffector`` bit that turns each stamp by the pen
azimuth stored on the sample (``angle_deg``), on top of ``RotationBase``.
Re-converting straight lines drawn with an elliptical tip put its long axis
at azimuth + 90° (azimuth 0 / 60 → 90° / 150°); clearing the bit put it at
90° whatever the stored azimuth, and RotationBase 60 matched azimuth 60."""

ROTATION_LINE_DIRECTION = 0x40
"""``BrushStyle.RotationEffector`` bit that turns each stamp with the line:
the stroke's direction at the stamp, plus 90°, on top of ``RotationBase``.
A thin shaped tip (ThicknessBase 0.76) then lies along the line with its
squashed side across it, so the line is as wide as the squashed side: CSP's
lines were 4 to 5 px wide where an unturned tip drew 7 px, and the turned
tip matched them (the turn without the 90° drew them wider still). Seen
only on shaped tips: elliptical disc tips and spray stamps do not take it
(not checked against CSP)."""

ROTATION_RANDOM = 0x80
"""``BrushStyle.RotationEffector`` bit that adds a random turn of up to
``RotationRandom`` × 360° per stamp. Without it a shaped stamp keeps
``RotationBase`` whatever the line direction: CSP's profile across a
lopsided tip shifts with the line direction, and re-converting with
RotationBase 0° / 90° / 328° moved the fitted tip angle with it."""

TEXTURE_DENSITY_GAIN = 0.64
"""Grain strength per unit ``TextureDensityBase`` for composite-mode-0
paper texture on accumulating disc strokes. With density 0 / 0.5 / 0.75 /
1.0 CSP lost 0 / 8.5 / 12.9 / 17.3 % of a half-opacity line's ink to the
grain; a full ``1 - density * (1 - grain)`` multiply loses 0.26 × density
with the same texture, so the grain acts at 0.64 × the stored density."""

SOFT_DISC_LINE_DENSITY = 3.4
"""How fast an accumulating soft-disc stroke builds up: across a straight
line CSP's alpha is ``cap × (1 - exp(-flow × D × I))`` where ``I`` is the
tip's falloff integrated along the line in radius units (2 at the center
of a hard tip, ``1 + hardness`` for the linear soft falloff) and
``D = LINE_DENSITY × (1 - exp(-size / SIZE_PX))``. Re-converted lines fit
flows 0.2 / 0.7 with one exponential; matching their ink needed D ≈ 1.1 /
1.6 / 2.45 / 3.3 at 2 / 3 / 6 / 12 px. Only the thin tips (hardness up
to ``ACCUMULATING_SOFT_DISC_TIP_MAX_HARDNESS``) build up this way; harder
soft discs are laid at CSP's own spacing (``render_vector_line_stamp``,
#277)."""

SOFT_DISC_DENSITY_SIZE_PX = 4.7
"""Stamp diameter (canvas px) over which ``SOFT_DISC_LINE_DENSITY`` ramps
up: thin soft lines build up much less than wide ones."""

TEXTURE_SUBTRACT_GAIN = 1.8
"""Texture composite 2 (subtract) removes ``density × GAIN × (1 - grain)``
from every stamp's alpha (see ``subtract_texture``), so faint strokes and
soft edges vanish first: in CSP a flow-0.1 stroke disappears at density
0.26 while a flow-1.0 stroke barely changes. 1.8 matches the peak, width
and ink CSP kept on 3 px and 12 px pencil lines at density 0.26 and 1.0
(ink within 0.82-1.04×)."""

STAMP_SUBTRACT_GAIN = 1.5
"""Texture composite 2 on a plain image tip (``AutoIntervalType`` 3):
every stamp's coverage loses ``min(1, density) × GAIN × (1 - grain)``
before it builds up (see ``pattern_alpha_into``), so stamps laid over each
other do not fill the grain's dips. Taking the grain off the finished
stroke (the shaped-tip loss) left pencil lines darker and smoother than
the layer images CSP stores; against those, the gain was best at 1.5 (1.25
and 2.0 farther). Measured on brushes without ``TEXTURE_PER_STAMP``; on a
file's key-animation cells, drawn mostly with brushes that have it, the
per-stamp cut also came nearer CSP's export than leaving those brushes'
grain on the finished stroke.

Accumulating round soft discs (``soft_build_up``) take the same cut, scaled
to the stamp: its alpha is ``rate × (falloff − min(1, density) × GAIN ×
(1 - grain) / flow_base)``, floored at 0 (``disc_alpha_into``'s ``cut``), so
a faint brush loses its line first while a pressure-tapered end fades with
the rest. The finished-stroke cut of such a pen stroke took its strength
from the thin tapered stamps alone and kept ~0.9 of the line's ink where
CSP kept ~0.45; against a CSP re-conversion of one such layer the per-stamp
cut was best at a gain of 1.5 (1.0 to 2.6 tried), and at texture density 0
both drew the same line. Pen strokes whose brush size is within
``PEN_SOFT_DISC_TIPS`` keep their fitted finished-stroke cut
(``PEN_SOFT_DISC_TEXTURE_ASPECT_CUT``); elongated soft tips were tried and
drew lighter than CSP, so they keep it too."""

SOFT_DISC_MIN_STEP_PX = 0.4
"""Maximum stamp interval (canvas px) for soft (hardness < 0.9) discs.

One stamp per path sample (~1 px) leaves a soft cone's ridge scalloped
and starves accumulating soft discs of build-up; stamping at least every
0.4 px removes both."""

HARD_DISC_DIAMETERS = (0.0, 0.63, 1.575, 2.52, 3.78, 5.04, 6.3, 7.56, 10.08, 12.6)
HARD_DISC_RENDER_DIAMETERS: Dict[int, Tuple[float, ...]] = {
    1: (0.0, 0.68, 1.06, 1.55, 2.69, 4.05, 5.38, 6.68, 9.25, 11.8),
    2: (0.0, 0.68, 1.06, 1.55, 2.47, 3.53, 4.92, 6.26, 8.87, 11.44),
    3: (0.0, 0.68, 1.06, 1.55, 2.47, 3.52, 4.64, 5.87, 8.53, 11.12),
}
"""Nominal → rendered diameter (canvas px) of hard anti-aliased discs, per
``AntiAlias`` level. Stronger anti-aliasing draws 3.8–12.6 px lines with
less ink in CSP (6.3 px: 4.83 / 4.43 / 4.18 px of ink per px of length
for levels 1 / 2 / 3); below 2.5 px the levels agree."""

ACCUMULATING_HARD_DISC_RENDER_DIAMETERS: Dict[int, Tuple[float, ...]] = {
    1: (0.0, 0.76, 1.218, 1.753, 2.863, 4.159, 5.38, 6.68, 9.25, 11.8),
    2: (0.0, 0.76, 1.218, 1.753, 2.629, 3.625, 4.92, 6.26, 8.87, 11.44),
    3: (0.0, 0.76, 1.218, 1.753, 2.629, 3.615, 4.64, 5.87, 8.53, 11.12),
}
"""``HARD_DISC_RENDER_DIAMETERS`` for accumulating hard disc strokes, whose
stamps ``phased_stamp_samples`` lays at ``HARD_DISC_STAMP_RATE``. Level 1
up to 5.04 is refitted so constant-pressure lines (pressures 0.2–1.0,
sizes 1–8) carry CSP's ink with those stamps. From 6.3 on the entries are
``HARD_DISC_RENDER_DIAMETERS``' own: CSP's lines of an untextured pen
(nominal 8–14 px, stroke opacity 0.5) came out 0.35–0.63 px wider than
the narrower entries fitted on one textured pencil drew them, and these
values matched both that pen and the pencil's file better."""


def stroke_opacity_ceiling(
    brush: BrushStyle,
    stroke_op: float,
    cp: CurvePoint,
    effector_curves: Dict[int, List[Tuple[float, float]]],
    gain: float = OPACITY_CEILING_GAIN,
) -> float:
    """Unclamped ceiling an accumulating disc stroke builds up to.

    CSP treats the OpacityEffector output as a ceiling on how far the
    stroke's flow can build up, not as a per-stamp flow: a stroke whose
    opacity curve is flat at ``a`` renders at a fixed level however many
    stamps overlap (see ``OPACITY_CEILING_GAIN``). A hard disc without a
    pressure opacity curve levels off at the stroke opacity, with no gain.
    """
    if not has_pressure_opacity_curve(brush):
        if brush.hardness >= HARD_CEILING_MIN_HARDNESS:
            return stroke_op
        return gain * stroke_op
    curve = apply_effector(brush.opacity_effector, 1.0, cp, effector_curves)
    return gain * stroke_op * curve


SOFT_DISC_DIAMETER_MAP: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (1.52, 1.08),
    (2.24, 1.72),
    (2.96, 2.78),
    (4.4, 4.58),
    (8.0, 8.6),
)
"""Nominal → rendered diameter (px) of a soft multiply pen's cone stamp
(``is_soft_multiply_pen``), fitted so clip-tools' per-stroke ink matches
CSP's for the same strokes redrawn at fixed pressures 0.05–1.0. Small
soft discs carry less ink in CSP than a cone of their nominal size;
above 8 px the ratio is held."""


def soft_disc_render_diameter(diameter_px: float) -> float:
    """Diameter to rasterize a soft multiply pen's stamp at
    (see ``SOFT_DISC_DIAMETER_MAP``)."""
    table = SOFT_DISC_DIAMETER_MAP
    last_d, last_eff = table[-1]
    if diameter_px >= last_d:
        return diameter_px * last_eff / last_d
    return float(np.interp(diameter_px, [a for a, _ in table], [b for _, b in table]))


def hard_disc_render_diameter(
    diameter_px: float, anti_alias: int = 1, accumulating: bool = False
) -> float:
    """Diameter (canvas px) to rasterize a hard anti-aliased disc at so the
    line it draws carries the ink CSP's does for ``diameter_px``.

    CSP draws thin hard lines lighter than their nominal width (a
    2.5 px line carries ~1.75 px of ink) and sub-pixel ones heavier, and
    the ink depends only on the diameter in pixels, not on the brush size
    or the size-curve value that produced it (2× brush at 0.4 matched 1×
    brush at 0.8 to 0.1%). Beyond the measured range the last offset is
    kept. See ``HARD_DISC_RENDER_DIAMETERS``, and
    ``ACCUMULATING_HARD_DISC_RENDER_DIAMETERS`` for ``accumulating`` strokes.
    """
    tables = (
        ACCUMULATING_HARD_DISC_RENDER_DIAMETERS
        if accumulating
        else HARD_DISC_RENDER_DIAMETERS
    )
    rendered = tables[min(max(anti_alias, 1), 3)]
    if diameter_px >= HARD_DISC_DIAMETERS[-1]:
        return diameter_px - (HARD_DISC_DIAMETERS[-1] - rendered[-1])
    return float(np.interp(diameter_px, HARD_DISC_DIAMETERS, rendered))


def sample_flow_factor(sample: VectorSample) -> float:
    """The per-sample flow factor multiplied into the stamp's flow on top
    of the flow-effector output, as ``sample_size_factor`` is for size.

    CSP interpolates the per-control flow along each segment and scales
    the ink by it: a 0.4 control fades the line toward it. Locked
    (bit 13) controls already hold the evaluated flow, which replaces the
    effector output instead.
    """
    return 1.0 if sample.lock_flow else sample.flow


def sample_size_factor(sample: VectorSample) -> float:
    """The per-sample size factor multiplied into the stamp size *on top
    of* the size-effector output.

    With the per-control lock_size bit set, ``sample.size`` already holds
    CSP's evaluated size (the size-effector pressure curve baked in at
    the sample's pressure — it tracks that curve within ~0.01) and
    replaces the effector output, so it must not be applied a second
    time. Without the bit, ``sample.size`` is a plain per-control size
    multiplier (observed ≈1.0–1.1).
    """
    return 1.0 if sample.lock_size else sample.size


def composite_alpha_onto(
    buffer: np.ndarray,
    stroke_alpha: np.ndarray,
    color: Tuple[int, int, int],
) -> None:
    """Over-composite a solid-color stroke (given by its alpha mask) onto the
    RGBA buffer in one pass. Called once per stroke after all its stamps have
    been MAX-accumulated into ``stroke_alpha``."""
    if _composite_alpha_onto_fast is not None:
        # Single-pass native loop: ~6× faster than the numpy version on
        # a large file (6k calls × bbox-sized temporaries) and allocates no scratch.
        _composite_alpha_onto_fast(
            buffer, stroke_alpha, color[0] / 255.0, color[1] / 255.0, color[2] / 255.0
        )
        return
    dst_a = buffer[..., 3]
    out_a = stroke_alpha + dst_a * (1.0 - stroke_alpha)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    for ch in range(3):
        buffer[..., ch] = (
            (color[ch] / 255.0) * stroke_alpha
            + buffer[..., ch] * dst_a * (1.0 - stroke_alpha)
        ) / safe_a
    buffer[..., 3] = out_a


def erase_alpha_onto(buffer: np.ndarray, stroke_alpha: np.ndarray) -> None:
    """Destination-out: scale the buffer's alpha by ``1 - stroke_alpha``.
    ``buffer`` holds straight RGB, so the color of a partly erased pixel
    stays as it was."""
    buffer[..., 3] *= 1.0 - np.minimum(stroke_alpha, 1.0)


SOFT_PEN_MULTIPLY_HARDNESS_THRESHOLD = 0.1
# When a soft-pen MULTIPLY stroke's layer sits under one or more
# MULTIPLY blend groups, downstream per-layer MULTIPLY composites
# amplify the stroke's colored contribution (CSP's layer blend math
# with a non-black source intensifies hue on each cascade). Scale
# ``stroke_alpha`` by this factor per MULTIPLY ancestor to counter the
# amplification and keep colored strokes (e.g. a cyan LOSS line) at
# roughly the GT-measured saturation level.
SOFT_PEN_MULTIPLY_CASCADE_DAMPING = 0.7


def is_soft_multiply_pen(brush: BrushStyle) -> bool:
    """A MULTIPLY (``composite_mode == 2``) soft pen (hardness < 0.1).

    Within one stroke CSP keeps the strongest stamp at each pixel (MAX of
    coverage × flow) for these pens rather than building up with OVER: a
    flow-1 stroke peaks at ~0.96, a flow-0.5 stroke at ~0.5, however many
    stamps overlap. Their discs also follow ``soft_disc_render_diameter``.
    """
    return (
        brush.composite_mode == 2
        and brush.hardness < SOFT_PEN_MULTIPLY_HARDNESS_THRESHOLD
    )


def soft_pen_multiply_or_fallback(
    brush: BrushStyle,
    buf_region: np.ndarray,
    stroke_alpha: np.ndarray,
    color: Tuple[int, int, int],
    multiply_cascade_depth: int = 0,
) -> None:
    """Composite a composite_mode=2 (MULTIPLY) brush stroke into a layer
    buffer. Soft-pen variants take an OVER path; harder brushes keep the
    original MULTIPLY.

    Issue #44 Phase B — two bugs with the straight MULTIPLY path on
    soft-pen brushes (``hardness < 0.1``) rendering through the vector
    line-stamp rasterizer:

    1. **Color loss on the transparent stroke buffer**. ``buf_region``
       for a fresh layer starts as ``(RGB=0, A=0)`` — fully transparent.
       ``multiply_alpha_onto`` computes
       ``out_rgb = dst_rgb * (1 - a*(1-src_rgb))``, so with ``dst_rgb=0``
       the result is ``0 * anything = 0`` regardless of ``src_rgb``. Any
       non-black brush ink (a cyan soft-pen ``(113, 198, 210)`` is a
       known example) was
       output as pure black.

    2. **Soft-OVER saturation on the stroke_alpha buffer** — fixed at
       the source: these pens no longer build up within a stroke (see
       ``is_soft_multiply_pen``), so ``stroke_alpha`` already carries
       CSP's per-stroke coverage and is composited unscaled.

    Fix for 1: swap ``multiply_alpha_onto`` for ``composite_alpha_onto``
    (OVER / source-over) so ``out_rgb = src*a`` preserves the brush color
    on the transparent buffer. The MULTIPLY blend the brush author
    intended is delivered at the layer-to-parent composite. Hard pens
    (``hardness`` ≥ 0.1) keep the straight MULTIPLY path.
    """
    if is_soft_multiply_pen(brush):
        if multiply_cascade_depth > 0:
            stroke_alpha *= SOFT_PEN_MULTIPLY_CASCADE_DAMPING**multiply_cascade_depth
        composite_alpha_onto(buf_region, stroke_alpha, color)
    else:
        multiply_alpha_onto(buf_region, stroke_alpha, color)


def multiply_alpha_onto(
    buffer: np.ndarray,
    stroke_alpha: np.ndarray,
    color: Tuple[int, int, int],
) -> None:
    """MULTIPLY-composite a solid-color stroke onto the RGBA buffer.

    Mirror of :func:`composite_alpha_onto` for ``brush.composite_mode == 2``
    (CSP's MULTIPLY). The stroke darkens the underlying buffer by the
    stroke color where the stroke covers, weighted by the stroke's alpha
    mask. In contrast to OVER (which replaces dst with src where the
    stroke is opaque), MULTIPLY keeps the dst showing through — just
    darkened — which is how line ink layers in CSP preserve the paper
    color behind them.

    ``buffer`` holds straight (un-premultiplied) RGBA. The blend follows
    the W3C separable-blend rule: where the layer below is transparent the
    stroke paints its own color, and only the covered part of the layer
    is darkened::

        Cs' = (1 - a_b) * Cs + a_b * Cb * Cs
        a_o = a_s + a_b * (1 - a_s)
        Co  = (a_s * Cs' + a_b * (1 - a_s) * Cb) / a_o

    CSP's layer alpha is the same as for a Normal stroke (only the color
    differs where strokes overlap). The previous ``Cb * (1 - a_s(1 - Cs))``
    form multiplied into the transparent layer's zero RGB and turned every
    multiply stroke black.

    No native fast path yet; the OVER fast path (:data:`
    _composite_alpha_onto_fast`) hard-codes the OVER formula and does
    not take a composite mode. The per-stroke numpy path is small
    relative to the stamp loop, and MULTIPLY brushes are a minority of
    strokes in real files.
    """
    a_s = stroke_alpha
    a_b = buffer[..., 3].copy()
    out_a = a_s + a_b * (1.0 - a_s)
    safe = np.where(out_a > 0.0, out_a, 1.0)
    for ch in range(3):
        src = color[ch] / 255.0
        dst = buffer[..., ch]
        blended = (1.0 - a_b) * src + a_b * dst * src
        buffer[..., ch] = np.where(
            out_a > 0.0, (a_s * blended + a_b * (1.0 - a_s) * dst) / safe, dst
        )
    buffer[..., 3] = out_a


def sample_pattern_stamp(
    buf_shape: Tuple[int, ...],
    pattern: np.ndarray,
    cx: float,
    cy: float,
    size_x: float,
    size_y: float,
    rotation_rad: float,
    flip_h: bool,
    flip_v: bool,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Nearest-sample a rotated, scaled pattern image onto a buffer grid.

    ``(size_x, size_y)`` is the footprint the image's ``(width, height)``
    maps to before rotation. Returns the clipped destination window
    ``(dy0, dy1, dx0, dx1)`` and the sampled u8 values (0 outside the
    image), or ``None`` when the stamp misses the buffer or is sub-pixel.
    """
    if size_x < 1.0 or size_y < 1.0:
        return None
    cos_r, sin_r = float(np.cos(rotation_rad)), float(np.sin(rotation_rad))
    th, tw = pattern.shape
    # Axis-aligned bounds of the turned footprint (a thin sliver needs a
    # thin window, not a square around its long side).
    half_x = (abs(size_x * cos_r) + abs(size_y * sin_r)) / 2.0
    half_y = (abs(size_x * sin_r) + abs(size_y * cos_r)) / 2.0
    dx0 = max(0, int(np.floor(cx - half_x)) - 1)
    dy0 = max(0, int(np.floor(cy - half_y)) - 1)
    dx1 = min(buf_shape[1], int(np.ceil(cx + half_x)) + 1)
    dy1 = min(buf_shape[0], int(np.ceil(cy + half_y)) + 1)
    if dx1 <= dx0 or dy1 <= dy0:
        return None

    yy = (np.arange(dy0, dy1) + 0.5 - cy)[:, None]
    xx = (np.arange(dx0, dx1) + 0.5 - cx)[None, :]
    local_x = xx * cos_r + yy * sin_r
    local_y = -xx * sin_r + yy * cos_r
    u_x = local_x * (tw / size_x) + tw / 2
    u_y = local_y * (th / size_y) + th / 2
    valid = (u_x >= 0) & (u_x < tw) & (u_y >= 0) & (u_y < th)
    sx = np.clip(u_x.astype(np.int32), 0, tw - 1)
    sy = np.clip(u_y.astype(np.int32), 0, th - 1)
    if flip_h:
        sx = (tw - 1) - sx
    if flip_v:
        sy = (th - 1) - sy
    return (dy0, dy1, dx0, dx1), np.where(valid, pattern[sy, sx], 0)


SHAPED_STAMP_INTERVAL = 0.62
"""Build-up of shaped (pattern-image) stamps along the path, for brushes
with ``AutoIntervalType`` 2: the stroke puts down what one stamp every
``0.62 × size`` (× ``IntervalBase``, 1.0 in every file seen) would. CSP's
ink for such a stroke grows in proportion to its size (sizes 2 / 6 / 12 put
down 1 : 2.9 : 6.1 the ink, at the same peak), so the build-up over a pixel
does not depend on the size; stamping once per path sample (~1 px) built up
three times as much at size 6 and drew it 2.2× too dark.

0.62 (0.7 before) keeps the ink of four re-conversions of one key-animation
layer at flows 0.2-1.0 within 0.94-1.04x of CSP's, with
``SHAPED_BUILD_UP_MIN_SIZE_PX``.

The stamps are laid every supersampled pixel, each at its share of the
rate (``1 - (1 - rate)^(step / spacing)``): CSP's line is evenly grainy,
where stamps spaced out show their edges as beads. Spread over more
positions the grain saturates less, so the share is of a wider spacing
(0.7 gave ink 0.97-1.03× at sizes 3 / 6 / 12) than the one that matches when
the stamps are actually spaced out (0.37). One stamp per canvas pixel
needs a size-dependent share (0.82× at size 3, 0.99× at 6 and 12).

Type-1 tips build up too, at their own spacing (``STAMP_INTERVAL_TYPE``),
except the textured pencils of ``PER_SAMPLE_TEXTURE_COMPOSITE``: a size-12.6
paper brush of that kind built up at 0.7 kept only 0.75× of its
ground-truth ink, against 0.99× per sample. (Rewriting the type-2 brush's column to 1 or 3 did not change
CSP's output, so the column may stand in for another setting.) Thin tips
(ThicknessBase < 1) of other types keep their own spacing."""

SHAPED_BUILD_UP_MIN_SIZE_PX = 2.0
"""Smallest size (canvas px) a type-2 stamp is spaced by in
``SHAPED_STAMP_INTERVAL``. A steep pressure curve shrinks a pencil tip to
well under 1 px on light strokes, where every stamp was spaced as if one
supersampled pixel wide and set its pixels at the full rate: three
key-animation layers came out 1.12x of CSP's own layer pixels at mean
pressures below 0.55 and 0.93x above 0.85. From 2 px they are 0.95-1.02x
at every pressure; tips of 2 px and more, as in the correction layers
measured for the interval, keep their spacing."""

SHAPED_BUILD_UP_RATE_MAX = 0.94
"""Most of the way one type-2 shaped stamp moves a pixel toward full alpha
(toward the ceiling before the stroke opacity became a clip, see
``SHAPED_OPACITY_CEILING_GAIN``; the fit below was at stroke opacity 1).
At flow 1.0 the share in ``SHAPED_STAMP_INTERVAL`` is 1 whatever the
spacing, so every stamp sets the pixels it covers to the ceiling × its
coverage: a grainy tip (an image averaging 0.4) then fills in solid. Its
strokes in two LO correction layers came out 1.35× the ink of CSP's own
render with the paper texture switched off (density 0 written into the file
and re-converted); capping the rate at 0.9-0.95 put the line at 0.98-1.08×
and its grain level at a mean of 0.56-0.60 against CSP's 0.59 where the line
shows. With the texture loss in ``render_vector_line_stamp``, 0.94 put seven
such layers at 0.96-1.03× CSP's ink. Solid tips reach the ceiling within two
stamps either way."""

SHAPED_FLOW_EXPONENT = 1.4
"""How a type-2 shaped stamp's flow turns into its rate: ``1 - (1 - flow)^1.4``
before ``SHAPED_BUILD_UP_RATE_MAX``. CSP builds a low-flow line up more than
the flow itself: a pencil tip (hard, ThicknessBase 0.85) re-converted at
flows 0.2 / 0.4 / 0.7 / 1.0 came out 0.79 / 0.82 / 0.90 / 0.99x of CSP's ink
with the flow used as the rate, and 0.96 / 0.99 / 1.03 / 0.99x with this
exponent. Flow 1.0 is unchanged (its rate is the cap either way)."""

AUTO_INTERVAL_SIZE = 2
"""``BrushStyle.AutoIntervalType`` of the shaped brushes built up per
``SHAPED_STAMP_INTERVAL``, thin tips (ThicknessBase < 1) included: a hard
pencil tip re-converted at ThicknessBase 0.5 / 0.7 / 0.85 came out at
0.95-0.97x of CSP's ink built up this way, and 0.63-0.71x drawn as a thin
tip (``thin_tip_mask`` and dense stamping), a soft line without CSP's solid
core. The thin-tip handling was measured on types 1 and 3."""


def hard_flat_shaped_tip(brush) -> bool:
    """Type-2 shaped tips that are hard (hardness 1) and flat (ThicknessBase
    < 1), drawn unlike the round ones in two ways.

    * They build up as a ``SHAPED_BUILD_UP_MIN_SIZE_PX`` tip at every size:
      CSP does not space them out as they grow. One key-animation layer of a
      grainy pencil of this kind, re-converted by CSP with every stroke 0.6 /
      1.0 / 1.5 / 2.0 times as large, came out 1.06 / 0.98 / 0.89 / 0.84x of
      CSP's ink spaced in proportion to the size (the thick lines' cores
      stayed grainy where CSP's fill in solid), and 1.06 / 1.03 / 1.03 /
      1.04x spaced as a 2 px tip.
    * Their image keeps its transparent padding at the brush size instead of
      being scaled up until its painted part spans it: a tip image painted
      over 45% of its width drew lines twice as wide as CSP's (6 px at size
      15), and 1.00x of CSP's ink unscaled.

    Across the ground truths the pair moved, all 20 came closer. Round tips
    (the colour-trace disc ``SHAPED_STAMP_INTERVAL`` was fitted on) and soft
    flat tips keep both: spaced at 2 px, a soft flat tip's painted background
    came out farther from its ground truth (mean difference 0.99 -> 1.34),
    and unscaled it did too (0.99 -> 1.29)."""
    return (
        brush.auto_interval_type == AUTO_INTERVAL_SIZE
        and brush.hardness >= 1.0
        and brush.thickness_base < 1.0
    )


FIXED_INTERVAL_TYPE = 0
"""``BrushStyle.AutoIntervalType`` of brushes stamped every ``diameter ×
IntervalBase``. Soft discs (hardness 0.2-0.9) of this type are laid at that
spacing (#277). A soft disc of type 2 at IntervalBase 1.0 came out solid in
CSP, where that spacing would draw a dotted line: type 2 does not use it."""

FLAT_SOFT_DISC_LONG_AXIS = 0.9
"""Length of a flat soft disc's long axis (``flat_soft_disc``), as a share
of the brush size."""


def flat_soft_disc(brush) -> bool:
    """Soft (hardness < 0.9) disc tips flattened by ThicknessBase < 1, of
    the fixed interval type with anti-aliasing 2, which CSP draws unlike
    ``compute_stamp_dimensions``' ellipse in two ways: their thin axis is
    the tip's x axis (not y), and their long axis is
    ``FLAT_SOFT_DISC_LONG_AXIS`` of the brush size.

    One layer of such a brush, re-converted by CSP with the rotation random
    off and ThicknessBase 0.3 / 0.6 / 0.85, drew vertical lines as thin as
    the thin axis and horizontal ones as wide as the long axis, where
    clip-tools drew the reverse (mean difference 2.96 / 2.06 / 1.13). Turned
    a quarter, 0.62 / 0.82 / 0.86; with the long axis at 0.95 / 0.9 / 0.85
    / 0.8 of the size as well, 0.95 / 0.91 / 0.93 / 1.03 for 0.3 and 0.75 /
    0.70 / 0.71 / 0.79 for 0.85. With the rotation random on, the copy went
    1.26 -> 1.01. Across the ground truths, the 22 images it moved came
    closer; applied to every flat disc, 14 more moved farther. The build-up
    rate (``soft_disc_line_density``, ``soft_disc_stamp_rate``) keeps the
    unshortened tip, as it was when the 0.9 was measured."""
    return (
        brush.pattern_style == 0
        and brush.auto_interval_type == FIXED_INTERVAL_TYPE
        and brush.anti_alias == 2
        and brush.hardness < 0.9
        and brush.thickness_base < 1.0
    )


STAMP_INTERVAL_TYPE = 1
"""``BrushStyle.AutoIntervalType`` of the shaped tips that are, like type 2
(``AUTO_INTERVAL_SIZE``), built up in proportion to their size, at
``SHAPED_TYPE1_STAMP_INTERVAL``. Full-width tips only: thin ones
(ThicknessBase < 1) keep ``thin_tip_mask``.

Stamped once per path sample instead, a tip thinned by the pen pressure
covered each pixel fewer times and its line came out light: one layer of
pencil strokes (size 5, size following a pressure curve down to 0.05),
re-converted by CSP with the paper texture off, kept 0.80x of CSP's ink,
and 0.77 / 0.85 / 0.93 / 1.02x as the size curve was rewritten to let the
tips get less thin. Built up per size, the same files came out at
0.97-1.05x with the mean difference to CSP down from 0.48-0.88 to
0.40-0.52. The tips fitted here and in ``SHAPED_TYPE1_STAMP_INTERVAL``
also thin with a thickness curve; the build-up spacing follows their
unsquashed size."""

PER_SAMPLE_TEXTURE_COMPOSITE = 1
"""``TextureComposite`` of the type-1 tips that keep one stamp per path
sample. The paper-texture loss of shaped strokes (the ``shaped`` branch of
the texture pass in ``render_vector_line_stamp``) was fitted on such
pencils (texture density 0.89) stamped per sample, and the pair matches
CSP: built up per size, ten cells of one file came out 1.11-1.15x of
their ground-truth ink, against 0.95-1.0x per sample."""

SHAPED_TYPE1_STAMP_INTERVAL = 0.4
"""``SHAPED_STAMP_INTERVAL`` of ``STAMP_INTERVAL_TYPE`` tips. Fitted on the
files in ``STAMP_INTERVAL_TYPE`` without the paper texture (0.45 left them
at 0.93-1.01x, 0.4 at 0.97-1.05x) and on two LO correction layers of
another file whose type-1 pencil has no texture (GT mean difference
0.19 / 0.13 at main, 0.16 / 0.10 at 0.4, 0.23 / 0.15 at 0.5)."""

TEXTURE_ON = 0x1
"""``TextureFlag`` bit that turns the paper texture on: CSP draws no grain
for a brush whose flag has it cleared, ``TexturePattern`` set or not
(a layer of textured pencil strokes re-converted with the flag at 272
matched the render with the texture density at 0). Every textured brush
in the files seen has the bit set."""


TEXTURE_PER_STAMP = 0x100
"""``TextureFlag`` bit read as laying the grain on every stamp. Only
brushes without it were measured for ``COMPOSITE4_GAIN``; composite-4
brushes with it keep the shaped-tip grain on the finished stroke."""


def paper_texture(brush: BrushStyle, pattern_images) -> Optional[np.ndarray]:
    """The brush's paper-texture tile, or ``None`` when it has none or its
    ``TextureFlag`` turns it off (``TEXTURE_ON``)."""
    if not brush.texture_flag & TEXTURE_ON:
        return None
    return pattern_images.get(brush.texture_pattern) if brush.texture_pattern else None


PATTERN_STAMP_OFFSET_PX = 0.3
"""CSP places a shaped (pattern-image) stamp about 0.3 canvas px right of
and below the sample point. Re-converted strokes of a thin hatching tip
(3 px, ThicknessBase 0.01) and of a full paper tip (12.6 px, RotationBase
0 / 90 / 328°, either direction) matched their CSP raster best at 0.3 /
0.25 on both axes, whatever the rotation; rewriting the anti-aliasing
level between 1 and 2, the hardness or the interval type did not move it.
A vertical hatching line at x = 440 put 0.69 in column 440 and 0.27 in
column 439, as a 1.4 px sliver centered 0.3 px right of the sample would.
Without anti-aliasing (level 0, not seen on a shaped brush in real files)
CSP matched best unshifted; that case is left at 0.3 too. Measured for
stamps laid along the path; scattered (spray) stamps are left as they
were."""


def thin_tip_mask(pattern: np.ndarray) -> np.ndarray:
    """The pattern image as a thin (ThicknessBase < 1) tip sees it: every
    column replaced by the row means. CSP squashes the image across its
    width by averaging, so the sliver is as dense as the whole image row;
    sampling single columns made a line drawn along the sliver pick up only
    the image's dense middle and come out ~0.6× as dark as a line across it."""
    mean = pattern.astype(np.float32).mean(axis=1, keepdims=True)
    # A faint row stays faint rather than rounding away to nothing.
    rows = np.where(mean > 0, np.maximum(np.rint(mean), 1), 0)
    return np.ascontiguousarray(np.broadcast_to(rows.astype(np.uint8), pattern.shape))


def pattern_footprint(
    pattern: np.ndarray,
    size: float,
    thickness: float,
    min_width: float,
    min_size: float = 0.0,
) -> Tuple[float, float]:
    """``(width, height)`` a shaped stamp covers before rotation: the long
    side of the image at ``size``, the width squashed by ``thickness`` but
    never below ``min_width``, and neither side below the image drawn
    unsquashed at ``min_size`` (see ``plain_tip_size``)."""
    th, tw = pattern.shape
    long_side = float(max(th, tw))
    return (
        max(min_width, size * tw / long_side * thickness, min_size * tw / long_side),
        max(size, min_size) * th / long_side,
    )


def pattern_alpha_into(
    alpha_buf: np.ndarray,
    pattern: np.ndarray,
    cx: float,
    cy: float,
    size: float,
    rate: float,
    cap: float,
    rotation_rad: float,
    flip_h: bool,
    flip_v: bool,
    thickness: float = 1.0,
    line: Optional[Tuple[float, float, float]] = None,
    min_width: float = 1.0,
    min_size: float = 0.0,
    cut: Optional[Tuple[np.ndarray, float]] = None,
) -> None:
    """Build a shaped-brush stamp up toward ``cap`` in a stroke alpha plane.

    The image keeps its aspect ratio with its long side at ``size``, its
    width squashed by ``thickness`` (never below ``min_width`` px), and
    each covered pixel moves ``coverage × rate`` of the way to ``cap``
    (``a += coverage·rate·(cap − a)``, see ``SHAPED_OPACITY_CEILING_GAIN``).

    ``line = (k_line, gap, tangent)`` turns ``rate`` into the build-up of a
    line laid every ``gap`` px along ``tangent``: the stamp's coverage
    through its center along the line sets how much each stamp adds, so
    the line's center reaches ``K = rate × k_line`` (see
    ``SOFT_DISC_LINE_DENSITY``) however thin or turned the stamp is.

    ``cut = (plane, k)`` takes ``k × plane`` (aligned with ``alpha_buf``)
    off the stamp's coverage first (see ``STAMP_SUBTRACT_GAIN``).
    """
    size_x, size_y = pattern_footprint(pattern, size, thickness, min_width, min_size)
    sampled = sample_pattern_stamp(
        alpha_buf.shape,
        pattern,
        cx,
        cy,
        size_x,
        size_y,
        rotation_rad,
        flip_h,
        flip_v,
    )
    if sampled is None:
        return
    (dy0, dy1, dx0, dx1), pat_u8 = sampled
    cover = pat_u8.astype(np.float32) / 255.0
    if cut is not None:
        plane, k = cut
        cover = np.maximum(cover - k * plane[dy0:dy1, dx0:dx1], 0.0)
    if line is not None:
        k_line, gap, tangent = line
        yy = (np.arange(dy0, dy1) + 0.5 - cy)[:, None]
        xx = (np.arange(dx0, dx1) + 0.5 - cx)[None, :]
        off = np.abs(yy * np.cos(tangent) - xx * np.sin(tangent))
        through = float((cover * np.maximum(0.0, 1.0 - off)).sum())
        if through <= 0.0:
            return
        rate = float(1.0 - np.exp(-rate * k_line * gap / through))
    dst = alpha_buf[dy0:dy1, dx0:dx1]
    dst += np.where(dst < cap, (cover * rate) * (cap - dst), 0.0)


ACCUMULATING_SOFT_DISC_TIPS: Tuple[Tuple[float, float, float], ...] = (
    (2.0, 1.6, 1.4),
    (3.0, 2.7, 1.3),
    (4.0, 3.72, 1.07),
    (6.0, 6.0, 1.0),
)
"""Nominal diameter (canvas px) → (rendered diameter, gain on
``soft_disc_line_density``) of accumulating soft discs. CSP draws thin
pencil lines narrower and darker at the center than the nominal tip at
the same ink: re-converted hardness-0.2 lines of 2 / 3 / 4 px had a
profile spread of 0.58 / 0.74 / 0.93 px and a peak of 0.40 / 0.62 /
0.68, which the nominal tip drew 3-8% wider and 0.01-0.06 lower. From
6 px on the nominal tip matches; below 2 px the 2 px ratios are kept.
Fitted on round tips at flow 1.0: CSP's build-up also depends on the
flow and the tip shape in ways not modeled here (round lines at flow
0.2-0.5 come out up to 1.25x too dark, elliptical tips at flow 1.0 too
light). Looked up per stamp, so pressure-thinned stamps of wider
brushes and elliptical tips follow it too; the hardness-0.2 pencil
strokes this covers (elliptical, 1.5-3.5 px, size following pressure)
matched their CSP export better that way than keyed on the long axis
or left nominal. Limited to the measured hardness
(``ACCUMULATING_SOFT_DISC_TIP_MAX_HARDNESS``)."""

ACCUMULATING_SOFT_DISC_TIP_MAX_HARDNESS = 0.2
"""Softest-measured bound for ``ACCUMULATING_SOFT_DISC_TIPS``: harder
soft discs keep their nominal tip."""


def accumulating_soft_disc_tip(diameter_px: float) -> Tuple[float, float]:
    """Rendered diameter (canvas px) and line-density gain of an
    accumulating soft disc of nominal ``diameter_px`` (see
    ``ACCUMULATING_SOFT_DISC_TIPS``)."""
    table = ACCUMULATING_SOFT_DISC_TIPS
    first_d, first_r, first_g = table[0]
    if diameter_px <= first_d:
        return diameter_px * first_r / first_d, first_g
    if diameter_px >= table[-1][0]:
        return diameter_px, 1.0
    ds = [d for d, _, _ in table]
    return (
        float(np.interp(diameter_px, ds, [r for _, r, _ in table])),
        float(np.interp(diameter_px, ds, [g for _, _, g in table])),
    )


PEN_SOFT_DISC_TIPS: Tuple[Tuple[float, float, float], ...] = (
    (2.0, 0.85, 1.9),
    (3.0, 0.93, 2.0),
    (4.0, 0.98, 1.75),
    (6.0, 1.06, 1.65),
)
"""Nominal diameter (canvas px) → (rendered / nominal diameter, build-up
``A``) of the pencil's accumulating soft discs at a pen velocity below
1.0. A line of flow ``f`` reaches
``K = A × -ln(1 - PEN_SOFT_DISC_FLOW_SATURATION × f)`` at its center,
whatever the tip's aspect: fitted on CSP re-conversions of straight
hardness-0.2 lines of 2-6 px at velocity 0.3-0.9 (tip aspect 2.4-1.0) and
flow 0.4-1.0, where ``K`` stayed within a few percent across the aspect
and the profile spread grew smoothly with the size. Below 2 px the 2 px
ratios are kept; stamps over 6 px keep ``ACCUMULATING_SOFT_DISC_TIPS``
(neither measured). CSP draws the same lines
stored at a velocity of exactly 1.0 ~40% lighter: a stroke takes this
model when any of its points has a velocity strictly between 0 and 1,
else ``ACCUMULATING_SOFT_DISC_TIPS``."""

PEN_SOFT_DISC_FLOW_SATURATION = 0.87
"""How the pencil's build-up saturates with the flow (see
``PEN_SOFT_DISC_TIPS``): CSP's line ``K`` at flow 0.4 / 0.7 / 1.0 stood
about 0.2 / 0.45 / 1 to each other, as overlapping stamps of alpha
``0.87 × f`` would build it."""

PEN_SOFT_DISC_TEXTURE_ASPECT_CUT = 0.5
"""Composite-2 texture cut of ``PEN_SOFT_DISC_TIPS`` strokes per unit of
tip elongation: ``subtract_texture`` takes ``k_ref`` as the mean
``K × max(1, aspect) × 0.5`` of the stroke's inked stamps. CSP's paper grain took more ink off the elongated
tips of slow strokes than off round ones, as each pixel sits under more
stamps' cut."""


def pen_soft_disc_tip(diameter_px: float) -> Tuple[float, float]:
    """Rendered diameter (canvas px) and build-up ``A`` of a pen-velocity
    accumulating soft disc of nominal ``diameter_px`` (see
    ``PEN_SOFT_DISC_TIPS``)."""
    table = PEN_SOFT_DISC_TIPS
    ds = [d for d, _, _ in table]
    ratio = float(np.interp(diameter_px, ds, [r for _, r, _ in table]))
    build_up = float(np.interp(diameter_px, ds, [a for _, _, a in table]))
    return diameter_px * ratio, build_up


def pen_soft_disc_line_density(flow: float, build_up: float) -> float:
    """``D`` such that a line of ``flow`` reaches ``K = flow × D`` (see
    ``PEN_SOFT_DISC_TIPS``)."""
    c = PEN_SOFT_DISC_FLOW_SATURATION
    if flow <= 1e-6:
        return build_up * c
    return float(build_up * -np.log1p(-c * min(flow, 1.0)) / flow)


def soft_disc_line_density(size: float, ss: int, aspect: float = 1.0) -> float:
    """``D`` of ``SOFT_DISC_LINE_DENSITY`` for a tip of diameter ``size``
    (supersampled px) whose long axis is ``aspect`` times longer: a line of
    flow ``f`` reaches ``K = f × D`` at its center."""
    ramp = 1.0 - np.exp(-size * max(1.0, aspect) / ss / SOFT_DISC_DENSITY_SIZE_PX)
    return float(SOFT_DISC_LINE_DENSITY * ramp)


def soft_disc_stamp_rate(
    flow: float, hardness: float, step: float, size: float, line_density: float
) -> float:
    """Per-stamp build-up rate of an accumulating soft disc of diameter
    ``size`` laid every ``step`` (both supersampled px) along a line, so the
    stroke reaches CSP's exponential profile (see ``SOFT_DISC_LINE_DENSITY``)
    whatever the stamp spacing."""
    density = line_density / (1.0 + hardness)
    return float(1.0 - np.exp(-flow * density * 2.0 * step / max(size, 1e-6)))


def built_up(alpha, cap: float):
    """Alpha in the build-up domain ``K = -ln(1 - alpha / cap)``, the
    measure ``subtract_texture`` cuts in. Takes an array or a scalar."""
    return -np.log1p(-np.clip(alpha / cap, 0.0, 1.0 - 1e-6))


def subtract_texture(
    stroke_alpha: np.ndarray,
    grain: np.ndarray,
    density: float,
    flow: float,
    cap: float,
    k_ref: Optional[float] = None,
) -> None:
    """Texture composite 2 on a finished stroke, in place. CSP takes
    ``density × TEXTURE_SUBTRACT_GAIN × (1 - grain)`` off every stamp's
    alpha (flow × falloff), so the faint edge stamps vanish first. In the
    build-up domain ``K = -ln(1 - alpha / cap)`` a single pass of stamps at
    full ``flow`` reaches ``k_ref`` (default: the stroke's strongest pixel),
    which makes the cut a fixed ``K``:
    ``k_ref × density × GAIN × (1 - grain) / flow``."""
    if density <= 0.0 or flow <= 0.0 or cap <= 0.0:
        return
    built = built_up(stroke_alpha, cap)
    if k_ref is None:
        k_ref = float(built.max())
    cut = k_ref * density * TEXTURE_SUBTRACT_GAIN * (1.0 - grain) / flow
    stroke_alpha[...] = cap * -np.expm1(-np.maximum(built - cut, 0.0))


COMPOSITE4_TIP_SCALE = 0.65
COMPOSITE4_GAIN = 1.3
COMPOSITE4_DEPTH = 0.3
"""Texture composite 4 on a shaped tip that is not a plain image tip,
without ``TEXTURE_PER_STAMP``: the tip is drawn at ``COMPOSITE4_TIP_SCALE``
of its size and the finished stroke becomes
``clip(alpha × GAIN − DEPTH × (1 − grain) × √alpha, 0, cap)`` (see
``composite4_texture``). The brushes it was fitted on have a texture
density below 1 and the fit takes it as it is: scaling gain and depth by
the density put the measured layers farther from CSP. Fitted on one family of round-tip brushes
(``AutoIntervalType`` 2) against the layer images CSP stores: CSP's grain
lies where clip-tools' does (correlation 0.48) but cuts deeper, and its
lines are narrower and their cores denser. Depth / gain 0.25 / 1.25,
0.3 / 1.2, 0.3 / 1.4 and 0.35 / 1.45 were all farther."""


def composite4_texture(stroke_alpha: np.ndarray, grain: np.ndarray, cap: float) -> None:
    """Texture composite 4 on a finished stroke, in place (see
    ``COMPOSITE4_GAIN``), at most the stroke's opacity ceiling ``cap``."""
    np.clip(
        stroke_alpha * COMPOSITE4_GAIN
        - COMPOSITE4_DEPTH * (1.0 - grain) * np.sqrt(np.maximum(stroke_alpha, 0.0)),
        0.0,
        cap,
        out=stroke_alpha,
    )


def stamp_rotation(
    brush: BrushStyle,
    base_rot: float,
    angle_deg: float,
    rng: np.random.Generator,
    line_rad: Optional[float] = None,
) -> float:
    """A stamp's turn in radians: ``RotationBase`` plus the pen azimuth
    (``ROTATION_PEN_AZIMUTH``), the line direction ``line_rad``
    (``ROTATION_LINE_DIRECTION``, only when given) and a random turn
    (``ROTATION_RANDOM``)."""
    rot = base_rot
    if brush.rotation_effector & ROTATION_PEN_AZIMUTH:
        rot += np.deg2rad(angle_deg)
    if line_rad is not None and brush.rotation_effector & ROTATION_LINE_DIRECTION:
        rot += line_rad + np.pi / 2
    if brush.rotation_effector & ROTATION_RANDOM:
        rot += brush.rotation_random * rng.uniform(0, 2 * np.pi)
    return rot


def effector_upper_bound(eff: Optional[BrushEffector]) -> float:
    """Largest factor ``apply_effector`` can return for a base of 1: every
    modulator but velocity stays within [min, 1]; velocity spans [min, max]."""
    if eff is None or eff.velocity is None:
        return 1.0
    return max(1.0, eff.velocity.min, eff.velocity.max)


def pattern_flips(reverse2: int, counter: int, next_unit) -> Tuple[bool, bool]:
    """``BrushPatternStyle.Reverse2`` → per-stamp ``(flip_h, flip_v)``.

    Bits 0/1/2 flip the X axis always / at random / every other stamp;
    bits 4/5/6 do the same for Y. ``next_unit`` draws a uniform [0, 1)
    and is called only for the random branches, X before Y.
    """
    flag_x = False
    flag_y = False
    if reverse2 & 0x01:
        flag_x = True
    elif reverse2 & 0x02:
        flag_x = next_unit() >= 0.5
    elif reverse2 & 0x04:
        flag_x = bool(counter & 1)
    if reverse2 & 0x10:
        flag_y = True
    elif reverse2 & 0x20:
        flag_y = next_unit() >= 0.5
    elif reverse2 & 0x40:
        flag_y = bool(counter & 1)
    return flag_x ^ flag_y, flag_y


def q15_stamp_pattern_into_alpha(
    alpha_buf: np.ndarray,
    pattern: np.ndarray,
    cx: float,
    cy: float,
    size_x: float,
    size_y: float,
    flow_q15: int,
    rotation_rad: float,
    flip_h: bool,
    flip_v: bool,
    continuous_plot: bool,
) -> None:
    """Q15 fixed-point pattern blit into a stroke-local alpha plane.

    Per-pixel formula: `pix = pix + ((target - pix) * strength) >> 15`
    (additive, default) or `cand = (target * strength) >> 15;
    if cand > pix: pix = cand` (alpha-max, when `continuous_plot` is true).
    `target = flow_q15` (per-stamp opacity in Q15); `strength` is the
    per-pixel pattern density mapped to Q15.
    """
    sampled = sample_pattern_stamp(
        alpha_buf.shape, pattern, cx, cy, size_x, size_y, rotation_rad, flip_h, flip_v
    )
    if sampled is None:
        return
    (dy0, dy1, dx0, dx1), pat_u8 = sampled
    # Pattern density u8 → 15-bit coverage: `value * 0x8000 / 0xff`.
    strength = (pat_u8.astype(np.int32) * 0x8000) // 255

    pix = alpha_buf[dy0:dy1, dx0:dx1].astype(np.int32)
    if continuous_plot:
        cand = (flow_q15 * strength) >> 15
        np.maximum(pix, cand, out=pix)
    else:
        # Only step pixels that are below the target opacity.
        active = (pix < flow_q15) & (strength > 0)
        delta = ((flow_q15 - pix) * strength) >> 15
        pix = np.where(active, pix + delta, pix)
    np.clip(pix, 0, 0x8000, out=pix)
    alpha_buf[dy0:dy1, dx0:dx1] = pix.astype(np.uint16)


def composite_q15_alpha_onto(
    buffer: np.ndarray,
    stroke_alpha_q15: np.ndarray,
    color: Tuple[int, int, int],
) -> None:
    """Composite a Q15 stroke alpha plane onto an RGBA float canvas.

    Standard "source-over" Porter-Duff composite for `CompositeMode = Normal`:
    `out_a = src_a + dst_a * (1 - src_a)`; channel `out_c = (src_c * src_a
    + dst_c * dst_a * (1 - src_a)) / out_a`. Source is straight alpha.
    """
    src_a = stroke_alpha_q15.astype(np.float32) / 32768.0
    dst_a = buffer[..., 3]
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    for ch in range(3):
        buffer[..., ch] = (
            (color[ch] / 255.0) * src_a + buffer[..., ch] * dst_a * (1.0 - src_a)
        ) / safe_a
    buffer[..., 3] = out_a


def alias_off_edges(
    alpha: np.ndarray,
    coverage: np.ndarray,
    origin: Tuple[int, int],
    ss: int,
) -> None:
    """Make a hard disc stroke of an anti-aliasing-off brush all-or-nothing
    per output pixel, in place.

    ``coverage`` is the same stroke stamped at opacity 1 (MAX-combined), so
    it says how much of each pixel the discs cover whatever their opacity.
    An output pixel (an ``ss`` × ``ss`` block of the supersampled buffer,
    counted from the canvas origin; ``origin`` is the buffer's place on it)
    covered half or more takes the stroke's own opacity there (alpha over
    coverage), the rest 0. Deciding on coverage, not on alpha, keeps the
    faded part of a pressure-tapered stroke; deciding per output pixel keeps
    the edge hard when another brush makes the layer supersampled.

    CSP draws such strokes with no partly covered pixels. The discs left
    grey edge pixels: on a red pen layer drawn with such a brush they put
    the mean difference from CSP's layer at 0.17, against 0.05
    all-or-nothing (with ``CLIP_SUBPIXEL_OFFSET_AA_OFF``)."""
    if not alpha.size:
        return
    h, w = alpha.shape
    ox, oy = origin[0] % ss, origin[1] % ss
    bh, bw = -(-(h + oy) // ss), -(-(w + ox) // ss)

    def blocks(a: np.ndarray) -> np.ndarray:
        pad = np.zeros((bh * ss, bw * ss), dtype=np.float64)
        pad[oy : oy + h, ox : ox + w] = a
        return pad.reshape(bh, ss, bw, ss).sum(axis=(1, 3))

    # Pixels the stroke left empty (cut away at a cut edge) count as
    # uncovered.
    cov = blocks(np.where(alpha > 0.0, coverage, 0.0))
    ink = blocks(alpha)
    covered = cov >= 0.5 * ss * ss
    # Not clamped to 1: a ceiling above 1 is left for the grain pass to cut.
    level = np.where(covered, ink / np.where(covered, cov, 1.0), 0.0)
    full = np.repeat(np.repeat(level, ss, axis=0), ss, axis=1)
    alpha[...] = full[oy : oy + h, ox : ox + w]
