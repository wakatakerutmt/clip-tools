"""Vector-stroke rasterization.

Separate from ``processing.py`` because the rendering pipeline is its own
concern: it takes raw vector binaries and brush-texture images that came out of
the chunk parser, resolves per-stroke BrushStyle parameters, and stamps pattern
images along each stroke's sampled path.

Integration point: :func:`rasterize_vectors` mutates ``clip_data`` in place,
replacing each raw-bytes vector entry with its rendered ``np.ndarray``. Call it
after ``process_chunk_binary`` and before ``process_clip_data``.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import psutil
import pandas as pd

from clip_tools._extensions import missing_extension_message
from clip_tools.brush_dynamics import (
    CurvePoint,
    MsvcRandom,
    apply_effector,
)
from clip_tools.constants import VectorType
from clip_tools.sqlite_records import BrushEffectorGraphDataRecord
from clip_tools.structs.blob_parsers import BrushEffector
from clip_tools.structs import process_layer_blocks
from clip_tools.structs.brush_attributes import parse_brush_pattern_image_index
from clip_tools.structs.vector import parse_vector_binary, rasterize_polylines
from clip_tools.types import BrushStyle, VectorPoint, VectorSample, VectorStroke


logger = logging.getLogger(__name__)

# Shared per-worker context for ProcessPoolExecutor. Populated once by
# ``_rasterize_vectors_worker_init``, consumed by ``_rasterize_one``. Keeping
# ``brush_styles`` / ``pattern_images`` / ``dfs`` in globals avoids pickling
# them with every task (DataFrame pickling is the dominant per-task cost).
_WORKER_CTX: Dict[str, Any] = {}


GIB = 1024**3
# Besides the supersampled RGBA buffer, rendering one vector layer holds
# per-stroke alpha planes, the reduced uint8 result and the parsed strokes.
# Measured on two large pages (traced peak / buffer, per layer): median
# 1.3-1.5, max 2.5-2.8. Sized for the max.
_VECTOR_PEAK_OVER_BUFFER = 3.0
# Share of the free memory the workers may take; the main process keeps
# the composite and the other layers.
_WORKER_MEMORY_SHARE = 0.8


def vector_layer_peak_bytes(
    canvas_shape: Tuple[int, int], brush_styles: Optional[pd.DataFrame]
) -> int:
    """Estimated peak memory to render one vector layer.

    ``render_vector_line_stamp`` draws into a ``canvas * ss`` float32 RGBA
    buffer, ``ss`` being the largest supersampling among the layer's
    brushes. Every brush in the file is counted, so this errs on the safe
    side.
    """
    ss = 2
    if brush_styles is not None and "AntiAlias" in brush_styles:
        levels = brush_styles["AntiAlias"].dropna().astype(int)
        ss = max((ANTI_ALIAS_TO_SS.get(level, 2) for level in levels), default=2)
    h, w = canvas_shape
    return int(h * ss * w * ss * 4 * 4 * _VECTOR_PEAK_OVER_BUFFER)


def vector_worker_count(
    n_tasks: int, per_layer_bytes: int, available_bytes: int, cpus: int
) -> int:
    """Worker processes for ``n_tasks`` vector layers: no more than the CPUs,
    and no more than fit in ``_WORKER_MEMORY_SHARE`` of the free memory."""
    by_memory = int(available_bytes * _WORKER_MEMORY_SHARE // max(per_layer_bytes, 1))
    return max(1, min(n_tasks, cpus, by_memory))


def _rasterize_vectors_worker_init(
    canvas_shape,
    brush_styles,
    pattern_images,
    dfs,
    multiply_cascade_depths,
    layer_offsets,
) -> None:
    _WORKER_CTX["canvas_shape"] = canvas_shape
    _WORKER_CTX["brush_styles"] = brush_styles
    _WORKER_CTX["pattern_images"] = pattern_images
    _WORKER_CTX["dfs"] = dfs
    _WORKER_CTX["multiply_cascade_depths"] = multiply_cascade_depths
    _WORKER_CTX["layer_offsets"] = layer_offsets


def _rasterize_one(args):
    """Rasterize a single vector blob. Called in a worker process; reads shared
    state (canvas / brush_styles / pattern_images / dfs) from ``_WORKER_CTX``.
    """
    key, value = args
    canvas_shape = _WORKER_CTX["canvas_shape"]
    brush_styles = _WORKER_CTX["brush_styles"]
    pattern_images = _WORKER_CTX["pattern_images"]
    dfs = _WORKER_CTX["dfs"]
    multiply_cascade_depths = _WORKER_CTX.get("multiply_cascade_depths", {})
    depth = multiply_cascade_depths.get(key, 0)

    offset = _WORKER_CTX.get("layer_offsets", {}).get(key)
    strokes = parse_layer_strokes(value, offset)
    rendered, skipped = render_vector_line_stamp(
        strokes,
        canvas_shape,
        brush_styles,
        pattern_images,
        dfs,
        multiply_cascade_depth=depth,
        layer_offset=offset,
    )
    if skipped:
        poly = rasterize_polylines(skipped, canvas_shape, brush_styles)
        if rendered is None:
            rendered = poly
        else:
            src = poly.astype(np.float32) / 255.0
            dst = rendered.astype(np.float32) / 255.0
            src_a = src[..., 3:4]
            out_a = src_a + dst[..., 3:4] * (1.0 - src_a)
            safe = np.where(out_a > 1e-6, out_a, 1.0)
            out_rgb = (
                src[..., :3] * src_a + dst[..., :3] * dst[..., 3:4] * (1.0 - src_a)
            ) / safe
            rendered = (np.concatenate([out_rgb, out_a], axis=-1) * 255.0).astype(
                np.uint8
            )
    if rendered is None:
        rendered = np.zeros((canvas_shape[0], canvas_shape[1], 4), dtype=np.uint8)
    return key, rendered


# Cython kernels, built by ``setup.py`` via ``cythonize``. They are
# required: a missing or stale build (one that predates a kernel or its
# signature) fails here instead of silently running the much slower numpy
# path, which once went unnoticed in a bundled app. The numpy paths stay
# for the tests that compare both (they set these names to ``None``).
#
# * ``_stamp_discs_fast`` batches circular disc stamps (hard + soft).
# * ``_composite_alpha_onto_fast`` runs the per-stroke Porter-Duff
#   alpha-over of a stroke's accumulated alpha plane onto the
#   supersampled buffer. Replaces the numpy loop in ``composite_alpha_onto``.
# * ``_reduce_and_cast_fast`` fuses the final supersample reduce +
#   uint8 quantization into a single pass over the painted region.
#
# * ``_stamp_ellipses_fast`` batches elliptical / turned disc stamps.
# * ``_stamp_patterns_fast`` batches shaped-brush (pattern image) stamps.
try:
    from clip_tools._rendering_fast import (
        composite_alpha_onto as _composite_alpha_onto_fast,
        reduce_and_cast as _reduce_and_cast_fast,
        stamp_discs_circular as _stamp_discs_fast,
        stamp_discs_elliptical as _stamp_ellipses_fast,
        stamp_patterns as _stamp_patterns_fast,
    )
except ImportError as e:
    raise ImportError(missing_extension_message("clip_tools._rendering_fast", e)) from e


# -----------------------------------------------------------------------------
# Brush pattern extraction: follows BrushPatternImage → Mipmap → Offscreen chain
# -----------------------------------------------------------------------------


def extract_brush_pattern_images(
    clip_data: Dict[str, Union[Dict[int, bytes], bytes, np.ndarray]],
    dfs: Dict[str, pd.DataFrame],
) -> Dict[int, np.ndarray]:
    """Return {BrushPatternImage.MainId: grayscale_mask [0..255]}.

    Chain: ``BrushPatternImage.Mipmap`` → ``Mipmap.BaseMipmapInfo``
        → ``MipmapInfo`` (linked list of mipmap levels)
        → ``Offscreen`` → ``BlockData`` → ``clip_data`` → ``process_layer_blocks``.
    """
    result: Dict[int, np.ndarray] = {}
    if "BrushPatternImage" not in dfs or "Mipmap" not in dfs:
        return result
    for _, bpi in dfs["BrushPatternImage"].iterrows():
        pattern_id = int(bpi["MainId"])
        mm_rows = dfs["Mipmap"][dfs["Mipmap"]["MainId"] == bpi["Mipmap"]]
        if len(mm_rows) == 0:
            continue
        mm = mm_rows.iloc[0]
        top_offscreen_id = None
        cur = mm["BaseMipmapInfo"]
        while cur != 0:
            mi_rows = dfs["MipmapInfo"][dfs["MipmapInfo"]["MainId"] == cur]
            if len(mi_rows) == 0:
                break
            mi = mi_rows.iloc[0]
            if mi["ThisScale"] == 100.0:
                top_offscreen_id = mi["Offscreen"]
                break
            cur = mi["NextIndex"]
        if top_offscreen_id is None:
            continue
        off_rows = dfs["Offscreen"][dfs["Offscreen"]["MainId"] == top_offscreen_id]
        if len(off_rows) == 0:
            continue
        off = off_rows.iloc[0]
        bd = off["BlockData"].decode("ascii")
        val = clip_data.get(bd)
        if not isinstance(val, dict) or not val:
            continue
        blocks = sorted(val.items(), key=lambda x: x[0])
        try:
            arr = process_layer_blocks(blocks, off)
        except Exception as e:
            logger.debug(f"Failed to decode brush pattern {pattern_id}: {e}")
            continue
        if arr.ndim == 3:
            arr = arr[..., 3] if arr.shape[-1] == 4 else arr[..., 0]
        result[pattern_id] = arr
    return result


def get_pattern_style_images(
    dfs: Dict[str, pd.DataFrame], pattern_style_id: int
) -> List[int]:
    """Resolve BrushPatternStyle.ImageIndex (packed uint32 array) to image ids."""
    if "BrushPatternStyle" not in dfs:
        return []
    rows = dfs["BrushPatternStyle"][
        dfs["BrushPatternStyle"]["MainId"] == pattern_style_id
    ]
    if len(rows) == 0:
        return []
    return parse_brush_pattern_image_index(rows.iloc[0]["ImageIndex"])


def get_pattern_style_order(
    dfs: Dict[str, pd.DataFrame], pattern_style_id: int
) -> Tuple[int, int]:
    """Return (OrderType, Reverse2) for a BrushPatternStyle row.

    ``OrderType`` is the 6-mode pattern-cycling dispatcher
    (0=cycle, 1=ping-pong, 2=clamp, 3=random, 4=once, 5=array).
    ``Reverse2`` is a bit field: bits 0/1/2 select X-axis flip behavior
    (always / random / ping-pong); bits 4/5/6 select Y-axis flip behavior.
    """
    if "BrushPatternStyle" not in dfs:
        return 0, 0
    rows = dfs["BrushPatternStyle"][
        dfs["BrushPatternStyle"]["MainId"] == pattern_style_id
    ]
    if len(rows) == 0:
        return 0, 0
    r = rows.iloc[0]
    return int(r.get("OrderType", 0) or 0), int(r.get("Reverse2", 0) or 0)


def pattern_index_for_counter(counter: int, n: int, order_type: int) -> int:
    """Map a stamp counter to a pattern-image index given the cycling mode."""
    if n <= 0:
        return 0
    if order_type == 0:  # cycle
        return counter % n
    if order_type == 1:  # ping-pong
        if n == 1:
            return 0
        period = 2 * n - 2
        idx = counter % period
        return idx if idx < n else period - idx
    if order_type == 2:  # clamp
        return min(counter, n - 1)
    if order_type == 4:  # play-once
        return counter if counter < n else -1
    return counter % n  # 3 (random) and 5 (array) handled at call site


# -----------------------------------------------------------------------------
# Stamp primitives
# -----------------------------------------------------------------------------


def make_disc_mask(radius_px: float, hardness: float) -> np.ndarray:
    """Anti-aliased grayscale disc stamp for pens / brushes without a texture.

    Hardness in [0, 1]: 1.0 = sharp (with a 2-px AA band at the boundary,
    matching CLIP's observed output); 0.0 = fully-soft radial falloff. Inner
    ``hardness * radius`` is full-opacity, then falls off linearly to 0 at
    ``radius``.
    """
    r = max(1.5, radius_px)
    size = max(3, int(np.ceil(r * 2 + 2)))
    y, x = np.indices((size, size))
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    dist = np.hypot(y - cy, x - cx)
    if hardness >= 1.0:
        mask = np.clip((r + 1.0 - dist) / 2.0, 0.0, 1.0)
    else:
        inner_r = max(0.0, hardness) * r
        outer_r = r
        mask = np.where(
            dist <= inner_r,
            1.0,
            np.clip((outer_r - dist) / max(1e-3, outer_r - inner_r), 0, 1),
        ).astype(np.float32)
    return (mask * 255).astype(np.uint8)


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
) -> None:
    """Accumulate an analytic elliptical soft stamp into an alpha buffer using
    MAX (not over-composite), or with ``accumulate`` toward ``cap``.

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
        return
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
    region = alpha_buf[dy0:dy1, dx0:dx1]
    if accumulate:
        # Each stamp moves the region toward ``cap`` at rate ``src_a``
        # (coverage × flow); ``cap == 1`` is Porter-Duff OVER.
        region[...] = np.where(region < cap, region + src_a * (cap - region), region)
    else:
        # Hard brushes: overlapping stamps form a single silhouette via MAX
        # (avoids per-stamp AA boundaries in the interior).
        np.maximum(region, src_a, out=region)


def _compute_stamp_dimensions(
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


def _compute_stamp_size(
    brush: BrushStyle,
    effective_size: float,
    size_mult: float,
    sample_size: float,
    shaped_scale: float,
) -> float:
    """Final per-stamp long axis for the rasterizer's draw loop.

    Factors:
    - ``effective_size``: brush-level stamp long axis from
      ``_compute_stamp_dimensions``.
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
      stamp drop to ~1.7px (kakidashi-kun #84, LOSS/A2 nuri over-collapse
      masked by compensating errors).
    - A standard pen whose brush carried any canvas texture (e.g. brush
      id 10948, ``texture_scale=0.25``) had 2.4px stamps drop to 0.6px
      sub-pixel, which the supersample reduce then zeroed — the line
      disappeared entirely from the rendered output.

    The ``brush`` argument stays in the signature so regression tests
    can assert this invariant by varying ``texture_scale``.
    """
    del brush  # texture_scale deliberately not consumed; see docstring.
    return effective_size * size_mult * sample_size * shaped_scale


def _compute_stamp_alpha(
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


def _paper_grain_texels(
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
    ``_sample_paper_grain_patch``. Unrotated tiles keep the separable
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


def _sample_paper_grain_patch(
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
    (``_paper_grain_texels``) but on a stroke-local bbox (so vector-heavy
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
        _paper_grain_texels(
            tile, bbox_h, bbox_w, bbox_x0_ss, bbox_y0_ss, scale, ss, origin, rotate_deg
        ).astype(np.float32)
        / 255.0
    )
    if brightness != 0.0 or contrast != 1.0:
        grain = np.clip((grain - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    return grain


def _has_implicit_pressure_flow(brush: BrushStyle) -> bool:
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
    (kakidashi-kun #81: Y4 sen had 17,681 alpha=255 pixels vs 183 in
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
    ``_has_implicit_pressure_flow``). Measured on CSP renders of strokes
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
0.359 at 0.7, measured before the 6.3 px and wider entries of that table
were refitted; the refit left those 0.7 strokes' width and ink within
0.1%); 0.5 matches the ink better but drops the peak to 0.33."""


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
with and without the paper texture."""

SHAPED_OPACITY_CEILING_GAIN = 1.0
"""Shaped (pattern-image) strokes level off at the stroke opacity × the
opacity-curve value itself. Re-converting a file with a shaped brush's
stroke opacity at 0.3 / 0.6 / 1.0 gave line peaks of 0.24 / 0.46 / 0.78,
proportional to the opacity (the 0.78 is its paper texture), however many
stamps overlapped; color and composite mode left the alpha unchanged."""

ROTATION_PEN_AZIMUTH = 0x10
"""``BrushStyle.RotationEffector`` bit that turns each stamp by the pen
azimuth stored on the sample (``angle_deg``), on top of ``RotationBase``.
Re-converting straight lines drawn with an elliptical tip put its long axis
at azimuth + 90° (azimuth 0 / 60 → 90° / 150°); clearing the bit put it at
90° whatever the stored azimuth, and RotationBase 60 matched azimuth 60."""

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
1.6 / 2.45 / 3.3 at 2 / 3 / 6 / 12 px."""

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
    1: (0.0, 0.76, 1.218, 1.753, 2.863, 4.159, 5.45, 6.40, 8.85, 11.2),
    2: (0.0, 0.76, 1.218, 1.753, 2.629, 3.625, 4.984, 5.998, 8.486, 10.858),
    3: (0.0, 0.76, 1.218, 1.753, 2.629, 3.615, 4.700, 5.624, 8.161, 10.555),
}
"""``HARD_DISC_RENDER_DIAMETERS`` for accumulating hard disc strokes, whose
stamps ``phased_stamp_samples`` lays at ``HARD_DISC_STAMP_RATE``. Level 1
up to 5.04 is refitted so constant-pressure lines (pressures 0.2–1.0,
sizes 1–8) carry CSP's ink with those stamps. From 6.3 on it is fitted on
CSP re-conversions of a real pencil layer's strokes pinned to pressures
0.7–0.95 (lines 4.7–10.7 px wide), which the earlier entries drew
4–11% wider than CSP over the whole line, not only at the edge; 12.6 lies
just past those lines and is set to keep their width ratio. Levels 2
and 3 keep their ratio to level 1 in ``HARD_DISC_RENDER_DIAMETERS``."""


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
    stamps overlap (see ``OPACITY_CEILING_GAIN``).
    """
    curve = (
        apply_effector(brush.opacity_effector, 1.0, cp, effector_curves)
        if has_pressure_opacity_curve(brush)
        else 1.0
    )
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
        # Y4 (6k calls × bbox-sized temporaries) and allocates no scratch.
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


# CSP's "Erase" brush (CompositeMode 27): destination-out. A stroke
# lays down no color and takes its alpha out of what the layer's
# earlier strokes painted (#89).
ERASE_COMPOSITE_MODE = 27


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
# amplification and keep colored strokes (e.g. Y4 LOSS/A2 cyan) at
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


def _soft_pen_multiply_or_fallback(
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
       non-black brush ink (Y4's cyan soft-pen ``(113, 198, 210)`` is a
       known example, ~80 strokes across brushes 10764/11460/11523) was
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
    darkened — which is how sen ink layers in CSP preserve the paper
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


SHAPED_STAMP_INTERVAL = 0.7
"""Build-up of shaped (pattern-image) stamps along the path, for brushes
with ``AutoIntervalType`` 2: the stroke puts down what one stamp every
``0.7 × size`` (× ``IntervalBase``, 1.0 in every file seen) would. CSP's
ink for such a stroke grows in proportion to its size (sizes 2 / 6 / 12 put
down 1 : 2.9 : 6.1 the ink, at the same peak), so the build-up over a pixel
does not depend on the size; stamping once per path sample (~1 px) built up
three times as much at size 6 and drew it 2.2× too dark.

The stamps are laid every supersampled pixel, each at its share of the
rate (``1 - (1 - rate)^(step / spacing)``): CSP's line is evenly grainy,
where stamps spaced out show their edges as beads. Spread over more
positions the grain saturates less, so the share is of a wider spacing
(0.7, ink 0.97-1.03× at sizes 3 / 6 / 12) than the one that matches when
the stamps are actually spaced out (0.37). One stamp per canvas pixel
needs a size-dependent share (0.82× at size 3, 0.99× at 6 and 12).

Type-1 brushes keep one stamp per path sample: a size-12.6 paper brush
built up this way kept only 0.75× of its ground-truth ink, against 0.99×
per sample. (Rewriting the type-2 brush's column to 1 or 3 did not change
CSP's output, so the column may stand in for another setting.) Thin tips
(ThicknessBase < 1) keep their own spacing."""

SHAPED_BUILD_UP_RATE_MAX = 0.94
"""Most of the way one type-2 shaped stamp moves a pixel toward the ceiling.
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

AUTO_INTERVAL_SIZE = 2
"""``BrushStyle.AutoIntervalType`` of the shaped brushes built up per
``SHAPED_STAMP_INTERVAL``."""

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
    pattern: np.ndarray, size: float, thickness: float, min_width: float
) -> Tuple[float, float]:
    """``(width, height)`` a shaped stamp covers before rotation: the long
    side of the image at ``size``, the width squashed by ``thickness`` but
    never below ``min_width``."""
    th, tw = pattern.shape
    long_side = float(max(th, tw))
    return max(min_width, size * tw / long_side * thickness), size * th / long_side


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
    """
    size_x, size_y = pattern_footprint(pattern, size, thickness, min_width)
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
    built = -np.log1p(-np.clip(stroke_alpha / cap, 0.0, 1.0 - 1e-6))
    if k_ref is None:
        k_ref = float(built.max())
    cut = k_ref * density * TEXTURE_SUBTRACT_GAIN * (1.0 - grain) / flow
    stroke_alpha[...] = cap * -np.expm1(-np.maximum(built - cut, 0.0))


def stamp_rotation(
    brush: BrushStyle, base_rot: float, angle_deg: float, rng: np.random.Generator
) -> float:
    """A stamp's turn in radians: ``RotationBase`` plus the pen azimuth
    (``ROTATION_PEN_AZIMUTH``) plus a random turn (``ROTATION_RANDOM``)."""
    rot = base_rot
    if brush.rotation_effector & ROTATION_PEN_AZIMUTH:
        rot += np.deg2rad(angle_deg)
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


# -----------------------------------------------------------------------------
# Vector parsing & curve sampling
# -----------------------------------------------------------------------------


CLIP_SUBPIXEL_OFFSET_AA_ON = (-0.001, -0.001)
CLIP_SUBPIXEL_OFFSET_AA_OFF = (0.499, -0.501)

# 1°-spaced sin/cos LUT for the spray scatter angle. Integer-degree
# truncation matters for sub-pixel position alignment vs the source
# renderer's stamp positions.
SIN_LUT_DEG = np.sin(np.deg2rad(np.arange(360, dtype=np.float64)))
COS_LUT_DEG = np.cos(np.deg2rad(np.arange(360, dtype=np.float64)))
"""Sub-pixel offsets applied to vertex coordinates before rasterization.

AA-off: near-half-pixel shift so integer truncation lands at pixel-center.
AA-on: essentially zero — a tiny nudge avoids exact-boundary numerical edge
cases while preserving sub-pixel precision on stroke edges."""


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
    "interpolates p2 and p3" behavior).
    """
    n = len(pts)
    p = lambda j: (pts[max(0, min(n - 1, j))].x, pts[max(0, min(n - 1, j))].y)
    return p(i - 2), p(i - 1), p(i), p(i + 1), p(i + 2), p(i + 3)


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
    - CURVE: quadratic Bezier chain. Each non-first control point owns one
      "curve" handle; the segment from control[i] → control[i+1] uses
      `(control[i], control[i+1].curve, control[i+1])`.
    - BEZIER: should be a cubic Bezier chain, but the parser currently
      captures handles only at controls i=1, i=N-2, i=N-1 (over-fit to
      3-/4-control samples). Until handle parsing is generalized for 5+
      control strokes, fall back to the STANDARD spline so paths still
      come out smooth.

    ``closed`` (a stroke with the header flag ``STROKE_CLOSED_FLAG``) adds
    one more segment, from the last point back to the first, unless they
    already coincide. On a CURVE stroke that segment is straight: no
    fixture has a closed CURVE stroke to show which handle CSP uses.
    """
    dx, dy = CLIP_SUBPIXEL_OFFSET_AA_ON if aa_on else CLIP_SUBPIXEL_OFFSET_AA_OFF
    out: List[VectorSample] = []
    if len(pts) < 2:
        return out

    use_spline = vtype in (VectorType.STANDARD, VectorType.BEZIER)
    if closed and (pts[-1].x, pts[-1].y) != (pts[0].x, pts[0].y):
        # A wrap-around spline window matched CSP no better than this.
        pts = [*pts, dataclasses.replace(pts[0], curve=None)]

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg_len = max(1, int(np.hypot(p1.x - p0.x, p1.y - p0.y)))
        n = max(2, seg_len)

        window = standard_window(pts, i) if use_spline else None

        for s in range(n):
            t = s / (n - 1)
            if vtype == VectorType.CURVE and p1.curve is not None:
                x, y = quadratic_bezier_point((p0.x, p0.y), p1.curve, (p1.x, p1.y), t)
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


# -----------------------------------------------------------------------------
# Top-level renderers
# -----------------------------------------------------------------------------


ANTI_ALIAS_TO_SS = {0: 1, 1: 4, 2: 4, 3: 4}
"""CLIP's ``AntiAlias`` enum → rendering supersampling factor.

AA strength behaves as binary for vector fills: 0 renders without edge
softening; 1/2/3 all use 4× Y-supersampling plus analytic X coverage."""


def default_brush(brush_id: int) -> BrushStyle:
    """Defaults when a stroke's brush isn't in this file's BrushStyle table
    (external brush reference)."""
    return BrushStyle(
        main_id=brush_id,
        pattern_style=0,
        texture_pattern=0,
        hardness=1.0,
        thickness_base=1.0,
        anti_alias=2,
        flow_base=1.0,
        interval_base=1.0,
        auto_interval_type=0,
        rotation_base=0.0,
        rotation_random=0.0,
        rotation_effector=0,
        rotation_in_spray_base=0.0,
        rotation_effector_in_spray=0,
        rotation_random_in_spray=0.0,
        texture_scale=1.0,
        texture_rotate=0.0,
        texture_offset_x=0.0,
        texture_offset_y=0.0,
        texture_density_base=1.0,
        composite_mode=0,
        spray_flag=0,
        spray_size_base=0.0,
        spray_density_base=0.0,
        spray_bias=0.0,
    )


def render_spray_stroke(
    st: VectorStroke,
    brush: BrushStyle,
    buf: np.ndarray,
    ss: int,
    brushes: Dict[int, BrushStyle],
    dfs: Dict[str, pd.DataFrame],
    pattern_images: Dict[int, np.ndarray],
    effector_curves: Dict[int, List[Tuple[float, float]]],
    layer_offset: Optional[Tuple[int, int]] = None,
) -> None:
    """Spray brush rendering — scattered pattern stamps along the path.

    The dispatcher routes non-bend brushes through this code path. Walks the
    polyline with an interval-based spacing accumulator
    (``step_px = stamp_size × IntervalBase / 30``); at each step, instead of
    stamping at the curve point, stamps at a random offset within a disk of
    radius derived from ``BrushSpraySize``. Random rotation and per-stamp
    size jitter come from the regular SizeEffector with ``use_random=True``.

    For ``num_stamps > 1`` (multiple stamps per curve point) the scatter
    cluster is replicated; ``SprayDensityBase`` controls that count.

    The ``BrushSprayBias`` 4-branch radius shaping is implemented in
    ``scatter_offset`` below.
    """
    samples = sample_curve_points(
        st.points, st.vtype, aa_on=(brush.anti_alias != 0), closed=st.closed
    )
    if len(samples) < 2:
        return

    color = st.color
    stroke_op = st.stroke_opacity

    canvas_h_ss, canvas_w_ss = buf.shape[:2]

    # Per-stroke alpha plane (Q15). Each stamp accumulates onto this via the
    # Q15 row writer; one final composite happens at stroke end.
    stroke_alpha_q15 = np.zeros((canvas_h_ss, canvas_w_ss), dtype=np.uint16)

    # Secondary canvas-grain texture. ``texture_pattern`` is a foreign-key
    # reference to a pattern image; the grain modulates per-pixel coverage
    # as ``strength = (strength * tex_density_q15) >> 15``. Applied to the
    # stroke alpha plane at composite time.
    secondary_tex: Optional[np.ndarray] = None
    if brush.texture_pattern and brush.texture_pattern in pattern_images:
        secondary_tex = pattern_images[brush.texture_pattern]

    # Spray brushes typically reference multiple pattern bitmaps and cycle
    # among them per stamp for visual variety. The cycling mode lives in
    # ``PatternStyle.OrderType``; ``Reverse2`` selects per-stamp X/Y flips.
    tex_masks: List[np.ndarray] = []
    order_type = 0
    reverse2 = 0
    if brush.pattern_style > 0:
        for iid in get_pattern_style_images(dfs, brush.pattern_style):
            if iid in pattern_images:
                tex_masks.append(pattern_images[iid])
        order_type, reverse2 = get_pattern_style_order(dfs, brush.pattern_style)

    rng = MsvcRandom(seed=st.random_seed or brush.main_id)
    num_stamps = max(1, int(round(brush.spray_density_base)))
    base_rot = np.deg2rad(brush.rotation_base)
    use_random_rot = brush.rotation_random > 0
    # Counter-increment toggle: increments per stamp iff ``StyleFlag`` bit 15
    # is clear. When bit 15 is set, the increment is gated by a pressure-
    # derived value (typically held when pressure is high) — holding the
    # counter for those brushes matches the source renderer better.
    counter_advances = not (brush.style_flag & (1 << 15))
    pattern_counter = 0

    # Cluster radius (max scatter distance) and per-stamp base size.
    # Cluster radius scales with the per-stroke brush size; per-stamp size
    # scales with ``SpraySizeBase``. ``SpraySizeEffector`` random jitter is
    # applied per-stamp inside ``stamp_at_sample``. Multipliers are
    # empirical (best IoU on the reference golden image).
    cluster_radius_base = (float(st.brush_size) / 2.0) * 0.5 * ss
    per_stamp_base_size_canvas = float(brush.spray_size_base) * 0.35

    def emit_stamp(
        cx: float,
        cy: float,
        alpha: float,
        rot: float,
        size: float,
        pattern_idx: int,
        flip_h: bool,
        flip_v: bool,
    ) -> None:
        if cx < 0 or cy < 0 or cx >= canvas_w_ss or cy >= canvas_h_ss:
            return
        flow_q15 = max(0, min(0x8000, int(round(alpha * 0x8000))))
        if tex_masks and pattern_idx >= 0:
            mask = tex_masks[pattern_idx % len(tex_masks)]
            q15_stamp_pattern_into_alpha(
                stroke_alpha_q15,
                mask,
                cx,
                cy,
                size,
                size,
                flow_q15,
                rot,
                flip_h,
                flip_v,
                continuous_plot=False,
            )
        else:
            # Soft disc fallback for brushes without a pattern.
            rx = size / 2.0
            stamp_alpha = np.zeros_like(buf[..., 0])
            disc_alpha_into(
                stamp_alpha,
                cx,
                cy,
                rx,
                rx,
                brush.hardness,
                0.0,
                alpha,
                accumulate=False,
            )
            # Convert to Q15 and additive-blend into stroke buffer.
            disc_q15 = np.minimum(0x8000, (stamp_alpha * 0x8000).astype(np.int32))
            sb = stroke_alpha_q15.astype(np.int32)
            active = sb < disc_q15
            sb = np.where(active, sb + (((disc_q15 - sb) * disc_q15) >> 15), sb)
            np.clip(sb, 0, 0x8000, out=sb)
            stroke_alpha_q15[...] = sb.astype(np.uint16)

    def scatter_offset(cluster_radius: float) -> Tuple[float, float]:
        # Spray scatter: bias <= -1 short-circuits to radius=1 with 1 RNG
        # draw; otherwise a 4-branch shaping law runs on u_a/u_b plus a
        # third draw for theta. Theta is in degrees and pre-truncated to
        # an integer degree to match the source renderer's 1° LUT.
        bias = brush.spray_bias
        if bias <= -1.0:
            radius_factor = 1.0
        else:
            u_a = rng.next_unit()
            u_b = rng.next_unit()
            if bias > 0:
                boundary = 1.0 - bias
                if u_a <= boundary:
                    radius_factor = (boundary * u_b) if (boundary * u_a <= u_b) else u_a
                else:
                    radius_factor = (
                        (1.0 - bias * u_b) if ((1.0 - u_a) / bias <= u_b) else u_a
                    )
            else:  # -1 < bias <= 0
                radius_factor = (bias + 1.0) * max(u_a, u_b) - bias
        u_theta = rng.next_unit()
        radius = radius_factor * cluster_radius
        theta_int = int(u_theta * 360.0) % 360
        s, c = SIN_LUT_DEG[theta_int], COS_LUT_DEG[theta_int]
        return radius * s, radius * c

    def calc_random_factor(eff_random, draw_rng) -> float:
        """Random-modulator factor: ``(1 - min) * r + min`` after one RNG draw."""
        r = draw_rng.next_unit()
        return r * (1.0 - eff_random.min) + eff_random.min

    def stamp_at_sample(s: VectorSample, tangent_rad: float) -> float:
        """Returns the per-stamp diameter so caller can drive ``step_px``.

        RNG draw order: cluster-centre size + density first, then per-stamp
        scatter offset, then per-stamp rotation / size / pattern / opacity.
        """
        nonlocal pattern_counter
        cp = CurvePoint(
            pressure=max(0.1, s.pressure),
            velocity=s.velocity,
            smooth=s.smooth,
            tilt=min(1.0, abs(s.tilt_x)),
        )
        # Cluster-centre parameters.
        # Step 1: size — 1 RNG draw iff ``size_effector.random``.
        size_mult = apply_effector(
            brush.size_effector,
            1.0,
            cp,
            effector_curves,
            rng=rng,
            use_random=True,
        )
        # Step 2: density — 1 RNG draw iff ``spray_density_effector.random``.
        density_factor = apply_effector(
            brush.spray_density_effector,
            1.0,
            cp,
            effector_curves,
            rng=rng,
            use_random=True,
        )
        # Step 3 angle: no RNG draw (bit-test only).
        # The plot-parameter pass is also called per cluster but its
        # effector chains run with random gating disabled for spray, so
        # no extra cluster-centre draws happen there.
        if s.lock_size:
            size_mult = s.size
        sample_size = sample_size_factor(s)
        cluster_radius = cluster_radius_base * size_mult * sample_size
        per_stamp_base = per_stamp_base_size_canvas * ss * size_mult * sample_size
        base_alpha = brush.flow_base * stroke_op
        num_local = max(1, int(round(num_stamps * density_factor)))

        for _ in range(num_local):
            # Per-stamp scatter offset within the cluster: 1 RNG draw when
            # ``bias <= -1`` (degenerate radius=1 case), 3 otherwise.
            dx, dy = scatter_offset(cluster_radius)
            cx = s.x * ss + dx
            cy = s.y * ss + dy

            # Per-stamp parameter modulation.
            # Step 1: rotation. Mutually-exclusive add branches on bits
            # 8/6/(9-clear) of ``rotation_effector_in_spray``; then a 1-RNG
            # jitter draw iff bit 7 is set.
            rot_eis = brush.rotation_effector_in_spray
            rot = base_rot + np.deg2rad(brush.rotation_in_spray_base)
            if rot_eis & (1 << 8):
                # bit 8: rot += cluster opacity — not modeled.
                pass
            elif rot_eis & (1 << 6):
                # bit 6: rot += per-control angle field (zero for our records).
                pass
            elif not (rot_eis & (1 << 9)):
                # bit 9 clear → rot += line-direction (stroke tangent).
                rot += tangent_rad
            if rot_eis & (1 << 7):
                rot += brush.rotation_random_in_spray * rng.next_unit() * 2.0 * np.pi
            # Step 2: per-stamp size jitter — 1 RNG draw iff
            # ``spray_size_effector.random`` is present.
            stamp_size = max(1.0, per_stamp_base)
            if (
                brush.spray_size_effector is not None
                and brush.spray_size_effector.random is not None
            ):
                stamp_size *= calc_random_factor(brush.spray_size_effector.random, rng)
            # Step 3: pattern selection. Mode 3 (random) draws 1 RNG;
            # ``reverse2`` X/Y axes each draw 1 if their random branch is
            # selected.
            n_tex = max(1, len(tex_masks))
            if order_type == 3:
                pattern_idx = int(rng.next_unit() * n_tex)
            else:
                pattern_idx = pattern_index_for_counter(
                    pattern_counter, n_tex, order_type
                )
            flip_h, flip_v = pattern_flips(reverse2, pattern_counter, rng.next_unit)
            # Step 4: opacity jitter — 1 RNG draw iff opacity_effector.random.
            stamp_alpha = base_alpha
            if (
                brush.opacity_effector is not None
                and brush.opacity_effector.random is not None
            ):
                stamp_alpha *= calc_random_factor(brush.opacity_effector.random, rng)
            # Step 5: flow jitter — 1 RNG draw iff flow_effector.random.
            if (
                brush.flow_effector is not None
                and brush.flow_effector.random is not None
            ):
                stamp_alpha *= calc_random_factor(brush.flow_effector.random, rng)
            # Step 6: thickness jitter — 1 RNG draw iff thickness_effector.random.
            if (
                brush.thickness_effector is not None
                and brush.thickness_effector.random is not None
            ):
                stamp_size *= calc_random_factor(brush.thickness_effector.random, rng)

            if counter_advances:
                pattern_counter += 1
            emit_stamp(
                cx,
                cy,
                stamp_alpha,
                rot,
                stamp_size,
                pattern_idx,
                flip_h,
                flip_v,
            )
        return per_stamp_base

    # The spacing accumulator threshold is a function of the *current*
    # stamp's diameter, which varies along the curve when the SizeEffector
    # is pressure-driven. Recompute step_px after every stamp.
    accum = 0.0
    last_sample = samples[0]
    init_tan = (
        float(np.arctan2(samples[1].y - samples[0].y, samples[1].x - samples[0].x))
        if len(samples) >= 2
        else 0.0
    )
    last_size = stamp_at_sample(last_sample, init_tan)
    step_px = max(1.0, last_size * brush.interval_base / 30.0)
    for i in range(1, len(samples)):
        s = samples[i]
        dx_ = (s.x - last_sample.x) * ss
        dy_ = (s.y - last_sample.y) * ss
        d = float(np.hypot(dx_, dy_))
        accum += d
        if accum >= step_px:
            tangent = float(np.arctan2(dy_, dx_)) if d > 0 else init_tan
            last_size = stamp_at_sample(s, tangent)
            step_px = max(1.0, last_size * brush.interval_base / 30.0)
            accum = 0.0
        last_sample = s

    # Apply the secondary canvas-grain texture
    # multiplicatively to the stroke alpha plane before compositing. Each
    # buffer pixel `p` is scaled by the wrap-tiled grain at that canvas
    # location: `p = (p * tex_density) >> 15`. `TextureScale` (×ss to map
    # from canvas-pixel space) controls the tiling rate; the tile is anchored
    # at the layer offset and turned by TextureRotate as on the line path.
    if secondary_tex is not None:
        grain = _paper_grain_texels(
            secondary_tex,
            canvas_h_ss,
            canvas_w_ss,
            0,
            0,
            max(0.001, brush.texture_scale),
            ss,
            layer_offset or (0, 0),
            brush.texture_rotate,
        )
        # Brightness/contrast preprocess. Default 0/1 is identity.
        b = brush.texture_brightness if hasattr(brush, "texture_brightness") else 0.0
        c = brush.texture_contrast if hasattr(brush, "texture_contrast") else 1.0
        if b != 0.0 or c != 1.0:
            t = grain.astype(np.float32) / 255.0
            t = np.clip((t - 0.5) * c + 0.5 + b, 0.0, 1.0)
            grain_q15 = (t * 0x8000).astype(np.int32)
        else:
            grain_q15 = (grain.astype(np.int32) * 0x8000) // 255
        sa = stroke_alpha_q15.astype(np.int32)
        sa = (sa * grain_q15) >> 15
        np.clip(sa, 0, 0x8000, out=sa)
        stroke_alpha_q15 = sa.astype(np.uint16)

    # Composite the per-stroke Q15 alpha plane onto the canvas in one
    # alpha-over pass at stroke end (NOT per-stamp blending). This is the
    # key behavioural difference vs the line-stamp path's direct blit.
    if brush.composite_mode == ERASE_COMPOSITE_MODE:
        erase_alpha_onto(buf, stroke_alpha_q15.astype(np.float32) / 32768.0)
    else:
        composite_q15_alpha_onto(buf, stroke_alpha_q15, color)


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
        # belongs to the segment the corner ended.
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
            if at_start:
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


def render_vector_line_stamp(
    strokes: List[VectorStroke],
    canvas_shape: Tuple[int, int],
    brush_styles: Optional[pd.DataFrame],
    pattern_images: Dict[int, np.ndarray],
    dfs: Dict[str, pd.DataFrame],
    multiply_cascade_depth: int = 0,
    layer_offset: Optional[Tuple[int, int]] = None,
) -> Tuple[Optional[np.ndarray], List[VectorStroke]]:
    """Line-stamp renderer: walk each stroke's sampled path, stamp brush texture.

    Handles ``SprayFlag == 0`` brushes. Returns ``(rendered, skipped)`` where
    ``skipped`` is the list of strokes whose brushes can't be line-stamped
    (currently: any ``SprayFlag != 0`` brush — spray rendering is a future
    addition). The caller is responsible for rasterizing those skipped
    strokes via the legacy Bresenham fallback onto the same canvas.

    ``rendered`` is ``None`` only when the input stroke list is empty after
    skipping; otherwise it's a fully-rendered buffer that may also need
    overlay from skipped strokes.

    Supersampling factor is chosen from the max ``AntiAlias`` level across
    all strokes so the full-canvas buffer can be reused.

    ``layer_offset`` is the owning layer's offset (see
    ``vector_layer_offsets``); it anchors the paper grain, while the strokes
    themselves are expected in canvas space already (``parse_layer_strokes``).
    """
    canvas_h, canvas_w = canvas_shape

    # Resolve each stroke's brush row up front.
    brushes: Dict[int, BrushStyle] = {}
    if brush_styles is not None and len(brush_styles) > 0:
        for st in strokes:
            bid = st.brush_id
            if bid in brushes:
                continue
            match = brush_styles[brush_styles["MainId"] == bid]
            brushes[bid] = (
                BrushStyle.from_row(match.iloc[0]) if len(match) else default_brush(bid)
            )

    # Effector curve graphs: {graph_id: control_points}. Effector chains
    # reference these by id; missing ids fall back to identity linear.
    effector_curves: Dict[int, List[Tuple[float, float]]] = {}
    graph_df = dfs.get("BrushEffectorGraphData")
    if graph_df is not None and len(graph_df) > 0:
        for _, row in graph_df.iterrows():
            rec = BrushEffectorGraphDataRecord.from_row(row)
            effector_curves[rec.main_id] = list(rec.control_points)

    ss = max(
        (ANTI_ALIAS_TO_SS.get(b.anti_alias, 2) for b in brushes.values()),
        default=2,
    )
    buf = np.zeros((canvas_h * ss, canvas_w * ss, 4), dtype=np.float32)
    skipped: List[VectorStroke] = []

    # Union bbox across every stroke that actually paints into ``buf`` (in
    # supersampled coords). Used at the end to skip the ss-reduce + uint8
    # cast on untouched regions of the canvas, which for a vector-heavy
    # file with localized strokes (Y4) dominates the remaining time after
    # the per-stroke bbox allocation win.
    blob_bbox: Optional[List[int]] = None

    for st in strokes:
        color = st.color
        brush_size = st.brush_size
        stroke_op = st.stroke_opacity
        brush_id = st.brush_id
        brush = brushes.get(brush_id) or default_brush(brush_id)

        # Dispatcher: brushes with ``spray_flag != 0`` go through the spray
        # path (scattered pattern stamps); the rest go through the
        # line-stamp path below (analytic disc + MAX-accumulation).
        if brush.spray_flag != 0:
            render_spray_stroke(
                st,
                brush,
                buf,
                ss,
                brushes,
                dfs,
                pattern_images,
                effector_curves,
                layer_offset,
            )
            continue

        # The fade is set first so it survives ``drop_cut_middles`` and the
        # fallback to the stored points below.
        stored_points = fade_square_cut_ends(st.points)
        cut_points, cut_edges = split_cut_ends(stored_points, brush_size)
        if cut_points is not st.points:
            st = dataclasses.replace(st, points=cut_points)

        tex_masks: List[np.ndarray] = []
        order_type = reverse2 = 0
        if brush.pattern_style > 0:
            tex_masks = [
                pattern_images[iid]
                for iid in get_pattern_style_images(dfs, brush.pattern_style)
                if iid in pattern_images
            ]
            order_type, reverse2 = get_pattern_style_order(dfs, brush.pattern_style)
        tex_mask: Optional[np.ndarray] = tex_masks[0] if tex_masks else None
        # For disc brushes (no pattern), defer the mask generation to draw
        # time so it's built at the exact stamp size without scaling artifacts.
        use_analytic_disc = tex_mask is None

        samples = sample_curve_points(
            st.points, st.vtype, aa_on=(brush.anti_alias != 0), closed=st.closed
        )
        # The samples' sub-pixel shift; cut edges are in stored coordinates.
        cut_dx, cut_dy = (
            CLIP_SUBPIXEL_OFFSET_AA_ON
            if brush.anti_alias != 0
            else CLIP_SUBPIXEL_OFFSET_AA_OFF
        )
        if cut_edges and samples:
            kept = settle_cut_edges(
                cut_edges,
                np.array([s.x - cut_dx for s in samples]),
                np.array([s.y - cut_dy for s in samples]),
                brush_size * effector_upper_bound(brush.size_effector) / 2,
            )
            if len(kept) != len(cut_edges):
                points = drop_cut_middles(st.points, cut_edges, kept)
                if len(points) < 2:
                    points, kept = stored_points, []
                st = dataclasses.replace(st, points=points)
                samples = sample_curve_points(
                    st.points, st.vtype, aa_on=(brush.anti_alias != 0), closed=st.closed
                )
            cut_edges = kept
        if not samples:
            continue

        stamp_long, stamp_short = _compute_stamp_dimensions(brush, brush_size, ss)
        effective_size = stamp_long  # used for step_px and texture scaling
        # The tip is an ellipse when ThicknessBase or the thickness effector
        # can move its y axis off the x axis; round tips keep the batch kernel.
        tip_aspect = stamp_short / stamp_long
        thick = brush.thickness_effector
        round_tip = tip_aspect == 1.0 and (
            thick is None
            or all(
                m is None
                for m in (
                    thick.pressure,
                    thick.velocity,
                    thick.smooth,
                    thick.random,
                    thick.tilt,
                )
            )
        )
        # Per-stamp alpha is ``FlowBase``. ``TextureDensityBase`` belongs to
        # the secondary paper-grain overlay, not the primary stamp.
        per_stamp_alpha = brush.flow_base

        # Shaped brushes (pattern_style > 0): the image is scaled so its
        # painted stripe (not its transparent padding) matches brush_size.
        shaped = brush.pattern_style > 0
        if shaped:
            tex_h, tex_w = tex_mask.shape
            # For tall textures the painted stripe runs vertically — its width
            # is the count of non-zero columns. For wide textures, it's rows.
            if tex_h >= tex_w:
                col_any = (tex_mask > 0).any(axis=0)
                painted_narrow = max(1, int(col_any.sum()))
                tex_narrow = tex_w
            else:
                row_any = (tex_mask > 0).any(axis=1)
                painted_narrow = max(1, int(row_any.sum()))
                tex_narrow = tex_h
            shaped_scale = float(tex_narrow) / painted_narrow
        else:
            shaped_scale = 1.0

        # Stamp spacing: step = diameter × IntervalBase / 10. Clamped to
        # ≥ 1 px so tiny brushes or a zeroed IntervalBase don't loop forever.
        step_px = max(1.0, effective_size * brush.interval_base / 10.0)

        # Per-stroke seed lifted from the saved blob so re-renders are
        # deterministic against the source's original output. Falls back
        # to the brush id when the stroke didn't store one.
        seed = st.random_seed or brush_id
        rng = np.random.default_rng(seed=seed)
        base_rot = np.deg2rad(brush.rotation_base)
        # Shaped-brush image cycling (``BrushPatternStyle.OrderType``); the
        # counter holds while ``StyleFlag`` bit 15 is set, as in the spray path.
        pattern_counter = [0]
        counter_advances = not (brush.style_flag & (1 << 15))

        # Compute the stroke's bounding box in supersampled coordinates. The
        # bbox serves two purposes:
        #   1) sizes the per-stroke alpha accumulator on the disc path so
        #      the final composite_alpha_onto runs only over the touched
        #      region (round-1 of #19)
        #   2) feeds the blob-wide union bbox so the final ss-reduce and
        #      uint8 cast skip the untouched regions of the canvas
        #      (round-2 of #19)
        #
        # The upper bound on stamp radius has to cover every possible stamp
        # the loop below might lay down:
        #     actual = effective_size × size_mult × s.size × shaped_scale
        # ``size_mult`` comes from the size-effector chain (typically peaks
        # near 2.0 for pressure-driven brushes) and gets replaced by ``s.size``
        # itself when a sample has the per-control lock_size bit (then the
        # ``s.size`` factor drops to 1, see ``sample_size_factor``). Guard
        # with a 4.0 cap on size_mult and ``max_s_size²`` so the bbox stays correct
        # even for aggressive size curves without re-scanning the samples.
        # ``+4`` absorbs AA bleed and the elliptical rotation diagonal.
        # ``brush.texture_scale`` is NOT part of the actual stamp size (see
        # ``_compute_stamp_size``); the ``max(1.0, texture_scale)`` factor
        # below is a historical conservative upper bound retained so an
        # unusual ``texture_scale > 1.0`` can't under-size the bbox during
        # the transition.
        if not samples:
            continue
        xs = [s.x * ss for s in samples]
        ys = [s.y * ss for s in samples]
        max_s_size = max((s.size for s in samples), default=1.0)
        max_stamp_radius = (
            effective_size
            * 4.0
            * max(1.0, max_s_size) ** 2
            * max(1.0, float(brush.texture_scale))
            * shaped_scale
            * max(1.0, tip_aspect * effector_upper_bound(brush.thickness_effector))
            / 2.0
            + 4.0
            + PATTERN_STAMP_OFFSET_PX * ss
        )
        sx0 = max(0, int(np.floor(min(xs) - max_stamp_radius)))
        sy0 = max(0, int(np.floor(min(ys) - max_stamp_radius)))
        sx1 = min(canvas_w * ss, int(np.ceil(max(xs) + max_stamp_radius)))
        sy1 = min(canvas_h * ss, int(np.ceil(max(ys) + max_stamp_radius)))
        if sx1 <= sx0 or sy1 <= sy0:
            # Stroke lives entirely off-canvas — nothing to do.
            continue

        # Grow the blob-level union bbox regardless of brush type. The
        # textured path paints straight into ``buf`` so the stroke itself
        # doesn't allocate anything bbox-shaped, but the final ss-reduce
        # still needs to know the touched region.
        if blob_bbox is None:
            blob_bbox = [sx0, sy0, sx1, sy1]
        else:
            if sx0 < blob_bbox[0]:
                blob_bbox[0] = sx0
            if sy0 < blob_bbox[1]:
                blob_bbox[1] = sy0
            if sx1 > blob_bbox[2]:
                blob_bbox[2] = sx1
            if sy1 > blob_bbox[3]:
                blob_bbox[3] = sy1

        # Per-stroke alpha accumulator: stamps build up here and the finished
        # stroke is textured and composited onto ``buf`` in one pass.
        stroke_alpha = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
        stroke_alpha_origin = (sx0, sy0)

        # Cython fast path: for circular analytic-disc strokes, collect
        # the per-stamp (cx, cy, radius, opacity) during the step loop
        # and hand them to the Cython batch kernel in one call after the
        # loop. Replaces thousands of per-stamp numpy allocations with
        # a single native-level inner loop. The elliptical path (chisel
        # brushes) keeps the per-stamp numpy fallback.
        use_fast_disc = (
            use_analytic_disc and _stamp_discs_fast is not None and round_tip
        )
        fast_cxs: List[float] = []
        fast_cys: List[float] = []
        fast_radii: List[float] = []
        fast_opacities: List[float] = []
        fast_caps: List[float] = []
        # Elliptical disc stamps for ``_stamp_ellipses_fast``, in order.
        fast_ellipses: List[Tuple[float, ...]] = []
        # Shaped stamps for ``_stamp_patterns_fast``, in stamping order.
        fast_patterns: List[int] = []
        fast_pattern_params: List[Tuple[float, ...]] = []
        fast_pattern_flips: List[Tuple[bool, bool]] = []

        # Implicit pressure-flow modulation: see _has_implicit_pressure_flow
        # for the rationale. Decided once per stroke (brush-level property,
        # not per-sample) so the OVER accumulation choice below can use it
        # without re-evaluating the condition in every stamp.
        stroke_implicit_pressure_flow = _has_implicit_pressure_flow(brush)
        # Implicit-pressure-flow and soft strokes build up toward a ceiling
        # (``stroke_opacity_ceiling``) instead of keeping the per-pixel MAX;
        # pressure does not scale their flow (CSP renders the same peak at
        # pressure 0.3 and 1.0 for these brushes).
        soft_multiply = is_soft_multiply_pen(brush)
        stroke_accumulate_over = (
            stroke_implicit_pressure_flow or brush.hardness < 0.9
        ) and not soft_multiply
        # Composite-mode-0 paper grain scales the opacity ceiling (applied
        # to the finished stroke alpha below), so the ceiling stays
        # unclamped until then.
        grain_on_ceiling = (
            use_analytic_disc
            and stroke_accumulate_over
            and brush.texture_composite == 0
            and bool(brush.texture_pattern)
            and brush.texture_pattern in pattern_images
        )
        hard_aa_disc = (
            use_analytic_disc and brush.hardness >= 0.9 and brush.anti_alias != 0
        )
        # Accumulating hard discs: CSP's stamp positions and per-stamp rate
        # (see ``phased_stamp_samples``).
        phased_hard = (
            hard_aa_disc
            and stroke_accumulate_over
            and brush.auto_interval_type == AUTO_INTERVAL_SIZE
            and brush.interval_base == 1.0
        )
        dense_soft = use_analytic_disc and brush.hardness < 0.9
        soft_build_up = dense_soft and stroke_accumulate_over
        thin_soft_tip = (
            soft_build_up and brush.hardness <= ACCUMULATING_SOFT_DISC_TIP_MAX_HARDNESS
        )
        # One model per stroke (see ``PEN_SOFT_DISC_TIPS``): a velocity of
        # 0 is taken as not recorded.
        pen_stroke = thin_soft_tip and any(0.0 < p.velocity < 1.0 for p in st.points)
        # Largest cap / flow and the mean texture density the stamps used,
        # for the texture pass on the finished stroke.
        stroke_stats = {
            "cap": 0.0,
            "flow": 0.0,
            "density": 0.0,
            "n": 0,
            "k": 0.0,
            "pen_k": 0.0,
            "pen_n": 0,
        }

        # Thin shaped tips (ThicknessBase < 1) need stamps closer than
        # their squashed width, not one per path sample.
        dense_shaped = shaped and brush.thickness_base < 1.0
        if dense_shaped:
            tex_masks = [thin_tip_mask(m) for m in tex_masks]

        size_build_up = (
            shaped
            and not dense_shaped
            and brush.auto_interval_type == AUTO_INTERVAL_SIZE
        )
        # Soft discs, thin shaped tips and type-2 shaped tips are laid
        # at their own spacing along the path, between path samples too.
        interpolate = dense_soft or dense_shaped or size_build_up

        def stamp_step(stamp_size: float) -> float:
            if dense_shaped:
                return max(
                    1.0, stamp_size * brush.interval_base / 30.0 * brush.thickness_base
                )
            if size_build_up:
                return max(1.0, stamp_size * brush.interval_base / 30.0)
            return max(
                stamp_size * brush.interval_base / 30.0,
                SOFT_DISC_MIN_STEP_PX * ss,
            )

        def draw_stamp(s: VectorSample, tangent_rad: float) -> float:
            """Returns the per-stamp size so the caller can adjust step_px."""
            # Per-stamp curve point. Pressure is used as stored: CSP draws
            # nothing for a pressure-0 sample of a brush whose flow curve
            # starts at 0 (a former 0.1 floor drew those). The disk only
            # stores tilt_x; the runtime "tilt" axis the effector chain
            # consumes is its magnitude.
            cp = CurvePoint(
                pressure=s.pressure,
                velocity=s.velocity,
                smooth=s.smooth,
                tilt=min(1.0, abs(s.tilt_x)),
            )
            # Size and flow effector chains run with random gating off
            # for the line-stamp path (the random modulator never fires
            # for these channels in this code path).
            size_mult = apply_effector(brush.size_effector, 1.0, cp, effector_curves)
            flow_mult = apply_effector(brush.flow_effector, 1.0, cp, effector_curves)
            # Per-control lock bits override the effector chain when set:
            # bit 12 (lock_size) replaces the size multiplier with the literal
            # cp.size, bit 13 (lock_flow) replaces flow with literal cp.flow.
            if s.lock_size:
                size_mult = s.size
            if s.lock_flow:
                flow_mult = s.flow
            flow_mult *= sample_flow_factor(s)
            size = _compute_stamp_size(
                brush, effective_size, size_mult, sample_size_factor(s), shaped_scale
            )
            if size <= 0.0:
                # A zero-size stamp (pressure 0 on a size curve from 0)
                # draws nothing in CSP; the kernels would clamp it to a dot.
                return size
            nominal_size, density_gain, build_up = size, 1.0, 0.0
            if pen_stroke and size / ss <= PEN_SOFT_DISC_TIPS[-1][0]:
                # Pen strokes (see ``PEN_SOFT_DISC_TIPS``).
                render_px, build_up = pen_soft_disc_tip(size / ss)
                size = render_px * ss
            elif thin_soft_tip:
                # Thin accumulating soft discs draw a narrower line than
                # their nominal tip (see ``ACCUMULATING_SOFT_DISC_TIPS``).
                render_px, density_gain = accumulating_soft_disc_tip(size / ss)
                size = render_px * ss
            alpha = _compute_stamp_alpha(per_stamp_alpha, flow_mult, stroke_op)
            cap = 1.0
            if use_analytic_disc and stroke_accumulate_over:
                # Accumulating disc strokes: flow is only the build-up
                # rate; the stroke opacity × the pressure opacity curve
                # sets a ceiling (see ``stroke_opacity_ceiling``). Pen
                # pressure does not scale the flow here: CSP renders the
                # same peak at pressure 0.3 and 1.0 for these brushes.
                alpha = _compute_stamp_alpha(per_stamp_alpha, flow_mult, 1.0)
                # The per-sample flow lowers the ceiling as well as the
                # rate: CSP's fade toward a low-flow point (a square cut
                # end) measured closer to this than to either alone.
                cap = stroke_opacity_ceiling(brush, stroke_op, cp, effector_curves)
                cap *= sample_flow_factor(s)
                if not grain_on_ceiling:
                    cap = min(1.0, cap)
                stroke_stats["cap"] = max(stroke_stats["cap"], cap)
                # The texture pass divides by the brush flow, not the share
                # one phased stamp lays.
                stroke_stats["flow"] = max(stroke_stats["flow"], alpha)
                if phased_hard:
                    alpha *= HARD_DISC_STAMP_RATE
                stroke_stats["density"] += apply_effector(
                    brush.texture_density_effector,
                    brush.texture_density_base,
                    cp,
                    effector_curves,
                )
                stroke_stats["n"] += 1
                if soft_build_up:
                    aspect = (
                        1.0
                        if round_tip
                        else tip_aspect
                        * apply_effector(thick, 1.0, cp, effector_curves)
                    )
                    if build_up:
                        line_density = pen_soft_disc_line_density(alpha, build_up)
                        # The texture cut follows the stroke's mean tip
                        # (see ``PEN_SOFT_DISC_TEXTURE_ASPECT_CUT``).
                        if alpha > 0.0:
                            stroke_stats["pen_k"] += (
                                alpha
                                * line_density
                                * max(1.0, aspect)
                                * PEN_SOFT_DISC_TEXTURE_ASPECT_CUT
                            )
                            stroke_stats["pen_n"] += 1
                    else:
                        line_density = density_gain * soft_disc_line_density(
                            nominal_size, ss, aspect
                        )
                        stroke_stats["k"] = max(stroke_stats["k"], alpha * line_density)
                    alpha = soft_disc_stamp_rate(
                        alpha, brush.hardness, stamp_step(size), size, line_density
                    )
            else:
                # MAX-combined strokes: the implicit linear pressure flow
                # (``FlowEffector`` flags 0x1) or the pressure opacity
                # curve scales each stamp (see ``pressure_alpha_factor``).
                alpha *= pressure_alpha_factor(
                    brush, cp, effector_curves, stroke_implicit_pressure_flow
                )
            if use_analytic_disc:
                # The tip is round unless ThicknessBase or the thickness
                # effector moves its y axis off ``size`` (see
                # ``_compute_stamp_dimensions``); an elliptical tip turns
                # by ``stamp_rotation``.
                if hard_aa_disc:
                    size = (
                        hard_disc_render_diameter(
                            size / ss, brush.anti_alias, stroke_accumulate_over
                        )
                        * ss
                    )
                elif soft_multiply:
                    size = soft_disc_render_diameter(size / ss) * ss
                rx = size / 2.0
                ry = rx
                rot = 0.0
                if not round_tip:
                    ry = (
                        rx
                        * tip_aspect
                        * apply_effector(thick, 1.0, cp, effector_curves)
                    )
                    rot = stamp_rotation(brush, base_rot, s.angle_deg, rng)
                # Accumulating strokes build up toward ``cap``; the rest
                # (hard pens, soft multiply pens) keep the per-pixel MAX.
                #
                # Coordinates are relative to the stroke_alpha buffer, which
                # is sized to the stroke bbox rather than the full canvas.
                if not round_tip and _stamp_ellipses_fast is not None:
                    fast_ellipses.append(
                        (
                            s.x * ss - stroke_alpha_origin[0],
                            s.y * ss - stroke_alpha_origin[1],
                            rx,
                            ry,
                            rot,
                            alpha,
                            cap,
                        )
                    )
                elif use_fast_disc:
                    # Just collect — the batched kernel runs once after
                    # the step loop. ``rx == ry`` holds (not elliptical).
                    fast_cxs.append(s.x * ss - stroke_alpha_origin[0])
                    fast_cys.append(s.y * ss - stroke_alpha_origin[1])
                    fast_radii.append(rx)
                    fast_opacities.append(alpha)
                    fast_caps.append(cap)
                else:
                    disc_alpha_into(
                        stroke_alpha,
                        s.x * ss - stroke_alpha_origin[0],
                        s.y * ss - stroke_alpha_origin[1],
                        rx,
                        ry,
                        brush.hardness,
                        rot,
                        alpha,
                        accumulate=stroke_accumulate_over,
                        cap=cap,
                    )
                return size
            # Shaped brushes: the stamp keeps RotationBase (CSP does not turn
            # it with the line), plus a random turn when RotationEffector
            # has ROTATION_RANDOM. Each stamp builds the stroke alpha up
            # toward stroke opacity × the pressure opacity curve.
            rot = stamp_rotation(brush, base_rot, s.angle_deg, rng)
            counter = pattern_counter[0]
            n_tex = len(tex_masks)
            if order_type == 3:
                pattern_idx = int(rng.random() * n_tex)
            else:
                pattern_idx = pattern_index_for_counter(counter, n_tex, order_type)
            if counter_advances:
                pattern_counter[0] = counter + 1
            if pattern_idx < 0:
                # Play-once order (OrderType 4) has run out of images.
                return size
            flip_h, flip_v = pattern_flips(reverse2, counter, rng.random)
            stroke_stats["density"] += apply_effector(
                brush.texture_density_effector,
                brush.texture_density_base,
                cp,
                effector_curves,
            )
            stroke_stats["n"] += 1
            cap = min(
                1.0,
                stroke_opacity_ceiling(
                    brush, stroke_op, cp, effector_curves, SHAPED_OPACITY_CEILING_GAIN
                ),
            )
            stroke_stats["cap"] = max(stroke_stats["cap"], cap)
            line = None
            if dense_shaped:
                line = (soft_disc_line_density(size, ss), stamp_step(size), tangent_rad)
            thickness = brush.thickness_base * apply_effector(
                thick, 1.0, cp, effector_curves
            )
            rate = min(1.0, per_stamp_alpha * flow_mult)
            if size_build_up:
                rate = min(rate, SHAPED_BUILD_UP_RATE_MAX)
                spacing = max(1.0, size * brush.interval_base * SHAPED_STAMP_INTERVAL)
                rate = 1.0 - (1.0 - rate) ** (stamp_step(size) / spacing)
            cx = (s.x + PATTERN_STAMP_OFFSET_PX) * ss - stroke_alpha_origin[0]
            cy = (s.y + PATTERN_STAMP_OFFSET_PX) * ss - stroke_alpha_origin[1]
            if _stamp_patterns_fast is not None:
                size_x, size_y = pattern_footprint(
                    tex_masks[pattern_idx % n_tex], size, thickness, 1.5 * ss
                )
                fast_patterns.append(pattern_idx % n_tex)
                fast_pattern_params.append(
                    (cx, cy, size_x, size_y, rate, cap, rot) + (line or (0.0, 0.0, 0.0))
                )
                fast_pattern_flips.append((flip_h, flip_v))
                return size
            pattern_alpha_into(
                stroke_alpha,
                tex_masks[pattern_idx % n_tex],
                cx,
                cy,
                size,
                rate,
                cap,
                rot,
                flip_h,
                flip_v,
                thickness,
                line,
                1.5 * ss,
            )
            return size

        if phased_hard:
            for sample, tangent in phased_stamp_samples(
                samples, st.points, closed=st.closed
            ):
                draw_stamp(sample, tangent)
        else:
            accum = 0.0
            last_sample = samples[0]
            if len(samples) >= 2:
                init_tan = float(
                    np.arctan2(samples[1].y - samples[0].y, samples[1].x - samples[0].x)
                )
            else:
                init_tan = 0.0
            last_size = draw_stamp(last_sample, init_tan)
            # Stamping spacing is a function of the *current* stamp's
            # diameter, which varies along the curve when the SizeEffector is
            # pressure-driven. Recompute step_px after every stamp.
            step_px = (
                stamp_step(last_size)
                if interpolate
                else max(1.0, last_size * brush.interval_base / 30.0)
            )
            for i in range(1, len(samples)):
                s = samples[i]
                dx_ = (s.x - last_sample.x) * ss
                dy_ = (s.y - last_sample.y) * ss
                d = float(np.hypot(dx_, dy_))
                if interpolate and d > 0:
                    # Soft discs, thin shaped tips and type-2 shaped tips
                    # need CSP's stamp density, not one stamp per path sample:
                    # place stamps every ``step_px`` along the segment (see
                    # ``SOFT_DISC_MIN_STEP_PX`` and ``SHAPED_STAMP_INTERVAL``).
                    tangent = float(np.arctan2(dy_, dx_))
                    along = 0.0
                    while accum + (d - along) >= step_px:
                        along += step_px - accum
                        last_size = draw_stamp(
                            lerp_sample(last_sample, s, along / d), tangent
                        )
                        step_px = stamp_step(last_size)
                        accum = 0.0
                    accum += d - along
                    last_sample = s
                    continue
                accum += d
                if accum >= step_px:
                    tangent = float(np.arctan2(dy_, dx_)) if d > 0 else init_tan
                    last_size = draw_stamp(s, tangent)
                    step_px = max(1.0, last_size * brush.interval_base / 30.0)
                    accum = 0.0
                last_sample = s

        # Fast path: flush the per-stamp arrays into the native kernel.
        # Does the equivalent of thousands of ``disc_alpha_into`` calls in
        # a single native-side loop — no Python call-overhead per stamp.
        if use_fast_disc and fast_cxs:
            _stamp_discs_fast(
                stroke_alpha,
                np.asarray(fast_cxs, dtype=np.float64),
                np.asarray(fast_cys, dtype=np.float64),
                np.asarray(fast_radii, dtype=np.float64),
                np.asarray(fast_opacities, dtype=np.float64),
                float(brush.hardness),
                bool(stroke_accumulate_over),
                np.asarray(fast_caps, dtype=np.float64)
                if any(c != 1.0 for c in fast_caps)
                else None,
            )

        if fast_ellipses:
            _stamp_ellipses_fast(
                stroke_alpha,
                np.asarray(fast_ellipses, dtype=np.float64),
                float(brush.hardness),
                bool(stroke_accumulate_over),
            )
        if fast_patterns:
            _stamp_patterns_fast(
                stroke_alpha,
                [np.ascontiguousarray(m, dtype=np.uint8) for m in tex_masks],
                np.asarray(fast_patterns, dtype=np.int64),
                np.asarray(fast_pattern_params, dtype=np.float64),
                np.asarray(fast_pattern_flips, dtype=np.uint8),
            )

        # Texture the finished stroke alpha and composite it onto the main
        # buffer in one pass. Only the stroke's bbox slice of ``buf``
        # participates — stroke_alpha is sized to that bbox.
        sx0, sy0 = stroke_alpha_origin
        if cut_edges:
            shift = 0.0 if use_analytic_disc else PATTERN_STAMP_OFFSET_PX
            clip_to_cut_edges(
                stroke_alpha,
                stroke_alpha_origin,
                ss,
                cut_edges,
                (cut_dx + shift, cut_dy + shift),
                brush.anti_alias != 0,
            )
        sh, sw = stroke_alpha.shape
        # Apply the brush's paper-grain texture per-pixel to the
        # stroke alpha plane before compositing.
        if brush.texture_pattern and brush.texture_pattern in pattern_images:
            tex = pattern_images[brush.texture_pattern]
            bright = (
                brush.texture_brightness
                if hasattr(brush, "texture_brightness")
                else 0.0
            )
            contrast = (
                brush.texture_contrast if hasattr(brush, "texture_contrast") else 1.0
            )
            grain = _sample_paper_grain_patch(
                tex,
                sh,
                sw,
                sx0,
                sy0,
                brush.texture_scale,
                ss,
                brightness=bright,
                contrast=contrast,
                block_average=brush.texture_composite == 2,
                origin=layer_offset or (0, 0),
                rotate_deg=brush.texture_rotate,
            )
            # Mean texture density over the stamps (``TextureDensityEffector``).
            mean_density = (
                stroke_stats["density"] / stroke_stats["n"]
                if stroke_stats["n"]
                else float(brush.texture_density_base)
            )
            if grain_on_ceiling:
                # Composite mode 0: the grain scales the stroke's
                # opacity ceiling by ``1 - density * (1 - grain)``
                # (see ``TEXTURE_DENSITY_GAIN``) and the result is
                # clamped afterwards, so a stroke whose ceiling exceeds
                # 1 shows the grain only in its darkest dips (CSP: ~3%
                # ink loss at a 1.2 ceiling, ~13% at 0.6), not as a
                # full multiply.
                density = TEXTURE_DENSITY_GAIN * mean_density
                stroke_alpha *= 1.0 - density * (1.0 - grain)
                np.minimum(stroke_alpha, 1.0, out=stroke_alpha)
            elif brush.texture_composite == 2 and not shaped and stroke_stats["n"]:
                subtract_texture(
                    stroke_alpha,
                    grain,
                    min(1.0, mean_density),
                    stroke_stats["flow"],
                    min(1.0, stroke_stats["cap"]),
                    (
                        stroke_stats["pen_k"] / stroke_stats["pen_n"]
                        if stroke_stats["pen_n"]
                        else stroke_stats["k"]
                    )
                    or None,
                )
            elif shaped:
                # Shaped strokes lose ``density × (1 - grain)`` of their
                # alpha where the tip covers them fully, less where it
                # covers them in part: a 0.89-density texture whose grain
                # averages 0.73 holds a full line at ~0.78 in CSP at any
                # stroke opacity (0.3 / 0.6 / 1.0 → 0.24 / 0.46 / 0.78),
                # while thin real lines keep more of their faint edges
                # (CSP's render with and without the texture, per alpha
                # level: 0.84 / 0.85 / 0.83 / 0.77 from 0.1 to 1.0).
                # Scaling the loss by the square root of the coverage (alpha
                # over the stroke's ceiling) follows both (0.88 / 0.82 /
                # 0.81 / 0.78); a flat loss took 0.74-0.78 everywhere.
                coverage = np.minimum(
                    stroke_alpha / max(stroke_stats["cap"], 1e-6), 1.0
                )
                stroke_alpha *= 1.0 - min(1.0, mean_density) * (1.0 - grain) * np.sqrt(
                    coverage
                )
            else:
                stroke_alpha *= grain
        buf_region = buf[sy0 : sy0 + sh, sx0 : sx0 + sw]
        # ``brush.composite_mode`` selects the per-stroke blend
        # formula. CSP exposes a dozen+ modes; the fixture set uses
        # Normal (0), Multiply (2) and Erase (27).
        if brush.composite_mode == ERASE_COMPOSITE_MODE:
            erase_alpha_onto(buf_region, stroke_alpha)
        elif brush.composite_mode == 2:
            _soft_pen_multiply_or_fallback(
                brush,
                buf_region,
                stroke_alpha,
                color,
                multiply_cascade_depth=multiply_cascade_depth,
            )
        else:
            composite_alpha_onto(buf_region, stroke_alpha, color)

    # Finalize the raster. For a vector-heavy file whose strokes only cover
    # a small region of the canvas, the full-canvas ss-reduce and uint8
    # cast dominate the remaining time (post round-1 of #19) because they
    # touch every pixel regardless of whether a stroke painted there. Use
    # ``blob_bbox`` to limit both passes to the union of all stroke bboxes;
    # untouched regions are already zeros in ``buf`` and stay zeros in the
    # output.
    #
    # CLIP's coverage→alpha conversion is ``min(255, floor(alpha * 256))``
    # — matches its internal ``coverage >> 7`` (15-bit coverage into 8-bit).
    # Differs by one unit from the naïve ``alpha * 255`` at most alpha values.
    rendered = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    if blob_bbox is not None:
        # Align the union bbox outward to supersample tile boundaries so
        # the reshape math works. Division is in supersampled space.
        bx0, by0, bx1, by1 = blob_bbox
        ub_x0 = (bx0 // ss) * ss
        ub_y0 = (by0 // ss) * ss
        ub_x1 = min(canvas_w * ss, -(-bx1 // ss) * ss)
        ub_y1 = min(canvas_h * ss, -(-by1 // ss) * ss)
        if ub_x1 > ub_x0 and ub_y1 > ub_y0:
            region_h = (ub_y1 - ub_y0) // ss
            region_w = (ub_x1 - ub_x0) // ss
            # Downsample in premultiplied-alpha space. ``buf`` stores
            # straight (un-premultiplied) RGBA. Averaging straight RGB
            # across ss×ss tiles that include never-painted (0,0,0,0)
            # neighbors pulls the RGB channels down toward zero — showing
            # as a dark ring around each stroke even though the alpha
            # channel averages correctly (kakidashi-kun #96, Y4 LOSS/A2
            # nuri had visible black edges around every dessin-pencil
            # stroke). Premultiplying before the reduce, then un-
            # premultiplying after, keeps the stroke color at its painted
            # value while the averaged alpha correctly reflects coverage.
            #
            # The Cython ``_reduce_and_cast_fast`` fast path hard-codes
            # the straight-space average and is skipped here; porting it
            # to premult-aware math is a follow-up (see #47).
            if ss > 1:
                tile = buf[ub_y0:ub_y1, ub_x0:ub_x1].astype(np.float32, copy=True)
                alpha = tile[..., 3:4]
                tile[..., :3] = tile[..., :3] * alpha  # straight -> premult
                tiled = tile.reshape(region_h, ss, region_w, ss, 4)
                reduced = np.einsum("hswSc->hwc", tiled) * (1.0 / (ss * ss))
                safe_a = np.where(reduced[..., 3:4] > 1e-6, reduced[..., 3:4], 1.0)
                reduced[..., :3] = reduced[..., :3] / safe_a  # premult -> straight
            else:
                reduced = buf[ub_y0:ub_y1, ub_x0:ub_x1]
            # CLIP's coverage→alpha conversion is ``min(255, floor(alpha * 256))``.
            rendered[
                ub_y0 // ss : ub_y0 // ss + region_h,
                ub_x0 // ss : ub_x0 // ss + region_w,
            ] = np.minimum(255, (reduced * 256).astype(np.int32)).astype(np.uint8)
    return rendered, skipped


def vector_layer_offsets(dfs: Dict[str, pd.DataFrame]) -> Dict[str, Tuple[int, int]]:
    """Return ``{vector_data_key: (LayerOffsetX, LayerOffsetY)}`` for vectors
    whose owning layer has been moved.

    Stroke coordinates are stored in layer space; moving a vector layer
    only updates the layer's offset, which CSP adds when it draws the
    strokes (``LayerRenderOffscrOffsetX/Y`` describes the cached raster
    and does not move them). ``ClipLayer.bbox`` places the resulting
    canvas-sized vector render unshifted. Zero offsets are omitted.
    """
    layer_df = dfs.get("Layer")
    vector_df = dfs.get("VectorObjectList")
    if layer_df is None or vector_df is None or len(vector_df) == 0:
        return {}
    if "LayerOffsetX" not in layer_df or "LayerOffsetY" not in layer_df:
        return {}
    offsets: Dict[int, Tuple[int, int]] = {}
    for mid, ox, oy in zip(
        layer_df["MainId"], layer_df["LayerOffsetX"], layer_df["LayerOffsetY"]
    ):
        if pd.isna(mid) or pd.isna(ox) or pd.isna(oy) or (ox, oy) == (0, 0):
            continue
        offsets[int(mid)] = (int(ox), int(oy))
    out: Dict[str, Tuple[int, int]] = {}
    for key, lid in zip(vector_df["VectorData"], vector_df["LayerId"]):
        if key is None or pd.isna(lid):
            continue
        off = offsets.get(int(lid))
        if off is None:
            continue
        try:
            out[key.decode("ascii") if isinstance(key, bytes) else str(key)] = off
        except UnicodeDecodeError:
            continue
    return out


def parse_layer_strokes(
    blob: bytes, offset: Optional[Tuple[int, int]] = None
) -> List[VectorStroke]:
    """Parse a vector blob and move its strokes to canvas space by the
    owning layer's ``offset`` (see ``vector_layer_offsets``)."""
    strokes = parse_vector_binary(blob)
    if offset:
        dx, dy = offset
        for stroke in strokes:
            for p in stroke.points:
                p.x += dx
                p.y += dy
    return strokes


def _compute_multiply_cascade_depths(
    dfs: Dict[str, pd.DataFrame],
) -> Dict[str, int]:
    """Return ``{vector_data_key: number of MULTIPLY blend ancestors}``.

    Keys are the ``clip_data`` dict keys that ``rasterize_vectors``
    iterates (``VectorObjectList.VectorData`` external-id strings).
    Depth counts MULTIPLY (``LayerComposite == 2``) on the vector's
    owning layer itself and every ancestor group. A leaf under
    ``LOSS[MUL] -> A[MUL]`` returns 2; under a single MULTIPLY group
    returns 1; otherwise 0.

    Used by ``_soft_pen_multiply_or_fallback`` to dampen colored stroke
    saturation under MULTIPLY cascades, countering the compositor's
    hue-amplification effect on non-black sources (Y4 LOSS/A2 cyan
    appeared over-saturated vs CSP GT; Issue #44 Phase B3).

    Returns ``{}`` on missing tables; callers treat a miss as depth 0.
    """
    layer_df = dfs.get("Layer")
    vector_df = dfs.get("VectorObjectList")
    if (
        layer_df is None
        or len(layer_df) == 0
        or vector_df is None
        or len(vector_df) == 0
    ):
        return {}

    main_ids = layer_df["MainId"].to_list()
    layer_folder = layer_df["LayerFolder"].to_list()
    first_child = layer_df["LayerFirstChildIndex"].to_list()
    next_idx = layer_df["LayerNextIndex"].to_list()
    composite = layer_df["LayerComposite"].to_list()

    id_to_pos = {mid: i for i, mid in enumerate(main_ids)}
    parent_of: Dict[int, int] = {}
    for i, mid in enumerate(main_ids):
        if not (int(layer_folder[i]) & 0x10):  # LayerFolderBit.IS_FOLDER
            continue
        child_id = int(first_child[i])
        while child_id != 0:
            parent_of[child_id] = mid
            pos = id_to_pos.get(child_id)
            if pos is None:
                break
            child_id = int(next_idx[pos])

    MULTIPLY_VALUE = 2  # LayerComposite.MULTIPLY

    def count_cascade(mid: int) -> int:
        n = 0
        pos = id_to_pos.get(mid)
        if pos is not None and int(composite[pos]) == MULTIPLY_VALUE:
            n += 1
        parent = parent_of.get(mid, 0)
        while parent != 0:
            p_pos = id_to_pos.get(parent)
            if p_pos is None:
                break
            if int(composite[p_pos]) == MULTIPLY_VALUE:
                n += 1
            parent = parent_of.get(parent, 0)
        return n

    layer_id_to_depth = {mid: count_cascade(mid) for mid in main_ids}
    result: Dict[str, int] = {}
    for vdata, lid in zip(
        vector_df["VectorData"].to_list(), vector_df["LayerId"].to_list()
    ):
        if vdata is None:
            continue
        try:
            key = (
                vdata.decode("ascii")
                if isinstance(vdata, (bytes, bytearray))
                else str(vdata)
            )
        except UnicodeDecodeError:
            continue
        result[key] = layer_id_to_depth.get(int(lid), 0)
    return result


def rasterize_vectors(
    clip_data: Dict[str, Union[Dict[int, bytes], bytes, np.ndarray]],
    dfs: Dict[str, pd.DataFrame],
    canvas_shape: Tuple[int, int],
) -> None:
    """Mutate ``clip_data`` in place: each raw-bytes vector entry becomes an
    ``np.ndarray`` render.

    Vectors are independent (each raw-bytes entry maps to a single output
    ndarray on its own key), so when there are enough of them to amortize
    the process-pool startup cost, we fan them out across worker
    processes. Thresholds + worker count are tuned on the Y4 fixture
    (18 vectors, ~8 s sequential). Below the threshold we stay on the
    original serial path to avoid pickling the ``dfs`` DataFrames when
    we would not recover the cost.

    Uses the line-stamp renderer when the brush is in line-stamp mode
    (``SprayFlag == 0``). Falls back to the legacy Bresenham-line renderer for
    spray brushes or when line-stamp cannot resolve a pattern.
    """
    brush_styles = dfs.get("BrushStyle")
    pattern_images = extract_brush_pattern_images(clip_data, dfs)
    multiply_cascade_depths = _compute_multiply_cascade_depths(dfs)
    layer_offsets = vector_layer_offsets(dfs)

    # Collect vector tasks up front so we know whether to parallelize.
    tasks = [
        (key, value)
        for key, value in list(clip_data.items())
        if isinstance(value, bytes)
    ]
    if not tasks:
        return

    # Serial path for small vector counts: process spawn + dfs pickling
    # dominates the Y4 bench once vector count drops below ~4.
    #
    # Also force serial when we are *already* inside a spawned worker:
    # on macOS Python 3.13+ ``multiprocessing`` defaults to the ``spawn``
    # start method, which re-imports the caller's script. If a caller
    # that invokes ``rasterize_vectors`` lacks an ``if __name__ ==
    # "__main__":`` guard, each worker would recursively spawn more
    # workers and the whole run deadlocks or thrashes. The MainProcess
    # check keeps the parallel path reachable from top-level scripts
    # (the standard Python multiprocessing contract) while making the
    # recursion impossible even when a caller script is malformed.
    is_main_process = multiprocessing.current_process().name == "MainProcess"
    use_parallel = (
        is_main_process
        and len(tasks) >= 4
        and os.environ.get("CLIP_TOOLS_NO_PARALLEL_VECTORS") != "1"
    )
    ctx_args = (
        canvas_shape,
        brush_styles,
        pattern_images,
        dfs,
        multiply_cascade_depths,
        layer_offsets,
    )

    if use_parallel:
        # Each worker holds a full-canvas supersampled float32 buffer per
        # layer (about 1 GiB for a large page), so the pool is sized by
        # free memory as well as by CPUs.
        per_layer = vector_layer_peak_bytes(canvas_shape, brush_styles)
        available = psutil.virtual_memory().available
        cpus = os.cpu_count() or 1
        workers = vector_worker_count(len(tasks), per_layer, available, cpus)
        logger.info(
            "vector layers: %d, workers: %d (cpus %d, available %.1f GiB, "
            "about %.2f GiB per layer)",
            len(tasks),
            workers,
            cpus,
            available / GIB,
            per_layer / GIB,
        )
        if workers > 1:
            try:
                # Workers share ``brush_styles`` / ``pattern_images`` / ``dfs``
                # via the initializer so each task payload is just the
                # per-vector bytes blob (cheap to pickle).
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_rasterize_vectors_worker_init,
                    initargs=ctx_args,
                ) as pool:
                    try:
                        for key, rendered in pool.map(_rasterize_one, tasks):
                            clip_data[key] = rendered
                    except BaseException:
                        # Leaving the ``with`` would otherwise wait for every
                        # queued layer, still short of memory.
                        pool.shutdown(cancel_futures=True)
                        raise
                return
            except (MemoryError, BrokenProcessPool) as e:
                tasks = [(k, v) for k, v in tasks if isinstance(clip_data[k], bytes)]
                logger.warning(
                    "parallel vector rendering failed (%s: %s); rendering the "
                    "remaining %d layers in this process",
                    type(e).__name__,
                    e,
                    len(tasks),
                )

    # Serial path: the same per-layer function as the workers, run here.
    _rasterize_vectors_worker_init(*ctx_args)
    try:
        for task in tasks:
            key, rendered = _rasterize_one(task)
            clip_data[key] = rendered
    finally:
        _WORKER_CTX.clear()
