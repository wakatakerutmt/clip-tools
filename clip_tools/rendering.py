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
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import psutil
import pandas as pd

from clip_tools._extensions import missing_extension_message
from clip_tools.brush_dynamics import (
    CurvePoint,
    MsvcRandom,
    apply_effector,
)
from clip_tools.sqlite_records import BrushEffectorGraphDataRecord
from clip_tools.brush_pattern import (
    extract_brush_pattern_images,
    get_pattern_style_images,
    get_pattern_style_order,
    pattern_index_for_counter,
)
from clip_tools.stamp import (
    ACCUMULATING_SOFT_DISC_TIP_MAX_HARDNESS,
    AUTO_INTERVAL_SIZE,
    ERASE_COMPOSITE_MODE,
    HARD_DISC_STAMP_RATE,
    PATTERN_STAMP_OFFSET_PX,
    PEN_SOFT_DISC_TEXTURE_ASPECT_CUT,
    PEN_SOFT_DISC_TIPS,
    SHAPED_BUILD_UP_RATE_MAX,
    SHAPED_OPACITY_CEILING_GAIN,
    SHAPED_STAMP_INTERVAL,
    SOFT_DISC_MIN_STEP_PX,
    TEXTURE_DENSITY_GAIN,
    accumulating_soft_disc_tip,
    composite_alpha_onto,
    composite_q15_alpha_onto,
    compute_stamp_alpha,
    compute_stamp_dimensions,
    compute_stamp_size,
    disc_alpha_into,
    effector_upper_bound,
    erase_alpha_onto,
    hard_disc_render_diameter,
    has_implicit_pressure_flow,
    is_soft_multiply_pen,
    paper_grain_texels,
    pattern_alpha_into,
    pattern_flips,
    pattern_footprint,
    pen_soft_disc_line_density,
    pen_soft_disc_tip,
    phased_stamp_samples,
    pressure_alpha_factor,
    q15_stamp_pattern_into_alpha,
    sample_flow_factor,
    sample_paper_grain_patch,
    sample_size_factor,
    soft_disc_line_density,
    soft_disc_render_diameter,
    soft_disc_stamp_rate,
    soft_pen_multiply_or_fallback,
    stamp_rotation,
    stroke_opacity_ceiling,
    subtract_texture,
    thin_tip_mask,
)
from clip_tools.structs.vector import parse_vector_binary, rasterize_polylines
from clip_tools.stroke_cut import (
    clip_to_cut_edges,
    drop_cut_middles,
    fade_square_cut_ends,
    settle_cut_edges,
    split_cut_ends,
)
from clip_tools.stroke_path import (
    CLIP_SUBPIXEL_OFFSET_AA_OFF,
    CLIP_SUBPIXEL_OFFSET_AA_ON,
    lerp_sample,
    sample_curve_points,
)
from clip_tools.types import BrushStyle, VectorSample, VectorStroke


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
# * ``stamp._composite_alpha_onto_fast`` (imported there) runs the
#   per-stroke Porter-Duff alpha-over in ``stamp.composite_alpha_onto``.
# * ``_reduce_and_cast_fast`` fuses the final supersample reduce +
#   uint8 quantization into a single pass over the painted region.
#
# * ``_stamp_ellipses_fast`` batches elliptical / turned disc stamps.
# * ``_stamp_patterns_fast`` batches shaped-brush (pattern image) stamps.
try:
    from clip_tools._rendering_fast import (
        reduce_and_cast as _reduce_and_cast_fast,
        stamp_discs_circular as _stamp_discs_fast,
        stamp_discs_elliptical as _stamp_ellipses_fast,
        stamp_patterns as _stamp_patterns_fast,
    )
except ImportError as e:
    raise ImportError(missing_extension_message("clip_tools._rendering_fast", e)) from e


# -----------------------------------------------------------------------------
# Spray scatter angles
# -----------------------------------------------------------------------------


# 1°-spaced sin/cos LUT for the spray scatter angle. Integer-degree
# truncation matters for sub-pixel position alignment vs the source
# renderer's stamp positions.
SIN_LUT_DEG = np.sin(np.deg2rad(np.arange(360, dtype=np.float64)))
COS_LUT_DEG = np.cos(np.deg2rad(np.arange(360, dtype=np.float64)))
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
        grain = paper_grain_texels(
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

        stamp_long, stamp_short = compute_stamp_dimensions(brush, brush_size, ss)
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
        # ``compute_stamp_size``); the ``max(1.0, texture_scale)`` factor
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

        # Implicit pressure-flow modulation: see has_implicit_pressure_flow
        # for the rationale. Decided once per stroke (brush-level property,
        # not per-sample) so the OVER accumulation choice below can use it
        # without re-evaluating the condition in every stamp.
        stroke_implicit_pressure_flow = has_implicit_pressure_flow(brush)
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
            size = compute_stamp_size(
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
                # their nominal tip (see ``stamp.ACCUMULATING_SOFT_DISC_TIPS``).
                render_px, density_gain = accumulating_soft_disc_tip(size / ss)
                size = render_px * ss
            alpha = compute_stamp_alpha(per_stamp_alpha, flow_mult, stroke_op)
            cap = 1.0
            if use_analytic_disc and stroke_accumulate_over:
                # Accumulating disc strokes: flow is only the build-up
                # rate; the stroke opacity × the pressure opacity curve
                # sets a ceiling (see ``stroke_opacity_ceiling``). Pen
                # pressure does not scale the flow here: CSP renders the
                # same peak at pressure 0.3 and 1.0 for these brushes.
                alpha = compute_stamp_alpha(per_stamp_alpha, flow_mult, 1.0)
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
                # ``compute_stamp_dimensions``); an elliptical tip turns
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
            # has ``stamp.ROTATION_RANDOM``. Each stamp builds the stroke alpha up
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
            grain = sample_paper_grain_patch(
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
            soft_pen_multiply_or_fallback(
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

    Used by ``soft_pen_multiply_or_fallback`` to dampen colored stroke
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
