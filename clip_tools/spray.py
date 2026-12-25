"""Spray brushes: pattern stamps scattered around the stroke path.

Split out of ``rendering.py`` (ADR 0087 of the downstream project);
``rendering.render_vector_line_stamp`` hands spray strokes to
``render_spray_stroke``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from clip_tools.brush_dynamics import CurvePoint, MsvcRandom, apply_effector
from clip_tools.brush_pattern import (
    get_pattern_style_images,
    get_pattern_style_order,
    pattern_index_for_counter,
)
from clip_tools.stamp import (
    ERASE_COMPOSITE_MODE,
    composite_q15_alpha_onto,
    disc_alpha_into,
    erase_alpha_onto,
    paper_grain_texels,
    pattern_flips,
    q15_stamp_pattern_into_alpha,
    sample_size_factor,
)
from clip_tools.layer_buffer import TiledLayerBuffer
from clip_tools.stroke_path import sample_curve_points
from clip_tools.types import BrushStyle, VectorSample, VectorStroke


# 1°-spaced sin/cos LUT for the spray scatter angle. Integer-degree
# truncation matters for sub-pixel position alignment vs the source
# renderer's stamp positions.
SIN_LUT_DEG = np.sin(np.deg2rad(np.arange(360, dtype=np.float64)))
COS_LUT_DEG = np.cos(np.deg2rad(np.arange(360, dtype=np.float64)))


def render_spray_stroke(
    st: VectorStroke,
    brush: BrushStyle,
    buf: TiledLayerBuffer,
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

    canvas_h_ss, canvas_w_ss = buf.shape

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
    # Particles without a pattern draw soft discs into one zeroed plane, made
    # at the first such particle and cleared again after each (``emit_stamp``).
    disc_scratch: Optional[np.ndarray] = None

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
            nonlocal disc_scratch
            if disc_scratch is None:
                disc_scratch = np.zeros(buf.shape, dtype=np.float32)
            rx = size / 2.0
            box = disc_alpha_into(
                disc_scratch,
                cx,
                cy,
                rx,
                rx,
                brush.hardness,
                0.0,
                alpha,
                accumulate=False,
            )
            if box is None:
                return
            # Convert to Q15 and additive-blend into the stroke buffer. Only
            # the box the disc was drawn in can be non-zero, and a zero disc
            # leaves the stroke buffer as it is, so the blend runs on that box
            # alone. A whole-canvas blend per particle took hours on dense
            # sprays.
            stamp_alpha = disc_scratch[box]
            disc_q15 = np.minimum(0x8000, (stamp_alpha * 0x8000).astype(np.int32))
            sb = stroke_alpha_q15[box].astype(np.int32)
            active = sb < disc_q15
            sb = np.where(active, sb + (((disc_q15 - sb) * disc_q15) >> 15), sb)
            np.clip(sb, 0, 0x8000, out=sb)
            stroke_alpha_q15[box] = sb.astype(np.uint16)
            stamp_alpha[...] = 0.0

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

    # Everything below runs on the box the particles covered: a full-canvas
    # grain and composite per stroke took about a second each, hours on a
    # file with thousands of spray strokes.
    rows = np.flatnonzero(stroke_alpha_q15.any(axis=1))
    if rows.size == 0:
        return
    cols = np.flatnonzero(stroke_alpha_q15.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    stroke_alpha_q15 = stroke_alpha_q15[y0:y1, x0:x1]

    # Apply the secondary canvas-grain texture
    # multiplicatively to the stroke alpha plane before compositing. Each
    # buffer pixel `p` is scaled by the wrap-tiled grain at that canvas
    # location: `p = (p * tex_density) >> 15`. `TextureScale` (×ss to map
    # from canvas-pixel space) controls the tiling rate; the tile is anchored
    # at the layer offset and turned by TextureRotate as on the line path.
    if secondary_tex is not None:
        grain = paper_grain_texels(
            secondary_tex,
            y1 - y0,
            x1 - x0,
            x0,
            y0,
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
        buf.apply(
            x0, y0, stroke_alpha_q15.astype(np.float32) / 32768.0, erase_alpha_onto
        )
    else:
        buf.apply(
            x0,
            y0,
            stroke_alpha_q15,
            lambda region, q15: composite_q15_alpha_onto(region, q15, color),
        )
