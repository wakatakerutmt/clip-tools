"""Vector-stroke rasterization of one layer: resolve each stroke's
BrushStyle and stamp its brush along the sampled path
(:func:`render_vector_line_stamp`). The per-layer driver and its worker
processes are in ``vector_layers``.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from clip_tools._extensions import missing_extension_message
from clip_tools.brush_dynamics import (
    CurvePoint,
    apply_effector,
)
from clip_tools.sqlite_records import BrushEffectorGraphDataRecord
from clip_tools.layer_buffer import TiledLayerBuffer
from clip_tools.brush_pattern import (
    get_pattern_style_images,
    get_pattern_style_order,
    pattern_index_for_counter,
)
from clip_tools.spray import render_spray_stroke
from clip_tools.constants import ERASE_COMPOSITE_MODES
from clip_tools.stamp import (
    FIXED_INTERVAL_TYPE,
    ACCUMULATING_SOFT_DISC_TIP_MAX_HARDNESS,
    AUTO_INTERVAL_SIZE,
    HARD_DISC_STAMP_RATE,
    PATTERN_STAMP_OFFSET_PX,
    PEN_SOFT_DISC_TEXTURE_ASPECT_CUT,
    PEN_SOFT_DISC_TIPS,
    SHAPED_BUILD_UP_MIN_SIZE_PX,
    SHAPED_BUILD_UP_RATE_MAX,
    SHAPED_FLOW_EXPONENT,
    SHAPED_OPACITY_CEILING_GAIN,
    PLAIN_TIP_INTERVAL_TYPE,
    plain_tip_scale,
    plain_tip_size,
    SHAPED_STAMP_INTERVAL,
    SHAPED_TYPE1_STAMP_INTERVAL,
    PER_SAMPLE_TEXTURE_COMPOSITE,
    STAMP_INTERVAL_TYPE,
    paper_texture,
    SOFT_DISC_MIN_STEP_PX,
    TEXTURE_DENSITY_GAIN,
    COMPOSITE4_TIP_SCALE,
    STAMP_SUBTRACT_GAIN,
    TEXTURE_PER_STAMP,
    accumulating_soft_disc_tip,
    alias_off_edges,
    built_up,
    hard_flat_shaped_tip,
    flat_soft_disc,
    FLAT_SOFT_DISC_LONG_AXIS,
    composite_alpha_onto,
    composite4_texture,
    compute_stamp_alpha,
    compute_stamp_dimensions,
    compute_stamp_size,
    disc_alpha_into,
    effector_upper_bound,
    erase_alpha_onto,
    hard_disc_render_diameter,
    has_implicit_pressure_flow,
    has_pressure_opacity_curve,
    is_soft_multiply_pen,
    pattern_alpha_into,
    pattern_flips,
    pattern_footprint,
    pen_soft_disc_line_density,
    pen_soft_disc_tip,
    phased_stamp_samples,
    pressure_alpha_factor,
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
# Top-level renderers
# -----------------------------------------------------------------------------


INK_SPAN_ROWS = 64
"""Height, in supersampled rows, of the bands ``ink_spans`` splits a
stroke's alpha plane into."""


def ink_spans(
    alpha: np.ndarray, band: int = INK_SPAN_ROWS
) -> List[Tuple[int, int, int, int]]:
    """``(r0, r1, c0, c1)`` boxes that together hold every nonzero pixel of
    ``alpha``: one per band of ``band`` rows that has ink, trimmed to the
    band's inked rows and columns. Bands without ink are left out."""
    inked = alpha != 0
    spans = []
    for b0 in range(0, alpha.shape[0], band):
        block = inked[b0 : b0 + band]
        cols = np.flatnonzero(block.any(axis=0))
        if cols.size == 0:
            continue
        rows = np.flatnonzero(block.any(axis=1))
        spans.append(
            (b0 + int(rows[0]), b0 + int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)
        )
    return spans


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


def resolve_brushes(
    strokes: List[VectorStroke], brush_styles: Optional[pd.DataFrame]
) -> Dict[int, BrushStyle]:
    """Each stroke's brush by id, from the file's ``BrushStyle`` table; ids
    missing from the table use ``default_brush``. Empty without a table
    (every stroke then uses ``default_brush``)."""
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
    return brushes


def _disc_coverage(
    shape: Tuple[int, int],
    hardness: float,
    cxs: List[float],
    cys: List[float],
    radii: List[float],
    ellipses: List[Tuple[float, ...]],
    slow_discs: List[Tuple[float, ...]],
) -> np.ndarray:
    """The stroke's disc stamps again, at opacity 1 and MAX-combined: how
    much of each pixel they cover (see ``alias_off_edges``)."""
    cov = np.zeros(shape, dtype=np.float32)
    if cxs:
        _stamp_discs_fast(
            cov,
            np.asarray(cxs, dtype=np.float64),
            np.asarray(cys, dtype=np.float64),
            np.asarray(radii, dtype=np.float64),
            np.ones(len(cxs), dtype=np.float64),
            float(hardness),
            False,
            None,
        )
    if ellipses:
        rows = np.asarray(ellipses, dtype=np.float64)
        rows[:, 5:7] = 1.0
        _stamp_ellipses_fast(cov, rows, float(hardness), False)
    for cx, cy, rx, ry, rot in slow_discs:
        disc_alpha_into(cov, cx, cy, rx, ry, hardness, rot, 1.0)
    return cov


def _over_op(color, region: np.ndarray, alpha: np.ndarray) -> None:
    composite_alpha_onto(region, alpha, color)


def _soft_pen_op(
    brush, color, depth: int, region: np.ndarray, alpha: np.ndarray
) -> None:
    soft_pen_multiply_or_fallback(
        brush, region, alpha, color, multiply_cascade_depth=depth
    )


def render_vector_line_stamp(
    strokes: List[VectorStroke],
    canvas_shape: Tuple[int, int],
    brush_styles: Optional[pd.DataFrame],
    pattern_images: Dict[int, np.ndarray],
    dfs: Dict[str, pd.DataFrame],
    multiply_cascade_depth: int = 0,
    layer_offset: Optional[Tuple[int, int]] = None,
    brushes: Optional[Dict[int, BrushStyle]] = None,
) -> np.ndarray:
    """Line-stamp renderer: walk each stroke's sampled path, stamp brush texture.

    ``SprayFlag != 0`` strokes are handed to ``spray.render_spray_stroke``.
    Returns the canvas-sized uint8 RGBA layer (all zero without strokes).

    Supersampling factor is chosen from the max ``AntiAlias`` level across
    all strokes, so one buffer serves the whole layer. It is made in tiles
    where strokes composite (``layer_buffer.TiledLayerBuffer``).

    ``layer_offset`` is the owning layer's offset (see
    ``vector_layers.vector_layer_offsets``); it anchors the paper grain, while the strokes
    themselves are expected in canvas space already (``parse_layer_strokes``).

    ``brushes`` gives each stroke's brush by id directly, in place of
    looking it up in ``brush_styles``; ids not in it use ``default_brush``.
    """
    canvas_h, canvas_w = canvas_shape

    if brushes is None:
        brushes = resolve_brushes(strokes, brush_styles)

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
    buf = TiledLayerBuffer(canvas_shape, ss)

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
        # painted stripe (not its transparent padding) matches brush_size,
        # except a hard flat type-2 tip's (``hard_flat_shaped_tip``).
        shaped = brush.pattern_style > 0
        if shaped and not hard_flat_shaped_tip(brush):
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

        # Compute the stroke's bounding box in supersampled coordinates. It
        # sizes the per-stroke alpha accumulator, so the composite onto the
        # layer runs only over the touched region (round-1 of #19).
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
        # ``brush.texture_scale`` is not part of the stamp size (see
        # ``compute_stamp_size``), so it is not part of the bound either: a
        # 12.5 texture scale made the box of a 30 px stroke ~1500 px wide.
        if not samples:
            continue
        xs = [s.x * ss for s in samples]
        ys = [s.y * ss for s in samples]
        max_s_size = max((s.size for s in samples), default=1.0)
        max_stamp_radius = (
            effective_size
            * 4.0
            * max(1.0, max_s_size) ** 2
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
        fast_cuts: List[float] = []
        # Elliptical disc stamps for ``_stamp_ellipses_fast``, in order.
        fast_ellipses: List[Tuple[float, ...]] = []
        # Disc stamps of the per-stamp numpy path, kept for the coverage
        # pass of an anti-aliasing-off hard stroke (see ``alias_off_edges``).
        aliased_hard = (
            use_analytic_disc and brush.anti_alias == 0 and brush.hardness >= 0.9
        )
        slow_discs: List[Tuple[float, ...]] = []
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
            and paper_texture(brush, pattern_images) is not None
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

        # Type-2 shaped tips build up in proportion to their size, thin
        # ones too (AUTO_INTERVAL_SIZE); full-width type-1 tips as well, at
        # their own spacing (STAMP_INTERVAL_TYPE).
        size_build_up = shaped and (
            brush.auto_interval_type == AUTO_INTERVAL_SIZE
            or (
                brush.auto_interval_type == STAMP_INTERVAL_TYPE
                and brush.thickness_base >= 1.0
                and not (
                    brush.texture_composite == PER_SAMPLE_TEXTURE_COMPOSITE
                    and paper_texture(brush, pattern_images) is not None
                )
            )
        )
        build_up_interval = (
            SHAPED_TYPE1_STAMP_INTERVAL
            if brush.auto_interval_type == STAMP_INTERVAL_TYPE
            else SHAPED_STAMP_INTERVAL
        )
        # Type-2 stamps build toward full alpha and the finished stroke is
        # clipped at its ceiling (``SHAPED_OPACITY_CEILING_GAIN``), when the
        # ceiling is one value for the whole stroke.
        clip_at_ceiling = (
            shaped
            and brush.auto_interval_type == AUTO_INTERVAL_SIZE
            and not has_pressure_opacity_curve(brush)
        )
        # Other thin shaped tips (ThicknessBase < 1) need stamps closer than
        # their squashed width, not one per path sample.
        dense_shaped = shaped and not size_build_up and brush.thickness_base < 1.0
        if dense_shaped:
            tex_masks = [thin_tip_mask(m) for m in tex_masks]
        # Plain (type-3) image tips are laid between path samples too, at the
        # type-2 spacing, with a narrower floor (``PLAIN_TIP_FULL_WIDTH_PX``).
        # The step is in supersampled px, so a tip of a few px is laid every
        # 1 / ss canvas px.
        # CSP lays them evenly, 1 px apart, each with its own grain; one
        # stamp per path sample put them 1-1.3 px apart, unevenly. Laid 1 px
        # apart as CSP does, clip-tools' stamps matched CSP's pixels worse
        # than this denser, smoother line.
        plain_tip = (
            shaped
            and brush.auto_interval_type == PLAIN_TIP_INTERVAL_TYPE
            and not dense_shaped
        )
        # Soft discs, thin shaped tips and type-2 and type-3 shaped tips are
        # laid at their own spacing along the path, between path samples too.
        interpolate = dense_soft or dense_shaped or size_build_up or plain_tip
        # Plain tips are drawn smaller than their painted stripe
        # (``PLAIN_TIP_SCALE``), and so are composite-4 grained tips
        # (``COMPOSITE4_TIP_SCALE``); the floor ``plain_tip_size`` keeps
        # the size before ``tip_scale``.
        tip_texture = paper_texture(brush, pattern_images)
        composite4 = (
            shaped
            and not plain_tip
            and brush.texture_composite == 4
            and not brush.texture_flag & TEXTURE_PER_STAMP
            and tip_texture is not None
        )
        tip_scale = plain_tip_scale(effective_size / ss) if plain_tip else 1.0
        stamp_scale = shaped_scale * tip_scale
        if composite4:
            stamp_scale *= COMPOSITE4_TIP_SCALE
        # Composite-2 plain tips take the grain off every stamp before it
        # builds up (``STAMP_SUBTRACT_GAIN``), not off the finished stroke.
        stamp_cut: Optional[np.ndarray] = None
        # Composite-2 accumulating round soft discs too (``STAMP_SUBTRACT_GAIN``).
        soft_cut = (
            soft_build_up
            and round_tip
            and not (pen_stroke and effective_size / ss <= PEN_SOFT_DISC_TIPS[-1][0])
            and brush.texture_composite == 2
            and tip_texture is not None
        )
        if soft_cut or (
            plain_tip and brush.texture_composite == 2 and tip_texture is not None
        ):
            stamp_cut = 1.0 - sample_paper_grain_patch(
                tip_texture,
                sy1 - sy0,
                sx1 - sx0,
                sx0,
                sy0,
                brush.texture_scale,
                ss,
                brightness=getattr(brush, "texture_brightness", 0.0),
                contrast=getattr(brush, "texture_contrast", 1.0),
                block_average=True,
                origin=layer_offset or (0, 0),
                rotate_deg=brush.texture_rotate,
            ).astype(np.float32)

        # Accumulating soft discs harder than the thin tips, of the fixed
        # interval type, are laid as CSP lays them: one stamp of the full flow
        # every ``diameter × IntervalBase`` and none at the start of the stroke
        # (#277). CSP drew a dotted line at IntervalBase 1.0 and a solid one at
        # 0.1-0.3, and nothing for a stroke shorter than one interval.
        csp_spaced = (
            soft_build_up
            and not thin_soft_tip
            and brush.auto_interval_type == FIXED_INTERVAL_TYPE
        )
        start_unlaid = csp_spaced

        def stamp_step(stamp_size: float) -> float:
            if csp_spaced:
                return max(1.0, stamp_size * brush.interval_base)
            if dense_shaped:
                return max(
                    1.0, stamp_size * brush.interval_base / 30.0 * brush.thickness_base
                )
            if size_build_up or plain_tip:
                return max(1.0, stamp_size * brush.interval_base / 30.0)
            return max(
                stamp_size * brush.interval_base / 30.0,
                SOFT_DISC_MIN_STEP_PX * ss,
            )

        def draw_stamp(s: VectorSample, tangent_rad: float) -> float:
            """Returns the per-stamp size so the caller can adjust step_px."""
            nonlocal start_unlaid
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
                brush, effective_size, size_mult, sample_size_factor(s), stamp_scale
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
                if csp_spaced and not has_pressure_opacity_curve(brush):
                    # levels off at the stroke opacity, without the gain
                    cap = stroke_op
                cap *= sample_flow_factor(s)
                if not grain_on_ceiling:
                    cap = min(1.0, cap)
                stroke_stats["cap"] = max(stroke_stats["cap"], cap)
                # The texture pass divides by the brush flow, not the share
                # one phased stamp lays.
                stroke_stats["flow"] = max(stroke_stats["flow"], alpha)
                if phased_hard:
                    alpha *= HARD_DISC_STAMP_RATE
                stamp_density = apply_effector(
                    brush.texture_density_effector,
                    brush.texture_density_base,
                    cp,
                    effector_curves,
                )
                stroke_stats["density"] += stamp_density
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
                    if csp_spaced:
                        alpha = 0.0 if start_unlaid else min(alpha, 1.0)
                        start_unlaid = False
                    else:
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
            # The per-stamp texture cut of a composite-2 soft disc: a share
            # of the falloff set by the brush's flow, not the pressure's
            # (see ``STAMP_SUBTRACT_GAIN``).
            disc_cut = 0.0
            if soft_cut and brush.flow_base > 0.0:
                disc_cut = (
                    min(1.0, stamp_density)
                    * STAMP_SUBTRACT_GAIN
                    * alpha
                    / brush.flow_base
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
                    if flat_soft_disc(brush):
                        # thin along x, long axis shortened (``flat_soft_disc``)
                        rx *= FLAT_SOFT_DISC_LONG_AXIS
                        rot += np.pi / 2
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
                    fast_cuts.append(disc_cut)
                else:
                    cx = s.x * ss - stroke_alpha_origin[0]
                    cy = s.y * ss - stroke_alpha_origin[1]
                    disc_alpha_into(
                        stroke_alpha,
                        cx,
                        cy,
                        rx,
                        ry,
                        brush.hardness,
                        rot,
                        alpha,
                        accumulate=stroke_accumulate_over,
                        cap=cap,
                        cut=None if stamp_cut is None else (stamp_cut, disc_cut),
                    )
                    if aliased_hard:
                        slow_discs.append((cx, cy, rx, ry, rot))
                return size
            # Shaped brushes: the stamp keeps RotationBase, plus the line
            # direction when RotationEffector has ``stamp.ROTATION_LINE_DIRECTION``
            # and a random turn when it has ``stamp.ROTATION_RANDOM``. Each
            # stamp builds the stroke alpha up toward stroke opacity × the
            # pressure opacity curve (toward 1 when ``clip_at_ceiling``).
            rot = stamp_rotation(brush, base_rot, s.angle_deg, rng, tangent_rad)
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
            stamp_density = apply_effector(
                brush.texture_density_effector,
                brush.texture_density_base,
                cp,
                effector_curves,
            )
            stroke_stats["density"] += stamp_density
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
            if clip_at_ceiling:
                cap = 1.0
            if size_build_up:
                rate = 1.0 - (1.0 - rate) ** SHAPED_FLOW_EXPONENT
                rate = min(rate, SHAPED_BUILD_UP_RATE_MAX)
                # A type-2 tip thinned under 2 px builds up as a 2 px one
                # (``SHAPED_BUILD_UP_MIN_SIZE_PX``); a hard flat one does at
                # every size (``hard_flat_shaped_tip``).
                if hard_flat_shaped_tip(brush):
                    build_size = SHAPED_BUILD_UP_MIN_SIZE_PX * ss
                elif brush.auto_interval_type == AUTO_INTERVAL_SIZE:
                    build_size = max(size, SHAPED_BUILD_UP_MIN_SIZE_PX * ss)
                else:
                    build_size = size
                spacing = max(1.0, build_size * brush.interval_base * build_up_interval)
                rate = 1.0 - (1.0 - rate) ** (stamp_step(size) / spacing)
            cx = (s.x + PATTERN_STAMP_OFFSET_PX) * ss - stroke_alpha_origin[0]
            cy = (s.y + PATTERN_STAMP_OFFSET_PX) * ss - stroke_alpha_origin[1]
            # A plain image tip is drawn at least ``plain_tip_size`` (see
            # ``PLAIN_TIP_FULL_WIDTH_PX``), taken from the size before
            # ``tip_scale``; the spacing follows the scaled ``size`` (as
            # ``PLAIN_TIP_SCALE`` was measured) and not the floor.
            tip_min_width, tip_min_size = 1.5 * ss, 0.0
            if plain_tip:
                tip_min_width, tip_min_size = 0.0, plain_tip_size(size / tip_scale, ss)
            cut_k = (
                0.0
                if stamp_cut is None
                else min(1.0, stamp_density) * STAMP_SUBTRACT_GAIN
            )
            if _stamp_patterns_fast is not None:
                size_x, size_y = pattern_footprint(
                    tex_masks[pattern_idx % n_tex],
                    size,
                    thickness,
                    tip_min_width,
                    tip_min_size,
                )
                fast_patterns.append(pattern_idx % n_tex)
                fast_pattern_params.append(
                    (cx, cy, size_x, size_y, rate, cap, rot)
                    + (line or (0.0, 0.0, 0.0))
                    + (cut_k,)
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
                tip_min_width,
                tip_min_size,
                cut=None if stamp_cut is None else (stamp_cut, cut_k),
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
            # The direction of the first segment with any length (a stroke
            # can start on a repeated point).
            init_tan = next(
                (
                    float(np.arctan2(b.y - a.y, b.x - a.x))
                    for a, b in zip(samples, samples[1:])
                    if (a.x, a.y) != (b.x, b.y)
                ),
                0.0,
            )
            last_tan = init_tan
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
                    # Soft discs, thin shaped tips and type-2 and type-3
                    # shaped tips need CSP's stamp density, not one stamp per path sample:
                    # place stamps every ``step_px`` along the segment (see
                    # ``SOFT_DISC_MIN_STEP_PX`` and ``SHAPED_STAMP_INTERVAL``).
                    tangent = last_tan = float(np.arctan2(dy_, dx_))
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
                if d > 0:
                    last_tan = float(np.arctan2(dy_, dx_))
                if accum >= step_px:
                    # a repeated point keeps the last direction
                    last_size = draw_stamp(s, last_tan)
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
                stamp_cut if soft_cut else None,
                np.asarray(fast_cuts, dtype=np.float64) if soft_cut else None,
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
                stamp_cut,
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
        if clip_at_ceiling:
            np.minimum(stroke_alpha, min(1.0, stroke_stats["cap"]), out=stroke_alpha)
        if aliased_hard:
            alias_off_edges(
                stroke_alpha,
                _disc_coverage(
                    stroke_alpha.shape,
                    brush.hardness,
                    fast_cxs,
                    fast_cys,
                    fast_radii,
                    fast_ellipses,
                    slow_discs,
                ),
                stroke_alpha_origin,
                ss,
            )
        # Texture and composite only the parts of the bbox that carry ink: a
        # long diagonal line's bbox is mostly empty, and the grain lookup
        # and the compositing cost as much per empty pixel as per inked one.
        # A stroke whose stamps took the grain off already has no texture
        # pass (``stamp_cut``).
        tex = tip_texture if stamp_cut is None else None
        if tex is not None:
            bright = (
                brush.texture_brightness
                if hasattr(brush, "texture_brightness")
                else 0.0
            )
            contrast = (
                brush.texture_contrast if hasattr(brush, "texture_contrast") else 1.0
            )
            # Mean texture density over the stamps (``TextureDensityEffector``).
            mean_density = (
                stroke_stats["density"] / stroke_stats["n"]
                if stroke_stats["n"]
                else float(brush.texture_density_base)
            )
            subtract_k_ref: Optional[float] = None
            if (
                not grain_on_ceiling
                and brush.texture_composite == 2
                and not shaped
                and stroke_stats["n"]
            ):
                subtract_k_ref = (
                    stroke_stats["pen_k"] / stroke_stats["pen_n"]
                    if stroke_stats["pen_n"]
                    else stroke_stats["k"]
                ) or None
                cap = min(1.0, stroke_stats["cap"])
                if subtract_k_ref is None and cap > 0.0:
                    # The whole stroke's strongest pixel, which
                    # ``subtract_texture`` would take from the full plane.
                    subtract_k_ref = float(
                        built_up(stroke_alpha.max(), np.float32(cap))
                    )
        full_alpha = stroke_alpha
        for r0, r1, c0, c1 in ink_spans(full_alpha, INK_SPAN_ROWS):
            stroke_alpha = full_alpha[r0:r1, c0:c1]
            sh, sw = stroke_alpha.shape
            if tex is not None:
                grain = sample_paper_grain_patch(
                    tex,
                    sh,
                    sw,
                    sx0 + c0,
                    sy0 + r0,
                    brush.texture_scale,
                    ss,
                    brightness=bright,
                    contrast=contrast,
                    block_average=brush.texture_composite == 2,
                    origin=layer_offset or (0, 0),
                    rotate_deg=brush.texture_rotate,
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
                        subtract_k_ref,
                    )
                elif composite4:
                    composite4_texture(
                        stroke_alpha,
                        grain,
                        min(1.0, stroke_stats["cap"]),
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
                    stroke_alpha *= 1.0 - min(1.0, mean_density) * (
                        1.0 - grain
                    ) * np.sqrt(coverage)
                else:
                    stroke_alpha *= grain
            # ``brush.composite_mode`` selects the per-stroke blend
            # formula. CSP exposes a dozen+ modes; the fixture set uses
            # Normal (0), Multiply (2) and Erase (27, 35).
            if brush.composite_mode in ERASE_COMPOSITE_MODES:
                op = erase_alpha_onto
            elif brush.composite_mode == 2:
                op = functools.partial(
                    _soft_pen_op, brush, color, multiply_cascade_depth
                )
            else:
                op = functools.partial(_over_op, color)
            buf.apply(sx0 + c0, sy0 + r0, stroke_alpha, op)

    return buf.reduce_to_uint8()
