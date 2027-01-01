"""Line-stamp stroke model measured against CSP's own renders.

Each behaviour below was pinned down by editing one parameter of a real
.clip (curve points, stroke opacity, texture density, brush size, pen
pressure), letting CSP convert it, and comparing the rendered ink with
clip-tools'. The tests encode the resulting rules on synthetic strokes.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from clip_tools import vector_layers
from clip_tools.layer_buffer import TiledLayerBuffer
from clip_tools.spray import render_spray_stroke
from clip_tools import stamp
import clip_tools.rendering as R
from clip_tools import stroke_cut, stroke_path
from clip_tools.brush_dynamics import CurvePoint, eval_curve_graph
from clip_tools.constants import VectorType
from clip_tools.structs.blob_parsers import BrushEffector, EffectorPressure
from clip_tools.types import VectorPoint, VectorSample, VectorStroke

IMPLICIT_FLOW = BrushEffector(flags=0x1)
OPACITY_CURVE = BrushEffector(
    flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=7)
)


# ---------------------------------------------------------------------------
# Effector curve evaluation
# ---------------------------------------------------------------------------


def quad_bezier_y(p0, p1, p2, x):
    t = np.linspace(0.0, 1.0, 200001)
    xs = (1 - t) ** 2 * p0[0] + 2 * t * (1 - t) * p1[0] + t**2 * p2[0]
    ys = (1 - t) ** 2 * p0[1] + 2 * t * (1 - t) * p1[1] + t**2 * p2[1]
    return float(np.interp(x, xs, ys))


@pytest.mark.parametrize("x", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_three_point_curve_is_a_quadratic_bezier(x):
    pts = [(0.0, 0.0), (0.8273, 0.2727), (1.0, 1.0)]
    assert eval_curve_graph(pts, x) == pytest.approx(quad_bezier_y(*pts, x), abs=1e-6)


def test_curve_does_not_pass_through_interior_points():
    # A B-spline only touches the midpoints of interior control edges.
    assert eval_curve_graph([(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)], 0.5) == pytest.approx(
        0.5
    )
    four = [(0.0, 0.0), (0.4727, 0.1182), (0.8273, 0.5455), (1.0, 1.0)]
    mid = ((0.4727 + 0.8273) / 2, (0.1182 + 0.5455) / 2)
    assert eval_curve_graph(four, mid[0]) == pytest.approx(mid[1], abs=1e-9)


def test_multi_point_curve_is_continuous_and_monotone():
    """The old interior-Bezier evaluator jumped 0.50 → 0.12 → 0.55 around
    x = 0.75 on this curve (its handles overshot in x)."""
    pts = [(0.0, 0.0), (0.4727, 0.1182), (0.8273, 0.5455), (1.0, 1.0)]
    ys = np.array([eval_curve_graph(pts, x) for x in np.linspace(0, 1, 2001)])
    assert np.all(np.diff(ys) >= -1e-12)
    assert np.max(np.abs(np.diff(ys))) < 0.01


def test_curve_endpoints_and_degenerate_inputs():
    pts = [(0.2, 0.3), (0.6, 0.9), (0.9, 0.4)]
    assert eval_curve_graph(pts, 0.0) == 0.3
    assert eval_curve_graph(pts, 1.0) == 0.4
    assert eval_curve_graph([(0.0, 0.2), (1.0, 0.6)], 0.5) == pytest.approx(0.4)
    assert eval_curve_graph([(0.0, 0.5)], 0.5) == 0.0
    assert eval_curve_graph([], 0.5) == 0.0


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------


def line(
    x0=10.0,
    x1=150.0,
    y=30.0,
    *,
    size=1.0,
    pressure=1.0,
    op=1.0,
    bsize=8.0,
    velocity=1.0,
):
    """A straight stroke. ``velocity`` defaults to 1.0, as stored on the
    calibration lines re-converted by CSP for these tests."""
    pts = [
        VectorPoint(x=float(x), y=y, pressure=pressure, size=size, velocity=velocity)
        for x in np.linspace(x0, x1, 8)
    ]
    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(0, 0, 0),
        stroke_opacity=op,
        brush_size=bsize,
        brush_id=1,
        points=pts,
    )


def render(brush, stroke, *, patterns=None, curves=None, layer_offset=None):
    import struct

    import pandas as pd

    dfs = {}
    if curves:
        dfs["BrushEffectorGraphData"] = pd.DataFrame(
            [
                {
                    "_PW_ID": i,
                    "MainId": cid,
                    "CanvasId": 1,
                    "NextIndex": 0,
                    "ControlNumber": len(pts),
                    "ControlDataSize": 16,
                    "ControlPoints": b"".join(struct.pack(">dd", x, y) for x, y in pts),
                }
                for i, (cid, pts) in enumerate(curves.items(), 1)
            ]
        )
    rendered = R.render_vector_line_stamp(
        [stroke],
        (60, 170),
        None,
        patterns or {},
        dfs,
        layer_offset=layer_offset,
        brushes={stroke.brush_id: brush},
    )
    return rendered[..., 3].astype(np.float64) / 255.0


def brush(**kw):
    return dataclasses.replace(R.default_brush(1), **kw)


# ---------------------------------------------------------------------------
# Opacity ceiling / flow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", [0.1, 0.25, 0.5])
def test_accumulating_stroke_levels_off_at_the_opacity_ceiling(level):
    """A flat opacity curve at ``level`` with stroke opacity 0.8 renders at
    1.5 × 0.8 × level however many stamps overlap; per-stamp OVER used to
    build it up toward 1 (0.1 → 0.33, 0.5 → 0.88)."""
    b = brush(flow_effector=IMPLICIT_FLOW, opacity_effector=OPACITY_CURVE)
    a = render(
        b,
        line(op=0.8),
        curves={7: [(0.0, level), (0.5, level), (1.0, level)]},
    )
    assert a.max() == pytest.approx(1.5 * 0.8 * level, abs=2 / 255)


@pytest.mark.parametrize("pressure", [0.3, 0.6, 1.0])
def test_pressure_does_not_scale_flow_of_accumulating_disc(pressure):
    """CSP draws the same peak at pressure 0.3 and 1.0 for an implicit
    flow brush; a hard one without an opacity curve peaks at the stroke
    opacity itself (``stroke_opacity_ceiling``)."""
    a = render(brush(flow_effector=IMPLICIT_FLOW), line(op=0.4, pressure=pressure))
    assert a.max() == pytest.approx(0.4, abs=2 / 255)


def test_a_soft_disc_without_an_opacity_curve_keeps_the_ceiling_gain():
    """Only hard discs without an opacity curve drop the 1.5 gain: CSP's
    light lines from a soft one (hardness 0.6) matched it."""
    hard = stamp.stroke_opacity_ceiling(brush(hardness=1.0), 0.4, CurvePoint(), {})
    soft = stamp.stroke_opacity_ceiling(brush(hardness=0.6), 0.4, CurvePoint(), {})
    assert hard == pytest.approx(0.4)
    assert soft == pytest.approx(1.5 * 0.4)


# ---------------------------------------------------------------------------
# Paper texture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "composite, density, expected",
    [
        (0, 0.0, 0.5),  # no grain at density 0
        (0, 1.0, 0.5 * (1 - 0.64 * 0.5)),  # grain at 0.64 × density
    ],
)
def test_texture_density_scales_the_grain_on_the_ceiling(composite, density, expected):
    grain = np.full((16, 16), 128, dtype=np.uint8)  # 0.5 everywhere
    b = brush(
        flow_effector=IMPLICIT_FLOW,
        texture_pattern=5,
        texture_density_base=density,
        texture_composite=composite,
    )
    a = render(b, line(op=0.5), patterns={5: grain})
    assert a.max() == pytest.approx(expected, abs=3 / 255)


STRIPES = np.tile(np.repeat(np.array([255, 0], dtype=np.uint8), 4), (8, 2))  # 8x16


def test_paper_grain_moves_with_the_layer():
    """CSP keeps a vector layer's paper grain fixed to the layer when the
    layer is moved: a layer offset of ``dx`` renders as the unmoved layer
    with its grain shifted by ``dx``. The grain used to stay at the canvas
    origin, which put it out of phase on every moved layer."""
    b = brush(flow_effector=IMPLICIT_FLOW, texture_pattern=5, texture_density_base=1.0)
    st = line(op=0.6, bsize=12.0)
    moved = render(b, st, patterns={5: STRIPES}, layer_offset=(3, 0))
    shifted = render(b, st, patterns={5: np.roll(STRIPES, 3, axis=1)})
    still = render(b, st, patterns={5: STRIPES})
    assert np.abs(moved - still).max() > 0.1
    assert np.array_equal(moved, shifted)


def test_spray_paper_grain_moves_with_the_layer():
    """The spray path reads the same layer-anchored grain as the line path."""
    b = brush(
        spray_flag=1,
        spray_size_base=20.0,
        spray_density_base=4.0,
        texture_pattern=5,
        texture_density_base=1.0,
    )
    st = line(op=0.6, bsize=12.0)

    def spray(grain, layer_offset=None):
        buf = TiledLayerBuffer((60, 170), 1)
        render_spray_stroke(
            st, b, buf, 1, {}, {}, {5: grain}, {}, layer_offset=layer_offset
        )
        return buf.dense()[..., 3]

    moved = spray(STRIPES, layer_offset=(3, 0))
    still = spray(STRIPES)
    assert still.max() > 0.1
    assert np.abs(moved - still).max() > 0.1
    assert np.array_equal(moved, spray(np.roll(STRIPES, 3, axis=1)))


def test_spray_soft_discs_blend_around_each_particle(monkeypatch):
    """A spray brush without a pattern draws soft discs. Each particle is
    blended over its own box, not over the whole canvas: a dense spray on a
    large canvas took hours when every particle touched every pixel."""
    import clip_tools.spray as spray_mod

    sizes = []

    class CountingNumpy:
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def where(cond, *a):
            sizes.append(np.asarray(cond).size)
            return np.where(cond, *a)

    monkeypatch.setattr(spray_mod, "np", CountingNumpy())
    b = brush(spray_flag=1, spray_size_base=3.0, spray_density_base=5.0)
    buf = TiledLayerBuffer((300, 400), 1)
    render_spray_stroke(line(op=0.6, bsize=12.0), b, buf, 1, {}, {}, {}, {})
    assert buf.dense()[..., 3].max() > 0.1
    assert sizes and max(sizes) < 100 * 100


def test_spray_composites_only_the_box_it_covered(monkeypatch):
    """The paper grain and the composite at the end of a spray stroke run
    on the box the particles covered. On the whole canvas they took about a
    second per stroke, hours on a file with thousands of spray strokes."""
    import clip_tools.spray as spray_mod

    shapes = []
    real = spray_mod.composite_q15_alpha_onto
    monkeypatch.setattr(
        spray_mod,
        "composite_q15_alpha_onto",
        lambda buf, a, color: shapes.append(a.shape) or real(buf, a, color),
    )
    b = brush(
        spray_flag=1,
        spray_size_base=3.0,
        spray_density_base=2.0,
        texture_pattern=5,
        texture_density_base=1.0,
    )
    buf = TiledLayerBuffer((600, 800), 1)
    render_spray_stroke(line(op=0.6, bsize=12.0), b, buf, 1, {}, {}, {5: STRIPES}, {})
    assert buf.dense()[..., 3].max() > 0.1
    # one composite per tile the box falls in
    assert shapes and sum(h * w for h, w in shapes) < 100 * 200


def test_line_renderer_hands_spray_brushes_to_the_spray_renderer(monkeypatch):
    """A ``SprayFlag != 0`` stroke goes from ``render_vector_line_stamp`` to
    ``render_spray_stroke``, once."""
    calls = []
    monkeypatch.setattr(
        R,
        "render_spray_stroke",
        lambda *a, **k: calls.append(1) or render_spray_stroke(*a, **k),
    )
    b = brush(spray_flag=1, spray_size_base=20.0, spray_density_base=4.0)
    render(b, line(op=0.6, bsize=12.0))
    assert calls == [1]


def textured(flow, density=0.26, **kw):
    return brush(
        hardness=0.2,
        flow_base=flow,
        texture_pattern=5,
        texture_density_base=density,
        texture_composite=2,
        **kw,
    )


GRAIN_HALF = {5: np.full((16, 16), 128, dtype=np.uint8)}


def test_subtract_texture_erases_faint_strokes_first():
    """Texture composite 2 takes density × gain × (1 - grain) off the flow:
    in CSP a flow-0.1 stroke vanishes at density 0.26 while a flow-1.0
    stroke keeps most of its ink."""
    brushes = [textured(0.1), textured(1.0), textured(1.0, density=0.0)]
    faint, strong, bare = (
        render(b, line(bsize=24.0), patterns=GRAIN_HALF) for b in brushes
    )
    assert faint.max() < 0.01
    assert 0.8 < strong.max() < bare.max() - 0.03


def test_subtract_texture_erodes_soft_edges_more_than_the_center():
    """CSP subtracts the grain from every stamp's alpha, so a 3 px pencil
    line keeps 0.78 of its center but only 0.53 of its soft edge at density
    0.26; cutting the flow scaled the whole profile alike."""
    brushes = [textured(0.7), textured(0.7, density=0.0)]
    tex, bare = (render(b, line(bsize=3.0), patterns=GRAIN_HALF) for b in brushes)
    col = bare.shape[1] // 2
    center = int(np.argmax(bare[:, col]))
    edge = (
        center + 1 + int(np.argmax(bare[center + 1 :, col] < 0.5 * bare[center, col]))
    )
    keep_center = tex[center, col] / bare[center, col]
    keep_edge = tex[edge, col] / bare[edge, col]
    assert keep_edge < keep_center - 0.15


def test_texture_density_effector_scales_the_density():
    from clip_tools.structs.blob_parsers import EffectorVelocity

    eff = BrushEffector(
        flags=0x21, velocity=EffectorVelocity(min=1.0, curve_id=9, max=2.6)
    )
    fast = line(bsize=24.0)
    for p in fast.points:
        p.velocity = 1.0
    with_effector = textured(0.7, density=0.1, texture_density_effector=eff)
    plain = textured(0.7, density=0.26)
    via_effector = render(with_effector, fast, patterns=GRAIN_HALF)
    direct = render(plain, fast, patterns=GRAIN_HALF)
    assert np.allclose(via_effector, direct, atol=2 / 255)


# ---------------------------------------------------------------------------
# Stamp geometry / density
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flow", [0.2, 0.7])
def test_soft_disc_line_builds_up_exponentially_with_flow(flow):
    """CSP's wide soft-disc line peaks at 1 - exp(-flow × D) (0.43 / 0.88
    for flow 0.2 / 0.7 at hardness 0.2, size 24); dense full-flow stamps
    used to saturate every line at the ceiling."""
    a = render(brush(hardness=0.2, flow_base=flow), line(bsize=24.0))
    d = stamp.SOFT_DISC_LINE_DENSITY * (
        1 - np.exp(-24.0 / stamp.SOFT_DISC_DENSITY_SIZE_PX)
    )
    assert a.max() == pytest.approx(1 - np.exp(-flow * d), abs=0.03)


def test_thin_soft_disc_line_builds_up_less():
    """CSP's ink per px of brush size falls from 0.64 at 12 px to 0.31
    at 2 px for the same soft pencil."""
    b = brush(hardness=0.2, flow_base=0.7)
    thin = render(b, line(bsize=2.0)).sum() / 2.0
    wide = render(b, line(bsize=12.0)).sum() / 12.0
    assert thin < 0.75 * wide


def test_accumulating_soft_disc_tip_table():
    f = stamp.accumulating_soft_disc_tip
    assert f(2.0) == pytest.approx((1.6, 1.4))
    assert f(3.5) == pytest.approx((3.21, 1.185))
    assert f(1.0) == pytest.approx((0.8, 1.4))
    assert f(8.0) == pytest.approx((8.0, 1.0))


def column_profile(a, x=80):
    col = a[:, x].astype(float)
    assert col.sum() > 0, f"no ink in column {x}"
    ys = np.arange(len(col)) + 0.5
    mean = (col * ys).sum() / col.sum()
    return col.max(), np.sqrt((col * (ys - mean) ** 2).sum() / col.sum()), col.sum()


def test_thin_soft_disc_line_is_narrower_at_the_same_ink(monkeypatch):
    """CSP draws a 3 px pencil line (hardness 0.2) with a 0.74 px profile
    spread where the nominal tip gives 0.79, at the same ink."""
    stroke = line(bsize=3.0, y=30.5)
    b = brush(hardness=0.2, flow_base=1.0)
    peak, spread, ink = column_profile(render(b, stroke))
    monkeypatch.setattr(
        stamp, "ACCUMULATING_SOFT_DISC_TIPS", ((2.0, 2.0, 1.0), (6.0, 6.0, 1.0))
    )
    n_peak, n_spread, n_ink = column_profile(render(b, stroke))
    assert ink == pytest.approx(n_ink, rel=0.03)
    assert spread < 0.97 * n_spread
    assert peak > n_peak + 0.04


def test_harder_soft_discs_keep_their_nominal_tip(monkeypatch):
    stroke = line(bsize=3.0, y=30.5)
    b = brush(hardness=0.6, flow_base=1.0)
    table = render(b, stroke)
    monkeypatch.setattr(
        stamp, "ACCUMULATING_SOFT_DISC_TIPS", ((2.0, 2.0, 1.0), (6.0, 6.0, 1.0))
    )
    assert np.array_equal(table, render(b, stroke))


def test_pen_soft_disc_tip_table():
    f = stamp.pen_soft_disc_tip
    assert f(2.0) == pytest.approx((1.7, 1.9))
    assert f(3.5) == pytest.approx((3.5 * 0.955, 1.875))
    assert f(1.0) == pytest.approx((0.85, 1.9))
    assert f(8.0) == pytest.approx((8.0 * 1.06, 1.65))


def test_pen_line_builds_up_more_than_a_velocity_one_line():
    """CSP draws a 3 px pencil line at pen velocity 0.9 with 1.6x the ink
    of the same line stored at velocity 1.0."""
    b = brush(hardness=0.2, flow_base=1.0)
    pen = render(b, line(bsize=3.0, velocity=0.9)).sum()
    one = render(b, line(bsize=3.0, velocity=1.0)).sum()
    assert pen > 1.2 * one


def test_pen_line_build_up_saturates_with_flow():
    """CSP's pencil line builds ``K`` at flow 0.4 to only ~0.2 of its value
    at flow 1.0, where a K linear in the flow would give 0.4."""

    def center_k(flow):
        a = render(
            brush(hardness=0.2, flow_base=flow),
            line(bsize=6.0, y=30.5, velocity=0.5),
        )
        return -np.log1p(-a[:, 80].max())

    assert 0.15 < center_k(0.4) / center_k(1.0) < 0.27


def test_unrecorded_velocity_keeps_the_velocity_one_model():
    b = brush(hardness=0.2, flow_base=0.7)
    zero = render(b, line(bsize=3.0, velocity=0.0))
    one = render(b, line(bsize=3.0, velocity=1.0))
    assert np.array_equal(zero, one)


def test_pen_stroke_keeps_its_model_where_velocity_reaches_one():
    """A pen stroke that touches velocity 1.0 midway draws no lighter band."""
    b = brush(hardness=0.2, flow_base=0.7)
    steady = render(b, line(bsize=3.0, velocity=0.5))
    peaked = line(bsize=3.0, velocity=0.5)
    for p in peaked.points[3:5]:
        p.velocity = 1.0
    assert np.array_equal(render(b, peaked), steady)


def test_pen_model_stops_at_the_measured_size():
    b = brush(hardness=0.2, flow_base=0.7)
    pen = render(b, line(bsize=8.0, velocity=0.5))
    one = render(b, line(bsize=8.0, velocity=1.0))
    assert np.array_equal(pen, one)


def test_pen_texture_cut_grows_with_the_tip_aspect():
    """CSP's paper grain takes more of the ink off the elongated tip of a
    slow pencil stroke than off a round one."""
    from clip_tools.structs.blob_parsers import EffectorVelocity

    wide = BrushEffector(
        flags=0x21, velocity=EffectorVelocity(min=2.0, curve_id=9, max=2.0)
    )

    brushes = [
        textured(0.7, thickness_effector=wide),
        textured(0.7, density=0.0, thickness_effector=wide),
        textured(0.7),
        textured(0.7, density=0.0),
    ]
    stroke = line(bsize=3.0, velocity=0.5)
    wide_tex, wide_bare, round_tex, round_bare = (
        render(b, stroke, patterns=GRAIN_HALF).sum() for b in brushes
    )
    assert wide_tex / wide_bare < round_tex / round_bare - 0.05


def test_soft_disc_texture_cut_ignores_the_thin_ends_of_a_pen_stroke():
    """A composite-2 soft disc over the pen tip sizes takes the grain off
    every stamp, so thin tapered ends do not weaken the whole line's cut
    (they set it when it came off the finished stroke)."""
    grain = {5: np.random.default_rng(0).integers(80, 256, (16, 16)).astype(np.uint8)}

    def kept(taper):
        stroke = line(bsize=14.0, velocity=0.5)
        if taper:
            stroke.points[0].size = stroke.points[-1].size = 0.2
        tex, bare = (
            render(textured(0.98, density=d), stroke, patterns=grain).sum()
            for d in (0.59, 0.0)
        )
        return tex / bare

    assert kept(True) < 0.7
    assert abs(kept(True) - kept(False)) < 0.02


def test_soft_disc_texture_cut_follows_the_brush_flow_not_the_pressure():
    """Pressure lowering the flow fades the line with its grain; it does
    not make the per-stamp cut take a larger share of it."""
    grain = {5: np.random.default_rng(0).integers(80, 256, (16, 16)).astype(np.uint8)}
    by_pressure = BrushEffector(
        flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=0)
    )

    def kept(pressure):
        stroke = line(bsize=14.0, pressure=pressure)
        tex, bare = (
            render(
                textured(0.98, density=d, flow_effector=by_pressure),
                stroke,
                patterns=grain,
            ).sum()
            for d in (0.59, 0.0)
        )
        return tex / bare

    assert kept(0.3) > kept(1.0) - 0.1


def test_soft_disc_stamps_every_min_step_between_path_samples(monkeypatch):
    counts = []
    real = R._stamp_discs_fast

    def spy(stroke_alpha, cxs, *args, **kw):
        counts.append(len(cxs))
        return real(stroke_alpha, cxs, *args, **kw)

    monkeypatch.setattr(R, "_stamp_discs_fast", spy)
    render(brush(hardness=0.01), line(x0=10, x1=150, bsize=4.0))
    length_px = 140.0
    assert counts and counts[0] >= 0.95 * length_px / stamp.SOFT_DISC_MIN_STEP_PX


def test_hard_disc_render_diameter_table():
    f = stamp.hard_disc_render_diameter
    assert f(2.52) == pytest.approx(1.55)
    assert f(6.3) == pytest.approx(5.38)
    assert f(20.0) == pytest.approx(20.0 - (12.6 - 11.8))
    ds = np.linspace(0, 30, 301)
    assert np.all(np.diff([f(d) for d in ds]) > 0)


def test_hard_line_carries_csp_ink_per_length():
    """A 6.3 px hard line (anti-alias level 1) carries ~5.4 px of ink per
    px of length in CSP, not its nominal 6.3."""
    a = render(brush(anti_alias=1), line(x0=10, x1=150, bsize=6.3))
    column = a[:, 60:120].sum(axis=0)
    assert np.median(column) == pytest.approx(5.38, abs=0.15)


@pytest.mark.parametrize(
    "anti_alias, expected", [(1, 5.38), (2, 4.92), (3, 4.64), (0, 5.38), (5, 4.64)]
)
def test_stronger_anti_alias_draws_thinner_hard_lines(anti_alias, expected):
    assert stamp.hard_disc_render_diameter(6.3, anti_alias) == pytest.approx(expected)


def test_hard_disc_tables_agree_below_2_5_px():
    for d in (0.3, 0.63, 1.2, 2.52):
        assert len({stamp.hard_disc_render_diameter(d, aa) for aa in (1, 2, 3)}) == 1


# ---------------------------------------------------------------------------
# Accumulating hard discs: stamp positions
# ---------------------------------------------------------------------------


def points_at(xs, pressures=None, phases=None, y=30.0):
    n = len(xs)
    pressures = pressures or [1.0] * n
    phases = phases or [0.0] * n
    return [
        VectorPoint(x=float(x), y=y, pressure=p, pattern_cache_lo=ph)
        for x, p, ph in zip(xs, pressures, phases)
    ]


def stroke_of(points, *, op=0.5, bsize=3.0):
    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(0, 0, 0),
        stroke_opacity=op,
        brush_size=bsize,
        brush_id=1,
        points=points,
    )


def test_phased_stamps_start_each_segment_at_its_stored_phase():
    """Each segment is split into the whole number of steps closest to the
    interval, and its first stamp sits the starting point's stored phase
    (a fraction of the step) past the start."""
    pts = points_at([10, 20, 30], phases=[0.0, 0.5, 0.9])
    samples = stroke_path.sample_curve_points(pts, VectorType.STANDARD)
    x0 = samples[0].x
    xs = [s.x - x0 for s, _ in stamp.phased_stamp_samples(samples, pts)]
    step = 10.0 / round(10.0 / stamp.HARD_DISC_STAMP_INTERVAL_PX)
    first = [x for x in xs if x < 10.0 - 1e-6]
    second = [x for x in xs if x >= 10.0 - 1e-6]
    assert first == pytest.approx([m * step for m in range(len(first))], abs=1e-6)
    assert second[0] == pytest.approx(10.0 + 0.5 * step, abs=1e-6)
    assert np.diff(second) == pytest.approx([step] * (len(second) - 1), abs=1e-6)
    assert second[-1] <= 20.0


def test_a_dot_stroke_gets_one_stamp():
    """A stroke whose points all sit on one spot is stamped once, not once
    per (zero-length) segment end."""
    pts = points_at([40, 40, 40], phases=[0.0, 0.3, 0.6])
    samples = stroke_path.sample_curve_points(pts, VectorType.STANDARD)
    assert len(stamp.phased_stamp_samples(samples, pts)) == 1


def stamp_xs(xs, phases):
    pts = points_at(xs, phases=phases)
    samples = stroke_path.sample_curve_points(pts, VectorType.STANDARD)
    return [s.x - samples[0].x for s, _ in stamp.phased_stamp_samples(samples, pts)]


def test_a_repeated_pen_down_point_keeps_the_start_stamp():
    """A zero-length first segment does not move the stroke's first stamp
    off its start by the next segment's random phase."""
    assert stamp_xs([10, 10, 20], [0.0, 0.7, 0.0])[0] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("length", [3.9, 10.0, 37.3])
def test_phase_zero_reaches_the_stroke_end(length):
    """(m × step) can round past the segment length (3.9 px: 5 × 0.78 =
    3.9000000000000004); the end stamp is still laid."""
    from clip_tools.types import VectorSample

    pts = points_at([0.0, length])
    samples = [
        VectorSample(x=0.0, y=0.0, pressure=1.0),
        VectorSample(x=length, y=0.0, pressure=1.0),
    ]
    xs = [s.x for s, _ in stamp.phased_stamp_samples(samples, pts)]
    assert xs[-1] == pytest.approx(length, abs=1e-9)
    assert len(xs) == round(length / stamp.HARD_DISC_STAMP_INTERVAL_PX) + 1


def test_a_nan_phase_stamps_from_the_segment_start():
    xs = stamp_xs([10, 20, 30], [0.0, float("nan"), 0.0])
    assert all(np.isfinite(xs))
    assert min(x for x in xs if x >= 10.0 - 1e-6) == pytest.approx(10.0, abs=1e-6)


def accumulating_hard(**kw):
    settings = dict(
        flow_effector=IMPLICIT_FLOW,
        opacity_effector=OPACITY_CURVE,
        auto_interval_type=stamp.AUTO_INTERVAL_SIZE,
        interval_base=1.0,
    )
    return brush(**{**settings, **kw})


LINEAR = {7: [(0.0, 0.0), (1.0, 1.0)]}


@pytest.mark.parametrize(
    "auto_interval_type, interval_base, phased",
    [
        (stamp.AUTO_INTERVAL_SIZE, 1.0, True),
        (stamp.AUTO_INTERVAL_SIZE, 2.0, False),
        (0, 1.0, False),
    ],
)
def test_only_the_measured_interval_setting_is_phased(
    monkeypatch, auto_interval_type, interval_base, phased
):
    calls = []
    real = stamp.phased_stamp_samples
    monkeypatch.setattr(
        R, "phased_stamp_samples", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    b = accumulating_hard(
        auto_interval_type=auto_interval_type, interval_base=interval_base
    )
    render(b, stroke_of(points_at([10, 60, 120])), curves=LINEAR)
    assert bool(calls) == phased


def test_texture_subtract_divides_by_the_brush_flow_not_the_stamp_share(monkeypatch):
    flows = []
    real = stamp.subtract_texture
    monkeypatch.setattr(
        R,
        "subtract_texture",
        lambda alpha, grain, density, flow, *a: (
            flows.append(flow) or real(alpha, grain, density, flow, *a)
        ),
    )
    b = accumulating_hard(
        texture_pattern=5, texture_density_base=0.26, texture_composite=2
    )
    render(
        b,
        stroke_of(points_at([10, 60, 120])),
        patterns=GRAIN_HALF,
        curves=LINEAR,
    )
    assert flows == [pytest.approx(1.0)]


def test_accumulating_hard_line_ink_does_not_follow_point_spacing():
    """The same thin line drawn with 3 or 41 control points carries the
    same ink; stamping every path sample made it depend on how far apart
    the points are (one stamp per 1–3 px)."""
    inks = [
        render(
            accumulating_hard(),
            stroke_of(points_at(np.linspace(10, 150, n), [0.6] * n), bsize=2.0),
            curves=LINEAR,
        )[:, 30:130].sum()
        for n in (3, 41)
    ]
    assert inks[1] == pytest.approx(inks[0], rel=0.03)


def test_wide_accumulating_hard_line_takes_the_hard_disc_width():
    """From 6.3 px on an accumulating hard line (anti-alias level 1) renders
    at the MAX-combined hard disc's diameter: a 10.08 px line at 9.25 px.
    CSP's lines of an untextured pen were 0.35-0.63 px wider than the
    former 8.85 px entry drew them."""
    for nominal in (6.3, 7.56, 10.08, 12.6):
        assert stamp.hard_disc_render_diameter(
            nominal, 1, accumulating=True
        ) == pytest.approx(stamp.hard_disc_render_diameter(nominal, 1))
    a = render(
        accumulating_hard(),
        stroke_of(points_at([10, 80, 150]), op=1.0, bsize=10.08),
        curves=LINEAR,
    )
    column = a[:, 60:120]
    width = (column / column.max()).sum(axis=0)
    assert 8.75 < np.median(width) < 9.6


def test_accumulating_hard_disc_table_is_increasing():
    for aa in (1, 2, 3):
        ds = np.linspace(0, 30, 301)
        f = [stamp.hard_disc_render_diameter(d, aa, accumulating=True) for d in ds]
        assert np.all(np.diff(f) > 0)


def test_pressure_peak_on_a_control_point_depends_on_the_stored_phase():
    """A pressure peak always sits on a control point; with phase 0 a stamp
    lands on it, with phase 0.5 the nearest stamps sit half a step away at
    lower pressure, so CSP draws the peak lighter."""

    def peak(phase):
        pts = points_at(
            [10, 60, 62, 64, 120],
            [0.3, 0.3, 1.0, 0.3, 0.3],
            [0.0, phase, phase, phase, phase],
        )
        a = render(accumulating_hard(), stroke_of(pts), curves=LINEAR)
        return a[:, 55:70].max()

    assert peak(0.5) < peak(0.0) - 0.03


# ---------------------------------------------------------------------------
# Soft multiply pens
# ---------------------------------------------------------------------------


def soft_multiply(**kw):
    return brush(hardness=0.01, composite_mode=2, **kw)


def test_is_soft_multiply_pen():
    assert stamp.is_soft_multiply_pen(soft_multiply())
    assert not stamp.is_soft_multiply_pen(brush(hardness=0.01))
    assert not stamp.is_soft_multiply_pen(brush(hardness=0.2, composite_mode=2))


@pytest.mark.parametrize("flow", [0.3, 0.6])
def test_soft_multiply_pen_peak_scales_with_flow(flow):
    """Stamps keep their maximum instead of building up: CSP's flow-0.5
    pen peaks at half its flow-1 peak, not at 1 - 0.5^n for n
    overlapping stamps."""
    full = render(soft_multiply(flow_base=1.0), line(bsize=10.0)).max()
    a = render(soft_multiply(flow_base=flow), line(bsize=10.0))
    assert full > 0.85
    assert a.max() == pytest.approx(flow * full, abs=2 / 255)


def test_soft_disc_render_diameter_table():
    f = stamp.soft_disc_render_diameter
    assert f(2.24) == pytest.approx(1.72)
    assert f(16.0) == pytest.approx(16.0 * 8.6 / 8.0)
    ds = np.linspace(0, 20, 201)
    assert np.all(np.diff([f(d) for d in ds]) > 0)


def test_zero_pressure_sample_draws_nothing_when_flow_curve_starts_at_zero():
    """A former 0.1 pressure floor drew pressure-0 strokes; CSP leaves
    them empty when the flow curve maps 0 to 0."""
    flow_curve = BrushEffector(
        flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=9)
    )
    b = soft_multiply(flow_effector=flow_curve)
    curves = {9: [(0.0, 0.0), (1.0, 1.0)]}
    assert render(b, line(pressure=0.0), curves=curves).max() == 0.0
    assert render(b, line(pressure=0.5), curves=curves).max() > 0.3


# ---------------------------------------------------------------------------
# Layer offsets
# ---------------------------------------------------------------------------


def offset_tables(offset):
    import pandas as pd

    plain = {
        "LayerFolder": 0,
        "LayerFirstChildIndex": 0,
        "LayerNextIndex": 0,
        "LayerComposite": 0,
    }
    layer = pd.DataFrame(
        [
            {
                "MainId": 7,
                "LayerOffsetX": offset[0],
                "LayerOffsetY": offset[1],
                **plain,
            },
            {"MainId": 8, "LayerOffsetX": 0, "LayerOffsetY": 0, **plain},
        ]
    )
    vectors = pd.DataFrame(
        [
            {"VectorData": b"moved", "LayerId": 7},
            {"VectorData": b"still", "LayerId": 8},
        ]
    )
    return {"Layer": layer, "VectorObjectList": vectors}


def test_vector_layer_offsets_maps_moved_layers_only():
    assert vector_layers.vector_layer_offsets(offset_tables((-3, 5))) == {
        "moved": (-3, 5)
    }
    assert vector_layers.vector_layer_offsets({}) == {}


def test_vector_layer_offsets_skips_incomplete_rows():
    """NULL offsets or ids (NaN after loading) and missing VectorData are
    skipped instead of failing every vector layer of the file."""
    tables = offset_tables((float("nan"), 5))
    assert vector_layers.vector_layer_offsets(tables) == {}
    tables = offset_tables((-3, 5))
    vectors = tables["VectorObjectList"]
    vectors.loc[len(vectors)] = {"VectorData": None, "LayerId": 7}
    vectors.loc[len(vectors)] = {"VectorData": b"orphan", "LayerId": float("nan")}
    assert vector_layers.vector_layer_offsets(tables) == {"moved": (-3, 5)}


def test_parse_layer_strokes_moves_points_by_offset(monkeypatch):
    monkeypatch.setattr(
        vector_layers, "parse_vector_binary", lambda blob: [line(x0=10, x1=20)]
    )
    moved = vector_layers.parse_layer_strokes(b"", (4, -2))[0].points
    assert (moved[0].x, moved[0].y) == (14.0, 28.0)
    assert vector_layers.parse_layer_strokes(b"", None)[0].points[0].x == 10.0


def test_parse_layer_strokes_moves_curve_handles_with_the_points(monkeypatch):
    """A CURVE point's handle is a position in layer space like the point
    itself. Left unmoved, a straight curve stroke on a moved layer bowed
    far off its line toward the handles' old place."""

    def curve_line(blob):
        st = line(x0=10, x1=20)
        st.vtype = VectorType.CURVE
        for p in st.points:
            p.curve = (p.x, p.y)
        return [st]

    monkeypatch.setattr(vector_layers, "parse_vector_binary", curve_line)
    moved = vector_layers.parse_layer_strokes(b"", (4, -2))[0].points
    assert [p.curve for p in moved] == [(p.x, p.y) for p in moved]


def test_rasterize_vectors_draws_moved_layer_at_its_offset(monkeypatch):
    """A stroke stored off-canvas in layer space must still be drawn when
    the layer offset moves it onto the canvas."""
    pen = brush()
    monkeypatch.setattr(R, "default_brush", lambda bid: pen)
    monkeypatch.setattr(
        vector_layers,
        "parse_vector_binary",
        lambda blob: [line(x0=10, x1=150, y=130.0, bsize=6.0)],
    )
    monkeypatch.setenv("CLIP_TOOLS_NO_PARALLEL_VECTORS", "1")
    clip_data = {"moved": b"", "still": b""}
    vector_layers.rasterize_vectors(clip_data, offset_tables((0, -100)), (60, 170))
    rows = np.nonzero(clip_data["moved"][..., 3].sum(axis=1))[0]
    assert rows.size and abs(rows.mean() - 30.0) < 1.0
    assert clip_data["still"][..., 3].max() == 0  # y = 130 is off this canvas


def test_zero_size_stamp_draws_nothing():
    """Pressure 0 on a size curve from 0 gives a zero-size stamp, which the
    kernels would otherwise clamp to a visible dot."""
    size_curve = BrushEffector(
        flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=9)
    )
    b = brush(size_effector=size_curve)
    curves = {9: [(0.0, 0.0), (1.0, 1.0)]}
    assert render(b, line(pressure=0.0), curves=curves).max() == 0.0
    assert render(b, line(pressure=0.5), curves=curves).max() > 0.5


# ---------------------------------------------------------------------------
# Cut stroke ends
# ---------------------------------------------------------------------------


def cut_end_points(xs, *, edge_x, half_width=5.0, y=30.0):
    """A stroke along ``xs`` whose last end CSP has cut flat at ``edge_x``.

    As stored by CSP: the centerline stops short of the edge on a point
    flagged 0x40 whose offset reaches the edge's upper corner; the last
    point (flag 0x20) is its lower corner.
    """
    pts = points_at(xs, y=y)
    c = pts[-1]
    dx, dy = edge_x - c.x, -half_width
    op = float(np.hypot(dx, dy))
    pts[-1] = dataclasses.replace(
        c,
        flags=0x43,
        stroke_opacity=op,
        outline_dx=dx / op,
        outline_dy=dy / op,
    )
    pts.append(VectorPoint(x=edge_x, y=y + half_width, pressure=1.0, flags=0x20))
    return pts


def drawn_path(points):
    samples = stroke_path.sample_curve_points(points, VectorType.STANDARD)
    return np.array([s.x for s in samples]), np.array([s.y for s in samples])


def ink_columns(a):
    return (a / a.max()).sum(axis=0)


def test_cut_end_is_flat_at_its_edge():
    """The lower corner used to be stamped as a path point: the line bent
    down into it and left a round blob below and past the edge."""
    a = render(
        accumulating_hard(),
        stroke_of(cut_end_points([10, 60, 97], edge_x=100.0), op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert cols[101:].sum() < 0.5
    assert a[37:, 90:].max() < 0.02 * a.max()
    assert cols[98] > 0.9 * cols[50]


def test_two_halves_of_a_cut_line_meet_without_a_blob():
    left = cut_end_points([10, 60, 97], edge_x=100.0)
    right = cut_end_points([190, 140, 103], edge_x=100.0)
    a = render(
        accumulating_hard(),
        stroke_of(left, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    b = render(
        accumulating_hard(),
        stroke_of(right, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    joined = 1 - (1 - a) * (1 - b)
    cols = ink_columns(joined)
    assert np.all(cols[95:106] < 1.15 * cols[50])
    assert np.all(cols[95:106] > 0.75 * cols[50])


def test_stroke_passing_its_own_cut_end_is_not_cut():
    """A stroke that turns back over its cut end keeps that other pass;
    the end is drawn round instead of cut along a line the pass crosses."""
    pts = cut_end_points([10, 160, 120, 103], edge_x=106.0)
    points, edges = stroke_cut.split_cut_ends(pts, 10.0)
    assert stroke_cut.settle_cut_edges(edges, *drawn_path(points), 5.0) == []
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert np.all(cols[20:150] > 0.9 * cols[50])


@pytest.mark.parametrize("gap", [16.0, 19.0])
def test_nearby_pass_keeps_its_ink(gap):
    """A pass whose centerline clears the cut zone still reaches into it
    with half its width; its ink is not notched."""
    pts = points_at([150, 10], y=30.0 + gap) + cut_end_points(
        [10, 60, 97], edge_x=100.0
    )
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    lower = ink_columns(a[int(30 + gap) - 8 : int(30 + gap) + 9])
    assert np.all(lower[95:115] > 0.97 * lower[50])


def test_stroke_without_cut_ends_is_left_alone():
    pts = points_at([10, 60, 150])
    assert stroke_cut.split_cut_ends(pts, 10.0) == (pts, [])
    assert stroke_cut.split_cut_ends(pts, 10.0)[0] is pts


def test_cut_start_is_replaced_by_the_middle_of_its_edge():
    end = cut_end_points([190, 140, 103], edge_x=100.0)
    flipped = [
        dataclasses.replace(p, flags={0x20: 0x10}.get(p.flags, p.flags))
        for p in reversed(end)
    ]
    points, edges = stroke_cut.split_cut_ends(flipped, 10.0)
    assert [e.at_start for e in edges] == [True]
    assert (points[0].x, points[0].y) == pytest.approx((100.0, 30.0))
    (kept,) = stroke_cut.settle_cut_edges(edges, *drawn_path(points), 5.0)
    assert kept.inside[0] > 100.0


def test_cut_start_of_a_curve_stroke_keeps_the_next_handle():
    """At a cut start the segment from the edge's middle is straight, and
    the point after it keeps its own handle for the segment it starts."""
    end = cut_end_points([190, 140, 103], edge_x=100.0)
    pts = [
        dataclasses.replace(p, flags={0x20: 0x10}.get(p.flags, p.flags))
        for p in reversed(end)
    ]
    pts = [
        dataclasses.replace(p, curve=((p.x + q.x) / 2, 50.0)) if q else p
        for p, q in zip(pts, pts[1:] + [None])
    ]
    points, _ = stroke_cut.split_cut_ends(pts, 10.0)
    samples = stroke_path.sample_curve_points(points, VectorType.CURVE)

    def y_span(seg):
        ys = [s.y for s in samples if s.segment == seg]
        return max(ys) - min(ys)

    assert y_span(0) < 0.01
    assert y_span(1) > 5.0


def test_spline_stops_at_a_corner_point():
    """A point with flag 0x1 is a corner: CSP bends the line there instead of
    rounding it, so the segments on either side are fitted without the
    points past the corner. Rounding it carried a line that turns back on
    itself 40-50 px past the corner."""
    pts = [
        VectorPoint(x=40.0, y=0.0, pressure=1.0),
        VectorPoint(x=0.0, y=0.0, pressure=1.0, flags=0x1),
        VectorPoint(x=0.0, y=40.0, pressure=1.0),
        VectorPoint(x=0.0, y=80.0, pressure=1.0),
    ]
    samples = stroke_path.sample_curve_points(pts, VectorType.STANDARD, aa_on=False)
    dx, dy = samples[0].x - 40.0, samples[0].y  # the samples' sub-pixel shift
    assert min(s.x - dx for s in samples) >= -0.01
    assert min(s.y - dy for s in samples) >= -0.01


def test_a_short_end_segment_does_not_hook_behind_its_point():
    """A 34 px first segment followed by a 730 px one (a real stroke's
    points): the far point's small negative weight used to pull the curve
    49 px back behind the first point. CSP's line starts at the point."""
    pts = [
        VectorPoint(x=1503.5, y=1080.3, pressure=0.2),
        VectorPoint(x=1503.2, y=1113.6, pressure=0.5),
        VectorPoint(x=1496.1, y=1842.5, pressure=0.6),
        VectorPoint(x=1494.0, y=2055.1, pressure=0.5),
    ]
    samples = stroke_path.sample_curve_points(pts, VectorType.STANDARD, aa_on=False)
    dy = samples[0].y - 1080.3
    assert min(s.y - dy for s in samples) >= 1080.3 - 0.5


def test_evenly_spaced_points_keep_the_six_point_spline():
    """The reach limit only moves points much further than the segment:
    an evenly spaced stroke keeps its window unchanged."""
    pts = [VectorPoint(x=10.0 * k, y=(k % 2) * 6.0, pressure=1.0) for k in range(8)]
    for i in range(len(pts) - 1):
        w = stroke_path.standard_window(pts, i)
        n = len(pts)
        raw = [pts[max(0, min(n - 1, j))] for j in range(i - 2, i + 4)]
        assert w == tuple((q.x, q.y) for q in raw)


def test_a_curve_handle_shapes_the_segment_leaving_its_point():
    """CSP bends a CURVE segment by the handle of the point it starts at
    (the handles lie between that point and the next)."""
    pts = [
        VectorPoint(x=0.0, y=0.0, pressure=1.0, curve=(50.0, 100.0)),
        VectorPoint(x=100.0, y=0.0, pressure=1.0, curve=(150.0, 0.0)),
        VectorPoint(x=200.0, y=0.0, pressure=1.0),
    ]
    samples = stroke_path.sample_curve_points(pts, VectorType.CURVE, aa_on=False)
    dy = samples[0].y
    first = [s.y - dy for s in samples if s.segment == 0]
    second = [s.y - dy for s in samples if s.segment == 1]
    assert max(first) == pytest.approx(50.0, abs=0.5)
    assert max(abs(y) for y in second) < 0.01


def test_cut_end_of_a_curve_stroke_ends_straight():
    """The segment to the middle of the edge must not keep the handle the
    point before it had for the segment to the corner: it would bend
    (and could loop back behind the point)."""
    pts = cut_end_points([10, 60, 97], edge_x=100.0)
    pts = [
        dataclasses.replace(p, curve=((p.x + q.x) / 2, 50.0)) if q else p
        for p, q in zip(pts, pts[1:] + [None])
    ]
    points, _ = stroke_cut.split_cut_ends(pts, 10.0)
    samples = stroke_path.sample_curve_points(points, VectorType.CURVE)
    last = [s for s in samples if s.segment == len(points) - 2]
    xs = [s.x for s in last]
    assert min(xs) > 96.9
    assert np.all(np.diff(xs) >= 0)
    assert max(s.y for s in last) - min(s.y for s in last) < 0.01


def test_only_the_cut_end_itself_is_cut():
    """Parts of the stroke far from its cut end may lie beyond the edge's
    line (here the lower run, under and past the edge) and keep their ink."""
    pts = points_at([150, 10], y=60.0) + cut_end_points([10, 60, 97], edge_x=100.0)
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    lower = ink_columns(a[45:75])
    assert np.all(lower[105:145] > 0.9 * lower[50])
    assert ink_columns(a[15:45])[101:].sum() < 0.5


def cut_alpha(anti_alias, offset=(0.0, 0.0)):
    """A 20x20 px block of ink cut by a vertical edge at x = 10.25."""
    edge = stroke_cut.CutEdge((10.25, 5.0), (10.25, 15.0), False, inside=(0.0, 10.0))
    a = np.ones((20, 20), np.float32)
    stroke_cut.clip_to_cut_edges(a, (0, 0), 1, [edge], offset, anti_alias)
    return a[10]


def test_cut_edge_fades_over_one_pixel_only_when_anti_aliased():
    assert cut_alpha(False).tolist() == [1.0] * 10 + [0.0] * 10
    soft = cut_alpha(True)
    assert soft[9] == 1.0 and soft[10] == pytest.approx(0.25) and soft[11] == 0.0


def test_cut_edge_moves_with_the_stamp_offset():
    """Stamps placed with an offset (aliased or shaped brushes) are cut
    where they landed, not at the stored edge."""
    assert cut_alpha(True, (1.0, 0.0))[11] == pytest.approx(0.25)


def test_cut_end_without_outline_is_square_at_its_end_point():
    """With no outline point the stored end lies on the centerline; the
    cut runs square across the stroke there instead of a round cap, and
    the ink fades out over the last segment toward it (CSP draws the end
    as if it stored flow 0)."""
    pts = points_at([10, 60, 100])
    pts[-1] = dataclasses.replace(pts[-1], flags=0x20)
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert cols[101:].sum() < 0.5
    assert cols[96] < 0.3 * cols[40]
    assert 0.3 * cols[40] < cols[80] < 0.9 * cols[40]


def sliver():
    """A 3-point stroke cut at both ends: corners (95, 34) and (105, 34)
    around an offset corner (100, 25) above the middle point."""
    c = VectorPoint(
        x=100.0,
        y=30.0,
        pressure=1.0,
        flags=0x43,
        stroke_opacity=5.0,
        outline_dx=0.0,
        outline_dy=-1.0,
    )
    return [
        VectorPoint(x=95.0, y=34.0, pressure=1.0, flags=0x10),
        c,
        VectorPoint(x=105.0, y=34.0, pressure=1.0, flags=0x20),
    ]


def test_sliver_between_two_cuts_is_cut_by_both():
    """The sliver used to be stamped through both corners as a bent path;
    CSP keeps only the wedge between the two cuts."""
    points, edges = stroke_cut.split_cut_ends(sliver(), 10.0)
    assert [e.a for e in edges] == [(100.0, 25.0), (100.0, 25.0)]
    assert [e.inside for e in edges] == [(100.0, 30.0), (100.0, 30.0)]
    a = render(
        accumulating_hard(),
        stroke_of(sliver(), op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    ys, xs = np.nonzero(a > 0.02 * a.max())
    # Inside both cuts: below the lines from (100, 25) to each corner.
    assert np.all(ys + 0.5 >= 25 + 1.8 * np.abs(xs + 0.5 - 100) - 1.0)
    assert a.sum() > 0


def test_square_cut_left_uncut_keeps_its_end_point():
    """When a square cut is not made (the stroke passes near its end), the
    stored end point still ends the path: it lies on the centerline."""
    pts = [
        VectorPoint(x=10.0, y=30.0, pressure=1.0),
        VectorPoint(x=160.0, y=30.0, pressure=1.0),
        VectorPoint(x=160.0, y=45.0, pressure=1.0),
        VectorPoint(x=103.0, y=45.0, pressure=1.0, flags=0x20),
    ]
    points, edges = stroke_cut.split_cut_ends(pts, 10.0)
    assert stroke_cut.settle_cut_edges(edges, *drawn_path(points), 5.0) == []
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    lower = ink_columns(a[41:50])
    # The last segment fades toward the stored end, and still reaches it.
    assert lower[108] < lower[130] < lower[155]
    assert lower[104:108].sum() > 0


def test_two_point_stroke_is_cut_square():
    pts = points_at([10, 100])
    pts[-1] = dataclasses.replace(pts[-1], flags=0x20)
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert cols[101:].sum() < 0.5
    # One segment: the fade toward the cut runs over the whole stroke.
    assert cols[20] > cols[55] > cols[90] > 0


def test_cut_side_is_judged_on_the_stored_path(monkeypatch):
    """Aliased stamps may sit off the stored path (``CLIP_SUBPIXEL_OFFSET_AA_OFF``).
    The side to keep is judged against the edge in stored coordinates, so
    the path handed over must be too: with an offset, a thin end could be
    judged from the wrong side and cut on its body."""
    seen = []
    real = stroke_cut.settle_cut_edges

    def spy(edges, xs, ys, half_width):
        seen.append((xs.copy(), ys.copy()))
        return real(edges, xs, ys, half_width)

    monkeypatch.setattr(R, "settle_cut_edges", spy)
    pts = points_at([10, 60, 100])
    pts[-1] = dataclasses.replace(pts[-1], flags=0x20)
    render(
        accumulating_hard(anti_alias=0),
        stroke_of(pts, op=1.0, bsize=1.0),
        curves=LINEAR,
    )
    ((xs, ys),) = seen
    assert (xs[-1], ys[-1]) == pytest.approx((100.0, 30.0))


def test_sliver_with_no_edges_left_is_still_drawn():
    """Both edges of a degenerate sliver are dropped; it is drawn uncut
    rather than reduced to one point and lost."""
    pts = sliver()
    pts[0] = dataclasses.replace(pts[0], x=100.0, y=25.0)
    pts[2] = dataclasses.replace(pts[2], x=100.0, y=25.0)
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    assert a.sum() > 10


def test_thin_cut_end_spares_a_thick_pass_nearby():
    """A cut where the line is thin has a short edge (2 px, cut zone 3 px
    around its middle). A pass of the same stroke 6 px away is 10 px wide
    and reaches into that zone, so the end is left round."""
    edge = stroke_cut.CutEdge((100.0, 29.0), (100.0, 31.0), at_start=False)
    xs = np.concatenate(
        [np.linspace(150, 10, 141), np.full(6, 10.0), np.linspace(10, 99, 90)]
    )
    ys = np.concatenate([np.full(141, 36.0), np.linspace(36, 30, 6), np.full(90, 30.0)])
    assert stroke_cut.settle_cut_edges([edge], xs, ys, 5.0) == []
    assert stroke_cut.settle_cut_edges(
        [edge], xs, ys + np.where(ys > 30, 6.0, 0.0), 5.0
    )


def test_square_cut_follows_the_drawn_path_not_a_stray_point():
    """The last two points nearly coincide, their chord pointing across the
    line; the cut is square to the drawn path, not along the line."""
    pts = points_at([10, 60, 99.9])
    pts.append(VectorPoint(x=100.0, y=30.3, pressure=1.0, flags=0x20))
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert np.all(cols[85:98] > 0.9 * cols[50])


def test_two_point_stroke_with_outlined_neighbour_is_cut_at_its_edge():
    """[corner (cut start), outlined point]: the corner is not on the
    centerline, so the stroke runs from the edge's middle, as with more
    points."""
    pts = [
        VectorPoint(x=10.0, y=25.0, pressure=1.0, flags=0x10),
        VectorPoint(
            x=40.0,
            y=30.0,
            pressure=1.0,
            flags=0x43,
            stroke_opacity=float(np.hypot(30, 5)),
            outline_dx=-30 / float(np.hypot(30, 5)),
            outline_dy=5 / float(np.hypot(30, 5)),
        ),
    ]
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    assert a[32:34, 13:30].min() > 0.5 * a.max()
    assert ink_columns(a)[:9].sum() < 0.5


def test_square_cut_end_fades_to_flow_zero_but_outlined_cut_does_not():
    square = points_at([10, 60, 100])
    square[-1] = dataclasses.replace(square[-1], flags=0x20)
    assert [p.flow for p in stroke_cut.fade_square_cut_ends(square)] == [1.0, 1.0, 0.0]
    outlined = points_at([10, 60, 100])
    outlined[1] = dataclasses.replace(
        outlined[1], flags=0x40, stroke_opacity=5.0, outline_dx=0.0, outline_dy=1.0
    )
    outlined[-1] = dataclasses.replace(outlined[-1], flags=0x20)
    assert stroke_cut.fade_square_cut_ends(outlined) is outlined


def test_two_point_piece_cut_square_at_both_ends_draws_nothing():
    """CSP draws no ink for a two-point piece cut square at both ends."""
    pts = points_at([10, 100])
    pts[0] = dataclasses.replace(pts[0], flags=0x10)
    pts[-1] = dataclasses.replace(pts[-1], flags=0x20)
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    assert a.sum() == 0


def test_two_point_stroke_with_outlined_start_and_square_end_is_drawn():
    """[corner (cut start), outlined point that is also a square cut end]:
    the end fades, but the stroke from the outlined edge's middle is drawn."""
    h = float(np.hypot(30, 5))
    pts = [
        VectorPoint(x=10.0, y=25.0, pressure=1.0, flags=0x10),
        VectorPoint(
            x=40.0,
            y=30.0,
            pressure=1.0,
            flags=0x63,
            stroke_opacity=h,
            outline_dx=-30 / h,
            outline_dy=5 / h,
        ),
    ]
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert cols[14] > 0.5 * cols.max()
    assert cols[38] < cols[14]


def test_square_cut_fade_survives_the_fallback_to_stored_points(monkeypatch):
    """When ``settle_cut_edges`` drops an outlined cut and too few points
    are left, the stored points are drawn; the square cut at the other end
    still fades."""
    pts = points_at([10, 100])
    pts[0] = dataclasses.replace(pts[0], flags=0x10)
    pts[1] = dataclasses.replace(
        pts[1], flags=0x40 | 0x20, stroke_opacity=5.0, outline_dx=0.0, outline_dy=1.0
    )
    monkeypatch.setattr(R, "settle_cut_edges", lambda edges, *a: [])
    a = render(
        accumulating_hard(),
        stroke_of(pts, op=1.0, bsize=10.0),
        curves=LINEAR,
    )
    cols = ink_columns(a)
    assert cols[15] > 0
    assert cols[90] < 0.5 * cols[15]


def test_per_point_flow_fades_the_ink():
    """CSP scales the ink by each control's flow, interpolated along the
    segment, so a 0.4 end leaves that end clearly lighter."""
    pts = points_at([10, 100])
    full = ink_columns(
        render(
            accumulating_hard(),
            stroke_of(pts, op=1.0, bsize=10.0),
            curves=LINEAR,
        )
    )
    pts[-1] = dataclasses.replace(pts[-1], flow=0.4)
    faded = ink_columns(
        render(
            accumulating_hard(),
            stroke_of(pts, op=1.0, bsize=10.0),
            curves=LINEAR,
        )
    )
    assert faded[15] == pytest.approx(full[15], rel=0.1)
    assert faded[95] < 0.7 * full[95]


def test_locked_flow_is_not_applied_twice():
    locked = VectorSample(x=0.0, y=0.0, pressure=1.0, flow=0.3, flags=0x2000)
    assert stamp.sample_flow_factor(locked) == 1.0
    assert (
        stamp.sample_flow_factor(VectorSample(x=0.0, y=0.0, pressure=1.0, flow=0.3))
        == 0.3
    )


# ---------------------------------------------------------------------------
# Anti-aliasing-off hard discs
# ---------------------------------------------------------------------------


def test_aliased_hard_stroke_is_all_or_nothing():
    """CSP draws a hard disc stroke of an anti-aliasing-off brush with no
    partly covered pixels (``stamp.alias_off_edges``)."""
    a = render(brush(anti_alias=0, hardness=1.0), line(op=1.0, bsize=5.0))
    levels = np.unique(np.round(a, 3))
    assert len(levels) == 2 and levels[0] == 0.0


def test_aliased_pressure_stroke_keeps_its_faded_end():
    """An anti-aliasing-off hard stroke whose opacity follows pressure is
    all-or-nothing in coverage, not in opacity: the faint end stays drawn
    at its own opacity rather than cut away at half the stroke's peak."""
    pts = [
        VectorPoint(x=float(x), y=30.0, pressure=p, size=1.0, velocity=1.0)
        for x, p in zip(np.linspace(10, 150, 8), np.linspace(1.0, 0.1, 8))
    ]
    a = render(
        brush(anti_alias=0, hardness=1.0, opacity_effector=OPACITY_CURVE),
        stroke_of(pts, op=1.0, bsize=5.0),
        curves={7: [(0, 0), (1, 1)]},
    )
    peaks = [float(a[25:36, c].max()) for c in (20, 80, 140)]
    assert peaks[0] > peaks[1] > peaks[2] > 0.05


def test_aliased_stroke_stays_hard_in_a_supersampled_layer():
    """Another brush with anti-aliasing on makes the layer supersampled;
    the anti-aliasing-off stroke must still come out with no partly
    covered pixels."""
    aa_on = dataclasses.replace(R.default_brush(2), anti_alias=2)
    out = R.render_vector_line_stamp(
        [line(op=1.0, bsize=5.0)],
        (60, 170),
        None,
        {},
        {},
        brushes={1: brush(anti_alias=0, hardness=1.0), 2: aa_on},
    )
    levels = np.unique(np.asarray(out[..., 3]))
    assert len(levels) == 2 and levels[0] == 0


def test_aliased_stroke_sits_on_its_stored_path():
    """A vertical anti-aliasing-off line through x = 50.5 is centred on
    pixel column 50 (``CLIP_SUBPIXEL_OFFSET_AA_OFF``); it was drawn half a
    pixel to the right."""
    pts = [VectorPoint(x=50.5, y=float(y), pressure=1.0) for y in range(10, 51, 5)]
    a = render(brush(anti_alias=0, hardness=1.0), stroke_of(pts, op=1.0, bsize=3.0))
    cols = a[20:40].sum(0)
    centre = float((cols * (np.arange(cols.size) + 0.5)).sum() / cols.sum())
    assert centre == pytest.approx(50.5, abs=0.15)


# ---------------------------------------------------------------------------
# Soft discs harder than the thin tips: laid at CSP's spacing (#277)
# ---------------------------------------------------------------------------


def csp_spaced_brush(**kw):
    return brush(hardness=0.6, flow_base=1.0, **kw)


def test_a_soft_disc_line_at_a_small_interval_is_solid_at_the_stroke_opacity():
    """CSP drew a solid line at IntervalBase 0.1 with flow 1.0 (hardness 0.6,
    15 px): the center reaches the stroke opacity, without the 1.5 gain of
    the build-up ceiling."""
    a = render(csp_spaced_brush(interval_base=0.1), line(bsize=15.0, op=0.7))
    assert a[:, 40:120].max(axis=0).min() == pytest.approx(0.7, abs=2 / 255)


def test_a_soft_disc_line_at_interval_1_is_dotted():
    """At IntervalBase 1.0 CSP lays one stamp every diameter: a dotted line."""
    a = render(csp_spaced_brush(interval_base=1.0), line(bsize=15.0, y=30.5))
    center = a[30, 20:140]
    assert center.max() > 0.9
    assert center.min() < 0.5 * center.max()


def test_a_stroke_shorter_than_one_interval_draws_nothing():
    """CSP lays no stamp at the start: a 2115 px airbrush stroke shorter than
    its interval drew nothing."""
    a = render(csp_spaced_brush(interval_base=0.5), line(x0=40, x1=50, bsize=40.0))
    assert a.max() == 0.0


def test_a_soft_disc_of_the_auto_interval_type_is_not_dotted_at_interval_1():
    """A type 2 soft disc (hardness 0.4) at IntervalBase 1.0 came out solid in
    CSP: type 2 does not stamp every diameter."""
    b = csp_spaced_brush(interval_base=1.0, auto_interval_type=stamp.AUTO_INTERVAL_SIZE)
    center = render(b, line(bsize=15.0, y=30.5))[30, 20:140]
    assert center.min() > 0.8 * center.max()
