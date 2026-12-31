"""Regression tests for compositor correctness fixes.

Two bugs were reported together by a downstream user when the
PSD and CLIP export routes disagreed on an identical fixture:

1. ``ClipLayer.children_ids`` used to return children in SQLite row order,
   which only coincidentally matches CSP's stack order for some groups.
   For groups where the raw row order was reversed vs. the real stack,
   a downstream paper layer
   was composited on top of the cel instead of under it.

2. ``solid_fill_rgba`` used to treat any layer with
   ``draw_color_enable == 1.0`` as a canvas-wide solid fill. CSP stores a
   layer's "paint color" in the same fields even when the layer has no
   actual raster (e.g. an empty ``水`` shading layer inside a cel); those
   layers were then rendered as a full-canvas opaque fill, overriding
   siblings.

Both fixes together let CLIP export output match PSD export output and
CSP native output on the reported fixture.
"""

from __future__ import annotations

import math
import types
from typing import List

import numpy as np
import pandas as pd
import pytest

from clip_tools import stamp
from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.layer_color import solid_fill_rgba
from tests.builders import SQUARE_NIB, layer_with, mk_single_stamp_stroke, render_shaped

# ---------------------------------------------------------------------------
# children_ids: linked-list walk
# ---------------------------------------------------------------------------


def _mk_children_layer(parent_first_child: int, chain: List[dict]) -> ClipLayer:
    """Build a bare ``ClipLayer`` substitute whose ``children_ids`` property
    can be exercised without rebuilding the whole ClipImage tree.

    ``chain`` lists children's ``{"MainId": int, "LayerNextIndex": int}``
    rows in the desired linked-list order. The parent's
    ``layer_first_child_index`` seeds the walk, and the DataFrame is
    constructed so each child's ``LayerNextIndex`` chains to the next.
    """
    df = pd.DataFrame(chain)
    layer_map = {int(row["MainId"]): idx for idx, row in df.iterrows()}

    # Minimal ClipLayer-ish shim: just the attributes ``children_ids``
    # reads (``metadata.layer_first_child_index``, ``self._record``,
    # ``self._layer_map``). Avoids constructing a full ClipLayer which
    # requires the whole SQLite surface.
    shim = types.SimpleNamespace()
    shim._record = df
    shim._layer_map = layer_map
    shim._meta = types.SimpleNamespace(layer_first_child_index=parent_first_child)
    shim.metadata = shim._meta
    # Bind the real method so we are testing the production code path.
    shim.children_ids = ClipLayer.children_ids.fget(shim)
    return shim


def test_children_ids_empty_when_no_first_child():
    shim = _mk_children_layer(parent_first_child=0, chain=[])
    assert shim.children_ids == []


def test_children_ids_follows_linked_list_order():
    # Chain: 10 → 20 → 30 → 0 (stop). Whatever DataFrame row order
    # happens to be, the returned ids must come back in walk order.
    chain = [
        {"MainId": 30, "LayerNextIndex": 0},  # row 0 (NOT the first in stack)
        {"MainId": 10, "LayerNextIndex": 20},  # row 1 (first in stack)
        {"MainId": 20, "LayerNextIndex": 30},  # row 2
    ]
    shim = _mk_children_layer(parent_first_child=10, chain=chain)
    assert shim.children_ids == [10, 20, 30]


def test_children_ids_stops_on_broken_chain():
    # A child's LayerNextIndex points at an id that isn't in the map.
    # children_ids must stop there rather than loop; the children it
    # already collected stay valid.
    chain = [
        {"MainId": 10, "LayerNextIndex": 20},
        {"MainId": 20, "LayerNextIndex": 999},  # 999 not in map
    ]
    shim = _mk_children_layer(parent_first_child=10, chain=chain)
    assert shim.children_ids == [10, 20]


def test_children_ids_single_child():
    shim = _mk_children_layer(
        parent_first_child=42,
        chain=[{"MainId": 42, "LayerNextIndex": 0}],
    )
    assert shim.children_ids == [42]


# ---------------------------------------------------------------------------
# solid_fill_rgba: paper-only guard
# ---------------------------------------------------------------------------


def test_solid_fill_returns_none_when_draw_color_disabled():
    layer = layer_with({"draw_color_enable": 0.0, "special_render_type": 20.0})
    assert solid_fill_rgba(layer) is None


def test_solid_fill_returns_none_for_cel_shading_layer():
    # Reproduces the bug pattern: cel shading layer (e.g. ``水``) with its
    # paint color saved but no paper-layer render type. Must NOT be treated
    # as a canvas-wide solid fill — doing so paints the whole canvas with
    # the shading color and swallows paper layers underneath.
    layer = layer_with(
        {
            "draw_color_enable": 1.0,
            "draw_color_main_red": 0.0,
            "draw_color_main_green": 2_330_168_035.0,
            "draw_color_main_blue": 4_294_967_295.0,
            "special_render_type": None,
        }
    )
    assert solid_fill_rgba(layer) is None


def test_solid_fill_returns_rgba_for_paper_layer():
    # A real CSP paper layer (``用紙``): draw_color_enable=1 AND
    # special_render_type=20. Rendered as a flat canvas-sized fill.
    layer = layer_with(
        {
            "draw_color_enable": 1.0,
            "draw_color_main_red": 4_294_967_295.0,  # full R
            "draw_color_main_green": 4_294_967_295.0,  # full G
            "draw_color_main_blue": 2_147_483_647.0,  # ~half B
            "special_render_type": 20.0,
        },
        canvas_size=(5, 3),
    )
    rgba = solid_fill_rgba(layer)
    assert rgba is not None
    assert rgba.shape == (5, 3, 4)
    assert rgba.dtype == np.float32
    assert np.allclose(rgba[..., 0], 1.0)
    assert np.allclose(rgba[..., 1], 1.0)
    assert 0.49 < float(rgba[0, 0, 2]) < 0.51
    assert np.allclose(rgba[..., 3], 1.0)


def test_solid_fill_returns_none_when_special_render_type_is_mismatched():
    # Any non-20 special_render_type should also disqualify. 20 is the
    # specific marker CSP uses for the paper-layer type.
    layer = layer_with(
        {
            "draw_color_enable": 1.0,
            "draw_color_main_red": 1.0,
            "draw_color_main_green": 1.0,
            "draw_color_main_blue": 1.0,
            "special_render_type": 5.0,
        }
    )
    assert solid_fill_rgba(layer) is None


# ---------------------------------------------------------------------------
# ClipLayer.composite: the same paper-only fill as the compositor
# ---------------------------------------------------------------------------


def _pixel_less_leaf(meta_attrs: dict, canvas_size=(5, 3)):
    """A ``ClipLayer`` stand-in with no raster entry, for the unbound
    ``ClipLayer.composite``."""
    from clip_tools.api.clip_layer import ClipLayer

    layer = layer_with(meta_attrs, canvas_size)
    layer.layer_id = 7
    layer._raster = {}
    layer.opacity = 1.0
    return ClipLayer, layer


PAPER = {
    "draw_color_enable": 1.0,
    "draw_color_main_red": 4_294_967_295.0,
    "draw_color_main_green": 2_147_483_647.0,
    "draw_color_main_blue": 0.0,
}


def test_layer_composite_fills_a_paper_layer_with_the_compositor_color():
    cls, layer = _pixel_less_leaf({**PAPER, "special_render_type": 20.0})
    img = np.asarray(cls.composite(layer))
    want = (solid_fill_rgba(layer)[0, 0, :3] * 255.0).astype(np.uint8)
    assert img.shape == (5, 3, 4)
    assert (img[..., :3] == want).all() and (img[..., 3] == 255).all()
    assert want.tolist() == [255, 127, 0]


def test_layer_composite_does_not_fill_a_layer_that_only_keeps_a_paint_color(
    monkeypatch,
):
    # Not paper: CSP shows nothing for a pixel-less layer that remembers a
    # paint color. It used to fill the whole canvas when composited alone.
    import clip_tools.api.clip_layer as clip_layer

    engine = []
    monkeypatch.setattr(
        clip_layer, "_composite_pil", lambda *a, **k: engine.append(a) or "engine"
    )
    cls, layer = _pixel_less_leaf(PAPER)
    assert cls.composite(layer) == "engine"
    assert len(engine) == 1


def plain_tip_line(monkeypatch, size, grain_tex=None, **brush_fields):
    """Alpha (0-1) of a straight plain-tip (type-3) line of a ``size`` px
    brush across ``y = 50``, at x 30-70."""
    fields = {"interval_base": 1.0, "auto_interval_type": 3, **brush_fields}
    return (
        render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(
                brush_size=size,
                points=[(20.0 + i, 50.0 + 0.05 * i) for i in range(61)],
            ),
            grain_tex=grain_tex,
            canvas=(100, 100),
            **fields,
        )[..., 3]
        / 255.0
    )[:, 30:70]


def plain_tip_ink(monkeypatch, size, **kw):
    """Ink across the line: its alpha summed over a column."""
    return float(plain_tip_line(monkeypatch, size, **kw).sum()) / 40


def test_a_thin_plain_image_tip_levels_off_in_width(monkeypatch):
    # A pencil's size curve can take its image tip down to a fraction of a
    # pixel; CSP's lines from such a tip level off at about 1.8 px wide and
    # thin out below 0.6 px (PLAIN_TIP_FULL_WIDTH_PX), from the size before
    # ``PLAIN_TIP_THIN_SCALE``.
    def width(size):
        return 1.8 * (1.0 - math.exp(-size / 0.27))

    for size in (0.2, 0.5, 1.0):
        assert plain_tip_ink(monkeypatch, size) == pytest.approx(width(size), rel=0.1)


@pytest.mark.parametrize(
    "size, scale",
    [(4.0, stamp.PLAIN_TIP_THIN_SCALE), (20.0, stamp.PLAIN_TIP_SCALE)],
)
def test_a_plain_image_tip_is_drawn_smaller_than_its_stripe(monkeypatch, size, scale):
    # CSP's pencil lines are about 1 / 1.4 the width of the tip's painted
    # stripe; thin brushes less narrowed (PLAIN_TIP_SCALE).
    assert plain_tip_ink(monkeypatch, size) == pytest.approx(scale * size, rel=0.1)


def flat_grain(value):
    return np.full((16, 16), value, dtype=np.uint8)


@pytest.mark.parametrize(
    "grain, interval_type, low, high",
    [
        # Each stamp loses 1.5 x 0.5 of its coverage, but the stamps
        # overlapping along the line still build the core up.
        (128, 3, 0.8, 1.0),
        # A cut over the coverage leaves no ink, however many stamps.
        (51, 3, 0.0, 0.0),
        # Other tips keep the grain on the finished stroke.
        (128, 0, 0.4, 0.6),
        (51, 0, 0.1, 0.3),
    ],
)
def test_subtract_grain_comes_off_every_plain_tip_stamp(
    monkeypatch, grain, interval_type, low, high
):
    a = plain_tip_line(
        monkeypatch,
        12.0,
        grain_tex=flat_grain(grain),
        texture_composite=2,
        auto_interval_type=interval_type,
    )
    assert low - 0.01 <= float(a.max()) <= high + 0.01


def test_composite4_grain_narrows_the_tip_and_deepens_the_grain(monkeypatch):
    def line(flag):
        return (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                mk_single_stamp_stroke(
                    brush_size=20.0, points=[(20.0 + i, 50.0) for i in range(61)]
                ),
                grain_tex=flat_grain(255),
                canvas=(100, 100),
                interval_base=1.0,
                texture_composite=4,
                texture_flag=flag,
            )[..., 3][:, 30:70]
            / 255.0
        )

    ink = float(line(0x1).sum())
    per_stamp_ink = float(line(0x101).sum())
    assert ink / per_stamp_ink == pytest.approx(stamp.COMPOSITE4_TIP_SCALE, rel=0.1)


def test_composite4_leaves_plain_image_tips_alone(monkeypatch):
    """Measured on round tips only: a plain (type-3) composite-4 tip keeps
    its width with or without TEXTURE_PER_STAMP."""

    def ink(flag):
        return plain_tip_ink(
            monkeypatch,
            20.0,
            grain_tex=flat_grain(255),
            texture_composite=4,
            texture_flag=flag,
        )

    assert ink(0x1) == pytest.approx(ink(0x101), rel=0.02)


def test_composite4_texture():
    alpha = np.array([1.0, 0.5, 0.5, 0.05], dtype=np.float32)
    grain = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    stamp.composite4_texture(alpha, grain, 1.0)
    np.testing.assert_allclose(
        alpha, [1.0, 0.65, 0.65 - 0.3 * math.sqrt(0.5), 0.0], atol=1e-6
    )


def test_composite4_texture_keeps_the_opacity_ceiling():
    alpha = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    stamp.composite4_texture(alpha, np.ones(3, dtype=np.float32), 0.5)
    np.testing.assert_allclose(alpha, [0.5, 0.5, 0.5], atol=1e-6)


def test_a_plain_image_tip_is_laid_between_path_samples(monkeypatch):
    # A plain (type-3) tip is laid at the type-2 spacing along the path,
    # between path samples too, as CSP lays its stamps evenly (about 1 px
    # apart); one stamp per path sample put them 1-1.3 px apart, unevenly.
    import clip_tools.rendering as rendering
    from clip_tools.stroke_path import sample_curve_points

    counts = []
    real = rendering._stamp_patterns_fast

    def spy(alpha, masks, idx, params, *rest):
        counts.append(len(params))
        return real(alpha, masks, idx, params, *rest)

    monkeypatch.setattr(rendering, "_stamp_patterns_fast", spy)
    stroke = mk_single_stamp_stroke(
        brush_size=0.5, points=[(10.0 + 20 * i, 20.0 + 3 * i) for i in range(5)]
    )
    render_shaped(
        monkeypatch,
        SQUARE_NIB,
        stroke,
        canvas=(60, 100),
        interval_base=1.0,
        auto_interval_type=3,
    )
    n_samples = len(sample_curve_points(stroke.points, stroke.vtype))
    assert sum(counts) > 1.5 * n_samples


def test_a_squashed_plain_tip_has_no_width_step():
    # Where the tip's own size overtakes PLAIN_TIP_FULL_WIDTH_PX, the
    # footprint changes smoothly, whatever the thickness.
    from clip_tools.stamp import pattern_footprint, plain_tip_size

    nib = np.ones((8, 8))
    for thickness in (0.45, 1.0, 1.4):
        widths = [
            pattern_footprint(nib, s, thickness, 0.0, plain_tip_size(s, 1))
            for s in np.linspace(2.5, 3.1, 61)
        ]
        steps = np.abs(np.diff(np.array(widths), axis=0))
        assert steps.max() < 0.05
