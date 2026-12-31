"""Erase brush (CompositeMode 27, and 35 #261): destination-out on the
strokes drawn before it on the same vector layer (#89)."""

import dataclasses

import numpy as np
import pytest

from clip_tools import spray
from clip_tools.layer_buffer import TiledLayerBuffer
import clip_tools.rendering as rendering
from clip_tools.constants import VectorType
from clip_tools.types import VectorPoint, VectorStroke

from tests.builders import mk_shaped_brush
from test_csp_stroke_model import brush, line

PEN, ERASER = 1, 2
CANVAS = (60, 100)  # (h, w)


def brushes_by_id(mode=27):
    pen = mk_shaped_brush(texture_pattern=0, interval_base=1.0)
    pen.pattern_style = 0
    eraser = dataclasses.replace(
        pen, main_id=ERASER, composite_mode=mode, hardness=0.01
    )
    return {PEN: pen, ERASER: eraser}


def make_stroke(brush_id, points, size, color=(200, 100, 50)):
    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=color,
        stroke_opacity=1.0,
        brush_size=size,
        brush_id=brush_id,
        points=[VectorPoint(x=x, y=y, pressure=1.0) for x, y in points],
        random_seed=42,
    )


LINE = ((10.0, 30.0), (90.0, 30.0))  # horizontal, y = 30
CROSS = ((50.0, 10.0), (50.0, 50.0))  # vertical, x = 50


def render(strokes, mode=27):
    rendered = rendering.render_vector_line_stamp(
        strokes, CANVAS, None, {}, {}, brushes=brushes_by_id(mode)
    )
    return rendered


@pytest.mark.parametrize("mode", [27, 35])
def test_eraser_removes_the_line_drawn_before_it(mode):
    out = render(
        [
            make_stroke(PEN, LINE, 6.0),
            make_stroke(ERASER, CROSS, 12.0, color=(242, 130, 225)),
        ],
        mode,
    )
    # The crossing point is (almost) gone: the soft eraser's centre takes
    # ~95% out. The line away from the eraser stays.
    assert out[30, 50, 3] <= 25
    assert out[30, 20, 3] > 200 and out[30, 80, 3] > 200
    # The eraser lays down no color anywhere.
    assert out[15, 50, 3] == 0 and out[45, 50, 3] == 0


def test_eraser_keeps_the_color_of_what_it_partly_erases():
    out = render(
        [
            make_stroke(PEN, LINE, 6.0),
            make_stroke(ERASER, CROSS, 12.0, color=(242, 130, 225)),
        ],
    )
    # On the soft edge of the eraser the line fades but keeps its color.
    row = out[30, 40:50]
    partial = row[(row[:, 3] > 0) & (row[:, 3] < 230)]
    assert len(partial) > 0
    assert np.all(np.abs(partial[:, :3].astype(int) - (200, 100, 50)) <= 2)


def test_eraser_does_not_touch_strokes_drawn_after_it():
    out = render(
        [make_stroke(ERASER, CROSS, 12.0), make_stroke(PEN, LINE, 6.0)],
    )
    assert out[30, 50, 3] > 200


@pytest.mark.parametrize("mode", [27, 35])
def test_spray_eraser_takes_alpha_out_without_painting(mode):
    eraser = brush(
        spray_flag=1, spray_size_base=20.0, spray_density_base=4.0, composite_mode=mode
    )
    buf = TiledLayerBuffer((60, 170), 1)
    # a layer painted all over
    buf.apply(
        0, 0, np.zeros((60, 170)), lambda r, a: r.__setitem__(..., (0.2, 0.4, 0.6, 1.0))
    )
    spray.render_spray_stroke(line(bsize=12.0), eraser, buf, 1, {}, {}, {}, {})
    painted = buf.dense()
    assert painted[..., 3].min() < 0.5  # the spray took alpha out
    assert np.allclose(painted[..., :3], (0.2, 0.4, 0.6))  # and laid down no color


@pytest.mark.parametrize("mode", [27, 35])
def test_fallback_rasterizer_draws_no_eraser(mode):
    import pandas as pd

    from clip_tools.structs.vector import rasterize_polylines

    styles = pd.DataFrame({"MainId": [ERASER], "CompositeMode": [mode]})
    out = rasterize_polylines([make_stroke(ERASER, LINE, 6.0)], CANVAS, styles)
    assert out[30, 50, 3] == 0
