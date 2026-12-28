"""Builders shared by the test modules: fake layers, RGBA planes and shaped strokes."""

from __future__ import annotations

import types

import numpy as np
import pandas as pd


def layer_with(meta_attrs: dict, canvas_size=(20, 10)):
    """Minimal layer shim exposing ``metadata.*`` and ``_canvas_size``."""
    meta = types.SimpleNamespace(
        draw_color_enable=None,
        draw_color_main_red=None,
        draw_color_main_green=None,
        draw_color_main_blue=None,
        special_render_type=None,
    )
    for k, v in meta_attrs.items():
        setattr(meta, k, v)
    layer = types.SimpleNamespace(metadata=meta, _canvas_size=canvas_size)
    return layer


def mk_rgba(h, w, r, g, b, a):
    buf = np.zeros((h, w, 4), dtype=np.float32)
    buf[..., 0] = r
    buf[..., 1] = g
    buf[..., 2] = b
    buf[..., 3] = a
    return buf


def mk_shaped_brush(
    texture_pattern: int,
    texture_density_base: float = 1.0,
    texture_scale: float = 1.0,
    interval_base: float = 5.0,
) -> "object":
    """Minimal BrushStyle for a line-stamp shaped brush, sized so the
    ``render_vector_line_stamp`` dispatcher takes the shaped (pattern_style>0)
    branch. ``spray_flag=0`` keeps it on the line-stamp path."""
    from clip_tools.types import BrushStyle

    return BrushStyle(
        main_id=1,
        pattern_style=1,
        texture_pattern=texture_pattern,
        hardness=1.0,
        thickness_base=1.0,
        anti_alias=2,
        flow_base=1.0,
        interval_base=interval_base,
        auto_interval_type=0,
        rotation_base=0.0,
        rotation_random=0.0,
        rotation_effector=0,
        rotation_in_spray_base=0.0,
        rotation_effector_in_spray=0,
        rotation_random_in_spray=0.0,
        texture_scale=texture_scale,
        texture_rotate=0.0,
        texture_offset_x=0.0,
        texture_offset_y=0.0,
        texture_density_base=texture_density_base,
        composite_mode=0,
        spray_flag=0,
        spray_size_base=0.0,
        spray_density_base=0.0,
        spray_bias=0.0,
    )


def mk_single_stamp_stroke(
    brush_size: float = 12.0,
    points=((50.0, 30.0), (51.0, 30.0)),
    stroke_opacity: float = 1.0,
) -> "object":
    """A short stroke; with a large ``interval_base`` only its first stamp
    fires, a predictable single-stamp footprint."""
    from clip_tools.constants import VectorType
    from clip_tools.types import VectorPoint, VectorStroke

    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(200, 100, 50),
        stroke_opacity=stroke_opacity,
        brush_size=brush_size,
        brush_id=1,
        points=[VectorPoint(x=x, y=y, pressure=1.0) for x, y in points],
        random_seed=42,
    )


def render_shaped(
    monkeypatch,
    nib: np.ndarray,
    stroke,
    grain_tex: np.ndarray | None = None,
    reverse2: int = 0,
    canvas=(60, 100),
    order_type: int = 0,
    **brush_fields,
):
    """Render ``stroke`` with a shaped brush whose only pattern image is
    ``nib``; ``brush_fields`` override the ``mk_shaped_brush`` defaults.
    Returns the uint8 RGBA canvas."""
    import clip_tools.rendering as rendering

    texture_pattern = 99 if grain_tex is not None else 0
    brush = mk_shaped_brush(texture_pattern=texture_pattern, interval_base=200.0)
    for k, v in brush_fields.items():
        setattr(brush, k, v)
    # Through ``default_brush`` (a brush missing from the file's table), not
    # ``brushes=``: the 0.3 px offset test below is laid out on the 2x grid
    # that gives (a brush's own AntiAlias gives 4x).
    monkeypatch.setattr(rendering, "default_brush", lambda _bid: brush)
    pattern_images = {100: nib}
    if grain_tex is not None:
        pattern_images[texture_pattern] = grain_tex
    bps = pd.DataFrame(
        [
            {
                "MainId": 1,
                "ImageIndex": (100).to_bytes(4, "big"),
                "OrderType": order_type,
                "Reverse2": reverse2,
            }
        ]
    )
    rendered = rendering.render_vector_line_stamp(
        [stroke],
        canvas,
        None,
        pattern_images,
        {"BrushPatternStyle": bps},
    )
    return rendered


SQUARE_NIB = np.full((8, 8), 255, dtype=np.uint8)
