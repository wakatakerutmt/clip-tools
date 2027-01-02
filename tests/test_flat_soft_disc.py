"""Flat soft disc tips (``stamp.flat_soft_disc``): thin along the tip's x
axis, the long axis ``FLAT_SOFT_DISC_LONG_AXIS`` of the brush size."""

from __future__ import annotations

import numpy as np

from builders import mk_shaped_brush, mk_single_stamp_stroke


def _line_width(monkeypatch, vertical: bool, **fields) -> float:
    """Mean width (alpha > 0.5, canvas px) across the middle of a straight
    line drawn with a disc brush of ``fields``."""
    import clip_tools.rendering as rendering

    brush = mk_shaped_brush(texture_pattern=0, interval_base=0.1)
    brush.pattern_style = 0
    for k, v in fields.items():
        setattr(brush, k, v)
    monkeypatch.setattr(rendering, "default_brush", lambda _bid: brush)
    pts = [(50.0, 20.0 + i) if vertical else (20.0 + i, 50.0) for i in range(61)]
    stroke = mk_single_stamp_stroke(brush_size=20.0, points=pts)
    a = rendering.render_vector_line_stamp([stroke], (100, 100), None, {}, {})
    a = a[..., 3] / 255.0
    across = a[45:55, :] if vertical else a[:, 45:55].T
    return float((across > 0.5).sum(axis=1).mean())


def test_a_flat_soft_disc_is_thin_along_x_and_shorter_along_y(monkeypatch):
    soft_flat = dict(hardness=0.6, thickness_base=0.5)
    vertical = _line_width(monkeypatch, True, **soft_flat)
    horizontal = _line_width(monkeypatch, False, **soft_flat)
    round_ = _line_width(monkeypatch, False, hardness=0.6, thickness_base=1.0)
    assert vertical < 0.7 * horizontal
    assert 0.8 * round_ < horizontal < 0.95 * round_


def test_a_hard_flat_disc_keeps_its_thin_y_axis(monkeypatch):
    hard_flat = dict(hardness=1.0, thickness_base=0.5)
    vertical = _line_width(monkeypatch, True, **hard_flat)
    horizontal = _line_width(monkeypatch, False, **hard_flat)
    assert horizontal < 0.7 * vertical
    assert np.isfinite(vertical)
