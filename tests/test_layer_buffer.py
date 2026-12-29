"""The vector layer's buffer is made in tiles, only where strokes composite."""

import dataclasses
import tracemalloc

import numpy as np

import clip_tools.layer_buffer as LB
import clip_tools.rendering as R
from clip_tools.layer_buffer import TiledLayerBuffer
from clip_tools.stamp import composite_alpha_onto, erase_alpha_onto
from test_csp_stroke_model import brush, line


def test_a_stroke_in_a_corner_makes_only_the_tiles_it_touches():
    """A short line in one corner of a large anti-aliased layer: the
    full-canvas buffer (1000 × 1000 × 4² × RGBA float32, 256 MB) is not made."""
    b = brush(anti_alias=1)
    tracemalloc.start()
    try:
        out = R.render_vector_line_stamp(
            [line()], (1000, 1000), None, {}, {}, brushes={1: b}
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out[30, 80, 3] > 200
    assert peak < 32 * 2**20


def _paint(buf, rng):
    """Strokes over tile edges, then an eraser, through ``apply``."""
    for color in ((255, 0, 0), (0, 128, 255)):
        a = rng.random((70, 90)).astype(np.float32)
        a[a < 0.3] = 0.0
        buf.apply(100, 90, a, lambda r, p, c=color: composite_alpha_onto(r, p, c))
    buf.apply(120, 120, rng.random((30, 30)).astype(np.float32) * 0.5, erase_alpha_onto)


def test_tiles_hold_what_one_buffer_holds(monkeypatch):
    """Painting tile by tile gives, bit for bit, what one buffer gives (a
    tile larger than the canvas), and so does the reduce to uint8."""
    tiled = TiledLayerBuffer((100, 150), 2)
    _paint(tiled, np.random.default_rng(1))
    monkeypatch.setattr(LB, "TILE_CANVAS_PX", 10_000)
    whole = TiledLayerBuffer((100, 150), 2)
    _paint(whole, np.random.default_rng(1))
    assert len(tiled.tiles) > 1 and len(whole.tiles) == 1
    assert np.array_equal(tiled.dense(), whole.dense())
    assert np.array_equal(tiled.reduce_to_uint8(), whole.reduce_to_uint8())
    assert tiled.reduce_to_uint8()[..., 3].max() > 0


def test_a_spray_only_layer_is_drawn():
    """Spray strokes alone used to leave the layer empty: the reduce ran
    only over the line strokes' bbox (#85)."""
    b = dataclasses.replace(
        brush(), spray_flag=1, spray_size_base=20.0, spray_density_base=4.0
    )
    out = R.render_vector_line_stamp(
        [line(bsize=12.0)], (60, 170), None, {}, {}, brushes={1: b}
    )
    assert out[..., 3].max() > 0


def test_texture_scale_does_not_widen_the_stroke_box():
    """``TextureScale`` scales the paper grain, not the tip, so the stroke's
    alpha plane is not made 12.5 times wider for it (a 6000 px square, 150
    MB, per 30 px stroke on a large page); the line is drawn the same."""

    def run(scale):
        b = brush(anti_alias=1, texture_scale=scale)
        tracemalloc.start()
        try:
            out = R.render_vector_line_stamp(
                [line(bsize=30.0)], (2000, 2000), None, {}, {}, brushes={1: b}
            )
            return out, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    plain, _ = run(1.0)
    scaled, peak = run(12.5)
    assert np.array_equal(plain, scaled)
    assert peak < 48 * 2**20
