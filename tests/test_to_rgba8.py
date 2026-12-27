"""The composite's float32 result becomes uint8 RGBA in one Cython pass, and a
paper layer is filled at the viewport's size (#213). Both match the numpy
expressions byte for byte."""

from __future__ import annotations

import numpy as np
import pytest

from clip_tools.composite import compositor as cm
from clip_tools.composite.layer_color import solid_fill_rgba
from tests.test_bugfixes import _layer_with
from tests.test_composite_boxes import H, W, blob, folder, leaf


def numpy_rgba8(color, alpha, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(cm, "_to_rgba8_fast", None)
        return cm.to_rgba8(color, alpha)


def test_edges_round_like_numpy(monkeypatch):
    k = np.arange(256, dtype=np.float32)
    # Exact levels, the halfway points between them (rint: half to even),
    # just around 0 and 1, and values out of range.
    values = np.concatenate(
        [
            k / 255,
            (k + 0.5) / 255,
            np.nextafter((k + 0.5) / 255, np.float32(0)),
            np.nextafter((k + 0.5) / 255, np.float32(1)),
            np.float32([0.0, -0.0, 1e-9, -1e-9, 1.0, 1 + 1e-7, -0.3, 1.7]),
            np.float32([np.inf, -np.inf, 3e38, -3e38]),
        ]
    ).astype(np.float32)
    n = values.size - values.size % 4
    color = values[:n].reshape(-1, 1, 4)[..., :3].copy()
    alpha = values[:n].reshape(-1, 1, 4)[..., 3:].copy()

    with np.errstate(over="ignore"):
        got = cm.to_rgba8(color, alpha)
        want = numpy_rgba8(color, alpha, monkeypatch)

    assert got.dtype == np.uint8 and got.shape == (n // 4, 1, 4)
    assert np.array_equal(got, want)
    assert got[2, 0, 1] == 9  # (9 + 0) / 255 → 9


def test_halfway_rounds_to_even():
    # 0.5 / 255 * 255 and 1.5 / 255 * 255 are 0.5 and 1.5 in float32.
    color = np.float32([[[0.5 / 255, 1.5 / 255, 2.5 / 255]]])
    alpha = np.float32([[[1.0]]])
    assert cm.to_rgba8(color, alpha).tolist() == [[[0, 2, 2, 255]]]


@pytest.mark.parametrize("seed", range(5))
def test_random_and_strided_inputs_match_numpy(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    full = rng.uniform(-0.2, 1.2, size=(23, 31, 4)).astype(np.float32)
    # A viewport's slice: neither array is contiguous.
    color, alpha = full[3:20, 2:29, :3], full[3:20, 2:29, 3:]

    assert np.array_equal(
        cm.to_rgba8(color, alpha), numpy_rgba8(color, alpha, monkeypatch)
    )


@pytest.mark.parametrize(
    ("color_shape", "alpha_shape"),
    [((4, 5, 3), (4, 6, 1)), ((4, 5, 3), (3, 5, 1)), ((4, 5, 2), (4, 5, 1))],
)
def test_mismatched_shapes_raise(color_shape, alpha_shape):
    with pytest.raises(ValueError):
        cm.to_rgba8(
            np.zeros(color_shape, np.float32), np.zeros(alpha_shape, np.float32)
        )


def test_a_composite_matches_the_numpy_conversion(test000_clip, monkeypatch):
    fast = np.array(test000_clip.composite())
    monkeypatch.setattr(cm, "_to_rgba8_fast", None)
    assert np.array_equal(fast, np.array(test000_clip.composite(force=True)))


PAPER = dict(
    draw_color_enable=1.0,
    special_render_type=20.0,
    draw_color_main_red=4_294_967_295.0,
    draw_color_main_green=2_147_483_647.0,
    draw_color_main_blue=123_456_789.0,
)


def test_a_paper_fill_of_a_size_is_the_canvas_fill_cut_to_it():
    layer = _layer_with(PAPER, canvas_size=(5, 3))

    assert np.array_equal(
        solid_fill_rgba(layer, (2, 1)), solid_fill_rgba(layer)[:2, :1]
    )


@pytest.mark.parametrize(
    "viewport", [(0, 0, W, H), (3, 2, 17, 11), (W - 6, H - 5, W, H)]
)
def test_a_paper_layer_over_a_viewport_is_the_canvas_fill_cut_to_it(viewport):
    paper = leaf(2, np.zeros((H, W, 4), np.uint8), **PAPER)
    paper._raster = {}
    group = folder(1, [paper, leaf(3, blob(1, 3, 4, 8, 9))])
    left, top, right, bottom = viewport

    got = cm.composite(group, viewport=viewport)
    whole = cm.composite(group)

    for g, w in zip(got, whole):
        assert np.array_equal(g, w[top:bottom, left:right])
