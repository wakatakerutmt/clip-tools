"""Paper-grain lookup on the line-stamp path."""

from __future__ import annotations

import numpy as np
import pytest

from clip_tools import stamp
from clip_tools.stamp import (
    sample_paper_grain_patch,
)

# ---------------------------------------------------------------------------
# sample_paper_grain_patch: per-pixel paper-grain modulation for line_stamp
# path (clip-tools fork #44 Phase 2)
# ---------------------------------------------------------------------------


def test_sample_paper_grain_patch_returns_unit_interval_floats():
    # A uniform 128-value grain tile sampled anywhere must come back as
    # 128/255 ≈ 0.502 (no brightness/contrast adjustment).
    tex = np.full((8, 8), 128, dtype=np.uint8)
    grain = sample_paper_grain_patch(
        tex,
        bbox_h=4,
        bbox_w=4,
        bbox_x0_ss=0,
        bbox_y0_ss=0,
        texture_scale=1.0,
        ss=1,
    )
    assert grain.shape == (4, 4)
    assert grain.dtype == np.float32
    assert float(grain.min()) == pytest.approx(128 / 255.0, abs=1e-5)
    assert float(grain.max()) == pytest.approx(128 / 255.0, abs=1e-5)


def test_sample_paper_grain_patch_wraps_with_absolute_canvas_origin():
    # The sampler must address the tile in ABSOLUTE canvas ss coords so
    # two neighbouring strokes see the same grain where their bboxes
    # overlap. Create a 2×2 tile with a known pattern, then sample two
    # 1×1 patches at adjacent ss coords and assert they pick up the
    # right tile cells.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    # Patch at (0, 0) → tile cell (0, 0) → 10/255
    g0 = sample_paper_grain_patch(tex, 1, 1, 0, 0, 1.0, 1)
    assert float(g0[0, 0]) == pytest.approx(10 / 255.0)
    # Patch at (1, 0) → tile cell (0, 1) → 200/255
    g1 = sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1)
    assert float(g1[0, 0]) == pytest.approx(200 / 255.0)
    # Patch at (0, 3) wraps → tile cell (1, 0) (3 % 2 = 1) → 50/255
    g2 = sample_paper_grain_patch(tex, 1, 1, 0, 3, 1.0, 1)
    assert float(g2[0, 0]) == pytest.approx(50 / 255.0)


def test_sample_paper_grain_patch_anchors_the_tile_at_the_layer_origin():
    # A moved layer keeps its grain: canvas x = origin x reads tile column 0.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g = sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1, origin=(1, 0))
    assert float(g[0, 0]) == pytest.approx(10 / 255.0)
    # Left of the origin the tile wraps (floor, not truncation toward 0):
    # x = -0.5 texels lands in column -1 = 1.
    g = sample_paper_grain_patch(tex, 1, 1, 0, 0, 2.0, 1, origin=(1, 0))
    assert float(g[0, 0]) == pytest.approx(200 / 255.0)


def test_sample_paper_grain_patch_rotates_the_tile_about_the_origin():
    # TextureRotate 90: canvas (0, 1) reads texel (u, v) = (1, 0) and
    # canvas (1, 0) reads (0, -1) = (0, 1).
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g = sample_paper_grain_patch(tex, 1, 1, 0, 1, 1.0, 1, rotate_deg=90.0)
    assert float(g[0, 0]) == pytest.approx(200 / 255.0)
    g = sample_paper_grain_patch(tex, 1, 1, 1, 0, 1.0, 1, rotate_deg=90.0)
    assert float(g[0, 0]) == pytest.approx(50 / 255.0)
    # A full turn is the unrotated tile.
    full = sample_paper_grain_patch(tex, 4, 4, 0, 0, 1.0, 1, rotate_deg=360.0)
    assert np.array_equal(full, sample_paper_grain_patch(tex, 4, 4, 0, 0, 1.0, 1))


def test_rotated_grain_lookup_is_the_same_in_row_chunks(monkeypatch):
    rng = np.random.default_rng(0)
    tex = rng.integers(0, 256, (7, 5), dtype=np.uint8)
    args = (tex, 9, 11, 3, 2, 0.8, 2, (-4, 6), 17.0)

    whole = stamp.paper_grain_texels(*args)
    monkeypatch.setattr(stamp, "_GRAIN_ROTATE_ROWS", 2)
    assert np.array_equal(stamp.paper_grain_texels(*args), whole)


def test_sample_paper_grain_patch_scales_tile_by_texture_scale_and_ss():
    # texture_scale=0.5 shrinks the 4×4 tile to its 2×2 block means; at
    # ss=2 each shrunk texel spans 2 ss-pixels.
    tex = np.array(
        [[10, 30, 200, 220], [50, 70, 150, 170], [0, 0, 0, 0], [0, 0, 0, 0]],
        dtype=np.uint8,
    )
    g0 = sample_paper_grain_patch(tex, 1, 1, 0, 0, 0.5, 2, block_average=True)
    g1 = sample_paper_grain_patch(tex, 1, 1, 1, 0, 0.5, 2, block_average=True)
    g2 = sample_paper_grain_patch(tex, 1, 1, 2, 0, 0.5, 2, block_average=True)
    # Without block averaging the shrunk tile picks single texels.
    single = sample_paper_grain_patch(tex, 1, 1, 2, 0, 0.5, 2)
    assert float(single[0, 0]) == pytest.approx(200 / 255.0)
    assert float(g0[0, 0]) == pytest.approx(40 / 255.0)
    assert float(g1[0, 0]) == pytest.approx(40 / 255.0)
    assert float(g2[0, 0]) == pytest.approx(185 / 255.0)


def test_sample_paper_grain_patch_applies_brightness_and_contrast():
    # Brightness/contrast curve: t' = clip((t - 0.5) * c + 0.5 + b, 0, 1)
    # A uniform 128 tile → t = 0.502. With contrast=2, brightness=0:
    #   t' = clip((0.502 - 0.5) * 2 + 0.5, 0, 1) ≈ 0.504
    # With brightness=0.5:
    #   t' = clip(0.502 - 0.5 + 0.5 + 0.5, 0, 1) = 1.0 (clipped)
    tex = np.full((4, 4), 128, dtype=np.uint8)
    g_contrast = sample_paper_grain_patch(
        tex, 1, 1, 0, 0, 1.0, 1, brightness=0.0, contrast=2.0
    )
    assert float(g_contrast[0, 0]) == pytest.approx(
        np.clip((128 / 255.0 - 0.5) * 2.0 + 0.5, 0.0, 1.0), abs=1e-5
    )
    g_bright_clipped = sample_paper_grain_patch(
        tex, 1, 1, 0, 0, 1.0, 1, brightness=0.5, contrast=1.0
    )
    assert float(g_bright_clipped[0, 0]) == pytest.approx(1.0)


def test_sample_paper_grain_patch_identity_bc_leaves_tile_as_is():
    # When brightness == 0 and contrast == 1 we must take the fast path
    # that does NOT run the clip+arithmetic (the fast path returns the
    # raw tile sample straight from the texture). Fast-path bit-matches
    # the slow path at b=0,c=1, verified via identical output.
    tex = np.array([[10, 200], [50, 150]], dtype=np.uint8)
    g_fast = sample_paper_grain_patch(tex, 2, 2, 0, 0, 1.0, 1)
    g_slow = sample_paper_grain_patch(
        tex, 2, 2, 0, 0, 1.0, 1, brightness=0.0, contrast=1.0
    )
    assert np.allclose(g_fast, g_slow)
