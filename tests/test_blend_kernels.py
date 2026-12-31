"""The Cython kernels of the NORMAL and MULTIPLY merge give numpy's bits (#269)."""

from __future__ import annotations

import numpy as np
import pytest

from clip_tools.composite import compositor as cm
from clip_tools.composite.compositor import Compositor
from clip_tools.constants import LayerComposite

H, W = 64, 48
KERNEL = {
    LayerComposite.NORMAL: "_apply_source_normal_fast",
    LayerComposite.MULTIPLY: "_apply_source_multiply_fast",
}


def values(rng, channels):
    """Random values in [0, 1], with many exact 0s and 1s."""
    v = rng.random((H, W, channels), np.float32)
    pick = rng.integers(0, 4, v.shape)
    return np.where(pick == 0, np.float32(0), np.where(pick == 1, np.float32(1), v))


def merged(mode, seed, isolated, box):
    rng = np.random.default_rng(seed)
    comp = Compositor((0, 0, W, H), values(rng, 3), values(rng, 1), isolated)
    top, left, bottom, right = box
    at = np.s_[top:bottom, left:right]
    for _ in range(3):  # the later ones over a state the first ones left
        shape = values(rng, 1)
        alpha = shape * values(rng, 1)
        color = values(rng, 3)
        comp._apply_source(color[at], shape[at], alpha[at], mode, False, box)
    return comp


@pytest.mark.parametrize("box", [(0, 0, H, W), (5, 7, 40, 31)])
@pytest.mark.parametrize("isolated", [True, False])
@pytest.mark.parametrize("mode", KERNEL)
def test_the_kernel_gives_the_bits_of_the_numpy_expression(
    mode, isolated, box, monkeypatch
):
    calls = []
    kernel = getattr(cm, KERNEL[mode])
    monkeypatch.setattr(cm, KERNEL[mode], lambda *a: calls.append(1) or kernel(*a))
    fast = [merged(mode, seed, isolated, box) for seed in range(8)]
    assert len(calls) == 24
    monkeypatch.setattr(cm, KERNEL[mode], None)
    for seed, got in enumerate(fast):
        want = merged(mode, seed, isolated, box)
        for name in ("_color", "_shape_g", "_alpha_g", "_alpha"):
            a, b = getattr(got, name), getattr(want, name)
            assert a.tobytes() == b.tobytes(), name
        assert got._partial == want._partial
