"""The Cython stamp kernels match their numpy references in rendering.py."""

import numpy as np
import pytest

from clip_tools import stamp
import clip_tools.rendering as R

import clip_tools._rendering_fast as fast  # noqa: E402  (required, see rendering.py)


def random_patterns(rng):
    shapes = [(16, 16), (24, 9), (7, 30)]
    return [rng.integers(0, 256, size=s, dtype=np.uint8) for s in shapes]


@pytest.mark.parametrize("with_cut", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_stamp_patterns_matches_pattern_alpha_into(seed, with_cut):
    rng = np.random.default_rng(seed)
    patterns = random_patterns(rng)
    ref = np.zeros((60, 70), dtype=np.float32)
    plane = rng.uniform(0, 1, ref.shape).astype(np.float32) if with_cut else None
    idx, rows, flips = [], [], []
    for i in range(40):
        k = int(rng.integers(len(patterns)))
        cx, cy = rng.uniform(-5, 75), rng.uniform(-5, 65)
        size = rng.uniform(0.5, 30)
        thickness = rng.choice([1.0, 0.3, 0.01])
        rate, cap = rng.uniform(0.05, 1.0), rng.uniform(0.2, 1.0)
        rot = rng.uniform(-np.pi, np.pi)
        fh, fv = bool(rng.integers(2)), bool(rng.integers(2))
        line = (rng.uniform(0.5, 3.4), rng.uniform(1, 4), rng.uniform(-np.pi, np.pi))
        line = line if i % 2 else None
        k_cut = rng.uniform(0, 1.5)
        stamp.pattern_alpha_into(
            ref,
            patterns[k],
            cx,
            cy,
            size,
            rate,
            cap,
            rot,
            fh,
            fv,
            thickness,
            line,
            3.0,
            cut=None if plane is None else (plane, k_cut),
        )
        size_x, size_y = stamp.pattern_footprint(patterns[k], size, thickness, 3.0)
        idx.append(k)
        rows.append(
            (cx, cy, size_x, size_y, rate, cap, rot)
            + (line or (0.0, 0.0, 0.0))
            + (k_cut,)
        )
        flips.append((fh, fv))
    out = np.zeros_like(ref)
    fast.stamp_patterns(
        out,
        patterns,
        np.asarray(idx, dtype=np.int64),
        np.asarray(rows, dtype=np.float64),
        np.asarray(flips, dtype=np.uint8),
        plane,
    )
    assert ref.max() > 0.1
    np.testing.assert_allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("hardness", [1.0, 0.4, 0.0])
@pytest.mark.parametrize("accumulate", [True, False])
def test_stamp_discs_elliptical_matches_disc_alpha_into(hardness, accumulate):
    rng = np.random.default_rng(7)
    ref = np.zeros((50, 60), dtype=np.float32)
    rows = []
    for i in range(30):
        cx, cy = rng.uniform(-3, 63), rng.uniform(-3, 53)
        rx = rng.uniform(0.3, 12)
        ry = rx if i % 3 == 0 else rng.uniform(0.3, 12)
        rot = rng.uniform(-np.pi, np.pi)
        opacity, cap = rng.uniform(0.05, 1.0), rng.uniform(0.2, 1.0)
        stamp.disc_alpha_into(
            ref, cx, cy, rx, ry, hardness, rot, opacity, accumulate=accumulate, cap=cap
        )
        rows.append((cx, cy, rx, ry, rot, opacity, cap))
    out = np.zeros_like(ref)
    fast.stamp_discs_elliptical(
        out, np.asarray(rows, dtype=np.float64), hardness, accumulate
    )
    assert ref.max() > 0.1
    np.testing.assert_allclose(out, ref, atol=1e-5)


def test_stale_kernel_module_falls_back_to_numpy(monkeypatch):
    # Without the batched kernels (missing or stale compiled module) a
    # shaped stroke renders the same through the numpy references.
    from tests.builders import SQUARE_NIB, mk_single_stamp_stroke, render_shaped

    stroke = mk_single_stamp_stroke(
        points=[(20.0 + i, 30.0 + i / 3) for i in range(60)]
    )
    kwargs = dict(interval_base=1.0, thickness_base=0.2)
    with_kernel = render_shaped(monkeypatch, SQUARE_NIB, stroke, **kwargs)
    monkeypatch.setattr(R, "_stamp_patterns_fast", None)
    monkeypatch.setattr(R, "_stamp_ellipses_fast", None)
    without = render_shaped(monkeypatch, SQUARE_NIB, stroke, **kwargs)
    assert with_kernel[..., 3].max() > 0
    assert np.abs(with_kernel.astype(int) - without.astype(int)).max() <= 1


@pytest.mark.parametrize("hardness", [0.2, 0.0])
def test_stamp_discs_circular_cut_matches_disc_alpha_into(hardness):
    # The per-stamp texture cut of accumulating soft discs.
    rng = np.random.default_rng(3)
    ref = np.zeros((50, 60), dtype=np.float32)
    plane = rng.uniform(0, 1, ref.shape).astype(np.float32)
    cxs, cys, radii, opacities, caps, cuts = [], [], [], [], [], []
    for _ in range(30):
        cx, cy = rng.uniform(-3, 63), rng.uniform(-3, 53)
        r = rng.uniform(0.6, 12)
        opacity, cap, k = (
            rng.uniform(0.05, 1.0),
            rng.uniform(0.2, 1.0),
            rng.uniform(0, 0.8),
        )
        stamp.disc_alpha_into(
            ref,
            cx,
            cy,
            r,
            r,
            hardness,
            0.0,
            opacity,
            accumulate=True,
            cap=cap,
            cut=(plane, k),
        )
        for xs, v in zip(
            (cxs, cys, radii, opacities, caps, cuts), (cx, cy, r, opacity, cap, k)
        ):
            xs.append(v)
    out = np.zeros_like(ref)
    f64 = lambda xs: np.asarray(xs, dtype=np.float64)  # noqa: E731
    fast.stamp_discs_circular(
        out,
        f64(cxs),
        f64(cys),
        f64(radii),
        f64(opacities),
        hardness,
        True,
        f64(caps),
        plane,
        f64(cuts),
    )
    uncut = np.zeros_like(ref)
    fast.stamp_discs_circular(
        uncut, f64(cxs), f64(cys), f64(radii), f64(opacities), hardness, True, f64(caps)
    )
    assert ref.max() > 0.1
    assert uncut.sum() > out.sum() * 1.1
    np.testing.assert_allclose(out, ref, atol=1e-5)
