"""CSP's 色相・彩度・明度 correction (clip_tools.adjustment_layers, #251)."""

from __future__ import annotations

import numpy as np


def hsl(color: np.ndarray, hue: int, saturation: int, lightness: int) -> np.ndarray:
    """``color`` (float, 0..1, the last axis RGB) corrected as CSP's 色相・彩度・明度.

    The hue turns about the HLS hue circle. The saturation scales the HLS
    saturation down (−100 makes it grey at the HLS lightness) or raises it
    toward full as Photoshop does. The lightness moves each channel toward
    white (+) or black (−100 is black). The hue matched CSP's export to its
    JPEG noise; the saturation and the lightness came within a few levels
    of it on a photograph (they are not exact).
    """
    c = np.clip(color, 0.0, 1.0).astype(np.float32, copy=False)
    if hue % 360:
        c = _turn_hue(c, hue / 360.0)
    if saturation:
        c = _saturate(c, saturation / 100.0)
    k = lightness / 100.0
    if k > 0:
        c = c * (1.0 - k) + k
    elif k < 0:
        c = c * (1.0 + k)
    return c


def _hls(c: np.ndarray):
    mx, mn = c.max(-1), c.min(-1)
    light = (mx + mn) / 2
    d = mx - mn
    flat = d <= 0
    denom = np.where(light <= 0.5, mx + mn, 2.0 - mx - mn)
    sat = np.where(flat, 0.0, d / np.where(denom > 0, denom, 1.0))
    dd = np.where(flat, 1.0, d)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    hue = np.where(
        mx == r,
        ((g - b) / dd) % 6,
        np.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4),
    )
    return np.where(flat, 0.0, hue / 6), light, sat


def _from_hls(hue, light, sat) -> np.ndarray:
    chroma = (1 - np.abs(2 * light - 1)) * sat
    h6 = (hue % 1.0) * 6
    x = chroma * (1 - np.abs(h6 % 2 - 1))
    m = light - chroma / 2
    z = np.zeros_like(chroma)
    i = np.floor(h6).astype(np.int64) % 6
    r = np.choose(i, [chroma, x, z, z, x, chroma])
    g = np.choose(i, [x, chroma, chroma, x, z, z])
    b = np.choose(i, [z, z, x, chroma, chroma, x])
    return np.stack([r + m, g + m, b + m], -1).astype(np.float32)


def _turn_hue(c: np.ndarray, turn: float) -> np.ndarray:
    hue, light, sat = _hls(c)
    return _from_hls(hue + turn, light, sat)


def _saturate(c: np.ndarray, k: float) -> np.ndarray:
    hue, light, sat = _hls(c)
    if k < 0:
        sat = sat * (1.0 + k)
    else:
        sat = sat + (1.0 - sat) * k
    return _from_hls(hue, light, np.clip(sat, 0.0, 1.0))
