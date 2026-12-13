"""composite_pil turns the float composite into 8 bit by rounding."""

import numpy as np

import clip_tools.composite.compositor as compositor


def test_composite_pil_rounds_to_the_nearest_level(monkeypatch):
    color = np.full((1, 3, 3), [218.99, 0.4, 254.6], np.float32) / 255.0
    alpha = np.full((1, 3, 1), 178.6 / 255.0, np.float32)
    monkeypatch.setattr(
        compositor, "composite", lambda *a, **k: (color, alpha.copy(), alpha)
    )
    out = np.asarray(compositor.composite_pil(object()))
    # Truncation gave (218, 0, 254, 178).
    assert tuple(out[0, 0]) == (219, 0, 255, 179)
