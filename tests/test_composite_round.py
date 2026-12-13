"""composite_pil turns the float composite into 8 bit by rounding."""

import numpy as np

import clip_tools.composite.compositor as compositor


def test_composite_pil_rounds_to_the_nearest_level(monkeypatch):
    color = np.full((1, 3, 3), [218.99, 0.4, 254.5], np.float32) / 255.0
    alpha = np.full((1, 3, 1), 178.6 / 255.0, np.float32)
    monkeypatch.setattr(
        compositor, "composite", lambda *a, **k: (color, alpha.copy(), alpha)
    )
    out = np.asarray(compositor.composite_pil(object()))
    # 218.99 is 219 (truncation gave 218); 0.4 stays 0; alpha 178.6 is 179.
    assert (out[0, 0, 0], out[0, 0, 1], out[0, 0, 3]) == (219, 0, 179)
