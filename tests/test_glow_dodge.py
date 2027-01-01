"""覆い焼き（発光） (GLOW_DODGE) dodges by the source colour times its alpha (#295).

CSP does not mix the dodged colour by the source's alpha, as the other modes
do: over an opaque backdrop the result is ``color_dodge(Cb, Cs * alpha)``.
"""

import numpy as np
import pytest

from clip_tools.composite.blend import color_dodge
from clip_tools.composite.compositor import composite
from clip_tools.constants import LayerComposite

from tests.test_composite_boxes import H, W, folder, leaf

BACKDROP = (200, 190, 170)
GLOW = (255, 188, 48)


def _paper(layer_id, **kw):
    img = np.full((H, W, 4), 255, dtype=np.uint8)
    img[..., :3] = BACKDROP
    return leaf(layer_id, img, **kw)


def _glow(layer_id, pixel_alpha, opacity, **kw):
    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[..., :3] = GLOW
    img[2:10, 3:12, 3] = pixel_alpha
    return leaf(layer_id, img, blend=LayerComposite.GLOW_DODGE, opacity=opacity, **kw)


def _expected(pixel_alpha, opacity):
    cb = np.array(BACKDROP, dtype=np.float32) / 255
    a = (
        pixel_alpha / 255 * (opacity - 1) / 255
    )  # LayerOpacity draws as (o - 1) / 255 (#227)
    return color_dodge(cb, np.array(GLOW, dtype=np.float32) / 255 * a)


@pytest.mark.parametrize("pixel_alpha, opacity", [(21, 41), (255, 41), (120, 256)])
def test_glow_dodge_dodges_by_colour_times_alpha(pixel_alpha, opacity):
    color, _, _ = composite(folder(1, [_paper(2), _glow(3, pixel_alpha, opacity)]))
    np.testing.assert_allclose(color[5, 5], _expected(pixel_alpha, opacity), atol=1e-5)
    np.testing.assert_allclose(color[20, 20], np.array(BACKDROP) / 255, atol=1e-6)


def test_glow_dodge_clipped_to_the_paper_dodges_the_same_way():
    color, _, _ = composite(folder(1, [_paper(2), _glow(3, 120, 100, clip=1)]))
    np.testing.assert_allclose(color[5, 5], _expected(120, 100), atol=1e-5)
