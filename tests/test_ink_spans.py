"""A stroke is textured and composited only where its alpha plane has ink
(``rendering.ink_spans``): a long diagonal line's bounding box is mostly
empty, and texturing the whole box made such layers several times slower."""

import numpy as np
import pytest

import clip_tools.rendering as R
from clip_tools.constants import VectorType
from clip_tools.types import VectorPoint, VectorStroke
from tests.test_csp_stroke_model import LINEAR, accumulating_hard, brush, render

GRAIN = {5: (np.arange(64, dtype=np.uint8).reshape(8, 8) * 4).astype(np.uint8)}


def diagonal():
    """A line across most of the 60 x 170 test canvas whose pressure falls
    from 1.0 to 0.05, so each band of it has its own peak."""
    pts = [
        VectorPoint(x=10.0 + 50.0 * k, y=5.0 + 16.0 * k, pressure=p)
        for k, p in enumerate((1.0, 0.5, 0.2, 0.05))
    ]
    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(0, 0, 0),
        stroke_opacity=0.3,
        brush_size=4.0,
        brush_id=1,
        points=pts,
    )


def textured(composite):
    return accumulating_hard(
        texture_pattern=5, texture_density_base=0.8, texture_composite=composite
    )


def draw(b):
    return render(b, diagonal(), patterns=GRAIN, curves=LINEAR)


def test_ink_spans_hold_every_inked_pixel_and_skip_empty_bands():
    a = np.zeros((40, 30), dtype=np.float32)
    a[3, 4] = 0.5
    a[5, 20] = 0.1
    a[33:35, 7:9] = 1.0
    spans = R.ink_spans(a, 10)
    assert spans == [(3, 6, 4, 21), (33, 35, 7, 9)]
    covered = np.zeros(a.shape, bool)
    for r0, r1, c0, c1 in spans:
        covered[r0:r1, c0:c1] = True
    assert covered[a != 0].all()
    assert R.ink_spans(np.zeros((8, 8), np.float32), 4) == []


def test_a_diagonal_stroke_is_textured_only_near_its_ink(monkeypatch):
    seen = []
    real = R.sample_paper_grain_patch

    def spy(tex, h, w, *a, **k):
        seen.append(h * w)
        return real(tex, h, w, *a, **k)

    monkeypatch.setattr(R, "sample_paper_grain_patch", spy)
    draw(textured(0))
    bbox = (48 + 2 * 4) * 4 * (150 + 2 * 4) * 4  # the stroke's box, ss = 4
    assert 0 < sum(seen) < 0.5 * bbox


@pytest.mark.parametrize("composite", [0, 2])
def test_splitting_into_spans_draws_the_same_line(monkeypatch, composite):
    """Bands of 8 rows draw the same layer as one band over the whole box,
    including the subtract texture, which cuts by the whole stroke's peak
    and not by each band's own."""
    monkeypatch.setattr(R, "INK_SPAN_ROWS", 8)
    split = draw(textured(composite))
    monkeypatch.setattr(R, "INK_SPAN_ROWS", 10**6)
    whole = draw(textured(composite))
    assert split.any()
    assert not np.array_equal(whole, draw(brush()))  # the texture shows
    assert np.array_equal(split, whole)
