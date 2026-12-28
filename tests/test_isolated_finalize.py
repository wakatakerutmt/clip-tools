"""An isolated group's colour needs no backdrop correction (#239).

Its backdrop is 0, so ``Compositor._finalized`` returns the colour as it
is. These tests compare every bit with the corrected colour, over the
trees of ``test_composite_boxes`` (blend modes, clipping, opacity 0,
pass-through and nested folders, colour kept under alpha 0).
"""

import numpy as np
import pytest

from clip_tools.composite import compositor as cm
from clip_tools.composite.compositor import composite
from clip_tools.constants import LayerComposite

from tests.test_composite_boxes import blob, folder, leaf, tree


def corrected_always(monkeypatch):
    """Undo the backdrop on every group, isolated or not, as before #239."""
    monkeypatch.setattr(
        cm.Compositor, "_finalized", lambda self, at: self._backdrop_corrected(at)
    )


def same_bits(got, want):
    for g, w in zip(got, want):
        assert g.shape == w.shape
        assert np.array_equal(g.view(np.uint32), w.view(np.uint32))


def knocked_out_tree():
    """Sources whose result is transparent somewhere they draw (opacity 0, a
    blend mode over nothing), in isolated folders nested three deep."""
    inner = folder(
        3,
        [
            leaf(4, blob(31, 0, 0, 10, 10), opacity=0),
            leaf(5, blob(32, 5, 5, 20, 15), blend=LayerComposite.MULTIPLY),
            folder(6, [leaf(7, blob(33, 2, 8, 30, 22), blend=LayerComposite.OVERLAY)]),
        ],
        blend=LayerComposite.SCREEN,
    )
    return folder(1, [folder(2, [inner, leaf(8, blob(34, 12, 0, 32, 6), opacity=1)])])


@pytest.mark.parametrize("make", [tree, knocked_out_tree], ids=["tree", "nested"])
@pytest.mark.parametrize(
    "viewport", [None, (5, 3, 29, 20)], ids=["canvas", "part of the canvas"]
)
def test_an_isolated_group_needs_no_correction(monkeypatch, make, viewport):
    group = make()
    got = composite(group, viewport=viewport)
    with monkeypatch.context() as m:
        corrected_always(m)
        want = composite(group, viewport=viewport)
    same_bits(got, want)


def test_only_a_pass_through_group_is_corrected(monkeypatch):
    corrected = []
    original = cm.Compositor._backdrop_corrected

    def spy(self, at):
        corrected.append(self._isolated)
        return original(self, at)

    monkeypatch.setattr(cm.Compositor, "_backdrop_corrected", spy)
    composite(tree())
    # tree() has two pass-through folders and isolated ones besides
    assert corrected == [False, False]
