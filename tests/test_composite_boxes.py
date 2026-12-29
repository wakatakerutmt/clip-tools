"""The compositor merges each source over the box it draws in (#208).

A leaf's source covers only where its raster's alpha is not 0, and a nested
folder's result only where its children drew; outside, the source is
transparent and only partly transparent pixels of the state are visited.
None of this may change a single bit of the result: every test compares
with the same composite done over the whole viewport.
"""

import types

import numpy as np
import pytest

from clip_tools.composite import compositor as cm
from clip_tools.composite.compositor import Plane, composite
from clip_tools.constants import LayerComposite
from clip_tools.types import LayerEntry, drawn_box

H, W = 24, 32


def leaf(layer_id, image, *, blend=LayerComposite.NORMAL, opacity=256, clip=0, **meta):
    return types.SimpleNamespace(
        layer_id=layer_id,
        name=f"L{layer_id}",
        metadata=types.SimpleNamespace(
            layer_folder=0,
            layer_clip=clip,
            layer_composite=int(blend),
            layer_opacity=opacity,
            **meta,
        ),
        visible=True,
        bbox=(0, 0, image.shape[1], image.shape[0]),
        _raster={layer_id: LayerEntry(type="raster", image=image)},
        _canvas_size=(H, W),
    )


def folder(layer_id, children, *, blend=LayerComposite.NORMAL, opacity=256, clip=0):
    return types.SimpleNamespace(
        layer_id=layer_id,
        name=f"F{layer_id}",
        metadata=types.SimpleNamespace(
            layer_folder=1,
            layer_clip=clip,
            layer_composite=int(blend),
            layer_opacity=opacity,
        ),
        visible=True,
        _children=children,
        _canvas_size=(H, W),
    )


def blob(seed, x0, y0, x1, y1):
    """A canvas-sized image (as CSP stores layers) drawing in a box only,
    with partly transparent pixels and colour kept under alpha 0."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 4), dtype=np.uint8)
    img[..., :3] = rng.integers(0, 256, (H, W, 3))  # colour where alpha is 0
    img[y0:y1, x0:x1, 3] = rng.integers(0, 256, (y1 - y0, x1 - x0))
    img[y0, x0, 3] = 255
    return img


def hidden(layer):
    layer.visible = False
    return layer


def paper(layer_id):
    img = np.full((H, W, 4), 255, dtype=np.uint8)
    img[..., :3] = (250, 240, 230)
    return leaf(layer_id, img)


def tree():
    lc = dict(
        draw_color_enable=1.0,
        draw_color_main_red=2**31,
        draw_color_main_green=0,
        draw_color_main_blue=2**32 - 1,
    )
    cel = folder(
        20,
        [
            leaf(21, blob(1, 2, 3, 12, 10)),
            leaf(22, blob(2, 8, 6, 20, 18), blend=LayerComposite.MULTIPLY),
            leaf(23, blob(3, 6, 4, 22, 20), clip=1, opacity=128),
            leaf(24, blob(4, 25, 15, 30, 22), opacity=0),
            leaf(25, blob(5, 4, 12, 9, 20), **lc),
            # A folder in the nested folder, and a hidden leaf left out of
            # the box the folder is composited over.
            folder(26, [leaf(27, blob(21, 11, 1, 17, 5))]),
            hidden(leaf(28, blob(22, 0, 0, 32, 24))),
        ],
    )
    shadow = folder(
        30,
        [leaf(31, blob(6, 10, 2, 28, 9)), leaf(32, blob(7, 14, 4, 16, 6))],
        blend=LayerComposite.MULTIPLY,
    )
    through = folder(
        40,
        [
            leaf(41, blob(8, 1, 1, 6, 6), blend=LayerComposite.SCREEN),
            folder(42, [leaf(43, blob(9, 18, 10, 26, 20))]),
            leaf(44, blob(10, 3, 18, 31, 23), blend=LayerComposite.SOFT_LIGHT),
        ],
        blend=LayerComposite.PASS_THROUGH,
    )
    # A pass-through folder composited over the box its children reach,
    # with the backdrop under it.
    through_boxed = folder(
        80,
        [
            leaf(81, blob(23, 13, 8, 21, 16), blend=LayerComposite.MULTIPLY),
            folder(82, [leaf(83, blob(24, 16, 12, 25, 19))]),
        ],
        blend=LayerComposite.PASS_THROUGH,
    )
    clipped_on_folder = leaf(50, blob(11, 8, 0, 24, 12), clip=1)
    # Small leaves after the others: each merge visits the partly
    # transparent pixels the earlier ones left outside its box.
    later = [leaf(60 + i, blob(12 + i, 27 - i, i, 32 - i, 4 + i)) for i in range(4)]
    # A folder whose blend mode is merged whole (not in _BOXED_BLENDS).
    dodge = folder(
        70, [leaf(71, blob(20, 5, 5, 15, 12))], blend=LayerComposite.COLOR_DODGE
    )
    return folder(
        1,
        [
            paper(10),
            cel,
            shadow,
            clipped_on_folder,
            through,
            through_boxed,
            dodge,
            *later,
        ],
    )


def whole(monkeypatch):
    """Composite every source over the whole viewport, as before #208."""
    original = cm.Compositor._get_source

    def get_source(self, layer, boxed):
        return original(self, layer, False)

    monkeypatch.setattr(cm.Compositor, "_get_source", get_source)
    monkeypatch.setattr(cm, "_BOXED_BLENDS", frozenset())
    monkeypatch.setattr(cm.Compositor, "source", lambda self: _whole_source(self))


def _whole_source(compositor):
    full = compositor._full_box()
    return cm.Source(compositor.color, compositor.shape, compositor.alpha, full)


@pytest.mark.parametrize(
    "viewport", [None, (5, 3, 29, 20)], ids=["canvas", "part of the canvas"]
)
@pytest.mark.parametrize("backdrop", [False, True], ids=["transparent", "paper"])
def test_boxes_change_no_bit(monkeypatch, viewport, backdrop):
    group = tree()
    if not backdrop:
        group._children = group._children[1:]
    boxed = composite(group, viewport=viewport)
    with monkeypatch.context() as m:
        whole(m)
        reference = composite(group, viewport=viewport)
    for got, want in zip(boxed, reference):
        assert got.shape == want.shape
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_the_colour_where_nothing_was_drawn_stays_the_same(monkeypatch):
    """The first merge still visits the whole result: where a small leaf
    draws nothing, the colour is what a merge over the whole viewport
    leaves there (1, not the initial 0)."""
    group = folder(1, [leaf(2, blob(1, 3, 4, 8, 9))])
    boxed = composite(group)
    with monkeypatch.context() as m:
        whole(m)
        reference = composite(group)
    assert np.array_equal(boxed[0], reference[0])
    assert boxed[0][0, 0].tolist() == [1.0, 1.0, 1.0]


def viewports(monkeypatch, group, viewport=None):
    """The viewport each folder of ``group`` was composited over, by name."""
    seen = {}
    original = cm._run

    def run(group, *args, **kwargs):
        compositor = original(group, *args, **kwargs)
        seen[group.name] = compositor._viewport
        return compositor

    monkeypatch.setattr(cm, "_run", run)
    composite(group, viewport=viewport)
    return seen


@pytest.mark.parametrize(
    "viewport", [None, (5, 3, 29, 20)], ids=["canvas", "part of the canvas"]
)
def test_a_nested_folder_is_composited_over_where_its_children_draw(
    monkeypatch, viewport
):
    seen = viewports(monkeypatch, tree(), viewport)
    vp = viewport or (0, 0, W, H)

    def at(left, top, right, bottom):  # a box of the canvas, in the viewport
        return (
            max(left, vp[0]),
            max(top, vp[1]),
            min(right, vp[2]),
            min(bottom, vp[3]),
        )

    assert seen["F1"] == vp
    # The boxes of its shown leaves (the one at opacity 0 too), not of the
    # hidden one.
    assert seen["F20"] == at(2, 1, 30, 22)
    assert seen["F26"] == at(11, 1, 17, 5)
    assert seen["F30"] == at(10, 2, 28, 9)
    assert seen["F80"] == at(13, 8, 25, 19)
    assert seen["F82"] == at(16, 12, 25, 19)
    # A leaf merged whole in the pass-through folder (SOFT_LIGHT), and a
    # folder merged whole itself (COLOR_DODGE): the whole viewport.
    assert seen["F40"] == vp
    assert seen["F70"] == vp


def test_a_nested_folder_with_a_paper_layer_is_composited_whole(monkeypatch):
    fill = leaf(
        3,
        np.zeros((H, W, 4), np.uint8),
        draw_color_enable=1.0,
        special_render_type=20.0,
        draw_color_main_red=2**31,
        draw_color_main_green=0,
        draw_color_main_blue=0,
    )
    fill._raster = {}
    group = folder(1, [folder(2, [leaf(4, blob(1, 3, 4, 8, 9)), fill])])
    with monkeypatch.context() as m:
        assert viewports(m, group)["F2"] == (0, 0, W, H)
    boxed = composite(group)
    with monkeypatch.context() as m:
        whole(m)
        reference = composite(group)
    for got, want in zip(boxed, reference):
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_a_leaf_source_covers_where_it_draws():
    layer = leaf(1, blob(1, 4, 5, 9, 7))
    comp = cm.Compositor((2, 1, 30, 20), None, None, isolated=True)
    src = comp._get_source(layer, boxed=True)
    assert src.box == (4, 2, 6, 7)  # (top, left, bottom, right) in the viewport
    assert src.alpha.shape == (2, 5, 1)
    assert comp._get_source(layer, boxed=False).box == (0, 0, 19, 28)


def test_the_kernel_refuses_a_box_off_the_state():
    state = np.zeros((4, 4, 1), np.float32)
    src = np.zeros((2, 2, 1), np.float32)
    with pytest.raises(ValueError):
        cm._apply_source_normal_fast(
            np.zeros((4, 4, 3), np.float32),
            state,
            state,
            state,
            state,
            np.zeros((2, 2, 3), np.float32),
            src,
            src,
            3,
            0,
        )
    with pytest.raises(ValueError):
        cm._merge_transparent_fast(
            np.zeros((4, 4, 3), np.float32), state, state, state, 0, 0, 5, 4, 0, 0, 0, 0
        )


def test_merge_transparent_is_the_merge_of_a_transparent_source():
    rng = np.random.default_rng(0)
    a0 = rng.random((16, 16, 1), dtype=np.float32) * (rng.random((16, 16, 1)) > 0.3)
    ag = rng.random((16, 16, 1), dtype=np.float32) * (rng.random((16, 16, 1)) > 0.3)
    color = rng.random((16, 16, 3), dtype=np.float32)
    alpha = (a0 + ag - a0 * ag).astype(np.float32)

    comp = cm.Compositor((0, 0, 16, 16), None, None, isolated=True)
    comp._alpha_0, comp._alpha_g, comp._alpha = a0, ag.copy(), alpha.copy()
    comp._color, comp._shape_g = color.copy(), ag.copy()
    zero = np.zeros((16, 16, 1), np.float32)
    comp._apply_source_numpy(
        np.zeros((16, 16, 3), np.float32),
        zero,
        zero,
        LayerComposite.NORMAL,
        False,
        (0, 0, 16, 16),
    )
    want_color, want_alpha = comp._color, comp._alpha

    got_color, got_alpha = color.copy(), alpha.copy()
    partial = cm._merge_transparent_fast(
        got_color, ag, got_alpha, a0, 0, 0, 16, 16, 0, 0, 0, 0
    )
    assert np.array_equal(got_color, want_color)
    assert np.array_equal(got_alpha, want_alpha)
    assert partial == cm._partial_box(got_alpha)


def test_plane_within_pads_with_transparency():
    plane = Plane(np.ones((2, 3, 1), np.float32), (1, 1, 3, 4))
    out = plane.within((0, 0, 3, 3))
    assert out[..., 0].tolist() == [[0, 0, 0], [0, 1, 1], [0, 1, 1]]
    assert plane.within((1, 1, 3, 4)) is plane.array


def test_drawn_box():
    img = np.zeros((5, 6, 4), np.uint8)
    assert drawn_box(img) == (0, 0, 0, 0)
    img[1, 2, 3] = 1
    img[3, 4, 3] = 9
    assert drawn_box(img) == (1, 2, 4, 5)
    assert drawn_box(img[..., :3]) is None
    assert LayerEntry(type="raster", image=img).drawn_box == (1, 2, 4, 5)


def test_union_box_ignores_empty_boxes():
    assert cm._union_box((0, 0, 0, 0), (1, 2, 3, 4)) == (1, 2, 3, 4)
    assert cm._union_box((1, 2, 3, 4), (5, 5, 5, 9)) == (1, 2, 3, 4)
    assert cm._union_box((1, 2, 3, 4), (0, 3, 2, 9)) == (0, 2, 3, 9)
