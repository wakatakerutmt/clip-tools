"""Clipping groups (``layer_clip``)."""

from __future__ import annotations

import types

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Issue #54: CSP clipping-group ("下のレイヤーでクリッピング", layer_clip=1)
# ---------------------------------------------------------------------------
#
# A clipped sibling should be masked by the alpha of the most recent
# non-clipped leaf sibling in the same group (the "chain base"). Previous
# behaviour: processing.py skipped clipped raster layers (silent drop), and
# the vector branch had no such check so clipped vectors rendered unmasked.
#
# Fix: keep clipped layers in raster_dict, apply chain mask in
# compositor.composite() via `extra_shape_mask` on `Compositor.apply()`.
# When no leaf chain base exists (first child of a group, or the last base
# was itself a group) the clipped sibling is dropped — safer than
# rendering it fully unmasked over the canvas.


def _mk_leaf_shim(*, image, bbox_xy, canvas_hw, layer_id, visible=True, layer_clip=0):
    """Minimum ClipLayer-like shim the Compositor can consume.

    `image` is a uint8 (H, W, 4) raster already in canvas coords (the
    shim's bbox is the raster's top-left offset).
    """
    meta = types.SimpleNamespace(
        layer_folder=0,
        layer_clip=layer_clip,
        layer_composite=0,  # NORMAL
        layer_opacity=256,
        layer_visibility=1 if visible else 0,
    )
    entry = types.SimpleNamespace(type="raster", image=image)
    shim = types.SimpleNamespace(
        layer_id=layer_id,
        metadata=meta,
        visible=visible,
        bbox=(bbox_xy[0], bbox_xy[1], image.shape[1], image.shape[0]),
        _raster={layer_id: entry},
        _canvas_size=canvas_hw,
    )
    return shim


def _mk_group_shim(*, children, canvas_hw, layer_id, visible=True, layer_clip=0):
    meta = types.SimpleNamespace(
        layer_folder=1,  # IS_FOLDER
        layer_clip=layer_clip,
        layer_composite=0,
        layer_opacity=256,
        layer_visibility=1 if visible else 0,
    )
    shim = types.SimpleNamespace(
        layer_id=layer_id,
        metadata=meta,
        visible=visible,
        _children=children,
        _canvas_size=canvas_hw,
    )
    return shim


def _mk_rect(canvas_hw, x0, y0, x1, y1, rgba):
    """Create an (H, W, 4) uint8 canvas with a filled rect of ``rgba``."""
    img = np.zeros((canvas_hw[0], canvas_hw[1], 4), dtype=np.uint8)
    img[y0:y1, x0:x1] = rgba
    return img


def test_clipping_group_leaf_base_masks_clipped_sibling():
    """Chain base = leaf raster. Clipped sibling's color only appears where
    the base has alpha, matching CSP's "下のレイヤーでクリッピング" behaviour.
    """
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)  # (H, W)
    # Base: small opaque blue rect at (10, 10)–(20, 20) — 10×10 inside canvas.
    base_img = _mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255))
    base = _mk_leaf_shim(
        image=base_img,
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    # Clipped sibling: full-canvas opaque red. Without clipping it would
    # paint everywhere; chain mask must restrict it to the base rect only.
    clipped_img = _mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255))
    clipped = _mk_leaf_shim(
        image=clipped_img,
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(children=[base, clipped], canvas_hw=canvas, layer_id=10)

    color, _shape, alpha = composite(grp)
    # Within base rect: clipped RED wins (NORMAL blend stacks red over blue).
    assert alpha[15, 15, 0] > 0.9, (
        f"inside base: alpha should be opaque, got {alpha[15, 15, 0]}"
    )
    assert color[15, 15, 0] > 0.9, (
        f"inside base: red channel should win, got {color[15, 15]}"
    )
    assert color[15, 15, 2] < 0.1, (
        f"inside base: blue should be overwritten by clipped red, got {color[15, 15]}"
    )
    # Outside base rect: nothing (clipped got masked, base has no coverage).
    assert alpha[5, 5, 0] == 0.0, (
        f"outside base: alpha must be zero, got {alpha[5, 5, 0]}"
    )
    assert alpha[30, 30, 0] == 0.0, (
        f"outside base: alpha must be zero, got {alpha[30, 30, 0]}"
    )


def test_clipping_group_no_base_drops_clipped():
    """A clipped layer at the top of a group (no leaf base above it) is
    DROPPED (safer than rendering unmasked across the canvas)."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    clipped_img = _mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255))
    clipped = _mk_leaf_shim(
        image=clipped_img,
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(children=[clipped], canvas_hw=canvas, layer_id=10)

    color, _shape, alpha = composite(grp)
    # Everything must be transparent — the clipped layer was dropped.
    assert float(alpha.max()) == 0.0, (
        f"no-base clipped must be dropped; got max alpha {alpha.max()}"
    )


def test_clipping_group_non_clipped_sibling_renders_normally():
    """Non-clipped siblings are unaffected by the chain tracker — they go
    through the normal blend path."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    base_img = _mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255))
    base = _mk_leaf_shim(image=base_img, bbox_xy=(0, 0), canvas_hw=canvas, layer_id=1)
    # A second non-clipped sibling at a DIFFERENT location — must render
    # normally, not be masked by base.
    other_img = _mk_rect(canvas, 25, 25, 35, 35, (0, 255, 0, 255))
    other = _mk_leaf_shim(image=other_img, bbox_xy=(0, 0), canvas_hw=canvas, layer_id=3)
    grp = _mk_group_shim(children=[base, other], canvas_hw=canvas, layer_id=10)

    _color, _shape, alpha = composite(grp)
    # Both rects must be opaque.
    assert alpha[15, 15, 0] > 0.9, "base rect alpha"
    assert alpha[30, 30, 0] > 0.9, "non-clipped sibling rect alpha"


def test_clipping_group_chain_reset_after_non_clipped_sibling():
    """Pattern [base_A, clipped_to_A, base_B, clipped_to_B] — the second
    clipped sibling must mask to base_B's alpha, not base_A's."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    # A chain: blue at left; red clipped to blue.
    base_a = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 10, 40, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    clip_to_a = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    # B chain: green at right; cyan clipped to green.
    base_b = _mk_leaf_shim(
        image=_mk_rect(canvas, 30, 0, 40, 40, (0, 255, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=3,
    )
    clip_to_b = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (0, 255, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=4,
        layer_clip=1,
    )
    grp = _mk_group_shim(
        children=[base_a, clip_to_a, base_b, clip_to_b],
        canvas_hw=canvas,
        layer_id=10,
    )

    color, _shape, alpha = composite(grp)
    # Left strip (base_a's region, x<10): red should win (clip_to_a masked here).
    assert color[20, 5, 0] > 0.9 and color[20, 5, 1] < 0.1 and color[20, 5, 2] < 0.1, (
        f"left strip should be red (clipped_to_a over base_a); got {color[20, 5]}"
    )
    # Right strip (base_b's region, x>=30): cyan (clip_to_b) should win here.
    assert (
        color[20, 35, 1] > 0.9 and color[20, 35, 2] > 0.9 and color[20, 35, 0] < 0.1
    ), f"right strip should be cyan (clipped_to_b over base_b); got {color[20, 35]}"
    # Middle (10 <= x < 30): both clipped are masked out, no base here either.
    assert alpha[20, 20, 0] == 0.0, (
        f"middle should be transparent; got alpha {alpha[20, 20, 0]}"
    )


def test_clipping_group_two_clipped_siblings_share_same_base():
    """CSP pattern [base, clipped_1, clipped_2]: both clipped siblings mask
    to the same base alpha (chain base doesn't advance to the first clipped)."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    base = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    # First clipped sibling — opaque red, would cover canvas without mask.
    clipped_a = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    # Second clipped sibling — opaque green in a different shape that also
    # extends past the base rect; must ALSO be masked by base, not by clipped_a.
    clipped_b = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 25, 25, (0, 255, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=3,
        layer_clip=1,
    )
    grp = _mk_group_shim(
        children=[base, clipped_a, clipped_b],
        canvas_hw=canvas,
        layer_id=10,
    )

    color, _shape, alpha = composite(grp)
    # Inside base rect (10..20): clipped_b (green) wins over clipped_a (red).
    assert alpha[15, 15, 0] > 0.9, "inside base: should be opaque"
    assert color[15, 15, 1] > 0.9, f"inside base: green on top; got {color[15, 15]}"
    assert color[15, 15, 0] < 0.1, (
        f"inside base: red should be covered; got {color[15, 15]}"
    )
    # Outside base rect, inside clipped_b's own extent (e.g. 5..10 or 20..25):
    # clipped_b's own extent is 5..25, but masked to base (10..20), so (7, 7) is
    # outside base → must be transparent (clipped_b was masked away).
    assert alpha[7, 7, 0] == 0.0, (
        f"clipped_b must mask to base, not to its own extent; got alpha {alpha[7, 7, 0]}"
    )
    # Same for (22, 22) — inside clipped_b but outside base.
    assert alpha[22, 22, 0] == 0.0, (
        f"clipped_b must mask to base; got alpha {alpha[22, 22, 0]}"
    )


def group_base_with_clipped_red(*, visible=True):
    """A folder holding a blue 10x10 rect, and a full-canvas red layer
    clipped onto the folder."""
    canvas = (40, 40)
    inner_leaf = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    group_base = _mk_group_shim(
        children=[inner_leaf], canvas_hw=canvas, layer_id=100, visible=visible
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    return _mk_group_shim(children=[group_base, clipped], canvas_hw=canvas, layer_id=10)


def test_clipping_group_group_base_clips_by_its_composited_alpha():
    """CSP clips a layer onto a folder by the folder's composited alpha
    (checked against CSP's export, #107): the clipped red covers the
    folder's blue rect and nothing outside it."""
    from clip_tools.composite.compositor import composite

    color, _shape, alpha = composite(group_base_with_clipped_red())
    assert alpha[15, 15, 0] > 0.9
    assert color[15, 15, 0] > 0.9 and color[15, 15, 2] < 0.1, color[15, 15]
    assert alpha[5, 5, 0] == 0.0, (
        f"outside the folder: transparent; got {alpha[5, 5, 0]}"
    )


@pytest.mark.parametrize("composite_mode", [0, 2])  # NORMAL, MULTIPLY
def test_clipping_group_folder_base_clips_at_any_opacity_and_blend_mode(composite_mode):
    """A folder at half opacity, in NORMAL or MULTIPLY, clips the layer onto
    it by its composited alpha, and the chain merges at the folder's
    opacity (checked against CSP's export, #87): red inside the folder's
    rect at about half alpha, nothing outside it."""
    from clip_tools.composite.compositor import composite

    grp = group_base_with_clipped_red()
    grp._children[0].metadata.layer_opacity = 128
    grp._children[0].metadata.layer_composite = composite_mode
    color, _shape, alpha = composite(grp)
    assert 0.4 < alpha[15, 15, 0] < 0.6, alpha[15, 15]
    assert color[15, 15, 0] > 0.9 and color[15, 15, 2] < 0.1, color[15, 15]
    assert alpha[5, 5, 0] == 0.0


def test_clipping_group_clipped_folder_on_a_half_opaque_folder_is_dropped():
    """A folder clipped onto a folder that is not NORMAL and opaque cannot go
    through the clipping chain, and the masked over-blend would ignore the
    base's opacity: the clipped folder is dropped, as before (not checked
    against CSP)."""
    from clip_tools.composite.compositor import composite

    grp = group_base_with_clipped_red()
    canvas = (40, 40)
    red = grp._children[1]
    red.metadata.layer_clip = 0
    grp._children[1] = _mk_group_shim(
        children=[red], canvas_hw=canvas, layer_id=3, layer_clip=1
    )
    grp._children[0].metadata.layer_opacity = 128
    color, _shape, alpha = composite(grp)
    assert color[15, 15, 0] < 0.1 and color[15, 15, 2] > 0.9, color[15, 15]
    assert alpha[5, 5, 0] == 0.0


def test_clipping_group_pass_through_folder_base_does_not_clip():
    """CSP draws a layer clipped onto a pass-through folder as if it were
    not clipped, outside the folder's layers too (checked against CSP's
    export with and without a paper under it, #109)."""
    from clip_tools.composite.compositor import composite

    grp = group_base_with_clipped_red()
    grp._children[0].metadata.layer_composite = 30  # PASS_THROUGH
    color, _shape, alpha = composite(grp)
    for y, x in ((15, 15), (5, 5), (30, 30)):
        assert alpha[y, x, 0] > 0.9, (y, x, alpha[y, x])
        assert color[y, x, 0] > 0.9 and color[y, x, 2] < 0.1, (y, x, color[y, x])


def leaf_base_with_clipped_red():
    canvas = (40, 40)
    base = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    return _mk_group_shim(children=[base, clipped], canvas_hw=canvas, layer_id=10)


def test_clipping_group_hidden_leaf_base_draws_nothing_clipped_onto_it():
    """A base left out of the drawing (hidden, as the export leaves it out
    with ``force`` and a filter) draws nothing of the layer clipped onto
    it: CSP's export does not draw it (#86). Its shape used to clip the
    layer, which then showed over the layers below."""
    from clip_tools.composite.compositor import composite

    _color, _shape, alpha = composite(
        leaf_base_with_clipped_red(),
        force=True,
        layer_filter=lambda layer: layer.layer_id != 1,
    )
    assert float(alpha.max()) == 0.0


def test_clipping_group_light_table_reference_base_clips_like_any_folder():
    """A cel folder registered to a light table (nested in a cel, with a
    ``linklayerid``) is a clipping base like any NORMAL, opaque folder, and
    it is not tinted with the canvas's onion-skin colour: CSP's export kept its own
    colour where nothing was clipped onto it, and drew the clipped layer
    where one was (#237)."""
    from clip_tools.composite.compositor import composite

    grp = group_base_with_clipped_red()
    base = grp._children[0]
    base.name = "11"
    base.parent = types.SimpleNamespace(name="9")
    base.metadata.layer_folder = 17
    base.metadata.light_table_info = (
        b"\x01\x01\x01\x08typename\x06\x00"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    )
    color, _shape, alpha = composite(grp)
    assert alpha[15, 15, 0] > 0.9
    assert color[15, 15, 0] > 0.9 and color[15, 15, 1] < 0.1, color[15, 15]  # red
    assert alpha[5, 5, 0] == 0.0

    grp._children = [base]  # nothing clipped onto it: its own blue, no tint
    color, _shape, alpha = composite(grp)
    assert color[15, 15, 2] > 0.9 and color[15, 15, 1] < 0.1, color[15, 15]


def test_clipping_group_group_base_recolours_source_atop():
    """A NORMAL, fully opaque folder base is composited source-atop with its
    clipped layers, as a leaf base is: a semi-transparent
    black line inside the folder under an opaque red clipped layer is pure
    red at the line's alpha (#107)."""
    from clip_tools.composite.compositor import composite

    canvas = (40, 40)
    line = _mk_leaf_shim(
        image=_mk_rect(canvas, 10, 10, 20, 20, (0, 0, 0, 153)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    folder = _mk_group_shim(children=[line], canvas_hw=canvas, layer_id=100)
    red = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 40, 40, (255, 0, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    grp = _mk_group_shim(children=[folder, red], canvas_hw=canvas, layer_id=10)
    color, _shape, alpha = composite(grp)
    assert abs(alpha[15, 15, 0] - 0.6) < 0.01, alpha[15, 15, 0]
    assert color[15, 15, 0] > 0.99 and color[15, 15, 1] < 0.01, color[15, 15]
    assert alpha[5, 5, 0] == 0.0


def test_clipping_group_hidden_group_base_drops_the_clipped_layer():
    """A hidden folder base draws nothing, so the clipped layer has no
    shape to clip to and is dropped rather than painted unmasked (#54)."""
    from clip_tools.composite.compositor import composite

    _color, _shape, alpha = composite(group_base_with_clipped_red(visible=False))
    assert float(alpha.max()) == 0.0


def semi_transparent_line_with_recoloured_copy(clipped_alpha):
    canvas = (20, 20)
    base = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 15, 15, (0, 0, 0, 153)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 15, 15, (255, 0, 0, clipped_alpha)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    return _mk_group_shim(children=[base, clipped], canvas_hw=canvas, layer_id=10)


def test_clipping_recolours_a_semi_transparent_line_without_the_base_showing():
    """CSP composites a clipped layer onto its base with source-atop: the
    clipped colour covers the base by the clipped alpha, and the result keeps
    the base's alpha. A 60% black line under an opaque red clipped layer comes
    out pure red at 60% (CSP ground truth), not red mixed with black at 84%
    (the old over-blend of the clipped layer at clipped alpha x base alpha)."""
    from clip_tools.composite.compositor import composite

    color, _shape, alpha = composite(semi_transparent_line_with_recoloured_copy(255))
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(1.0, abs=1e-6)
    assert color[10, 10, 1] == pytest.approx(0.0, abs=1e-6)


def test_clipping_covers_the_base_by_the_clipped_alpha():
    """Source-atop, not "replace wherever the clipped layer has alpha": a
    clipped layer at alpha 0.2 mixes 20% of its colour into the base."""
    from clip_tools.composite.compositor import composite

    color, _shape, alpha = composite(semi_transparent_line_with_recoloured_copy(51))
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(51 / 255, abs=1e-6)


def test_clipping_covers_the_base_by_the_clipped_layer_opacity_too():
    """The clipped layer's opacity scales its alpha before it covers the base."""
    from clip_tools.composite.compositor import composite

    group = semi_transparent_line_with_recoloured_copy(255)
    group._children[1].metadata.layer_opacity = 52  # drawn as 51/255 (#227)
    color, _shape, alpha = composite(group)
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(51 / 255, abs=1e-6)


def test_a_base_at_255_draws_at_254_with_or_without_layers_clipped_on_it():
    """LayerOpacity 255 is drawn at 254/255 (#227), also on the clipping path."""
    from clip_tools.composite.compositor import composite

    group = semi_transparent_line_with_recoloured_copy(255)
    base, clipped = group._children
    base.metadata.layer_opacity = 255
    _c, _s, with_clipped = composite(group)
    clipped.visible = False
    _c, _s, without = composite(group)
    assert with_clipped[10, 10, 0] == pytest.approx(without[10, 10, 0], abs=1e-6)


def test_clipping_chain_takes_only_the_form_checked_against_csp():
    """Source-atop applies to a shown leaf base in any blend mode with a
    blend function, at any opacity, with shown leaves clipped on it in any
    blend mode with a blend function; anything else keeps the masked
    over-blend."""
    from clip_tools.composite.compositor import Compositor

    def chain_taken(edit):
        group = semi_transparent_line_with_recoloured_copy(255)
        base, clipped = group._children
        edit(base, clipped)
        compositor = Compositor(
            viewport=(0, 0, 20, 20), color=None, alpha=None, isolated=True
        )
        return compositor.apply_clipping_chain(base, [clipped])

    assert chain_taken(lambda b, c: None)
    assert chain_taken(lambda b, c: setattr(c.metadata, "layer_composite", 2))
    assert chain_taken(lambda b, c: setattr(b.metadata, "layer_composite", 2))
    assert chain_taken(lambda b, c: setattr(b.metadata, "layer_opacity", 128))
    # 255 still counts as an opaque base, though it draws at 254/255 (#227).
    assert chain_taken(lambda b, c: setattr(b.metadata, "layer_opacity", 255))
    assert not chain_taken(lambda b, c: setattr(b, "visible", False))
    assert not chain_taken(lambda b, c: setattr(c, "visible", False))


def test_a_chain_on_a_multiply_base_merges_by_the_bases_blend_mode_and_opacity():
    """CSP draws the clipped layers onto the base, then merges the result by
    the base's blend mode and opacity (#275): an opaque red clipped onto a
    grey MULTIPLY base at alpha 128/255 over white tints the white red by
    128/255. The masked over-blend drew the grey, then the red over it."""
    from clip_tools.composite.compositor import composite

    canvas = (20, 20)
    white = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 20, 20, (255, 255, 255, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=3,
    )
    group = semi_transparent_line_with_recoloured_copy(255)
    base, clipped = group._children
    base._raster[1].image[5:15, 5:15] = (128, 128, 128, 128)
    base.metadata.layer_composite = 2
    group._children = [white, base, clipped]
    for layer in group._children:
        layer._raster = {k: v for c in group._children for k, v in c._raster.items()}
    color, _shape, alpha = composite(group)
    assert alpha[10, 10, 0] == pytest.approx(1.0, abs=1e-6)
    assert color[10, 10].tolist() == pytest.approx(
        [1.0, 1 - 128 / 255, 1 - 128 / 255], abs=1e-6
    )


def test_a_hidden_clipped_layer_does_not_change_how_the_others_draw():
    """A hidden MULTIPLY layer in the chain is skipped, not a reason to fall
    back: the shown red still recolours the line source-atop."""
    from clip_tools.composite.compositor import composite

    group = semi_transparent_line_with_recoloured_copy(255)
    hidden = _mk_leaf_shim(
        image=_mk_rect((20, 20), 0, 0, 20, 20, (0, 255, 0, 255)),
        bbox_xy=(0, 0),
        canvas_hw=(20, 20),
        layer_id=3,
        visible=False,
        layer_clip=1,
    )
    hidden.metadata.layer_composite = 2
    group._children.append(hidden)
    color, _shape, alpha = composite(group)
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    assert color[10, 10, 0] == pytest.approx(1.0, abs=1e-6)


def test_a_clipped_overlay_blends_with_the_base_and_keeps_its_alpha():
    """A clipped layer in another blend mode also covers the base
    source-atop: the base's colour becomes blend(base, clipped) by the
    clipped alpha, and the base's alpha stays. The masked over-blend mixed
    the clipped colour itself in where the base is semi-transparent, so a
    dark overlay darkened a semi-transparent sky more than CSP's export."""
    from clip_tools.composite.compositor import composite

    canvas = (20, 20)
    base = _mk_leaf_shim(
        image=_mk_rect(canvas, 5, 5, 15, 15, (100, 100, 100, 153)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=1,
    )
    clipped = _mk_leaf_shim(
        image=_mk_rect(canvas, 0, 0, 20, 20, (64, 64, 64, 255)),
        bbox_xy=(0, 0),
        canvas_hw=canvas,
        layer_id=2,
        layer_clip=1,
    )
    clipped.metadata.layer_composite = 14  # OVERLAY
    color, _shape, alpha = composite(
        _mk_group_shim(children=[base, clipped], canvas_hw=canvas, layer_id=10)
    )
    assert alpha[10, 10, 0] == pytest.approx(153 / 255, abs=1e-6)
    # overlay of base 100/255 (dark half) with 64/255: 2 * b * c
    assert color[10, 10, 0] == pytest.approx(2 * (100 / 255) * (64 / 255), abs=1e-6)
