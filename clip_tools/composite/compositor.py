"""Compositor engine — port of ``psd_tools.composite.composite``.

Produces ``(color, shape, alpha)`` float32 triples using the full PDF 1.7
§11.4 group compositing model (shape vs alpha distinction, pass-through
vs isolated groups, knockout, Porter-Duff over, backdrop-aware color).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from clip_tools._extensions import missing_extension_message
from clip_tools.composite import utils as cu
from clip_tools.composite.blend import BLEND_FUNC, normal
from clip_tools.composite.edge import (
    edge_cover_on_canvas,
    edge_folder,
    folder_edge,
    edge_pad,
    under_edge,
)
from clip_tools.composite.layer_color import (
    apply_layer_color,
    paper_color_rgb,
    solid_fill_rgba,
)
from clip_tools.composite.leaf import (
    edge_effect,
    flag_on,
    image_material_half_pixel,
    image_material_transform,
    is_group,
    keyframe_matrix,
    keyframe_pose,
    leaf_drawn_box,
    leaf_hsl,
    folder_mask,
    leaf_mask,
    leaf_raster,
)
from clip_tools.composite.placement import (
    Viewport,
    crop_to_viewport,
    index_raster_on_canvas,
    linear_scale,
    move_raster_on_canvas,
    place_raster_on_canvas,
    place_raster_through,
    translate,
    warp_composite,
    warp_raster_on_canvas,
)
from clip_tools.composite.hsl import hsl
from clip_tools.composite.unsupported import (
    Feature,
    drawn_from_settings,
    warn_unsupported,
)
from clip_tools.constants import LayerComposite

# Required Cython kernels, like ``clip_tools.rendering``'s: a missing or
# stale build fails here instead of silently using the numpy expressions
# (which stay for the tests that compare both).
try:
    from clip_tools.composite._composite_fast import (
        apply_source_multiply as _apply_source_multiply_fast,
        apply_source_normal as _apply_source_normal_fast,
        finalize_color as _finalize_color_fast,
        merge_transparent as _merge_transparent_fast,
        to_rgba8 as _to_rgba8_fast,
    )
except ImportError as e:
    raise ImportError(
        missing_extension_message("clip_tools.composite._composite_fast", e)
    ) from e

if TYPE_CHECKING:
    from clip_tools.api.clip_layer import ClipLayer

logger = logging.getLogger(__name__)

LayerFilter = Callable[["ClipLayer"], bool]

Box = Tuple[int, int, int, int]  # (top, left, bottom, right) in viewport pixels

# Blend modes merged over their source's box only. Outside it the source is
# transparent, and the merge reduces to ``merge_transparent``'s expression
# as long as the blend function gives a finite value in [0, 1] there, as
# these do for colours in [0, 1]. The others get their source whole.
_BOXED_BLENDS = frozenset(
    {
        LayerComposite.NORMAL,
        LayerComposite.MULTIPLY,
        LayerComposite.SCREEN,
        LayerComposite.DARKEN,
        LayerComposite.LIGHTEN,
        LayerComposite.ADD,
        LayerComposite.ADD_GLOW,
        LayerComposite.LINEAR_BURN,
        LayerComposite.SUBTRACT,
        LayerComposite.DIFFERENCE,
        LayerComposite.EXCLUSION,
        LayerComposite.OVERLAY,
        LayerComposite.HARD_LIGHT,
    }
)


def _blend_func(blend_mode: LayerComposite, alpha: np.ndarray) -> Callable:
    """The blend function of ``blend_mode`` for a source of ``alpha``.

    CSP's 覆い焼き（発光） (GLOW_DODGE) dodges by the source colour times its
    alpha and does not mix the result by that alpha. Returned in the form the
    merge mixes by ``alpha``, so that the mix gives ``color_dodge(Cb, Cs * alpha)``
    back. Checked in CSP on an opaque backdrop (clip-tools #295)."""
    fn = BLEND_FUNC.get(blend_mode, normal)
    if blend_mode != LayerComposite.GLOW_DODGE:
        return fn

    def glow_dodge(cb: np.ndarray, cs: np.ndarray) -> np.ndarray:
        return cb + (fn(cb, cs * alpha) - cb) / np.maximum(alpha, 1e-6)

    return glow_dodge


class Plane(NamedTuple):
    """An (h, w, c) array covering ``box`` of the viewport; transparent
    (zero) outside it. A source covers only where its layer draws, so the
    work for one layer follows the size of its drawing, not the viewport's."""

    array: np.ndarray
    box: Box

    def within(self, box: Box) -> np.ndarray:
        """The array over ``box``, zero where this plane does not reach."""
        if box == self.box:
            return self.array
        top, left, bottom, right = box
        out = np.zeros(
            (bottom - top, right - left, self.array.shape[2]), dtype=np.float32
        )
        t, l_ = max(top, self.box[0]), max(left, self.box[1])
        b, r = min(bottom, self.box[2]), min(right, self.box[3])
        if t < b and l_ < r:
            out[t - top : b - top, l_ - left : r - left] = self.array[
                t - self.box[0] : b - self.box[0], l_ - self.box[1] : r - self.box[1]
            ]
        return out


class Source(NamedTuple):
    color: np.ndarray
    shape: np.ndarray
    alpha: np.ndarray
    box: Box


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def composite(
    group,  # ClipLayer
    color: Optional[np.ndarray] = None,
    alpha: Optional[np.ndarray] = None,
    viewport: Optional[Viewport] = None,
    layer_filter: Optional[LayerFilter] = None,
    force: bool = False,
    as_layer: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composite ``group`` and return ``(color, shape, alpha)`` as float32.

    - ``viewport`` defaults to the full canvas of ``group``.
    - ``color`` / ``alpha`` are the initial backdrop (defaults to black / zero).
    - ``as_layer=True`` composites ``group`` as a single layer source
      (used when the caller asked for one specific group's output rather
      than its parent's output).
    """
    return _run(group, color, alpha, viewport, layer_filter, force, as_layer).finish()


def _run(
    group,
    color: Optional[np.ndarray],
    alpha: Optional[np.ndarray],
    viewport: Optional[Viewport],
    layer_filter: Optional[LayerFilter],
    force: bool,
    as_layer: bool,
    nested: bool = False,
    view_scale: float = 1.0,
) -> "Compositor":
    """Composite ``group``'s children and return the Compositor holding the
    result. ``nested`` is for a folder drawn inside another composite, whose
    result is only read where its children drew (``Compositor.source``).
    ``view_scale`` is how much the folders that hold ``group`` enlarge it on
    the way to the canvas (``Compositor._view_scale``)."""
    if viewport is None:
        h, w = group._canvas_size  # (H, W)
        viewport = (0, 0, int(w), int(h))

    # Decide isolation first (ADR 0018). When the resulting Compositor is
    # isolated it allocates its own zero backdrop internally, so we don't
    # need to materialize a zero ``color``/``alpha`` here just to have the
    # Compositor ignore it. For the pass-through case we still need the
    # real backdrop, so a caller-supplied None is filled in with zeros.
    isolated = True
    if is_group(group):
        bm = _blend_mode(group)
        isolated = bm != LayerComposite.PASS_THROUGH

    if not isolated:
        vw = viewport[2] - viewport[0]
        vh = viewport[3] - viewport[1]
        if color is None:
            color = np.zeros((vh, vw, 3), dtype=np.float32)
        if alpha is None:
            alpha = np.zeros((vh, vw, 1), dtype=np.float32)

    compositor = Compositor(
        viewport=viewport,
        color=color,
        alpha=alpha,
        isolated=isolated,
        layer_filter=layer_filter,
        force=force,
        nested=nested,
        view_scale=view_scale,
    )
    target = group._children if (is_group(group) and not as_layer) else [group]
    # CSP clipping-group (「下のレイヤーでクリッピング」, layer_clip=1): a
    # clipped sibling draws only where the most recent non-clipped sibling
    # (the chain base) has alpha; a folder base clips by its composited
    # alpha, in any blend mode and at any opacity. A pass-through folder base
    # does not clip: CSP draws the clipped layers as if not clipped, outside
    # the folder's layers too, with or without a paper under them. A hidden
    # base draws nothing of the layers clipped onto it. All checked against
    # CSP's export (#86, #87, #109).
    # A leaf base, or a NORMAL opaque folder base, whose shown clipped layers
    # are all leaves in a blend mode with a blend function is composited as
    # CSP does (``apply_clipping_chain``): the clipped layers onto the base,
    # then the result by the base's blend mode and opacity.
    # Otherwise each clipped layer is masked by the base's alpha and blended
    # over what is below. Without a chain base — clipped at the top of a
    # group, or after a hidden folder or one of an unchecked shape — drop
    # the clipped layer rather than paint it unmasked (which leaks its full
    # source across the canvas; see Issue #54).
    clip_mask_source: Optional[Plane] = None
    clip_unmasked = False  # the base is a shown pass-through folder
    # A layer clipped onto an HSL correction is not drawn: how CSP clips onto
    # a correction is not checked. Reported, not dropped silently.
    clips_onto_correction = False
    i = 0
    while i < len(target):
        layer = target[i]
        is_clipped = _layer_clip_flag(layer) != 0
        if not is_clipped:
            end = i + 1
            while end < len(target) and _layer_clip_flag(target[end]) != 0:
                end += 1
            if compositor.apply_clipping_chain(layer, target[i + 1 : end]):
                i = end
                continue
        i += 1
        if is_clipped and clip_unmasked:
            compositor.apply(layer)
            continue
        if is_clipped and clip_mask_source is None:
            if clips_onto_correction and compositor.is_shown(layer):
                warn_unsupported(layer, also=(Feature.ADJUSTMENT_LAYER,))
            continue
        drawn = compositor.apply(
            layer,
            extra_shape_mask=clip_mask_source if is_clipped else None,
        )
        if not is_clipped:
            clips_onto_correction = leaf_hsl(layer) is not None
            shown = compositor.is_shown(layer)
            clip_unmasked = shown and _passes_through(layer)
            # Here the chain was declined (a clipped folder, or a blend mode
            # without a blend function). The masked over-blend ignores the
            # base's opacity and blend mode, so on a folder that is not
            # NORMAL and opaque the clipped layers are dropped, as before.
            if (
                not shown
                or clip_unmasked
                or (is_group(layer) and not _opaque_normal(layer))
            ):
                clip_mask_source = None
            else:
                clip_mask_source = (
                    drawn if drawn is not None else compositor._own_alpha(layer)
                )
    return compositor


def composite_pil(
    group,
    viewport: Optional[Viewport] = None,
    layer_filter: Optional[LayerFilter] = None,
    force: bool = False,
    as_layer: bool = False,
) -> Image.Image:
    """``composite()`` + float32→uint8 PIL conversion (rounded to nearest). Returns RGBA."""
    color, _shape, alpha = composite(
        group,
        viewport=viewport,
        layer_filter=layer_filter,
        force=force,
        as_layer=as_layer,
    )
    return Image.fromarray(to_rgba8(color, alpha), mode="RGBA")


def to_rgba8(color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """uint8 RGBA of float32 ``color`` and ``alpha``, rounded to nearest.

    Round, not truncate: truncation made every composite up to one level
    darker than the float result (a 70%-opacity tint over white came out
    218 where the exact value is 218.99), and psd-tools rounds too. The
    Cython kernel does it in one pass (#213); set ``_to_rgba8_fast`` to None
    for the numpy expression it matches byte for byte."""
    if _to_rgba8_fast is not None:
        return _to_rgba8_fast(color, alpha)
    rgba = np.concatenate([color, alpha], axis=2)
    # In place: the same values as np.rint(np.clip(rgba * 255, 0, 255)).
    np.multiply(rgba, 255.0, out=rgba)
    np.clip(rgba, 0.0, 255.0, out=rgba)
    np.rint(rgba, out=rgba)
    return rgba.astype(np.uint8)


# ---------------------------------------------------------------------------
# Compositor
# ---------------------------------------------------------------------------


class Compositor:
    """Accumulates `(color, shape, alpha)` across a group's children."""

    def __init__(
        self,
        viewport: Viewport,
        color: Optional[np.ndarray],
        alpha: Optional[np.ndarray],
        isolated: bool,
        layer_filter: Optional[LayerFilter] = None,
        force: bool = False,
        nested: bool = False,
        view_scale: float = 1.0,
    ) -> None:
        self._viewport = viewport
        # How much the folders moved by keyframes (a 2D camera) enlarge this
        # composite on the way to the canvas: CSP lays a フチ that many
        # canvas pixels wide, not that many of the folder's own.
        self._view_scale = view_scale
        self._layer_filter = layer_filter
        self._force = force
        self._isolated = isolated

        vw = viewport[2] - viewport[0]
        vh = viewport[3] - viewport[1]

        # Group's accumulated geometric and effective coverage.
        self._shape_g = np.zeros((vh, vw, 1), dtype=np.float32)
        self._alpha_g = np.zeros((vh, vw, 1), dtype=np.float32)

        if isolated:
            # Fresh zero backdrop; the caller may pass None in this case
            # (ADR 0018). Allocating directly skips the old pattern of
            # ``_color_0 = np.zeros_like(color)`` + ``_color = _color_0.copy()``
            # which produced two zero buffers out of one incoming backdrop
            # that was itself a wasted copy.
            self._color_0 = np.zeros((vh, vw, 3), dtype=np.float32)
            self._alpha_0 = np.zeros((vh, vw, 1), dtype=np.float32)
            self._color = np.zeros((vh, vw, 3), dtype=np.float32)
            self._alpha = np.zeros((vh, vw, 1), dtype=np.float32)
        else:
            # Pass-through: ``_color_0`` and ``_alpha_0`` are read-only
            # backdrop references (checked across finish() and the
            # knockout path). ``_color`` and ``_alpha`` are the running
            # composite buffers and must be writable, so copy once here.
            assert color is not None and alpha is not None
            self._color_0 = color
            self._alpha_0 = alpha
            self._color = color.copy()
            self._alpha = alpha.copy()
        # Where alpha may be strictly between 0 and 1: the region a merge
        # must visit beside its source's box. For the whole result, the whole
        # viewport until a merge establishes it, so that the colour is the
        # same everywhere, even where nothing was drawn. A nested folder's
        # result is read only where its children drew (``source``): there
        # only the backdrop's partly transparent pixels need visiting.
        self._partial: Box = self._full_box()
        self._nested = nested
        if nested:
            self._partial = (0, 0, 0, 0) if isolated else _partial_box(self._alpha_0)
        # Where the merged sources reach: shape and alpha are 0 outside.
        self._touched: Box = (0, 0, 0, 0)

    # ---- Public: apply one child ---------------------------------------
    def apply(self, layer, extra_shape_mask: Optional[Plane] = None) -> Optional[Plane]:
        """Composite ``layer`` and return its own source alpha (a folder's
        composited alpha), before masks and opacity: the clipping-chain mask
        for the clipped siblings above it. None when nothing was drawn."""
        if not self.is_shown(layer):
            return None

        knockout = False  # clip-tools has no knockout tag yet; always False.
        blend_mode = _blend_mode(layer)

        if not _layer_clip_flag(layer) and (settings := leaf_hsl(layer)) is not None:
            if self._isolated:
                self._correct(layer, settings)
            else:
                # Under a pass-through folder it would correct what is under
                # the folder, which its result (drawn where its layers drew)
                # cannot carry
                warn_unsupported(layer, also=(Feature.ADJUSTMENT_LAYER,))
            return None
        if is_group(layer):
            color, shape, alpha, box = self._get_group(layer, knockout)
        else:
            src = self._get_source(layer, boxed=blend_mode in _BOXED_BLENDS)
            if src is None:
                return None
            color, shape, alpha, box = src

        warn_unsupported(layer)
        source_alpha = Plane(alpha, box)

        # Clipping-chain mask from the caller (composite() iteration). The
        # layer has no raster mask, and no fill opacity (shape_const 1).
        if extra_shape_mask is not None:
            mask = extra_shape_mask.within(box)
            shape = shape * mask
            alpha = alpha * mask
        alpha = alpha * self._get_const(layer)[1]

        self._apply_source(color, shape, alpha, blend_mode, knockout, box)
        return source_alpha

    def _correct(self, layer, settings) -> None:
        """Correct what is drawn so far in this folder merged as one image
        by the HSL correction ``layer`` not clipped (#274): its colour, by the
        layer's opacity through its mask, keeping its alpha."""
        a = self._get_const(layer)[1]
        if (mask := leaf_mask(layer)) is not None:
            visible = crop_to_viewport(mask, self._viewport)[..., None]
            a = a * (visible.astype(np.float32) / 255.0)
        corrected = hsl(self._color, *settings)
        self._color = (self._color * (1.0 - a) + corrected * a).astype(
            np.float32, copy=False
        )

    def apply_clipping_chain(self, base, clipped) -> bool:
        """Composite ``base`` with the leaves ``clipped`` onto it.

        CSP draws a clipping chain source-atop: each clipped layer covers the
        base's colour by its own alpha, and the chain keeps the base's alpha.
        A semi-transparent black line under an opaque red clipped layer is
        pure red at the line's alpha in CSP's export; the masked over-blend
        mixed in the black and raised the alpha (0.6 -> 0.84), so recoloured
        lines came out darker.

        A clipped layer in another blend mode covers the base the same way
        with ``blend(base, clipped)`` (#276): over a semi-transparent base the
        masked over-blend mixed the clipped colour itself in, so a dark
        overlay came out darker than CSP's export.

        The chain then merges onto what is below by the base's blend mode and
        opacity (#275): a COLOR layer clipped onto a MULTIPLY base at 25%
        tinted the base in CSP's export, where the masked over-blend drew the
        colour over everything below.

        This path takes a shown leaf base in any blend mode with a blend
        function, at any opacity, or a folder base by its composited colour
        and alpha in any blend mode with a blend function, at any opacity
        (#107, #87), with shown clipped leaves
        in any blend mode with a blend function or HSL corrections
        (clip_tools.adjustment_layers). Otherwise it returns False and draws
        nothing, and the caller uses the masked over-blend.
        """
        shown = [c for c in clipped if self.is_shown(c)]
        if (
            not shown
            or not self.is_shown(base)
            or _blend_mode(base) not in BLEND_FUNC
            or any(is_group(c) or _blend_mode(c) not in BLEND_FUNC for c in shown)
        ):
            return False
        if is_group(base):
            color, shape, alpha, box = self._get_group(base, False)
        else:
            src = self._get_source(base, boxed=True)
            if src is None:
                return False
            color, shape, alpha, box = src
        warn_unsupported(base)
        # Only the base's box matters: the chain keeps the base's alpha, and
        # a clipped layer is transparent outside its own box.
        for layer in shown:
            if (settings := leaf_hsl(layer)) is not None:
                # A correction recolours what the chain has drawn so far,
                # through its mask (clip_tools.adjustment_layers)
                a = self._get_const(layer)[1]
                if (mask := leaf_mask(layer)) is not None:
                    top, left, bottom, right = box
                    visible = crop_to_viewport(mask, self._viewport)
                    visible = visible[top:bottom, left:right, None]
                    a = a * (visible.astype(np.float32) / 255.0)
                color = color * (1.0 - a) + hsl(color, *settings) * a
                warn_unsupported(layer)
                continue
            clipped_src = self._get_source(layer, boxed=True)
            if clipped_src is not None:
                warn_unsupported(layer)
                c = Plane(clipped_src.color, clipped_src.box).within(box)
                a = Plane(clipped_src.alpha, clipped_src.box).within(box)
                a = a * self._get_const(layer)[1]
                blend_fn = _blend_func(_blend_mode(layer), a)
                color = color * (1.0 - a) + blend_fn(color, c) * a
        # A base stored at 255 draws at 254/255, as it does with nothing
        # clipped on it (#227).
        alpha = alpha * self._get_const(base)[1]
        self._apply_source(color, shape, alpha, _blend_mode(base), False, box)
        return True

    def is_shown(self, layer) -> bool:
        if self._layer_filter is not None and not self._layer_filter(layer):
            return False
        meta = getattr(layer, "metadata", None)
        # A selection layer keeps a saved selection: CSP tints it on screen
        # but never exports it, even when shown (#150).
        if flag_on(meta, "select_area_layer_info"):
            return False
        # Nor a layer whose output attribute (出力属性) has bit 0 set (#189).
        if flag_on(meta, "output_attribute") and int(meta.output_attribute) & 1:
            return False
        # Nor, at the frame drawn, a layer whose keyframes keep it off the
        # timeline (clip_tools.layer_keyframes).
        pose = keyframe_pose(layer)
        if pose is not None and not pose.shown:
            return False
        return bool(getattr(layer, "visible", True) or self._force)

    # ---- Source extraction --------------------------------------------
    def _full_box(self) -> Box:
        left, top, right, bottom = self._viewport
        return (0, 0, bottom - top, right - left)

    def _get_object(
        self, layer
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """(color, shape, alpha) of a leaf layer over the whole viewport."""
        src = self._get_source(layer, boxed=False)
        if src is None:
            return None, None, None
        return src.color, src.shape, src.alpha

    def _raster_box(self, layer) -> Optional[Box]:
        """The box of the viewport where a plain raster draws (alpha not 0),
        placed as ``place_raster_on_canvas`` puts it; None when only the
        canvas-sized path handles the raster or the viewport. Outside it the
        source is transparent, whatever colour the raster keeps there."""
        drawn = leaf_drawn_box(layer)
        h_c, w_c = layer._canvas_size
        v_left, v_top, v_right, v_bottom = self._viewport
        if drawn is None or v_left < 0 or v_top < 0 or v_right > w_c or v_bottom > h_c:
            return None
        x, y = int(layer.bbox[0]), int(layer.bbox[1])
        left = min(max(x + drawn[1], v_left), v_right) - v_left
        top = min(max(y + drawn[0], v_top), v_bottom) - v_top
        right = max(min(x + drawn[3], v_right) - v_left, left)
        bottom = max(min(y + drawn[2], v_bottom) - v_top, top)
        return (top, left, bottom, right)

    def _boxed_raster_box(self, layer) -> Optional[Box]:
        """``_raster_box`` for a leaf ``_get_source`` takes over its box only:
        a plain raster, not moved by keyframes, warped or given a フチ."""
        if (
            leaf_raster(layer) is None
            or keyframe_matrix(layer) is not None
            or image_material_transform(layer) is not None
            or edge_effect(layer) is not None
        ):
            return None
        return self._raster_box(layer)

    def _reach(self, layer) -> Optional[Box]:
        """A box of the viewport holding everything ``layer`` draws as a child
        of a nested folder (``_get_group``); None when that is not known, and
        the whole viewport has to be composited."""
        if not self.is_shown(layer):
            return (0, 0, 0, 0)
        blend_mode = _blend_mode(layer)
        if is_group(layer):
            if (
                blend_mode not in _BOXED_BLENDS
                and blend_mode != LayerComposite.PASS_THROUGH
            ) or keyframe_matrix(layer) is not None:
                return None
            if folder_edge(layer) is not None:
                # its border reaches in from what its layers draw anywhere
                return None
            return self._children_reach(layer)
        if blend_mode not in _BOXED_BLENDS:
            return None
        if leaf_raster(layer) is None:
            # A solid fill covers the viewport; anything else draws nothing.
            return None if paper_color_rgb(layer) is not None else (0, 0, 0, 0)
        return self._boxed_raster_box(layer)

    def _children_reach(self, group) -> Optional[Box]:
        box: Box = (0, 0, 0, 0)
        for child in group._children:
            reach = self._reach(child)
            if reach is None:
                return None
            box = _union_box(box, reach)
        return box

    def _get_source(self, layer, boxed: bool) -> Optional[Source]:
        """(color, shape, alpha) of a leaf layer and the box they cover.
        With ``boxed`` a plain raster gives only the box it lands on (the
        rest is transparent); otherwise, and for every other kind of leaf,
        the box is the whole viewport. None when the leaf draws nothing."""
        raster = leaf_raster(layer)
        edge = edge_cover = None
        box = self._full_box()
        if raster is None:
            # Fall back to solid-color fill layers (CSP's "用紙" / paper layer
            # exposed via draw_color_enable / draw_color_main_* fields).
            # Only the viewport's part of the canvas (#213): the size that
            # crop_to_viewport would leave of a canvas-sized fill.
            left, top, right, bottom = self._viewport
            rgba = solid_fill_rgba(layer, (bottom - top, right - left))
            if rgba is not None and self._beyond(layer):
                inside = np.ones(layer._canvas_size, dtype=np.float32)
                rgba = rgba * crop_to_viewport(inside, self._viewport)[..., None]
            if rgba is None:
                # Not when a hidden layer is read only for the shape it
                # clips with (_own_alpha): nothing of it is drawn
                if drawn_from_settings(layer) and self.is_shown(layer):
                    warn_unsupported(layer)
                elif (
                    leaf_hsl(layer) is not None
                    and _layer_clip_flag(layer)
                    and self.is_shown(layer)
                ):
                    # A clipped one is drawn only in a clipping chain
                    # (apply_clipping_chain); one not clipped by _correct
                    warn_unsupported(layer, also=(Feature.ADJUSTMENT_LAYER,))
                return None
        elif (matrix := keyframe_matrix(layer)) is not None:
            left, top, right, bottom = self._viewport
            to_view = translate(-left, -top) @ matrix
            rgba = place_raster_through(raster, (bottom - top, right - left), to_view)
        elif (matrix := image_material_transform(layer)) is not None:
            if (index := image_material_half_pixel(layer)) is not None:
                rgba = index_raster_on_canvas(raster, *index)
            else:
                rgba = warp_raster_on_canvas(
                    raster, layer._canvas_size, matrix, mipmap=True
                )
            rgba = crop_to_viewport(rgba, self._viewport)
        elif boxed and (raster_box := self._boxed_raster_box(layer)) is not None:
            box = raster_box
            top, left, bottom, right = box
            x = self._viewport[0] - int(layer.bbox[0])
            y = self._viewport[1] - int(layer.bbox[1])
            # The same conversion as place_raster_on_canvas, on the box only.
            rgba = (
                raster[top + y : bottom + y, left + x : right + x].astype(np.float32)
                / 255.0
            )
        else:
            edge = edge_effect(layer)
            if edge is not None:
                edge_cover = edge_cover_on_canvas(
                    raster, layer, edge.width, self._viewport, self._view_scale
                )
            if self._beyond(layer):
                left, top, right, bottom = self._viewport
                at = (int(layer.bbox[0]) - left, int(layer.bbox[1]) - top)
                rgba = place_raster_on_canvas(raster, (bottom - top, right - left), at)
            else:
                rgba = place_raster_on_canvas(
                    raster, layer._canvas_size, layer.bbox[:2]
                )
                rgba = crop_to_viewport(rgba, self._viewport)
        color = rgba[..., :3].astype(np.float32, copy=False)
        alpha = rgba[..., 3:4].astype(np.float32, copy=False)
        if raster is not None:
            color = apply_layer_color(layer, color)
        if edge is not None:
            color, alpha = under_edge(color, alpha, edge_cover, edge.color)
        if (mask := leaf_mask(layer)) is not None:
            top, left, bottom, right = box
            visible = crop_to_viewport(mask, self._viewport)[top:bottom, left:right]
            alpha = alpha * (visible[..., None].astype(np.float32) / 255.0)
        shape = alpha.copy()  # Leaves: shape == alpha before opacity.
        # The light-table tint goes on nested cel folders only
        # (``_get_group``): CSP does not tint a leaf (#107).
        return Source(color, shape, alpha, box)

    def _get_group(self, group, knockout: bool) -> Source:
        """Recursively composite a child group within this parent's viewport,
        over the box its children drew in.

        ADR 0018 (Phase 3) memory optimization: previously this ``.copy()`` 'd
        the parent's backdrop buffers before passing them in. Those copies
        were wasteful because:

        - Isolated child (``bm != PASS_THROUGH``): the child Compositor
          replaces the passed-in buffers with ``np.zeros_like`` anyway
          (``_color_0`` is set to a fresh zero buffer). Passing ``None``
          lets ``composite()`` allocate a single zero buffer per axis,
          skipping both the caller's ``.copy()`` and the inner
          ``zeros_like``.
        - Pass-through child: the child's Compositor still ``.copy()`` s
          the incoming buffer into its own working ``_color`` / ``_alpha``,
          and only ever READS ``_color_0`` / ``_alpha_0`` from then on
          (``finish()`` + knockout path, never mutates). The outer
          ``.copy()`` duplicated that work.

        For an 8K canvas each saved ``.copy()`` is ~hundreds of MiB; on
        fixtures with 3+ nesting levels this cuts GB-level transient
        allocations. Composite semantics are unchanged — the bit-exact
        regression stays green.
        """
        if (matrix := keyframe_matrix(group)) is not None:
            return self._get_moved_group(group, matrix)
        if knockout:
            backdrop_color = self._color_0
            backdrop_alpha = self._alpha_0
        else:
            backdrop_color = self._color
            backdrop_alpha = self._alpha

        # Decide isolation up front so we can skip the backdrop entirely in
        # the isolated case. Matches the logic inside composite() around
        # the ``isolated =`` assignment — no behavioural drift.
        child_bm = _blend_mode(group) if is_group(group) else LayerComposite.NORMAL
        child_isolated = child_bm != LayerComposite.PASS_THROUGH

        # A folder merged by a blend mode taken whole (``_BOXED_BLENDS``) is
        # composited whole too: its colour where nothing was drawn feeds the
        # blend function as before.
        nested = child_bm in _BOXED_BLENDS or not child_isolated
        # A nested folder's result is read only where its children drew:
        # composite it over a viewport just holding that, when it is known.
        reach = self._children_reach(group) if nested else None
        if reach is None or reach[0] >= reach[2] or reach[1] >= reach[3]:
            reach = self._full_box()
        if child_isolated and (edge := folder_edge(group)) is not None:
            return self._get_edged_group(group, edge)
        top, left, bottom, right = reach
        at = np.s_[top:bottom, left:right]
        v_left, v_top = self._viewport[:2]
        color, shape, alpha, box = _run(
            group,
            None if child_isolated else backdrop_color[at],
            None if child_isolated else backdrop_alpha[at],
            (v_left + left, v_top + top, v_left + right, v_top + bottom),
            self._layer_filter,
            self._force,
            as_layer=False,
            nested=nested,
            view_scale=self._view_scale,
        ).source()
        box = (box[0] + top, box[1] + left, box[2] + top, box[3] + left)
        if child_isolated:
            # A folder's layer color recolours everything drawn in it, as a
            # leaf's does its own pixels (checked against CSP flatten export).
            # A pass-through folder's colour also holds its backdrop, so it
            # is left alone (no sample yet).
            color = apply_layer_color(group, color)
        if (mask := folder_mask(group)) is not None:
            # It hides what the folder drew, as a leaf's mask its pixels
            b_top, b_left, b_bottom, b_right = box
            visible = crop_to_viewport(mask, self._viewport)
            visible = visible[b_top:b_bottom, b_left:b_right, None]
            visible = visible.astype(np.float32) / 255.0
            shape, alpha = shape * visible, alpha * visible
        return Source(color, shape, alpha, box)

    def _get_edged_group(self, group, edge) -> Source:
        """A folder with a フチ (#262): its layers composited, then the border
        drawn under the result, over the whole viewport. The layers are
        composited a border's reach past it, so a border reaches into the
        viewport from what they draw outside it."""
        pad = edge_pad(group, edge.width, self._view_scale)
        left, top, right, bottom = self._viewport
        color, shape, alpha = _run(
            group,
            None,
            None,
            (left - pad, top - pad, right + pad, bottom + pad),
            self._layer_filter,
            self._force,
            as_layer=False,
            view_scale=self._view_scale,
        ).finish()
        # recoloured before the border goes under it, as a leaf's pixels are
        color = apply_layer_color(group, color)
        color, shape, alpha = edge_folder(
            group, edge, color, shape, alpha, self._view_scale
        )
        at = np.s_[pad:-pad, pad:-pad]
        return Source(color[at], shape[at], alpha[at], self._full_box())

    def _get_moved_group(self, group, matrix: np.ndarray) -> Source:
        """A folder its keyframes move (clip_tools.layer_keyframes): its
        layers composited, then moved as one image, as CSP moves the folder's
        drawing. They are composited over the part of the folder's own canvas
        that lands on the viewport, which may lie past the canvas: a folder
        moved up shows what its layers hold below the canvas."""
        left, top, right, bottom = self._viewport
        corners = np.float32(
            [[left, top], [right, top], [right, bottom], [left, bottom]]
        ).reshape(-1, 1, 2)
        seen = cv2.perspectiveTransform(corners, np.linalg.inv(matrix)).reshape(-1, 2)
        # One pixel of margin: bilinear reads the neighbours of each edge pixel.
        x0, y0 = np.floor(seen.min(0)).astype(int) - 1
        x1, y1 = np.ceil(seen.max(0)).astype(int) + 2
        # Nothing is drawn past the folder's layers and the canvas.
        h, w = group._canvas_size
        reach = _drawn_reach(group, (0, 0, int(w), int(h)))
        x0, y0 = max(x0, reach[0]), max(y0, reach[1])
        x1, y1 = min(x1, reach[2]), min(y1, reach[3])
        size = (bottom - top, right - left)
        if x0 >= x1 or y0 >= y1:
            empty = np.zeros((*size, 1), dtype=np.float32)
            return Source(
                np.zeros((*size, 3), np.float32), empty, empty.copy(), self._full_box()
            )
        color, shape, alpha = _run(
            group,
            None,
            None,
            (int(x0), int(y0), int(x1), int(y1)),
            self._layer_filter,
            self._force,
            as_layer=False,
            view_scale=self._view_scale * linear_scale(matrix),
        ).finish()
        to_view = translate(-left, -top) @ matrix @ translate(x0, y0)
        color, shape, alpha = warp_composite(color, shape, alpha, to_view, size)
        color = apply_layer_color(group, color)
        return Source(color, shape, alpha, self._full_box())

    def _beyond(self, layer) -> bool:
        """Whether the viewport reaches past the canvas (``_get_moved_group``)."""
        h, w = layer._canvas_size
        left, top, right, bottom = self._viewport
        return left < 0 or top < 0 or right > w or bottom > h

    def _own_alpha(self, layer) -> Optional[Plane]:
        """Return the layer's own source alpha (pre-composite) within the
        current viewport, or None if it has no raster.

        Used as the clipping-chain mask source so subsequent clipped
        siblings are masked by this layer's shape, not by the accumulated
        backdrop under it.
        """
        if is_group(layer):
            return None
        src = self._get_source(layer, boxed=True)
        return None if src is None else Plane(src.alpha, src.box)

    def _get_const(self, layer) -> Tuple[float, float]:
        """(shape_const=fill_opacity, opacity_const=layer_opacity).

        clip-tools has no fill_opacity concept; return (1.0, layer_opacity).

        CSP draws a layer's ``LayerOpacity`` (0..256) as the 8-bit alpha
        ``LayerOpacity - 1`` over 255 (0 stays 0): checked against CSP's own
        export at 22 opacities on a NORMAL leaf, and folders drawn this way
        came closer to CSP's export in every changed image (#227). A MULTIPLY
        paper on a transparent canvas matched it too, and the other blend
        modes drawn this way came closer to CSP's export in every changed
        image (#273). ``ClipLayer.opacity`` keeps /256, the stored scale.
        A pass-through folder over keyframed layers takes another alpha
        (``_opacity_over_keyframes``).
        """
        stored = _stored_opacity(layer)
        if _opacity_over_keyframes(layer, self.is_shown):
            raw = int(stored * 255 / 256 + 0.5)
        else:
            raw = stored - 1
        return 1.0, min(max(raw, 0), 255) / 255.0

    # ---- Porter-Duff + blend merge ------------------------------------
    def _apply_source(
        self,
        color: np.ndarray,
        shape: np.ndarray,
        alpha: np.ndarray,
        blend_mode: LayerComposite,
        knockout: bool,
        box: Optional[Box] = None,
    ) -> None:
        """Merge a source covering ``box`` (default: the whole viewport)."""
        if blend_mode == LayerComposite.PASS_THROUGH:
            # A pass-through folder's result already holds its backdrop, and
            # merges by the NORMAL expression (it has no BLEND_FUNC entry).
            blend_mode = LayerComposite.NORMAL
        full = self._full_box()
        box = full if box is None else box
        if box != full and (knockout or blend_mode not in _BOXED_BLENDS):
            color = Plane(color, box).within(full)
            shape = Plane(shape, box).within(full)
            alpha = Plane(alpha, box).within(full)
            box = full
        # Outside the box the source is transparent; only where alpha may be
        # strictly between 0 and 1 does that change anything.
        partial = _merge_transparent_fast(
            self._color,
            self._alpha_g,
            self._alpha,
            self._alpha_0,
            *_union_box(self._partial, box),
            *box,
        )
        # Fast path: NORMAL and MULTIPLY, non-knockout, handled by a Cython kernel
        # that fuses shape/alpha/color accumulation into one pass over the
        # box, avoiding ~15 numpy temporary arrays per call. The numpy
        # expression below handles the other blend modes and knockout (and
        # these two when their kernel is monkeypatched away in the tests).
        kernel = None
        if not knockout and blend_mode == LayerComposite.NORMAL:
            kernel = _apply_source_normal_fast
        elif not knockout and blend_mode == LayerComposite.MULTIPLY:
            kernel = _apply_source_multiply_fast
        if kernel is not None:
            in_box = kernel(
                self._color,
                self._shape_g,
                self._alpha_g,
                self._alpha,
                self._alpha_0,
                color,
                shape,
                alpha,
                box[0],
                box[1],
            )
        else:
            in_box = self._apply_source_numpy(
                color, shape, alpha, blend_mode, knockout, box
            )
        self._partial = _union_box(partial, in_box)
        self._touched = _union_box(self._touched, box)

    def _apply_source_numpy(
        self,
        color: np.ndarray,
        shape: np.ndarray,
        alpha: np.ndarray,
        blend_mode: LayerComposite,
        knockout: bool,
        box: Box,
    ) -> Box:
        """The merge expression over ``box`` of the state; returns the box of
        the pixels it left with alpha strictly between 0 and 1."""
        top, left, bottom, right = box
        at = np.s_[top:bottom, left:right]
        alpha_0 = self._alpha_0[at]
        alpha_previous = self._alpha[at]
        color_s = self._color[at]

        shape_g = cu.union(self._shape_g[at], shape)
        if knockout:
            alpha_g = (
                (1.0 - shape) * self._alpha_g[at] + (shape - alpha) * alpha_0 + alpha
            )
        else:
            alpha_g = cu.union(self._alpha_g[at], alpha)
        alpha_new = cu.union(alpha_0, alpha_g)

        alpha_b = alpha_0 if knockout else alpha_previous
        color_b = self._color_0[at] if knockout else color_s

        blend_fn = _blend_func(blend_mode, alpha)
        color_t = (shape - alpha) * alpha_b * color_b + alpha * (
            (1.0 - alpha_b) * color + alpha_b * blend_fn(color_b, color)
        )
        color_new = cu.clip(
            cu.divide((1.0 - shape) * alpha_previous * color_s + color_t, alpha_new)
        )
        self._shape_g[at] = shape_g
        self._alpha_g[at] = alpha_g
        self._alpha[at] = alpha_new
        self._color[at] = color_new

        p = _partial_box(alpha_new)
        if p[0] >= p[2]:
            return p
        return (top + p[0], left + p[1], top + p[2], left + p[3])

    # ---- Finish -------------------------------------------------------
    def finish(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.color, self.shape, self.alpha

    def source(self) -> Source:
        """The result as a source for the parent: for a nested folder over
        the box the merged sources reach (``_touched``), transparent outside
        it; otherwise over the whole viewport."""
        box = self._touched if self._nested else self._full_box()
        at = np.s_[box[0] : box[2], box[1] : box[3]]
        return Source(self._finalized(at), self._shape_g[at], self._alpha_g[at], box)

    @property
    def color(self) -> np.ndarray:
        return self._finalized(np.s_[:, :])

    def _finalized(self, at) -> np.ndarray:
        """The colour over ``at`` with the backdrop's contribution undone.

        An isolated group's backdrop is 0 (``color_0`` and ``alpha_0``), and
        then the correction changes no bit: where something was drawn
        (``alpha_g > 0``) it adds ``color * (0 / alpha_g - 0) = 0``; where
        nothing was, it gives ``clip(2 * color)``, and the colour there is 0
        or 1: it starts at 0, and every merge (``merge_transparent``,
        ``apply_source_normal``, ``_apply_source_numpy``) writes 1 where its
        result is transparent and clips the rest to [0, 1]. So it is skipped
        (10-15% of an export's time): the colour is returned as it is.
        """
        if self._isolated:
            return self._color[at]
        return self._backdrop_corrected(at)

    def _backdrop_corrected(self, at) -> np.ndarray:
        # Adobe "group color correction": undo backdrop contribution.
        # Fast path: the Cython kernel fuses the 5 numpy intermediates
        # (two subtracts, one divide, one multiply, one add + clip) into
        # a single pass, cutting per-call allocation churn. Falls back
        # to the pure-numpy expression when the compiled module is
        # unavailable, keeping ``_finalize_color_fast`` monkey-patchable
        # for the bit-exact regression test.
        color, color_0 = self._color[at], self._color_0[at]
        alpha_0, alpha_g = self._alpha_0[at], self._alpha_g[at]
        if _finalize_color_fast is not None:
            return _finalize_color_fast(color, color_0, alpha_0, alpha_g)
        return cu.clip(
            color + (color - color_0) * (cu.divide(alpha_0, alpha_g) - alpha_0)
        )

    @property
    def shape(self) -> np.ndarray:
        return self._shape_g

    @property
    def alpha(self) -> np.ndarray:
        return self._alpha_g


# ---------------------------------------------------------------------------
# clip-tools layer adapters
# ---------------------------------------------------------------------------


def _partial_box(alpha: np.ndarray) -> Box:
    """The box of the pixels of ``alpha`` strictly between 0 and 1."""
    a = alpha[..., 0]
    partial = (a > 0) & (a < 1)
    rows = np.flatnonzero(partial.any(axis=1))
    if rows.size == 0:
        return (0, 0, 0, 0)
    cols = np.flatnonzero(partial[rows[0] : rows[-1] + 1].any(axis=0))
    return (int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1)


def _union_box(a: Box, b: Box) -> Box:
    """The smallest box holding both; an empty box adds nothing."""
    if a[0] >= a[2] or a[1] >= a[3]:
        return b
    if b[0] >= b[2] or b[1] >= b[3]:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _layer_clip_flag(layer) -> int:
    """CSP's "下のレイヤーでクリッピング" bit. 0 = normal, 1 = clipped."""
    return int(getattr(layer.metadata, "layer_clip", 0) or 0)


def _opacity_over_keyframes(layer, is_shown) -> bool:
    """Whether CSP draws ``layer``'s opacity as the 8-bit alpha
    ``round(LayerOpacity × 255 / 256)`` instead of ``LayerOpacity - 1``: a
    pass-through folder whose shown layers all have keyframes (a folder
    holding a 2D camera). Measured with CSP's own export of such a folder at
    60 / 113 / 200 (drawn at 60 / 113 / 199 over 255, against the same folder
    at 256); a pass-through folder over a folder without keyframes drew 95
    as 94 (#288)."""
    if not is_group(layer) or _blend_mode(layer) != LayerComposite.PASS_THROUGH:
        return False
    children = [c for c in getattr(layer, "_children", None) or [] if is_shown(c)]
    return bool(children) and all(
        flag_on(child.metadata, "timeline_layer_keyframe_enabled") for child in children
    )


def _stored_opacity(layer) -> int:
    """``LayerOpacity`` (0..256); 255 and up count as fully opaque. At the
    frame drawn, the opacity the layer's keyframes give it."""
    pose = keyframe_pose(layer)
    if pose is not None and pose.opacity is not None:
        return int(round(pose.opacity))
    raw = getattr(layer.metadata, "layer_opacity", 256)
    try:
        return int(raw) if raw is not None else 256
    except (TypeError, ValueError):
        return 256


def _drawn_reach(layer, box: Viewport) -> Viewport:
    """``box`` grown to where the leaves' rasters under ``layer`` are drawn,
    on or off the canvas: placed at ``bbox[:2]``, or through their own
    keyframes and those of the folders between (as ``_get_source`` and
    ``_get_moved_group`` draw them)."""
    for child in getattr(layer, "_children", None) or []:
        reach = _child_reach(child)
        if reach is not None:
            box = _union_viewport(box, reach)
    return box


def _child_reach(layer) -> Optional[Viewport]:
    """Where ``layer`` draws in its folder's coordinates; None: nothing."""
    matrix = keyframe_matrix(layer)
    if is_group(layer):
        reach = None
        for child in layer._children or []:
            inner = _child_reach(child)
            if inner is not None:
                reach = inner if reach is None else _union_viewport(reach, inner)
        if reach is None or matrix is None:
            return reach
    else:
        raster = leaf_raster(layer)
        if raster is None:
            return None
        if matrix is None:
            x0, y0 = int(layer.bbox[0]), int(layer.bbox[1])
            return (x0, y0, x0 + raster.shape[1], y0 + raster.shape[0])
        reach = (0, 0, raster.shape[1], raster.shape[0])
    x0, y0, x1, y1 = reach
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
    (x0, y0), (x1, y1) = np.floor(moved.min(0)), np.ceil(moved.max(0)) + 1
    return (int(x0), int(y0), int(x1), int(y1))


def _union_viewport(a: Viewport, b: Viewport) -> Viewport:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _blend_mode(layer) -> LayerComposite:
    try:
        return LayerComposite(layer.metadata.layer_composite)
    except (ValueError, TypeError):
        return LayerComposite.NORMAL


def _opaque_normal(layer) -> bool:
    return _blend_mode(layer) == LayerComposite.NORMAL and _stored_opacity(layer) >= 255


def _passes_through(layer) -> bool:
    return is_group(layer) and _blend_mode(layer) == LayerComposite.PASS_THROUGH
