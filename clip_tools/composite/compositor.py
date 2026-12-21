"""Compositor engine — port of ``psd_tools.composite.composite``.

Produces ``(color, shape, alpha)`` float32 triples using the full PDF 1.7
§11.4 group compositing model (shape vs alpha distinction, pass-through
vs isolated groups, knockout, Porter-Duff over, backdrop-aware color).
"""

from __future__ import annotations

import logging
import struct
from typing import TYPE_CHECKING, Any, Callable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from clip_tools._extensions import missing_extension_message
from clip_tools.composite import utils as cu
from clip_tools.composite.blend import BLEND_FUNC, normal
from clip_tools.constants import LayerComposite, LayerFolderBit, LayerKind
from clip_tools.structs.blob_parsers import (
    EdgeEffect,
    parse_layer_effect_info,
    parse_light_table_info,
)
from clip_tools.structs.resizable_image_attributes import (
    process_resizable_image_attributes,
)

# Required Cython kernels, like ``clip_tools.rendering``'s: a missing or
# stale build fails here instead of silently using the numpy expressions
# (which stay for the tests that compare both).
try:
    from clip_tools.composite._composite_fast import (
        apply_source_normal as _apply_source_normal_fast,
        finalize_color as _finalize_color_fast,
    )
except ImportError as e:
    raise ImportError(
        missing_extension_message("clip_tools.composite._composite_fast", e)
    ) from e

if TYPE_CHECKING:
    from clip_tools.api.clip_layer import ClipLayer

logger = logging.getLogger(__name__)

Viewport = Tuple[int, int, int, int]  # (left, top, right, bottom)
LayerFilter = Callable[["ClipLayer"], bool]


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
    if viewport is None:
        h, w = group._canvas_size  # (H, W)
        viewport = (0, 0, int(w), int(h))

    # Decide isolation first (ADR 0018). When the resulting Compositor is
    # isolated it allocates its own zero backdrop internally, so we don't
    # need to materialize a zero ``color``/``alpha`` here just to have the
    # Compositor ignore it. For the pass-through case we still need the
    # real backdrop, so a caller-supplied None is filled in with zeros.
    isolated = True
    if _is_group(group):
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
    )
    target = group._children if (_is_group(group) and not as_layer) else [group]
    # CSP clipping-group (「下のレイヤーでクリッピング」, layer_clip=1): a
    # clipped sibling draws only where the most recent non-clipped sibling
    # (the chain base) has alpha; a folder base clips by its composited
    # alpha (only in the shape checked against CSP: ``_clips_by_folder_alpha``).
    # A NORMAL, fully opaque base (leaf or folder) whose shown clipped layers
    # are all NORMAL leaves is composited as CSP does (``apply_clipping_chain``).
    # Otherwise each clipped layer is masked by the base's alpha and blended
    # over what is below. Without a chain base — clipped at the top of a
    # group, or after a hidden folder or one of an unchecked shape — drop
    # the clipped layer rather than paint it unmasked (which leaks its full
    # source across the canvas; see Issue #54).
    clip_mask_source: Optional[np.ndarray] = None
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
        if is_clipped and clip_mask_source is None:
            continue
        drawn = compositor.apply(
            layer,
            extra_shape_mask=clip_mask_source if is_clipped else None,
        )
        if not is_clipped:
            if _is_group(layer) and not _clips_by_folder_alpha(compositor, layer):
                clip_mask_source = None
            else:
                clip_mask_source = (
                    drawn if drawn is not None else compositor._own_alpha(layer)
                )
    return compositor.finish()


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
    rgba = np.concatenate([color, alpha], axis=2)
    # Round, not truncate: truncation made every composite up to one level
    # darker than the float result (a 70%-opacity tint over white came out
    # 218 where the exact value is 218.99), and psd-tools rounds too.
    rgba = np.rint(np.clip(rgba * 255.0, 0.0, 255.0)).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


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
    ) -> None:
        self._viewport = viewport
        self._layer_filter = layer_filter
        self._force = force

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

    # ---- Public: apply one child ---------------------------------------
    def apply(
        self, layer, extra_shape_mask: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        """Composite ``layer`` and return its own source alpha (a folder's
        composited alpha), before masks and opacity: the clipping-chain mask
        for the clipped siblings above it. None when nothing was drawn."""
        if not self.is_shown(layer):
            return None

        knockout = False  # clip-tools has no knockout tag yet; always False.

        if _is_group(layer):
            color, shape, alpha = self._get_group(layer, knockout)
        else:
            color, shape, alpha = self._get_object(layer)

        if color is None:
            return None
        warn_unsupported(layer)
        source_alpha = alpha

        shape_mask, opacity_mask = self._get_mask(layer)
        # Clipping-chain mask from the caller (composite() iteration).
        if extra_shape_mask is not None:
            shape_mask = shape_mask * extra_shape_mask
        shape_const, opacity_const = self._get_const(layer)
        shape = shape * shape_mask
        alpha = alpha * shape_mask * opacity_mask * opacity_const

        self._apply_source(
            color,
            shape * shape_const,
            alpha * shape_const,
            _blend_mode(layer),
            knockout,
        )
        return source_alpha

    def apply_clipping_chain(self, base, clipped) -> bool:
        """Composite ``base`` with the leaves ``clipped`` onto it.

        CSP draws a clipping chain source-atop: each clipped layer covers the
        base's colour by its own alpha, and the chain keeps the base's alpha.
        A semi-transparent black line under an opaque red clipped layer is
        pure red at the line's alpha in CSP's export; the masked over-blend
        mixed in the black and raised the alpha (0.6 -> 0.84), so recoloured
        lines came out darker.

        Only what has been checked against CSP's export takes this path: a
        shown NORMAL base at full opacity (a leaf, or a folder by its
        composited colour and alpha, #107), and shown clipped layers that are
        all NORMAL leaves. Otherwise (including a chain mixing NORMAL and
        other blend modes) it returns False and draws nothing, and the caller
        uses the masked over-blend.
        """
        shown = [c for c in clipped if self.is_shown(c)]
        if (
            not shown
            or (_is_group(base) and not _clips_by_folder_alpha(self, base))
            or not self.is_shown(base)
            or _blend_mode(base) != LayerComposite.NORMAL
            or self._get_const(base)[1] < 1.0
            or any(
                _is_group(c) or _blend_mode(c) != LayerComposite.NORMAL for c in shown
            )
        ):
            return False
        if _is_group(base):
            color, shape, alpha = self._get_group(base, False)
        else:
            color, shape, alpha = self._get_object(base)
        if color is None:
            return False
        warn_unsupported(base)
        for layer in shown:
            c, _, a = self._get_object(layer)
            if c is not None:
                warn_unsupported(layer)
                a = a * self._get_const(layer)[1]
                color = color * (1.0 - a) + c * a
        self._apply_source(color, shape, alpha, LayerComposite.NORMAL, False)
        return True

    def is_shown(self, layer) -> bool:
        if self._layer_filter is not None and not self._layer_filter(layer):
            return False
        # A selection layer keeps a saved selection: CSP tints it on screen
        # but never exports it, even when shown (#150).
        if _flag_on(getattr(layer, "metadata", None), "select_area_layer_info"):
            return False
        return bool(getattr(layer, "visible", True) or self._force)

    # ---- Source extraction --------------------------------------------
    def _get_object(
        self, layer
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Produce (color, shape, alpha) from a leaf layer."""
        raster = _leaf_raster(layer)
        edge = edge_cover = None
        if raster is None:
            # Fall back to solid-color fill layers (CSP's "用紙" / paper layer
            # exposed via draw_color_enable / draw_color_main_* fields).
            solid = _solid_fill_rgba(layer)
            if solid is None:
                # Not when a hidden layer is read only for the shape it
                # clips with (_own_alpha): nothing of it is drawn
                if _drawn_from_settings(layer.metadata) and self.is_shown(layer):
                    warn_unsupported(layer)
                return None, None, None
            rgba = _crop_to_viewport(solid, self._viewport)
        elif (offset := keyframe_offset(layer)) is not None:
            rgba = move_raster_on_canvas(raster, layer._canvas_size, offset)
            rgba = _crop_to_viewport(rgba, self._viewport)
        elif (matrix := image_material_transform(layer)) is not None:
            rgba = warp_raster_on_canvas(raster, layer._canvas_size, matrix)
            rgba = _crop_to_viewport(rgba, self._viewport)
        else:
            rgba = _place_raster_on_canvas(raster, layer._canvas_size, layer.bbox[:2])
            edge = _edge_effect(layer)
            if edge is not None:
                edge_cover = _edge_cover_on_canvas(raster, layer, edge.width)
                edge_cover = _crop_to_viewport(edge_cover, self._viewport)
            rgba = _crop_to_viewport(rgba, self._viewport)
        color = rgba[..., :3].astype(np.float32, copy=False)
        alpha = rgba[..., 3:4].astype(np.float32, copy=False)
        if raster is not None:
            color = apply_layer_color(layer, color)
        if edge is not None:
            color, alpha = _under_edge(color, alpha, edge_cover, edge.color)
        shape = alpha.copy()  # Leaves: shape == alpha before opacity.
        # The light-table tint goes on nested cel folders only
        # (``_get_group``): CSP does not tint a leaf (#107).
        return color, shape, alpha

    def _get_group(
        self, group, knockout: bool
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recursively composite a child group within this parent's viewport.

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
        if knockout:
            backdrop_color = self._color_0
            backdrop_alpha = self._alpha_0
        else:
            backdrop_color = self._color
            backdrop_alpha = self._alpha

        # Decide isolation up front so we can skip the backdrop entirely in
        # the isolated case. Matches the logic inside composite() around
        # the ``isolated =`` assignment — no behavioural drift.
        child_bm = _blend_mode(group) if _is_group(group) else LayerComposite.NORMAL
        child_isolated = child_bm != LayerComposite.PASS_THROUGH

        color, shape, alpha = composite(
            group,
            color=None if child_isolated else backdrop_color,
            alpha=None if child_isolated else backdrop_alpha,
            viewport=self._viewport,
            layer_filter=self._layer_filter,
            force=self._force,
            as_layer=False,
        )
        # CSP light-table / onion-skin tint for the WHOLE group output when
        # the group itself is marked (``light_table_info``). CSP flattens
        # these folders to a baked tinted raster at PSD export time; we
        # reproduce the same by overriding the composited RGB channels
        # with the tint color, preserving the group's own shape/alpha.
        tint = _onion_skin_tint(group)
        if tint is not None:
            color = np.broadcast_to(
                np.asarray(tint, dtype=np.float32), color.shape
            ).copy()
        return color, shape, alpha

    def _get_mask(self, layer) -> Tuple[np.ndarray, np.ndarray]:
        """(shape_mask, opacity_mask). clip-tools has no raster mask yet, so ones."""
        vw = self._viewport[2] - self._viewport[0]
        vh = self._viewport[3] - self._viewport[1]
        ones = np.ones((vh, vw, 1), dtype=np.float32)
        return ones, ones

    def _own_alpha(self, layer) -> Optional[np.ndarray]:
        """Return the layer's own source alpha (pre-composite) within the
        current viewport, or None if it has no raster.

        Used as the clipping-chain mask source so subsequent clipped
        siblings are masked by this layer's shape, not by the accumulated
        backdrop under it.
        """
        if _is_group(layer):
            return None
        _, _, alpha = self._get_object(layer)
        return alpha

    def _get_const(self, layer) -> Tuple[float, float]:
        """(shape_const=fill_opacity, opacity_const=layer_opacity).

        clip-tools has no fill_opacity concept; return (1.0, layer_opacity).

        We bypass ``ClipLayer.opacity`` (which divides by 256, matching
        CSP's internal 0-256 integer scale) and use /255 effective scale
        here. CSP stores LayerOpacity as 0-256 but when it exports to PSD
        the same byte value shifts semantics to /255. For byte-exact
        parity with psd-tools output we need the same /255 interpretation
        at composite time; the public ``layer.opacity`` property keeps
        /256 for CSP-format fidelity.
        """
        raw = getattr(layer.metadata, "layer_opacity", 256)
        try:
            raw_i = int(raw) if raw is not None else 256
        except (TypeError, ValueError):
            raw_i = 256
        opacity = min(raw_i, 255) / 255.0
        return 1.0, opacity

    # ---- Porter-Duff + blend merge ------------------------------------
    def _apply_source(
        self,
        color: np.ndarray,
        shape: np.ndarray,
        alpha: np.ndarray,
        blend_mode: LayerComposite,
        knockout: bool,
    ) -> None:
        # Fast path: NORMAL + non-knockout handled by a single Cython kernel
        # that fuses shape/alpha/color accumulation into one pass over the
        # viewport, avoiding ~15 numpy temporary arrays per call. Falls
        # through to the full numpy expression below when the compiled
        # module isn't available, when a non-NORMAL blend mode is in
        # play, or when the group is in knockout.
        if (
            _apply_source_normal_fast is not None
            and blend_mode == LayerComposite.NORMAL
            and not knockout
        ):
            _apply_source_normal_fast(
                self._color,
                self._shape_g,
                self._alpha_g,
                self._alpha,
                self._alpha_0,
                color,
                shape,
                alpha,
            )
            return

        self._shape_g = cu.union(self._shape_g, shape)
        if knockout:
            self._alpha_g = (
                (1.0 - shape) * self._alpha_g + (shape - alpha) * self._alpha_0 + alpha
            )
        else:
            self._alpha_g = cu.union(self._alpha_g, alpha)

        alpha_previous = self._alpha
        self._alpha = cu.union(self._alpha_0, self._alpha_g)

        alpha_b = self._alpha_0 if knockout else alpha_previous
        color_b = self._color_0 if knockout else self._color

        blend_fn = BLEND_FUNC.get(blend_mode, normal)
        color_t = (shape - alpha) * alpha_b * color_b + alpha * (
            (1.0 - alpha_b) * color + alpha_b * blend_fn(color_b, color)
        )
        self._color = cu.clip(
            cu.divide(
                (1.0 - shape) * alpha_previous * self._color + color_t,
                self._alpha,
            )
        )

    # ---- Finish -------------------------------------------------------
    def finish(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.color, self.shape, self.alpha

    @property
    def color(self) -> np.ndarray:
        # Adobe "group color correction": undo backdrop contribution.
        # Fast path: the Cython kernel fuses the 5 numpy intermediates
        # (two subtracts, one divide, one multiply, one add + clip) into
        # a single pass, cutting per-call allocation churn. Falls back
        # to the pure-numpy expression when the compiled module is
        # unavailable, keeping ``_finalize_color_fast`` monkey-patchable
        # for the bit-exact regression test.
        if _finalize_color_fast is not None:
            return _finalize_color_fast(
                self._color,
                self._color_0,
                self._alpha_0,
                self._alpha_g,
            )
        return cu.clip(
            self._color
            + (self._color - self._color_0)
            * (cu.divide(self._alpha_0, self._alpha_g) - self._alpha_0)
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


# ``extra`` key of the warning ``warn_unsupported`` logs: ``(layer id, layer
# name, [feature, ...])``, for callers that collect the warnings (#103).
UNSUPPORTED_LOG_KEY = "clip_tools_unsupported_layer"


def _flag_on(meta, attr: str) -> bool:
    value = getattr(meta, attr, None)
    return value is not None and not np.isnan(value) and value != 0


def unsupported_features(layer) -> list:
    """CSP features ``layer`` uses that clip-tools does not draw (#103): layer
    keyframes (#104) other than a move, layer effects (#105) other than a
    leaf's フチ (not drawn on a moved or resized image material, #115), the
    preview colour (#114) and its layer mask's (#156), 3D layers (#116),
    layer masks (#120), adjustment layers (#154) and fill / gradient layers
    (#155). An audio layer's keyframes (#113) change only its sound; a 2D
    camera's (#118) move only its frame, not the drawing."""
    meta = getattr(layer, "metadata", None)
    used = []
    if (
        _flag_on(meta, "timeline_layer_keyframe_enabled")
        and not _flag_on(meta, "audio_layer")
        # bit 1 of LayerType is the layer-mask bit
        and int(getattr(meta, "layer_type", 0) or 0) & ~2 != LayerKind.CAMERA_2D
        and keyframe_offset(layer) is None
    ):
        used.append("layer keyframes")
    if _flag_on(meta, "layer_effect_attached"):
        effects = parse_layer_effect_info(getattr(meta, "layer_effect_info", None))
        if (
            effects is None
            or effects.others
            or (
                effects.edge is not None
                and (_is_group(layer) or image_material_transform(layer) is not None)
            )
        ):
            used.append("layer effects")
    if _flag_on(meta, "use_preview_color_type") or _flag_on(
        meta, "use_preview_mask_color_type"
    ):
        used.append("preview color")
    if getattr(meta, "manager_3d_od", None) is not None:
        used.append("3D layer")
    if _is_adjustment(meta):
        used.append("adjustment layer")
    if getattr(meta, "gradation_fill_info", None) is not None:
        used.append("gradient layer")
    if getattr(meta, "layer_layer_mask_mipmap", None):
        used.append("layer mask")
    return used


def _is_adjustment(meta) -> bool:
    """A colour-correction layer (トーンカーブ etc., #154)."""
    return int(getattr(meta, "layer_type", 0) or 0) & ~2 == LayerKind.FILTER


def _drawn_from_settings(meta) -> bool:
    """CSP draws this layer from its settings and the file holds no image of
    it: a 3D layer from its scene (#116), an adjustment layer by correcting
    what is under it (#154), a fill or gradient layer from its colours (#155).
    clip-tools draws nothing for it."""
    return (
        getattr(meta, "manager_3d_od", None) is not None
        or _is_adjustment(meta)
        or getattr(meta, "gradation_fill_info", None) is not None
    )


def _edge_effect(layer) -> Optional[EdgeEffect]:
    """The フチ (border) effect of leaf ``layer`` when it is on (#105)."""
    meta = layer.metadata
    if not _flag_on(meta, "layer_effect_attached"):
        return None
    effects = parse_layer_effect_info(getattr(meta, "layer_effect_info", None))
    return None if effects is None else effects.edge


# Coverage of CSP's フチ is ``width + reach - distance`` (clipped to 0-1), the
# distance from the nearest drawn pixel. Fitted on CSP's flattened export:
# - older CSP (#105): drawn pixels are alpha >= 0.5 and reach is 1.5, so width
#   3.0 covers 3 px fully and the 4th at half (mean difference 0.40 -> 0.004 /
#   255); only width 3.0 has been checked
# - ``LayerEffectEdgeNewRender`` = 1 (#112): the distance is from the nearest
#   pixel with any alpha, which reaches further the more opaque it is, and the
#   border fades out over 1 / 0.6 px: coverage is
#   ``0.6 * (width + 0.9 + 0.9 * that pixel's alpha - distance)``. Taking the
#   most coverage over all nearby pixels, or ignoring faint ones, fits worse
_EDGE_REACH = 1.5
EDGE_NEW_REACH = 0.9
EDGE_NEW_ALPHA_REACH = 0.9
EDGE_NEW_SLOPE = 0.6


def edge_reach(new_render: bool) -> float:
    """How far past its width a フチ can reach."""
    return EDGE_NEW_REACH + EDGE_NEW_ALPHA_REACH if new_render else _EDGE_REACH


def _edge_coverage(
    alpha: np.ndarray, width: float, new_render: bool = False
) -> np.ndarray:
    """Coverage (0-1) of a フチ of ``width`` px around the drawn pixels of
    ``alpha`` (H, W); 1 on the drawn pixels themselves."""
    inside = alpha > 0 if new_render else alpha >= 0.5
    reach = edge_reach(new_render)
    cover = np.zeros(alpha.shape, dtype=np.float32)
    if not inside.any():
        return cover
    margin = int(np.ceil(width + reach)) + 1
    ys, xs = np.nonzero(inside)
    y0, y1 = max(0, ys.min() - margin), min(alpha.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(alpha.shape[1], xs.max() + margin + 1)
    outside = (~inside[y0:y1, x0:x1]).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    if not new_render:
        cover[y0:y1, x0:x1] = np.clip(width + reach - dist, 0.0, 1.0)
        return cover
    # the labelled transform only finds the nearest drawn pixel: it ignores
    # DIST_MASK_PRECISE, so the distance comes from the call above. Labels
    # number the drawn pixels from 1 in raster order
    _, label = cv2.distanceTransformWithLabels(
        outside, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.concatenate(([0.0], alpha[y0:y1, x0:x1][outside == 0]))[label]
    reach = EDGE_NEW_REACH + EDGE_NEW_ALPHA_REACH * nearest
    cover[y0:y1, x0:x1] = np.clip(EDGE_NEW_SLOPE * (width + reach - dist), 0.0, 1.0)
    cover[y0:y1, x0:x1][outside == 0] = 1.0
    return cover


def _edge_cover_on_canvas(raster: np.ndarray, layer, width: float) -> np.ndarray:
    """フチ coverage of ``raster`` placed on the canvas as (H, W, 1).

    Computed on the whole raster, padded by the border's reach, before it is
    cropped: a border reaches into the canvas (and the viewport) from pixels
    drawn outside them."""
    alpha = raster[..., 3].astype(np.float32)
    if raster.dtype == np.uint8:
        alpha /= 255.0
    new_render = _flag_on(layer.metadata, "layer_effect_edge_new_render")
    pad = int(np.ceil(width + edge_reach(new_render))) + 1
    cover = _edge_coverage(np.pad(alpha, pad), width, new_render)
    x, y = layer.bbox[:2]
    placed = _place_raster_on_canvas(
        np.repeat(cover[..., None], 4, axis=2), layer._canvas_size, (x - pad, y - pad)
    )
    return placed[..., :1]


def _under_edge(color, alpha, cover, edge_color):
    """``color``/``alpha`` drawn over a フチ of ``edge_color`` with ``cover``:
    CSP draws the border under the layer's own pixels."""
    rgb = np.asarray(edge_color, dtype=np.float32)
    edge_alpha = cover * (1.0 - alpha)
    out_alpha = alpha + edge_alpha
    safe = np.where(out_alpha > 0, out_alpha, 1.0)
    out_color = (color * alpha + rgb * edge_alpha) / safe
    return out_color.astype(np.float32), out_alpha.astype(np.float32)


def warn_unsupported(layer) -> None:
    """Log once per layer that ``layer``, which is being composited, uses features
    clip-tools does not draw, so the result may differ from CSP."""
    features = unsupported_features(layer)
    if not features or getattr(layer, "unsupported_warned", False):
        return
    try:
        layer.unsupported_warned = True
    except AttributeError:  # an object that takes no attributes: warn each time
        pass
    name = getattr(layer, "name", None)
    layer_id = getattr(layer, "layer_id", None)
    logger.warning(
        "Layer %r (id %s) uses %s, which clip-tools does not draw; it may differ from CSP",
        name,
        layer_id,
        " and ".join(features),
        extra={UNSUPPORTED_LOG_KEY: (layer_id, name, features)},
    )


def _is_group(layer) -> bool:
    return bool(layer.metadata.layer_folder & LayerFolderBit.IS_FOLDER)


def _layer_clip_flag(layer) -> int:
    """CSP's "下のレイヤーでクリッピング" bit. 0 = normal, 1 = clipped."""
    return int(getattr(layer.metadata, "layer_clip", 0) or 0)


def _blend_mode(layer) -> LayerComposite:
    try:
        return LayerComposite(layer.metadata.layer_composite)
    except (ValueError, TypeError):
        return LayerComposite.NORMAL


def _leaf_raster(layer) -> Optional[np.ndarray]:
    """Return the leaf raster for ``layer`` as a numpy ndarray (RGBA uint8)."""
    entry = layer._raster.get(layer.layer_id)
    if entry is not None and entry.type in ("raster", "vector", "text"):
        return entry.image
    return None


def keyframe_offset(layer) -> Optional[Tuple[float, float]]:
    """Where the layer's keyframes put its image (clip_tools.layer_keyframes);
    None when they do not move it, or it also has a フチ or is a moved or
    resized image material (#115), which are not drawn on a moved layer yet."""
    raster = getattr(layer, "_raster", None)
    entry = raster.get(layer.layer_id) if raster is not None else None
    offset = getattr(entry, "offset", None)
    if (
        offset is None
        or _edge_effect(layer) is not None
        or image_material_transform(layer) is not None
    ):
        return None
    return offset


def image_material_transform(layer) -> Optional[np.ndarray]:
    """The 3 x 3 matrix that places an image material layer's stored image on
    the canvas (#115): its ``ResizableImageInfo`` corners, moved by the
    layer's offset. Maps pixel centres, while the info maps the image's
    corners. None when the image is not moved or resized (it is placed as
    before), or when the info cannot be used: unreadable, collapsed to a line
    or a point, or for an image of another size than the stored one, and for
    the image CSP drew on the canvas, which is already placed (#121)."""
    meta = layer.metadata
    blob = getattr(meta, "resizable_image_info", None)
    if blob is None:
        return None
    entry = layer._raster.get(layer.layer_id)
    if not getattr(entry, "original", False):
        return None  # the image CSP drew is already placed (#121)
    raster = _leaf_raster(layer)
    if raster is None:
        return None
    try:
        info = process_resizable_image_attributes(blob)
    except (ValueError, struct.error):
        return None
    if raster.shape[:2] != (info.original_height, info.original_width):
        return None
    src = np.float32(info.source_coords)
    dst = np.float32(info.polygon_coords)
    if np.allclose(src, dst) or cv2.contourArea(dst) < 1.0:
        return None
    corners = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    to_corner = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    to_canvas = np.array(
        [
            [1, 0, meta.layer_offset_x - 0.5],
            [0, 1, meta.layer_offset_y - 0.5],
            [0, 0, 1],
        ]
    )
    return to_canvas @ corners @ to_corner


def warp_raster_on_canvas(arr: np.ndarray, canvas_size, matrix) -> np.ndarray:
    """Like ``move_raster_on_canvas`` for any 3 x 3 ``matrix`` (scale,
    rotation, perspective): bilinear, on premultiplied colour. Only the part
    of the image that lands on the canvas is converted to float."""
    h_c, w_c = canvas_size
    canvas = np.float32([[0, 0], [w_c, 0], [w_c, h_c], [0, h_c]]).reshape(-1, 1, 2)
    seen = cv2.perspectiveTransform(canvas, np.linalg.inv(matrix)).reshape(-1, 2)
    # One pixel of margin: bilinear reads the neighbours of each edge pixel.
    x0, y0 = np.maximum(np.floor(seen.min(0)).astype(int) - 1, 0)
    x1 = min(int(np.ceil(seen[:, 0].max())) + 2, arr.shape[1])
    y1 = min(int(np.ceil(seen[:, 1].max())) + 2, arr.shape[0])
    if x0 >= x1 or y0 >= y1:
        return np.zeros((h_c, w_c, 4), dtype=np.float32)
    src = arr[y0:y1, x0:x1].astype(np.float32) / 255.0
    src[..., :3] *= src[..., 3:]
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    out = cv2.warpPerspective(
        src,
        matrix @ shift,
        (w_c, h_c),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = out[..., 3:]
    np.divide(out[..., :3], alpha, out=out[..., :3], where=alpha > 0)
    return out


def move_raster_on_canvas(arr: np.ndarray, canvas_size, offset) -> np.ndarray:
    """Like ``_place_raster_on_canvas`` for an RGBA uint8 raster at a
    fractional ``offset``: bilinear, on premultiplied colour (cv2 rounds the
    fraction to 1/32 px). Only the part that lands on the canvas is converted
    to float."""
    h_c, w_c = canvas_size
    tx, ty = offset
    # One pixel of margin: bilinear reads the neighbours of each edge pixel.
    x0, y0 = max(int(np.floor(-tx)) - 1, 0), max(int(np.floor(-ty)) - 1, 0)
    x1 = min(int(np.ceil(w_c - tx)) + 1, arr.shape[1])
    y1 = min(int(np.ceil(h_c - ty)) + 1, arr.shape[0])
    if x0 >= x1 or y0 >= y1:
        return np.zeros((h_c, w_c, 4), dtype=np.float32)
    src = arr[y0:y1, x0:x1].astype(np.float32) / 255.0
    src[..., :3] *= src[..., 3:]
    shift = np.float32([[1, 0, tx + x0], [0, 1, ty + y0]])
    out = cv2.warpAffine(
        src,
        shift,
        (w_c, h_c),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = out[..., 3:]
    # Premultiplied colour is 0 wherever alpha is, so those pixels stay 0.
    np.divide(out[..., :3], alpha, out=out[..., :3], where=alpha > 0)
    return out


def _place_raster_on_canvas(
    arr: np.ndarray,
    canvas_size,
    offset_xy: Tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Convert a uint8 raster to canvas-sized float32 (H, W, 4) in [0, 1],
    placing it at ``offset_xy = (offset_x, offset_y)`` within the canvas.

    Ports the clipping logic from the old ``composit_layers``: when the
    raster extends past a canvas edge (negative offset or image larger
    than remaining space), the overflowing portion is cropped so the
    visible region is placed at the right spot. CSP writes layer images
    larger than the canvas when the painted content extends off-canvas,
    so a top-left-origin paste would wrongly show the off-canvas region.
    """
    arr_f = arr.astype(np.float32)
    if arr.dtype == np.uint8:
        arr_f = arr_f / 255.0
    elif arr_f.max() > 1.0 + 1e-6:
        arr_f = arr_f / 255.0

    # Normalize channel count to RGBA.
    if arr_f.ndim == 2:
        arr_f = np.stack([arr_f, arr_f, arr_f, np.full_like(arr_f, 1.0)], axis=2)
    elif arr_f.shape[2] == 3:
        alpha = np.ones((*arr_f.shape[:2], 1), dtype=np.float32)
        arr_f = np.concatenate([arr_f, alpha], axis=2)

    h_c, w_c = canvas_size
    canvas = np.zeros((h_c, w_c, 4), dtype=np.float32)

    offset_x, offset_y = int(offset_xy[0]), int(offset_xy[1])
    img_h, img_w = arr_f.shape[:2]

    # X clipping — mirror the old composit_layers logic for signed offsets.
    if offset_x < 0:
        src_x0 = -offset_x
        dst_x0 = 0
    else:
        src_x0 = 0
        dst_x0 = offset_x
    src_x1 = min(img_w, src_x0 + (w_c - dst_x0))
    width = src_x1 - src_x0
    if width <= 0:
        return canvas
    dst_x1 = dst_x0 + width

    # Y clipping — same pattern.
    if offset_y < 0:
        src_y0 = -offset_y
        dst_y0 = 0
    else:
        src_y0 = 0
        dst_y0 = offset_y
    src_y1 = min(img_h, src_y0 + (h_c - dst_y0))
    height = src_y1 - src_y0
    if height <= 0:
        return canvas
    dst_y1 = dst_y0 + height

    canvas[dst_y0:dst_y1, dst_x0:dst_x1] = arr_f[src_y0:src_y1, src_x0:src_x1]
    return canvas


def _crop_to_viewport(arr: np.ndarray, viewport: Viewport) -> np.ndarray:
    left, top, right, bottom = viewport
    return arr[top:bottom, left:right]


_CEL_NAME_PREFIX = _re_cel_name_prefix = __import__("re").compile(r"^\d")


def _is_nested_cel_reference(layer) -> bool:
    """A CSP cel ("1", "9", "11a", etc.) nested INSIDE another cel is the
    CSP data shape for a light-table reference — an animation cel that
    displays the content of another cel for tracing. These are the layers
    CSP tints with the onion-skin color.

    Top-level cels (child of a letter group like ``A`` / ``B``) carry
    `light_table_info` too, but as *metadata about their own references*,
    not as content to be tinted. Those render normally.

    Heuristic: this layer is a folder, and both it and its parent have
    cel-style names (match ``_CEL_NAME_PREFIX`` = starts with a digit). A
    raster layer named like a cel inside a cel (a drawing copied in at a low
    opacity to trace over) is part of the cel's own drawing: CSP does not tint
    it (checked against CSP's export, #107).
    """
    if not _is_group(layer):
        return False
    name = getattr(layer, "name", None)
    if not name or not _CEL_NAME_PREFIX.match(name):
        return False
    parent = getattr(layer, "parent", None)
    if parent is None:
        return False
    pname = getattr(parent, "name", None)
    if not pname or not _CEL_NAME_PREFIX.match(pname):
        return False
    return True


def _is_light_table_reference(layer) -> bool:
    """True for a nested cel folder registered to a light table: it carries
    ``light_table_info`` that links to a reference layer. CSP also writes a
    light_table_info record on ordinary cels that are not registered to any
    light table: it then has no ``linklayerid``, so a non-empty blob is not
    enough."""
    lti_bytes = getattr(getattr(layer, "metadata", None), "light_table_info", None)
    if not lti_bytes:
        return False
    info = parse_light_table_info(lti_bytes)
    if info is None or not info.link_layer_id:
        return False
    return _is_nested_cel_reference(layer)


def _clips_by_folder_alpha(compositor, folder) -> bool:
    """Whether the layers clipped onto ``folder`` are masked by its
    composited alpha. Only the shape checked against CSP's export (#107): a
    NORMAL, fully opaque folder. A light-table reference cel is shown apart
    from the drawing and CSP draws nothing clipped onto it. Otherwise the
    clipped layers are dropped, as before."""
    return (
        _blend_mode(folder) == LayerComposite.NORMAL
        and compositor._get_const(folder) == (1.0, 1.0)
        and not _is_light_table_reference(folder)
    )


def _onion_skin_tint(layer) -> Optional[Tuple[float, float, float]]:
    """Return the CSP onion-skin/light-table tint color for ``layer`` as
    float32 RGB (0..1), or ``None`` if no tint applies.

    Preconditions:
    - layer carries ``light_table_info`` metadata (CSP's marker for the
      light-table / onion-skin feature) that links to a reference layer
      (non-empty ``link_layer_id``)
    - the canvas has ``OnionSkinUseColor=1`` (feature left on by the user)
    - layer is a *nested cel reference* (see ``_is_nested_cel_reference``):
      a cel folder whose parent is also a cel. Top-level cels carry
      ``light_table_info`` too, but as config about their own references
      rather than content to be tinted — CSP does not tint those.

    The color is the canvas-level ``OnionSkinBehindColor*`` triple;
    Front/Behind differentiation would require timeline state clip-tools
    doesn't carry yet, so Behind — the color CSP shows for previous-frame
    references and the only one the Issue #61 regression exercises — is
    used as the default (Issue #61 Phase A).
    """
    if not _is_light_table_reference(layer):
        return None
    canvas = getattr(layer, "_canvas_record", None)
    if canvas is None:
        return None
    if int(getattr(canvas, "onion_skin_use_color", 0) or 0) != 1:
        return None
    rgb = getattr(canvas, "onion_skin_behind_color", None)
    if not rgb or len(rgb) != 3:
        return None
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def layer_color_rgb(
    layer,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """CSP "layer color" (レイヤーカラー) of a painted layer, or ``None``.

    ``draw_color_enable == 1`` on a layer that is NOT the paper layer
    (``special_render_type != 20``) means the layer-color toggle is on. CSP
    then displays (and bakes into PSD export) the layer's pixels remapped
    between ``draw_color_main_*`` (dark side) and ``draw_color_sub_*`` (light
    side); alpha is kept. Returns ``(main_rgb, sub_rgb)`` in 0..1. A missing
    sub color defaults to white.

    Callers must only use this on layers that carry pixels: CSP also writes
    ``draw_color_enable`` on pixel-less layers to remember a paint color
    (see ``_solid_fill_rgba``), which has no visible effect.
    """
    meta = getattr(layer, "metadata", None)
    if meta is None:
        return None
    if float(getattr(meta, "draw_color_enable", None) or 0.0) != 1.0:
        return None
    if float(getattr(meta, "special_render_type", None) or 0.0) == 20.0:
        return None
    scale = 1.0 / (2**32 - 1)

    def rgb(prefix: str, default: float) -> Tuple[float, float, float]:
        vals = [getattr(meta, prefix + c, None) for c in ("red", "green", "blue")]
        if any(v is None for v in vals):
            return (default, default, default)
        return (scale * float(vals[0]), scale * float(vals[1]), scale * float(vals[2]))

    return rgb("draw_color_main_", 0.0), rgb("draw_color_sub_", 1.0)


def apply_layer_color(layer, color: np.ndarray) -> np.ndarray:
    """Remap a leaf's RGB (0..1) to its CSP layer color, if one is set.

    Each pixel's luminance (RGB mean) picks a point between the layer
    color's main (luminance 0) and sub (luminance 1) colors, so black ink
    becomes the main color and white stays the sub color.
    """
    lc = layer_color_rgb(layer)
    if lc is None:
        return color
    main, sub = lc
    lum = color.mean(axis=-1, keepdims=True)
    main_a = np.asarray(main, dtype=np.float32)
    sub_a = np.asarray(sub, dtype=np.float32)
    return (main_a * (1.0 - lum) + sub_a * lum).astype(np.float32)


def _solid_fill_rgba(layer) -> Optional[np.ndarray]:
    """Return canvas-sized float32 RGBA for a CSP paper ("用紙") solid-fill layer.

    CSP's paper layer has no raster entry; its content is a flat color
    stored in draw_color_main_red/green/blue scaled by 2**32-1.

    ``draw_color_enable == 1.0`` alone is NOT sufficient — a cel shading
    layer like ``水`` / ``ピンク`` also carries its selected paint color
    in the same fields even when it has no painted raster. For those, the
    intent is "this layer would paint in this color if you drew on it,"
    not "this layer fills the canvas with this color." Treating them as
    solid fills makes clip-tools paint the whole canvas with their saved
    color, which then overrides sibling layers (e.g., ``paper_yellow``
    under GSA — kakidashi-kun #89).

    The distinguishing marker is ``special_render_type == 20``, which CSP
    sets on the paper-layer type (observed on top-level ``用紙``). Regular
    pixel layers leave that field unset.
    """
    meta = layer.metadata
    if float(getattr(meta, "draw_color_enable", 0.0) or 0.0) != 1.0:
        return None
    if float(getattr(meta, "special_render_type", 0.0) or 0.0) != 20.0:
        return None
    scale = 1.0 / (2**32 - 1)
    r = scale * float(meta.draw_color_main_red or 0.0)
    g = scale * float(meta.draw_color_main_green or 0.0)
    b = scale * float(meta.draw_color_main_blue or 0.0)
    h, w = layer._canvas_size
    rgba = np.empty((h, w, 4), dtype=np.float32)
    rgba[..., 0] = r
    rgba[..., 1] = g
    rgba[..., 2] = b
    rgba[..., 3] = 1.0
    return rgba
