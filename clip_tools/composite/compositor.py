"""Compositor engine — port of ``psd_tools.composite.composite``.

Produces ``(color, shape, alpha)`` float32 triples using the full PDF 1.7
§11.4 group compositing model (shape vs alpha distinction, pass-through
vs isolated groups, knockout, Porter-Duff over, backdrop-aware color).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional, Tuple

import numpy as np
from PIL import Image

from clip_tools._extensions import missing_extension_message
from clip_tools.composite import utils as cu
from clip_tools.composite.blend import BLEND_FUNC, normal
from clip_tools.composite.edge import edge_cover_on_canvas, under_edge
from clip_tools.composite.layer_color import (
    apply_layer_color,
    is_light_table_reference,
    onion_skin_tint,
    solid_fill_rgba,
)
from clip_tools.composite.leaf import (
    edge_effect,
    flag_on,
    image_material_transform,
    is_group,
    keyframe_offset,
    leaf_raster,
)
from clip_tools.composite.placement import (
    Viewport,
    crop_to_viewport,
    move_raster_on_canvas,
    place_raster_on_canvas,
    warp_raster_on_canvas,
)
from clip_tools.composite.unsupported import drawn_from_settings, warn_unsupported
from clip_tools.constants import LayerComposite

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
    )
    target = group._children if (is_group(group) and not as_layer) else [group]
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
            if is_group(layer) and not _clips_by_folder_alpha(compositor, layer):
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

        if is_group(layer):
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
            or (is_group(base) and not _clips_by_folder_alpha(self, base))
            or not self.is_shown(base)
            or _blend_mode(base) != LayerComposite.NORMAL
            or self._get_const(base)[1] < 1.0
            or any(
                is_group(c) or _blend_mode(c) != LayerComposite.NORMAL for c in shown
            )
        ):
            return False
        if is_group(base):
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
        meta = getattr(layer, "metadata", None)
        # A selection layer keeps a saved selection: CSP tints it on screen
        # but never exports it, even when shown (#150).
        if flag_on(meta, "select_area_layer_info"):
            return False
        # Nor a layer whose output attribute (出力属性) has bit 0 set (#189).
        if flag_on(meta, "output_attribute") and int(meta.output_attribute) & 1:
            return False
        return bool(getattr(layer, "visible", True) or self._force)

    # ---- Source extraction --------------------------------------------
    def _get_object(
        self, layer
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Produce (color, shape, alpha) from a leaf layer."""
        raster = leaf_raster(layer)
        edge = edge_cover = None
        if raster is None:
            # Fall back to solid-color fill layers (CSP's "用紙" / paper layer
            # exposed via draw_color_enable / draw_color_main_* fields).
            solid = solid_fill_rgba(layer)
            if solid is None:
                # Not when a hidden layer is read only for the shape it
                # clips with (_own_alpha): nothing of it is drawn
                if drawn_from_settings(layer) and self.is_shown(layer):
                    warn_unsupported(layer)
                return None, None, None
            rgba = crop_to_viewport(solid, self._viewport)
        elif (offset := keyframe_offset(layer)) is not None:
            rgba = move_raster_on_canvas(raster, layer._canvas_size, offset)
            rgba = crop_to_viewport(rgba, self._viewport)
        elif (matrix := image_material_transform(layer)) is not None:
            rgba = warp_raster_on_canvas(raster, layer._canvas_size, matrix)
            rgba = crop_to_viewport(rgba, self._viewport)
        else:
            rgba = place_raster_on_canvas(raster, layer._canvas_size, layer.bbox[:2])
            edge = edge_effect(layer)
            if edge is not None:
                edge_cover = edge_cover_on_canvas(raster, layer, edge.width)
                edge_cover = crop_to_viewport(edge_cover, self._viewport)
            rgba = crop_to_viewport(rgba, self._viewport)
        color = rgba[..., :3].astype(np.float32, copy=False)
        alpha = rgba[..., 3:4].astype(np.float32, copy=False)
        if raster is not None:
            color = apply_layer_color(layer, color)
        if edge is not None:
            color, alpha = under_edge(color, alpha, edge_cover, edge.color)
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
        child_bm = _blend_mode(group) if is_group(group) else LayerComposite.NORMAL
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
        tint = onion_skin_tint(group)
        if tint is not None:
            color = np.broadcast_to(
                np.asarray(tint, dtype=np.float32), color.shape
            ).copy()
        elif child_isolated:
            # A folder's layer color recolours everything drawn in it, as a
            # leaf's does its own pixels (checked against CSP flatten export).
            # A pass-through folder's colour also holds its backdrop, so it
            # is left alone (no sample yet).
            color = apply_layer_color(group, color)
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
        if is_group(layer):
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


def _layer_clip_flag(layer) -> int:
    """CSP's "下のレイヤーでクリッピング" bit. 0 = normal, 1 = clipped."""
    return int(getattr(layer.metadata, "layer_clip", 0) or 0)


def _blend_mode(layer) -> LayerComposite:
    try:
        return LayerComposite(layer.metadata.layer_composite)
    except (ValueError, TypeError):
        return LayerComposite.NORMAL


def _clips_by_folder_alpha(compositor, folder) -> bool:
    """Whether the layers clipped onto ``folder`` are masked by its
    composited alpha. Only the shape checked against CSP's export (#107): a
    NORMAL, fully opaque folder. A light-table reference cel is shown apart
    from the drawing and CSP draws nothing clipped onto it. Otherwise the
    clipped layers are dropped, as before."""
    return (
        _blend_mode(folder) == LayerComposite.NORMAL
        and compositor._get_const(folder) == (1.0, 1.0)
        and not is_light_table_reference(folder)
    )
