"""CSP features clip-tools does not draw, and the warning when a composited
layer uses one (#103).

Every feature is in ``_CHECKS``: its name (``Feature``), how to tell a layer
uses it, and whether CSP draws such a layer from its settings alone, the file
holding no image of it. To add one, add a ``Feature`` and its check here.

The compositor calls ``warn_unsupported`` for each layer it draws. A caller
collects the warnings with ``collect_unsupported``.
"""

from __future__ import annotations

import enum
import logging
import threading
from contextlib import contextmanager
from typing import Callable, Iterator, List, NamedTuple, Optional, Tuple

from clip_tools.composite.leaf import (
    flag_on,
    folder_mask,
    image_material_transform,
    is_group,
    keyframe_pose,
    leaf_hsl,
    leaf_mask,
)
from clip_tools.composite.edge import folder_edge
from clip_tools.constants import LayerKind, LayerVisibilityBit
from clip_tools.structs.blob_parsers import parse_layer_effect_info

logger = logging.getLogger(__name__)


class Feature(str, enum.Enum):
    """A CSP feature clip-tools does not draw. The value is the name in the
    warning, which callers may show in their own words."""

    LAYER_KEYFRAMES = "layer keyframes"  # #104
    LAYER_EFFECTS = "layer effects"  # #105
    PREVIEW_COLOR = "preview color"  # #114, its layer mask's #156
    LAYER_3D = "3D layer"  # #116
    ADJUSTMENT_LAYER = "adjustment layer"  # #154
    GRADIENT_LAYER = "gradient layer"  # #155
    LAYER_MASK = "layer mask"  # #120

    def __str__(self) -> str:
        return self.value


def _layer_kind(meta) -> int:
    # bit 1 of LayerType is the layer-mask bit
    return int(getattr(meta, "layer_type", 0) or 0) & ~2


def _uses_keyframes(layer) -> bool:
    """Layer keyframes that are not drawn (clip_tools.layer_keyframes): the
    layer has no pose at the frame drawn. An audio layer's keyframes (#113)
    change only its sound; a 2D camera's (#118) move only its frame, not the
    drawing, unless it is inside another camera's folder and applies its
    transform (clip_tools.layer_keyframes.CameraView)."""
    meta = getattr(layer, "metadata", None)
    return (
        flag_on(meta, "timeline_layer_keyframe_enabled")
        and not flag_on(meta, "audio_layer")
        and (
            _layer_kind(meta) != LayerKind.CAMERA_2D
            or (flag_on(meta, "camera_2d_apply_transform") and _in_a_camera(layer))
        )
        and keyframe_pose(layer) is None
    )


def _in_a_camera(layer) -> bool:
    folder = getattr(layer, "parent", None)
    while folder is not None:
        if _layer_kind(getattr(folder, "metadata", None)) == LayerKind.CAMERA_2D:
            return True
        folder = getattr(folder, "parent", None)
    return False


def _uses_effects(layer) -> bool:
    """Layer effects other than a フチ, which is drawn on a leaf (#105) and on
    a folder merged as one image (#262), but not on a moved or resized image
    material (#115) nor on a pass-through folder or one its keyframes move."""
    meta = getattr(layer, "metadata", None)
    if not flag_on(meta, "layer_effect_attached"):
        return False
    effects = parse_layer_effect_info(getattr(meta, "layer_effect_info", None))
    return (
        effects is None
        or bool(effects.others)
        or (
            effects.edge is not None
            and (
                folder_edge(layer) is None
                if is_group(layer)
                else image_material_transform(layer) is not None
            )
        )
    )


def _uses_preview_color(layer) -> bool:
    meta = getattr(layer, "metadata", None)
    return flag_on(meta, "use_preview_color_type") or flag_on(
        meta, "use_preview_mask_color_type"
    )


def _is_3d(layer) -> bool:
    return getattr(getattr(layer, "metadata", None), "manager_3d_od", None) is not None


def _is_adjustment(layer) -> bool:
    """A colour-correction layer (トーンカーブ etc.), but an HSL one clipped
    onto the layer below (clip_tools.adjustment_layers): the compositor draws
    that in a clipping chain, and warns itself when it cannot."""
    return (
        _layer_kind(getattr(layer, "metadata", None)) == LayerKind.FILTER
        and leaf_hsl(layer) is None
    )


def _entry(layer):
    raster = getattr(layer, "_raster", None)
    return None if raster is None else raster.get(getattr(layer, "layer_id", None))


def _is_gradient(layer) -> bool:
    """A gradient or fill layer that clip_tools.gradient_render did not draw."""
    meta = getattr(layer, "metadata", None)
    return getattr(meta, "gradation_fill_info", None) is not None and (
        getattr(_entry(layer), "type", None) != "gradient"
    )


def _has_mask(layer) -> bool:
    """A layer mask that is on and not drawn: one that could not be read or
    placed (clip_tools.layer_masks), or one the compositor leaves out
    (leaf_mask, folder_mask)."""
    meta = getattr(layer, "metadata", None)
    return (
        bool(getattr(meta, "layer_layer_mask_mipmap", None))
        and bool(
            int(getattr(meta, "layer_visibility", 0) or 0) & LayerVisibilityBit.MASK_ON
        )
        and (folder_mask(layer) if is_group(layer) else leaf_mask(layer)) is None
    )


class _Check(NamedTuple):
    feature: Feature
    used_by: Callable[[object], bool]
    # CSP draws the layer from its settings: a 3D layer from its scene, an
    # adjustment layer by correcting what is under it, a fill or gradient
    # layer from its colours. clip-tools draws nothing for it.
    drawn_from_settings: bool = False


# In the order the features are named in a warning
_CHECKS = (
    _Check(Feature.LAYER_KEYFRAMES, _uses_keyframes),
    _Check(Feature.LAYER_EFFECTS, _uses_effects),
    _Check(Feature.PREVIEW_COLOR, _uses_preview_color),
    _Check(Feature.LAYER_3D, _is_3d, drawn_from_settings=True),
    _Check(Feature.ADJUSTMENT_LAYER, _is_adjustment, drawn_from_settings=True),
    _Check(Feature.GRADIENT_LAYER, _is_gradient, drawn_from_settings=True),
    _Check(Feature.LAYER_MASK, _has_mask),
)


def unsupported_features(layer) -> List[Feature]:
    """The features ``layer`` uses that clip-tools does not draw."""
    return [c.feature for c in _CHECKS if c.used_by(layer)]


def drawn_from_settings(layer) -> bool:
    """CSP draws ``layer`` from its settings and the file holds no image of it."""
    return any(c.drawn_from_settings and c.used_by(layer) for c in _CHECKS)


class UnsupportedLayer(NamedTuple):
    """A composited layer that uses features clip-tools does not draw."""

    layer_id: Optional[int]
    name: Optional[str]
    features: List[Feature]


# ``extra`` key of the warning ``warn_unsupported`` logs; the value is an
# ``UnsupportedLayer``. ``collect_unsupported`` reads it.
UNSUPPORTED_LOG_KEY = "clip_tools_unsupported_layer"


_WARNED_LOCK = threading.Lock()


def warn_unsupported(layer, also: Tuple[Feature, ...] = ()) -> None:
    """Log that ``layer``, which is being composited, uses features clip-tools
    does not draw, so the result may differ from CSP: once per layer, and again
    when a feature not yet logged for it comes up. ``also``: the features the
    compositor knows it could not draw here, beside those."""
    features = unsupported_features(layer)
    features += [f for f in also if f not in features]
    if not features:
        return
    # Several threads may be drawing the layer: one of them warns
    with _WARNED_LOCK:
        warned = getattr(layer, "unsupported_warned", ())
        if set(features) <= set(warned):
            return
        try:
            layer.unsupported_warned = tuple(warned) + tuple(
                f for f in features if f not in warned
            )
        except AttributeError:  # an object that takes no attributes: warn each time
            pass
    found = UnsupportedLayer(
        getattr(layer, "layer_id", None), getattr(layer, "name", None), features
    )
    logger.warning(
        "Layer %r (id %s) uses %s, which clip-tools does not draw; it may differ from CSP",
        found.name,
        found.layer_id,
        " and ".join(features),
        extra={UNSUPPORTED_LOG_KEY: found},
    )


class _Collector(logging.Handler):
    def __init__(self, found: List[UnsupportedLayer]):
        super().__init__(logging.WARNING)
        self.found = found
        self.seen: dict = {}

    def emit(self, record: logging.LogRecord) -> None:
        item = getattr(record, UNSUPPORTED_LOG_KEY, None)
        if item is None:
            return
        # the same layer composited again (another row, or the file opened
        # again) is listed once, with every feature logged for it
        key = (
            item.layer_id
            if item.layer_id is not None
            else (item.name, tuple(item.features))
        )
        listed = self.seen.get(key)
        if listed is None:
            self.seen[key] = item
            self.found.append(item)
        else:
            listed.features.extend(f for f in item.features if f not in listed.features)


@contextmanager
def collect_unsupported() -> Iterator[List[UnsupportedLayer]]:
    """The layers warned about in this process while in the block, each once,
    in the order they were composited."""
    found: List[UnsupportedLayer] = []
    handler = _Collector(found)
    logger.addHandler(handler)
    try:
        yield found
    finally:
        logger.removeHandler(handler)
