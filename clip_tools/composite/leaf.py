"""What a leaf layer holds and where its image goes on the canvas.

Shared by the compositor, which draws the layer, and by
``clip_tools.composite.unsupported``, which tells what of it cannot be drawn.
"""

from __future__ import annotations

import struct
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from clip_tools.constants import LayerComposite, LayerFolderBit, LayerVisibilityBit
from clip_tools.structs.blob_parsers import EdgeEffect, parse_layer_effect_info
from clip_tools.structs.resizable_image_attributes import (
    process_resizable_image_attributes,
)
from clip_tools.types import LayerEntry, drawn_box


def flag_on(meta, attr: str) -> bool:
    value = getattr(meta, attr, None)
    return value is not None and not np.isnan(value) and value != 0


def is_group(layer) -> bool:
    return bool(layer.metadata.layer_folder & LayerFolderBit.IS_FOLDER)


def leaf_raster(layer) -> Optional[np.ndarray]:
    """Return the leaf raster for ``layer`` as a numpy ndarray (RGBA uint8)."""
    entry = layer._raster.get(layer.layer_id)
    if entry is not None and entry.type in ("raster", "vector", "text", "gradient"):
        return entry.image
    return None


def leaf_hsl(layer) -> Optional[Tuple[int, int, int]]:
    """The (hue, saturation, lightness) of an HSL correction layer
    (clip_tools.adjustment_layers); None for any other layer, and for one
    whose mask is on but not drawn (``leaf_mask``)."""
    raster = getattr(layer, "_raster", None)
    entry = raster.get(layer.layer_id) if raster is not None else None
    if getattr(entry, "type", None) != "adjustment":
        return None
    meta = getattr(layer, "metadata", None)
    mask_on = (
        int(getattr(meta, "layer_visibility", 0) or 0) & LayerVisibilityBit.MASK_ON
    )
    if (
        mask_on
        and getattr(meta, "layer_layer_mask_mipmap", None)
        and leaf_mask(layer) is None
    ):
        return None
    return entry.hsl


def leaf_mask(layer) -> Optional[np.ndarray]:
    """The leaf's layer mask on the canvas (uint8, 255 shows) while it is on
    (clip_tools.layer_masks, #221). It hides the layer's フチ too, the フチ
    drawn around the unmasked shape (compared with CSP's export, #241). None
    when it has none, for a folder (``folder_mask``), and when the layer's
    image is moved: by keyframes, or as an image material. These were not
    compared with CSP: the mask stays where it is while the image moves."""
    raster = getattr(layer, "_raster", None)
    entry = raster.get(layer.layer_id) if raster is not None else None
    mask = getattr(entry, "mask", None)
    if (
        mask is None
        or is_group(layer)
        or (
            keyframe_matrix(layer) is not None
            or entry.original
            or image_material_transform(layer) is not None
        )
    ):
        return None
    return mask


def folder_mask(folder) -> Optional[np.ndarray]:
    """The folder's layer mask on the canvas (uint8, 255 shows) while it is
    on (#273): it hides what the folder's layers drew. Only on a folder
    merged as one image (not pass-through), with no フチ and not moved by
    keyframes, the form compared with CSP; None otherwise, and without one."""
    raster = getattr(folder, "_raster", None)
    entry = raster.get(folder.layer_id) if raster is not None else None
    mask = getattr(entry, "mask", None)
    meta = folder.metadata
    if (
        mask is None
        or int(getattr(meta, "layer_composite", 0) or 0) == LayerComposite.PASS_THROUGH
        or keyframe_matrix(folder) is not None
        or edge_effect(folder) is not None
    ):
        return None
    return mask


def leaf_drawn_box(layer) -> Optional[Tuple[int, int, int, int]]:
    """Where in its raster (``leaf_raster``) the leaf draws: ``drawn_box``,
    kept with a parsed layer image."""
    entry = layer._raster.get(layer.layer_id)
    if isinstance(entry, LayerEntry):
        return entry.drawn_box
    return drawn_box(entry.image)


def edge_effect(layer) -> Optional[EdgeEffect]:
    """The フチ (border) effect of leaf ``layer`` when it is on (#105)."""
    meta = layer.metadata
    if not flag_on(meta, "layer_effect_attached"):
        return None
    effects = parse_layer_effect_info(getattr(meta, "layer_effect_info", None))
    return None if effects is None else effects.edge


# {layer_id: Pose} of the frame ``drawn_with_poses`` draws at, in this thread
# (a new thread starts without one); None: the layers' own ``_pose``.
_DRAWN_POSES: ContextVar[Optional[dict]] = ContextVar("drawn_poses", default=None)


@contextmanager
def drawn_with_poses(poses: dict) -> Iterator[None]:
    """Composite with ``poses`` in the block, in this thread only: the layers
    are not touched, so other threads may draw the same image at another
    frame (#266)."""
    token = _DRAWN_POSES.set(poses)
    try:
        yield
    finally:
        _DRAWN_POSES.reset(token)


def keyframe_pose(layer):
    """The layer's pose at the frame drawn (``clip_tools.layer_keyframes``);
    None when its keyframes are not drawn: it has none that change how it is
    drawn, they were not read, or they move a leaf that is not a raster
    image, has a フチ, or is a moved or resized image material (#115). A
    folder is moved as one image, a pass-through folder too (its layers
    composited on their own, then put over the backdrop)."""
    poses = _DRAWN_POSES.get()
    pose = getattr(layer, "_pose", None) if poses is None else poses.get(layer.layer_id)
    if pose is None or pose.matrix is None or is_group(layer):
        return pose
    entry = layer._raster.get(layer.layer_id)
    if (
        entry is None
        or entry.type != "raster"
        or entry.image.dtype != np.uint8
        or entry.image.shape[2:] != (4,)
        or edge_effect(layer) is not None
        or image_material_transform(layer) is not None
    ):
        return None
    return pose


def keyframe_matrix(layer) -> Optional[np.ndarray]:
    """``keyframe_pose(layer).matrix``: how the keyframes move the layer."""
    pose = keyframe_pose(layer)
    return None if pose is None else pose.matrix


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
    raster = leaf_raster(layer)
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


def _half_pixel_index(n: int, shift: float, centre: float) -> np.ndarray:
    """The source index of each of ``n`` canvas pixels on one axis, for an
    image moved by ``shift`` (a whole or half number of pixels)."""
    canvas = np.arange(n)
    if shift == np.floor(shift):
        return canvas - int(shift)
    # Moved forwards, CSP rounds the move up. Moved backwards, it rounds it
    # down before the centre and up from the first pixel whose centre is at
    # or past it, so one source pixel is drawn twice (#293). Checked on images
    # of odd and of even size.
    up = int(np.ceil(shift))
    if shift > 0:
        return canvas - up
    return canvas - np.where(canvas + 0.5 >= centre, up, up - 1)


def image_material_half_pixel(layer) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """For an image material moved by a half pixel (not resized or turned):
    the source column of each canvas column and the source row of each
    canvas row, as CSP places it (#293). CSP draws it without blending:
    checked against its export over 11 moves of either sign on either axis,
    all on layers with no offset of their own and with the pivot in the
    material's middle. The centre is where the middle lands
    (ResizableImageInfo's offset). None for any other image material, placed
    by ``image_material_transform``."""
    meta = layer.metadata
    if meta.layer_offset_x or meta.layer_offset_y:
        return None  # not checked against CSP
    matrix = image_material_transform(layer)
    if matrix is None or not np.allclose(matrix[:2, :2], np.eye(2), rtol=0, atol=1e-9):
        return None
    twice = matrix[:2, 2] * 2
    if not np.allclose(twice, np.round(twice), rtol=0, atol=1e-9):
        return None
    shifts = np.round(twice) / 2
    if np.all(shifts == np.floor(shifts)):
        return None
    info = process_resizable_image_attributes(meta.resizable_image_info)
    middle = (info.original_width / 2, info.original_height / 2)
    if not np.allclose((info.origin_x, info.origin_y), middle, rtol=0, atol=1e-6):
        return None  # a moved pivot: not checked against CSP
    # The centre on the half-pixel grid, as the move is
    centre = np.round(np.array([info.offset_x, info.offset_y]) * 2) / 2
    h_c, w_c = layer._canvas_size
    return (
        _half_pixel_index(w_c, shifts[0], centre[0]),
        _half_pixel_index(h_c, shifts[1], centre[1]),
    )
