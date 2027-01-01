"""Put a layer's raster on the canvas: at an integer offset, a fractional
offset, or through a 3 x 3 transform, and crop to the viewport."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

Viewport = Tuple[int, int, int, int]  # (left, top, right, bottom)


def mip_levels(matrix) -> int:
    """How many times ``warp_raster_on_canvas`` halves the image (2 x 2 box
    average) before placing it bilinearly, as from a mipmap:
    ``floor(log2(1 / scale))``, ``scale`` that of the axis shrunk least
    (the larger singular value), so no axis is averaged below the size it
    is drawn at. A photo material placed at about 0.24x drew
    blurrier and lighter in its dark detail than CSP's export when placed
    bilinearly from full size; halving it first put its mean difference
    from CSP at 0.18 against 0.26 (an area average to the final size: 0.20,
    bicubic: 0.29, blending the two nearest levels: 0.22)."""
    scale = float(np.linalg.svd(np.asarray(matrix, dtype=np.float64)[:2, :2])[1][0])
    if scale <= 0.0 or scale > 0.5:
        return 0
    return int(np.floor(np.log2(1.0 / scale)))


def warp_raster_on_canvas(
    arr: np.ndarray, canvas_size, matrix, mipmap: bool = False
) -> np.ndarray:
    """Like ``move_raster_on_canvas`` for any 3 x 3 ``matrix`` (scale,
    rotation, perspective): bilinear, on premultiplied colour. With
    ``mipmap`` (image material layers, the only place it was measured), from
    a halved image when it shrinks to half or less (``mip_levels``). Only
    the part of the image that lands on the canvas is converted to float."""
    h_c, w_c = canvas_size
    canvas = np.float32([[0, 0], [w_c, 0], [w_c, h_c], [0, h_c]]).reshape(-1, 1, 2)
    seen = cv2.perspectiveTransform(canvas, np.linalg.inv(matrix)).reshape(-1, 2)
    # One pixel of margin: bilinear reads the neighbours of each edge pixel.
    x0, y0 = np.maximum(np.floor(seen.min(0)).astype(int) - 1, 0)
    x1 = min(int(np.ceil(seen[:, 0].max())) + 2, arr.shape[1])
    y1 = min(int(np.ceil(seen[:, 1].max())) + 2, arr.shape[0])
    if x0 >= x1 or y0 >= y1:
        return np.zeros((h_c, w_c, 4), dtype=np.float32)
    levels = mip_levels(matrix) if mipmap else 0
    # The halved texels keep the image's own 2^n grid.
    x0 -= x0 % (1 << levels)
    y0 -= y0 % (1 << levels)
    src = arr[y0:y1, x0:x1].astype(np.float32) / 255.0
    src[..., :3] *= src[..., 3:]
    shift = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    if levels:
        h, w = src.shape[:2]
        for _ in range(levels):
            src = cv2.resize(
                src,
                (max(1, src.shape[1] // 2), max(1, src.shape[0] // 2)),
                interpolation=cv2.INTER_AREA,
            )
        fx, fy = w / src.shape[1], h / src.shape[0]
        # Texel centres: full-size x = (halved x + 0.5) × f − 0.5.
        shift = shift @ np.array(
            [[fx, 0, 0.5 * fx - 0.5], [0, fy, 0.5 * fy - 0.5], [0, 0, 1]],
            dtype=np.float64,
        )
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


def index_raster_on_canvas(arr: np.ndarray, columns, rows) -> np.ndarray:
    """An RGBA uint8 raster on the canvas, each canvas pixel taken from the
    raster's pixel at ``(rows[y], columns[x])`` (transparent where that is
    off the raster), as float32 in [0, 1]."""
    columns, rows = np.asarray(columns), np.asarray(rows)
    out = np.zeros((len(rows), len(columns), 4), dtype=np.float32)
    x_in = (columns >= 0) & (columns < arr.shape[1])
    y_in = (rows >= 0) & (rows < arr.shape[0])
    if x_in.any() and y_in.any():
        picked = arr[np.ix_(rows[y_in], columns[x_in])]
        out[np.ix_(y_in, x_in)] = picked.astype(np.float32) / 255.0
    return out


def move_raster_on_canvas(arr: np.ndarray, canvas_size, offset) -> np.ndarray:
    """Like ``place_raster_on_canvas`` for an RGBA uint8 raster at a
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


def place_raster_through(arr: np.ndarray, canvas_size, matrix) -> np.ndarray:
    """``arr`` (RGBA uint8) put on the canvas through the 3 x 3 ``matrix`` on
    pixel indices: ``move_raster_on_canvas`` when it only moves, else
    ``warp_raster_on_canvas``."""
    if np.array_equal(matrix[:2, :2], np.eye(2)) and not matrix[2, :2].any():
        return move_raster_on_canvas(arr, canvas_size, (matrix[0, 2], matrix[1, 2]))
    return warp_raster_on_canvas(arr, canvas_size, matrix)


def warp_composite(color, shape, alpha, matrix, size):
    """A composited (color, shape, alpha) put through the 3 x 3 ``matrix`` on
    pixel indices onto an image of ``size`` (H, W): bilinear, on
    premultiplied colour."""
    h, w = size
    flags = dict(
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    planes = np.concatenate([color * alpha, alpha], axis=2).astype(np.float32)
    planes = cv2.warpPerspective(planes, matrix, (w, h), **flags)
    shape = cv2.warpPerspective(shape[..., 0], matrix, (w, h), **flags)[..., None]
    alpha = planes[..., 3:]
    color = planes[..., :3]
    np.divide(color, alpha, out=color, where=alpha > 0)
    return color, shape, alpha


def place_raster_on_canvas(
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


def crop_to_viewport(arr: np.ndarray, viewport: Viewport) -> np.ndarray:
    """The viewport's part of a canvas-sized ``arr``; transparent (0) where
    the viewport reaches past the canvas (a folder moved by its keyframes is
    composited over the part of its own canvas that lands on the viewport)."""
    left, top, right, bottom = viewport
    h, w = arr.shape[:2]
    if left >= 0 and top >= 0 and right <= w and bottom <= h:
        return arr[top:bottom, left:right]
    out = np.zeros((bottom - top, right - left, *arr.shape[2:]), dtype=arr.dtype)
    x0, y0, x1, y1 = max(left, 0), max(top, 0), min(right, w), min(bottom, h)
    if x0 < x1 and y0 < y1:
        out[y0 - top : y1 - top, x0 - left : x1 - left] = arr[y0:y1, x0:x1]
    return out


def translate(x: float, y: float) -> np.ndarray:
    """A 3 x 3 matrix moving pixel indices by (``x``, ``y``)."""
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def linear_scale(matrix: np.ndarray) -> float:
    """How much ``matrix`` (3 x 3) enlarges lengths: the square root of its
    area scale, so a stretch along one axis counts by its mean."""
    return float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))
