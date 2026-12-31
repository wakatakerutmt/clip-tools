"""Image material layers placed by their ``ResizableImageInfo`` (#115).

CSP stores an image material's own image; the info says where its corners go
on the canvas, and the layer's offset moves it further. Until #115 the
compositor put the stored image at the canvas' top-left.
"""

from __future__ import annotations

import struct
import types

import cv2
import numpy as np
import pytest
from test_layer_effect_edge import effect_blob

from clip_tools.composite.compositor import Compositor
from clip_tools.composite.placement import mip_levels, warp_raster_on_canvas
from clip_tools.composite.leaf import image_material_transform
from clip_tools.composite.unsupported import unsupported_features
from clip_tools.layer_keyframes import Pose


def info_blob(width, height, corners):
    """A ``ResizableImageInfo`` mapping a ``width`` x ``height`` image's corners
    (top-left, top-right, bottom-left, bottom-right) to ``corners``."""
    head = struct.pack(">II4I2I2I", 120, 0, 0, 0, 0, 0, 0, 0, width, height)
    transform = struct.pack(">7d", 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    middle = struct.pack(">4I2I", 0, 0, 0, 0, 0, 0)
    return head + transform + middle + struct.pack(">8d", *np.ravel(corners))


def material(rgba, corners, offset=(0, 0), canvas=(6, 10)):
    h, w = rgba.shape[:2]
    meta = types.SimpleNamespace(
        resizable_image_info=info_blob(w, h, corners),
        layer_offset_x=offset[0],
        layer_offset_y=offset[1],
        timeline_layer_keyframe_enabled=None,
        layer_effect_attached=None,
        layer_effect_info=None,
        layer_folder=0,
        layer_composite=0,
        layer_color_type_index=None,
    )
    return types.SimpleNamespace(
        layer_id=3,
        name="Tap",
        visible=True,
        metadata=meta,
        _raster={3: types.SimpleNamespace(type="raster", image=rgba, original=True)},
        _canvas_size=canvas,
        bbox=(0, 0, 0, 0),
    )


def dot():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = (255, 0, 0, 255)
    return rgba


def test_an_image_left_as_stored_has_no_transform():
    layer = material(dot(), [(0, 0), (2, 0), (0, 2), (2, 2)])
    assert image_material_transform(layer) is None


def test_the_image_csp_drew_is_not_moved_again():
    """It is already placed on the canvas, even when it has the size of the
    original image (#121)."""
    layer = material(dot(), [(3, 1), (5, 1), (3, 3), (5, 3)])
    layer._raster[3].original = False
    assert image_material_transform(layer) is None


def test_the_image_is_moved_to_its_corners_and_by_the_layer_offset():
    # corners moved by (3, 1), the layer offset adds (1, 2)
    layer = material(dot(), [(3, 1), (5, 1), (3, 3), (5, 3)], offset=(1, 2))
    comp = Compositor((0, 0, 10, 6), None, None, isolated=True)
    color, _, alpha = comp._get_object(layer)
    assert alpha[..., 0].sum() == pytest.approx(1.0)
    assert alpha[3, 4, 0] == pytest.approx(1.0)
    assert color[3, 4].tolist() == pytest.approx([1.0, 0.0, 0.0])


def test_an_image_in_place_is_not_moved_by_the_offset_alone():
    # not checked against CSP: placed as before (at the layer's bbox)
    layer = material(dot(), [(0, 0), (2, 0), (0, 2), (2, 2)], offset=(2, 1))
    assert image_material_transform(layer) is None


@pytest.mark.parametrize(
    "blob",
    [
        b"\x00\x00\x00\x10" + bytes(200),  # another header
        info_blob(2, 2, [(3, 1), (5, 1), (3, 3), (5, 3)])[:-20],  # cut short
        info_blob(2, 2, [(1, 1)] * 4),  # collapsed to a point
        info_blob(2, 2, [(0, 0), (4, 0), (0, 0), (4, 0)]),  # to a line
        info_blob(3, 2, [(3, 1), (6, 1), (3, 3), (6, 3)]),  # not the stored size
    ],
)
def test_info_that_cannot_be_used_places_the_image_as_before(blob):
    layer = material(dot(), [(3, 1), (5, 1), (3, 3), (5, 3)])
    layer.metadata.resizable_image_info = blob
    assert image_material_transform(layer) is None


MOVED = Pose(matrix=np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))


def test_a_moved_material_with_keyframes_or_a_border_is_reported():
    """Neither is drawn on a moved or resized image material yet."""
    moved = [(3, 1), (5, 1), (3, 3), (5, 3)]
    layer = material(dot(), moved)
    layer.metadata.timeline_layer_keyframe_enabled = 1.0
    layer._pose = MOVED
    assert unsupported_features(layer) == ["layer keyframes"]
    in_place = material(dot(), [(0, 0), (2, 0), (0, 2), (2, 2)])
    in_place.metadata.timeline_layer_keyframe_enabled = 1.0
    in_place._pose = MOVED
    assert unsupported_features(in_place) == []
    bordered = material(dot(), moved)
    bordered.metadata.layer_effect_attached = 1.0
    bordered.metadata.layer_effect_info = effect_blob()
    assert unsupported_features(bordered) == ["layer effects"]


def test_only_the_part_on_the_canvas_is_warped():
    """Cropping the image to what lands on the canvas changes nothing."""
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (40, 60, 4), dtype=np.uint8)
    matrix = np.array([[0.7, 0.2, -13.3], [-0.1, 0.9, -7.6], [0, 0, 1]])
    out = warp_raster_on_canvas(rgba, (12, 15), matrix)
    src = rgba.astype(np.float32) / 255.0
    src[..., :3] *= src[..., 3:]
    full = cv2.warpPerspective(src, matrix, (15, 12), flags=cv2.INTER_LINEAR)
    np.divide(full[..., :3], full[..., 3:], out=full[..., :3], where=full[..., 3:] > 0)
    # float32 rounding: the crop moves the warp's origin, which shifts the
    # last bits (up to ~1.2e-5 here).
    assert np.abs(out - full).max() < 1e-4


def test_scaling_maps_the_corners_not_the_pixel_centres():
    # a 2 x 2 image stretched to 4 x 4: pixel (0, 0) covers canvas 0-1 x 0-1,
    # so the canvas pixel centred at 0.5 reads source 0.25 (still pixel 0)
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[0, 0, :3] = 255
    layer = material(rgba, [(0, 0), (4, 0), (0, 4), (4, 4)])
    out = warp_raster_on_canvas(rgba, (4, 4), image_material_transform(layer))
    assert out[0, 0, 0] == pytest.approx(1.0)
    assert out[3, 3, 0] == pytest.approx(0.0)
    assert out[1, 1, 0] == pytest.approx(0.75 * 0.75)


@pytest.mark.parametrize(
    "scale, levels", [(1.0, 0), (0.6, 0), (0.5, 1), (0.24, 2), (0.1, 3)]
)
def test_mip_levels_halve_down_to_the_level_above_the_scale(scale, levels):
    assert mip_levels(np.diag([scale, scale, 1.0])) == levels


def test_a_shrunk_image_averages_its_fine_detail():
    """At a quarter size, 1 px stripes average to grey as from a mipmap;
    placed bilinearly from full size they would come out as a pattern."""
    rgba = np.full((64, 64, 4), 255, dtype=np.uint8)
    rgba[:, ::2, :3] = 0
    out = warp_raster_on_canvas(rgba, (16, 16), np.diag([0.25, 0.25, 1.0]), mipmap=True)
    inner = out[2:-2, 2:-2, 0]
    assert inner.mean() == pytest.approx(0.5, abs=0.02)
    assert inner.std() < 0.02


def test_an_axis_kept_at_full_size_is_not_averaged():
    """Squashed to a quarter across only, rows of 1 px stripes stay sharp."""
    assert mip_levels(np.diag([0.25, 1.0, 1.0])) == 0
    rgba = np.full((64, 64, 4), 255, dtype=np.uint8)
    rgba[::2, :, :3] = 0
    out = warp_raster_on_canvas(rgba, (64, 16), np.diag([0.25, 1.0, 1.0]), mipmap=True)
    assert out[2:-2, 2:-2, 0].std() > 0.4
