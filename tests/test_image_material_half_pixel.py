"""An image material moved by a half pixel is placed without blending (#293).

CSP rounds a half-pixel move of an image material (not resized or turned)
to whole pixels: up when it moves forwards; when it moves backwards, down
before the centre (where the material's middle lands) and up from the pixel
whose centre is on it, so that one source pixel is drawn twice. Checked
against CSP's export over 11 moves (either sign, either axis).
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
from test_image_material_transform import material

from clip_tools.composite.compositor import Compositor
from clip_tools.composite.leaf import image_material_half_pixel
from clip_tools.composite.placement import index_raster_on_canvas

W, H = 6, 4  # the stored image
CANVAS = (8, 14)


def info_blob(move, size=(W, H), origin=None, offset=None):
    """``ResizableImageInfo`` of an image of ``size`` moved by ``move``, as CSP
    writes it: the middle (``origin``) lands at ``offset``."""
    w, h = size
    origin = origin or (w / 2, h / 2)
    offset = offset or (origin[0] + move[0], origin[1] + move[1])
    head = struct.pack(">II4I2I2I", 120, 0, 0, 0, 0, 0, 0, 0, w, h)
    transform = struct.pack(">7d", 1.0, 1.0, 0.0, *offset, *origin)
    middle = struct.pack(">4I2I", 0, 0, 0, 0, 0, 0)
    dx, dy = move
    corners = [(dx, dy), (w + dx, dy), (dx, h + dy), (w + dx, h + dy)]
    return head + transform + middle + struct.pack(">8d", *np.ravel(corners))


def stripes():
    """Each column and row of another colour: red 20 * x, green 40 * y."""
    rgba = np.full((H, W, 4), 255, np.uint8)
    rgba[..., 0] = np.arange(W)[None, :] * 20
    rgba[..., 1] = np.arange(H)[:, None] * 40
    rgba[..., 2] = 0
    return rgba


def moved(move, offset=(0, 0), rgba=None, origin=None, centre=None):
    """A material moved by ``move``; ``offset`` is the layer's own offset."""
    rgba = stripes() if rgba is None else rgba
    layer = material(rgba, [(0, 0)] * 4, offset=offset, canvas=CANVAS)
    blob = info_blob(move, rgba.shape[1::-1], origin=origin, offset=centre)
    layer.metadata.resizable_image_info = blob
    return layer


def test_moved_forwards_by_half_a_pixel_rounds_the_move_up():
    columns, rows = image_material_half_pixel(moved((3.5, 1.0)))
    assert columns.tolist() == [x - 4 for x in range(CANVAS[1])]
    assert rows.tolist() == [y - 1 for y in range(CANVAS[0])]


def test_moved_backwards_draws_the_pixel_at_the_centre_twice():
    # the middle (x = 3) lands at 3 - 1.5 = 1.5, the centre of canvas pixel
    # 1: pixels 0 and 1 both show source pixel 2
    columns, _ = image_material_half_pixel(moved((-1.5, 2.0)))
    assert columns[:5].tolist() == [2, 2, 3, 4, 5]
    rows = image_material_half_pixel(moved((2.0, -0.5)))[1]
    # the middle (y = 2) lands at 1.5: rows 0 and 1 from rows 1 and 1
    assert rows[:4].tolist() == [1, 1, 2, 3]


def test_an_odd_width_splits_at_the_first_pixel_past_the_centre():
    # 5 wide, middle 2.5 moved by -1.5 lands at 1.0 (a pixel edge): pixel 0
    # rounds down, pixels 1.. round up, so source pixel 2 is drawn twice
    columns, _ = image_material_half_pixel(moved((-1.5, 0.0), rgba=stripes()[:, :5]))
    assert columns[:4].tolist() == [2, 2, 3, 4]


def test_a_centre_stored_a_hair_off_the_half_pixel_splits_at_the_same_place():
    columns, _ = image_material_half_pixel(
        moved((-1.5, 2.0), centre=(1.5 + 1e-10, 4.0))
    )
    assert columns[:5].tolist() == [2, 2, 3, 4, 5]


def test_a_moved_pivot_is_placed_as_before():
    # not checked against CSP
    layer = moved((-1.5, 2.0), origin=(2.0, 2.0), centre=(0.5, 4.0))
    assert image_material_half_pixel(layer) is None


@pytest.mark.parametrize("move", [(2.0, 1.0), (1.25, 0.0), (0.5, 0.3)])
def test_other_moves_are_placed_as_before(move):
    assert image_material_half_pixel(moved(move)) is None


def test_a_layer_with_an_offset_of_its_own_is_placed_as_before():
    # not checked against CSP
    assert image_material_half_pixel(moved((-1.5, 2.0), offset=(4, 0))) is None


def test_the_image_is_placed_without_blending():
    layer = moved((3.5, -0.5))
    comp = Compositor((0, 0, CANVAS[1], CANVAS[0]), None, None, isolated=True)
    color, _, alpha = comp._get_object(layer)
    assert set(np.unique(alpha)) == {0.0, 1.0}
    # canvas (x 4, y 0) shows the source pixel (x 0, y 1), drawn twice
    assert color[0, 4].tolist() == pytest.approx([0.0, 40 / 255, 0.0])
    assert color[1, 4].tolist() == pytest.approx([0.0, 40 / 255, 0.0])
    assert color[2, 9].tolist() == pytest.approx([100 / 255, 80 / 255, 0.0])


def test_index_raster_on_canvas_is_transparent_off_the_raster():
    out = index_raster_on_canvas(stripes(), np.array([-1, 0, 5, 6]), np.array([3, 4]))
    assert out[..., 3].tolist() == [[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert out[0, 2, :2].tolist() == pytest.approx([100 / 255, 120 / 255])
