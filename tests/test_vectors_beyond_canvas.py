"""Vectors inside folders their keyframes move (#104).

A vector layer is drawn from its strokes, the canvas's size. A folder its
keyframes move brings onto the canvas what lies beyond it, so such a layer is
drawn over the box the folder's moves need (``layer_reaches``) and placed at
the box's top-left; on the canvas it is drawn as before.
"""

from __future__ import annotations

import copy
import types

import numpy as np
import pandas as pd

import clip_tools.rendering as rendering
import clip_tools.vector_layers as vector_layers
from builders import SQUARE_NIB, mk_shaped_brush, mk_single_stamp_stroke
from clip_tools.api.clip_image import place_beyond_canvas
from clip_tools.api.clip_layer import ClipLayer
from clip_tools.layer_keyframes import (
    Motion,
    Timeline,
    animated_clips,
    layer_reaches,
)
from clip_tools.types import LayerEntry
from test_layer_keyframes import track_doc

CANVAS = (40, 100)  # h, w
REACH_CANVAS = (100, 200)


def layers(*rows):
    """A Layer table: (id, first child, next)."""
    return pd.DataFrame(
        [
            {"MainId": i, "LayerFirstChildIndex": c, "LayerNextIndex": n}
            for i, c, n in rows
        ]
    )


def folder_motion(**doc):
    return Motion(animated_clips(track_doc(**doc)), True)


# Folder 1 holds layer 2. Its keys move it up 30 px over the first second
# (centre (50, 20) put at y 20 then -10), its span 2 s.
UP = dict(position=((50.0, 50.0), (20.0, -10.0)))


def test_a_layer_in_a_folder_moved_up_reaches_below_the_canvas():
    reach = layer_reaches(
        {"Layer": layers((1, 2, 0), (2, 0, 0))},
        {1: folder_motion(**UP)},
        Timeline(0.0, 24.0),
        REACH_CANVAS,
    )
    # Every frame's canvas taken back through the move, a pixel beyond
    assert reach == {2: (-1, -1, 201, 131)}


def test_the_moves_of_folders_inside_moved_folders_add_up():
    reach = layer_reaches(
        {"Layer": layers((1, 2, 0), (2, 3, 0), (3, 0, 0))},
        {1: folder_motion(**UP), 2: folder_motion(**UP)},
        Timeline(0.0, 24.0),
        REACH_CANVAS,
    )
    assert reach[3] == (-1, -1, 201, 161)


def test_a_folder_that_moves_nothing_onto_the_canvas_gives_no_reach():
    down = dict(position=((50.0, 50.0), (20.0, 20.0)))
    reach = layer_reaches(
        {"Layer": layers((1, 2, 0), (2, 0, 0))},
        {1: folder_motion(**down)},
        Timeline(0.0, 24.0),
        REACH_CANVAS,
    )
    assert reach == {}


class ReadUntil:
    """``folder_motion(**UP)`` whose pose is not read from ``frame`` on."""

    def __init__(self, frame):
        self.motion, self.frame, self.folder = folder_motion(**UP), frame, True
        self.clips = self.motion.clips

    def pose(self, frame, fps):
        if frame >= self.frame:
            raise ValueError("not read")
        return self.motion.pose(frame, fps)


def test_frames_whose_poses_are_not_read_are_left_out_of_the_reach():
    def reach(motion):
        return layer_reaches(
            {"Layer": layers((1, 2, 0), (2, 0, 0))},
            {1: motion},
            Timeline(0.0, 24.0),
            REACH_CANVAS,
        )

    # up to frame 9: up 30 * 9 / 24 = 11.25 px
    assert reach(ReadUntil(10)) == {2: (-1, -1, 201, 113)}
    assert reach(ReadUntil(0)) == {}


def test_a_reach_is_at_most_a_canvas_beyond_each_side():
    far = dict(position=((50.0, 50.0), (20.0, -3000.0)))
    reach = layer_reaches(
        {"Layer": layers((1, 2, 0), (2, 0, 0))},
        {1: folder_motion(**far)},
        Timeline(0.0, 24.0),
        REACH_CANVAS,
    )
    assert reach == {2: (-1, -1, 201, 200)}


def rasterize(monkeypatch, strokes, reaches=None, offset=(0, 0)):
    """``rasterize_vectors`` of one vector layer (id 7) whose blob parses to
    ``strokes``, drawn with a shaped brush on a paper grain."""
    rng = np.random.default_rng(0)
    grain = rng.integers(0, 256, (13, 11), dtype=np.uint8)
    brush = mk_shaped_brush(texture_pattern=99, interval_base=3.0)
    brush.texture_density_base = 1.0
    monkeypatch.setattr(rendering, "default_brush", lambda _bid: brush)
    monkeypatch.setattr(
        vector_layers,
        "extract_brush_pattern_images",
        lambda *_: {100: SQUARE_NIB, 99: grain},
    )
    monkeypatch.setattr(
        vector_layers, "parse_vector_binary", lambda _blob: copy.deepcopy(strokes)
    )
    dfs = {
        "VectorObjectList": pd.DataFrame([{"VectorData": b"v", "LayerId": 7}]),
        "Layer": pd.DataFrame(
            [
                {
                    "MainId": 7,
                    "LayerOffsetX": offset[0],
                    "LayerOffsetY": offset[1],
                    "LayerComposite": 0,
                    "LayerFolder": 0,
                    "LayerFirstChildIndex": 0,
                    "LayerNextIndex": 0,
                }
            ]
        ),
        "BrushPatternStyle": pd.DataFrame(
            [
                {
                    "MainId": 1,
                    "ImageIndex": (100).to_bytes(4, "big"),
                    "OrderType": 0,
                    "Reverse2": 0,
                }
            ]
        ),
    }
    clip_data = {"v": b"blob"}
    vector_layers.rasterize_vectors(clip_data, dfs, CANVAS, reaches)
    return clip_data["v"]


ACROSS = [
    mk_single_stamp_stroke(brush_size=6.0, points=((-20.0, 10.0), (60.0, 52.0))),
    mk_single_stamp_stroke(brush_size=4.0, points=((30.0, 5.0), (90.0, 30.0))),
]


def test_a_vector_drawn_over_its_reach_is_drawn_on_the_canvas_as_before(monkeypatch):
    for offset in ((0, 0), (3, -2)):
        on_canvas = rasterize(monkeypatch, ACROSS, offset=offset)
        beyond = rasterize(monkeypatch, ACROSS, {7: (-30, -10, 110, 60)}, offset)
        assert beyond.shape == (70, 140, 4)
        assert np.array_equal(beyond[10:50, 30:130], on_canvas)
        assert on_canvas[..., 3].any()


def test_a_vector_drawn_over_its_reach_shows_its_strokes_beyond_the_canvas(
    monkeypatch,
):
    beyond = rasterize(monkeypatch, ACROSS, {7: (-30, -10, 110, 60)})
    assert beyond[:, :30, 3].any()  # left of the canvas
    assert beyond[50:, :, 3].any()  # below it


def test_a_vector_drawn_over_its_reach_is_placed_at_its_top_left():
    raster = {7: LayerEntry("vector", np.zeros((70, 140, 4), np.uint8))}
    place_beyond_canvas(raster, {7: (-30, -10, 110, 60)}, {}, CANVAS)
    assert raster[7].placed_at == (-30, -10)
    layer = types.SimpleNamespace(
        layer_id=7,
        _raster=raster,
        metadata=types.SimpleNamespace(text_layer_type=None),
    )
    assert ClipLayer.bbox.fget(layer) == (-30, -10, 0, 0)


def test_a_vector_with_a_mask_is_cut_back_to_the_canvas():
    image = np.arange(70 * 140 * 4, dtype=np.uint32).reshape(70, 140, 4)
    raster = {7: LayerEntry("vector", image)}
    place_beyond_canvas(raster, {7: (-30, -10, 110, 60)}, {7: object()}, CANVAS)
    assert raster[7].placed_at is None
    assert np.array_equal(raster[7].image, image[10:50, 30:130])


def test_reaches_that_cannot_be_read_leave_the_keyframes_read(
    monkeypatch, test000_clip_path
):
    import clip_tools.api.clip_image as clip_image

    def broken(*_args):
        raise ValueError("not seen before")

    timeline = Timeline(0.0, 24.0)
    monkeypatch.setattr(clip_image, "current_timeline", lambda _dfs: timeline)
    monkeypatch.setattr(clip_image, "layer_reaches", broken)
    image = clip_image.ClipImage.open(str(test000_clip_path))
    assert image._timeline == timeline


def test_a_border_reaches_as_far_beyond_the_canvas_as_the_viewport():
    from clip_tools.composite.edge import edge_cover_on_canvas

    raster = np.zeros((70, 140, 4), np.uint8)
    raster[55:60, 10:120, 3] = 255  # a line below the canvas
    raster[20:25, 40:60, 3] = 255  # and one on it
    layer = types.SimpleNamespace(
        bbox=(-30, -10, 0, 0),
        _canvas_size=CANVAS,
        metadata=types.SimpleNamespace(layer_effect_edge_new_render=0),
    )
    on_canvas = edge_cover_on_canvas(raster, layer, 3.0)
    viewport = (-30, -10, 110, 60)
    beyond = edge_cover_on_canvas(raster, layer, 3.0, viewport)
    assert beyond.shape == (70, 140, 1)
    assert np.array_equal(beyond[10:50, 30:130], on_canvas)
    assert beyond[62, 50, 0] > 0  # under the line below the canvas


def test_the_memory_a_vector_drawn_over_its_reach_takes_counts_its_strokes_beyond(
    monkeypatch,
):
    seen = []
    monkeypatch.setattr(
        vector_layers,
        "vector_layer_peak_bytes",
        lambda strokes, shape, _styles: (
            seen.append((min(p.x for st in strokes for p in st.points), shape)) or 1
        ),
    )
    monkeypatch.setattr(vector_layers, "vector_worker_budget", lambda *_: (1, 10))
    monkeypatch.setattr(
        vector_layers, "parse_vector_binary", lambda _blob: copy.deepcopy(ACROSS)
    )
    dfs = {
        "VectorObjectList": pd.DataFrame(
            [{"VectorData": k, "LayerId": 7} for k in (b"a", b"b", b"c", b"d")]
        )
    }
    clip_data = {k: k.encode() for k in "abcd"}  # no two equal: each is drawn
    monkeypatch.setattr(vector_layers, "_rasterize_one", lambda t: (t[0], 0))
    vector_layers.rasterize_vectors(clip_data, dfs, CANVAS, {7: (-30, -10, 110, 60)})
    # The stroke from x -20 lies at 10 in the box, as it is drawn
    assert seen == [(10.0, (70, 140))] * 4


def test_only_layers_that_are_drawn_are_drawn_beyond_the_canvas(
    monkeypatch, test000_clip_path
):
    import clip_tools.api.clip_image as clip_image

    box = (-30, -10, 110, 60)
    seen = []
    monkeypatch.setattr(
        clip_image, "current_timeline", lambda _dfs: Timeline(0.0, 24.0)
    )
    monkeypatch.setattr(clip_image, "layer_reaches", lambda *_: {1: box, 2: box})
    monkeypatch.setattr(
        clip_image, "rasterize_vectors", lambda *args: seen.append(args[3])
    )
    clip_image.ClipImage.open(str(test000_clip_path), touched_layer_ids={2, 5})
    assert seen == [{2: box}]
