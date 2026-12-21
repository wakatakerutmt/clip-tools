"""Layer keyframes that move a layer (#104).

CSP saves the image before the move; clip-tools reads the move from the
layer's track document and draws the image there. Anything else the keyframes
do is not drawn and stays reported.
"""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from clip_tools.composite.compositor import Compositor
from clip_tools.composite.placement import move_raster_on_canvas, place_raster_on_canvas
from clip_tools.composite.unsupported import unsupported_features
from clip_tools.layer_keyframes import attach_offsets, layer_keyframe_offsets
from clip_tools.types import LayerEntry
from clip_tools.structs.binc import BincDocument, BincNode
from test_layer_effect_edge import effect_blob

UUID = bytes(range(16))
TRACK_ID = "extrnlid" + "A" * 32


def curve(param, values, axis=None, frames=(0.0, 60.0), interp="Linear"):
    return BincNode(
        "FCurve",
        "null",
        attrs={"Type": param, **({"Axis": axis} if axis else {})},
        children=[
            BincNode("Frame", "Double[]", list(frames)),
            BincNode("Value", "Double[]", list(values)),
            BincNode("Interp", "String[]", [interp] * len(frames)),
        ],
    )


def param(name, value):
    return BincNode(
        "Param",
        "Double2" if isinstance(value, tuple) else "Double",
        value,
        {"Name": name},
    )


def track_doc(
    position=((100.0, 160.0), (40.0, 10.0)),
    scale=100.0,
    rotation=0.0,
    opacity=100.0,
    start=0.0,
    interp="Linear",
    y_curve=True,
):
    """A ``TrackActionMixer2`` document: keys at time 0 and 60 (= 1 s)."""
    (x0, x1), (y0, y1) = position
    anim = [
        param("ImageAspectScale", (scale, scale)),
        param("ImageCenter", (50.0, 20.0)),
        param("ImagePosition", (x0, y0)),
        curve("ImagePosition", (x0, x1), "X", interp=interp),
        param("ImageRotation", rotation),
        param("Opacity", opacity),
    ]
    if y_curve:
        anim.append(curve("ImagePosition", (y0, y1), "Y"))
    clip = BincNode(
        "ActionNodeClip",
        "null",
        children=[
            BincNode(
                "TimeClip",
                "null",
                children=[
                    BincNode("Start", "Double", start),
                    BincNode("End", "Double", 120.0),
                ],
            ),
            BincNode("MotionClip", "null", children=[BincNode("Start", "Double", 0.0)]),
            BincNode("TimeInfo", "null", children=[BincNode("Rate", "Double", 60.0)]),
            BincNode("AnimInfo", "null", children=anim),
        ],
    )
    root = BincNode(
        "celsysdocument",
        "null",
        children=[BincNode("General", "null", children=[clip])],
    )
    return BincDocument("0110", 0, [], root)


def tables(frame=0, folder=0, render_blocks=False, refreshed=70):
    layer = {
        "DrawToRenderOffscreenType": refreshed,
        "MainId": 7,
        "LayerFolder": folder,
        "LayerUuid": "0001020304-0506-0708-090a-0B0C0D0E0F",  # as CSP writes it
        "TimeLineLayerKeyFrameEnabled": 1,
        "LayerRenderMipmap": 1,
        "LayerOffsetX": -10,
        "LayerOffsetY": -20,
        "TimeLineRenderOriginalOffsetX": -5,
        "TimeLineRenderOriginalOffsetY": -3,
    }
    dfs = {
        "Layer": pd.DataFrame(
            [layer, {"MainId": 8, "TimeLineLayerKeyFrameEnabled": 0}]
        ),
        "TimeLine": pd.DataFrame([{"CurrentFrame": frame, "FrameRate": 24}]),
        "Track": pd.DataFrame(
            [{"LayerUuidWithTrack": UUID, "TrackActionMixer2": TRACK_ID.encode()}]
        ),
        "Mipmap": pd.DataFrame([{"MainId": 1, "BaseMipmapInfo": 2}]),
        "MipmapInfo": pd.DataFrame([{"MainId": 2, "Offscreen": 3}]),
        "Offscreen": pd.DataFrame([{"MainId": 3, "BlockData": b"extrnlidRENDER"}]),
    }
    data = {"extrnlidRENDER": {0: b"x"} if render_blocks else {}}
    return dfs, data


def offsets(doc=None, **kw):
    dfs, data = tables(**kw)
    data[TRACK_ID] = doc if doc is not None else track_doc()
    return layer_keyframe_offsets(dfs, data)


def test_the_image_moves_by_position_minus_centre():
    # LayerOffset + TimeLineRenderOriginalOffset + ImagePosition - ImageCenter
    assert offsets() == {7: (-10 - 5 + 100 - 50, -20 - 3 + 40 - 20)}


def test_the_position_is_read_at_the_current_frame():
    # frame 12 at 24 fps is time 30 of 60: halfway between the two keys
    assert offsets(frame=12) == {7: (-15 + 130 - 50, -23 + 25 - 20)}
    # past the last key (time 100 of the clip's 120) the curve holds its last value
    assert offsets(frame=40) == {7: (-15 + 160 - 50, -23 + 10 - 20)}


@pytest.mark.parametrize(
    "doc, kw",
    [
        (track_doc(scale=50.0), {}),
        (track_doc(rotation=10.0), {}),
        (track_doc(opacity=50.0), {}),
        (track_doc(start=30.0), {}),
        (track_doc(interp="Bezier"), {}),
        (track_doc(y_curve=False), {}),  # a two-axis parameter with one curve
        (track_doc(), {"folder": 1}),
        (track_doc(), {"render_blocks": True}),  # the moved image is saved
        (track_doc(), {"refreshed": None}),  # offscreen not refreshed: not compared
        (track_doc(), {"frame": 48}),  # time 120: past the end of the clip
        (track_doc(), {"frame": float("nan")}),
        ("not a document", {}),
    ],
)
def test_keyframes_that_do_more_than_move_get_no_offset(doc, kw):
    assert offsets(doc, **kw) == {}


def test_data_never_seen_leaves_the_layer_unmoved_instead_of_failing():
    dfs, data = tables()
    dfs["Track"] = dfs["Track"].drop(columns=["LayerUuidWithTrack"])
    data[TRACK_ID] = track_doc()
    assert layer_keyframe_offsets(dfs, data) == {}
    doc = track_doc()
    doc.root.children[0].children[0].children[3].children[
        0
    ].value = 100.0  # a scalar scale
    assert offsets(doc) == {}


def test_a_layer_without_a_uuid_matches_no_track():
    dfs, data = tables()
    dfs["Layer"].loc[0, "LayerUuid"] = ""
    dfs["Track"].loc[0, "LayerUuidWithTrack"] = b""
    data[TRACK_ID] = track_doc()
    assert layer_keyframe_offsets(dfs, data) == {}


def test_a_value_that_is_not_a_number_gives_no_offset():
    doc = track_doc()
    doc.root.children[0].children[0].children[3].children[1].value = (
        float("nan"),
        20.0,
    )
    assert offsets(doc) == {}  # ImageCenter, which has no curve


def test_a_file_without_keyframes_has_no_offsets():
    assert layer_keyframe_offsets({"Layer": pd.DataFrame([{"MainId": 1}])}, {}) == {}


def red_block(h=4, w=6):
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[1:3, 2:4] = (255, 0, 0, 255)
    return rgba


def test_a_whole_pixel_move_places_the_raster_like_the_bbox_does():
    arr = red_block()
    for offset in ((0, 0), (3, 1), (-2, -1), (-20, 0)):
        moved = move_raster_on_canvas(arr, (5, 8), offset)
        assert np.array_equal(moved, place_raster_on_canvas(arr, (5, 8), offset))


def test_a_half_pixel_move_blends_neighbours_on_premultiplied_colour():
    arr = red_block()
    arr[arr[..., 3] == 0] = (255, 255, 255, 0)  # transparent white around it
    moved = move_raster_on_canvas(arr, (4, 6), (0.5, 0))
    assert moved[1, 2:5, 3].tolist() == [0.5, 1.0, 0.5]
    # half covered, still pure red: the colour is not darkened by the empty pixel
    assert moved[1, 2, :3].tolist() == [1.0, 0.0, 0.0]


def test_a_raster_larger_than_the_canvas_is_read_only_where_it_lands():
    arr = np.zeros((300, 400, 4), np.uint8)
    arr[250, 390] = (0, 255, 0, 255)
    moved = move_raster_on_canvas(arr, (4, 6), (-388, -249))
    assert moved[1, 2].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert moved[..., 3].sum() == 1.0


def make_layer(offset, keyframes=1.0, rgba=None, effects=None):
    rgba = red_block() if rgba is None else rgba
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=keyframes,
        layer_effect_attached=1.0 if effects else None,
        layer_effect_info=effects,
        layer_folder=0,
        layer_composite=0,
        layer_color_type_index=None,
    )
    return types.SimpleNamespace(
        layer_id=9,
        name="L",
        visible=True,
        metadata=meta,
        _raster={9: types.SimpleNamespace(type="raster", image=rgba, offset=offset)},
        _canvas_size=(4, 6),
        bbox=(0, 0, 6, 4),
    )


def test_the_compositor_draws_a_moved_layer_at_its_offset():
    comp = Compositor((0, 0, 6, 4), None, None, isolated=True)
    _, _, alpha = comp._get_object(make_layer((1, 1)))
    assert np.argwhere(alpha[..., 0] == 1.0).tolist() == [
        [2, 3],
        [2, 4],
        [3, 3],
        [3, 4],
    ]
    _, _, alpha = comp._get_object(make_layer(None))
    assert np.argwhere(alpha[..., 0] == 1.0).tolist() == [
        [1, 2],
        [1, 3],
        [2, 2],
        [2, 3],
    ]


def test_only_keyframes_that_are_not_drawn_are_reported():
    assert unsupported_features(make_layer((1, 1))) == []
    assert unsupported_features(make_layer(None)) == ["layer keyframes"]
    assert unsupported_features(make_layer(None, keyframes=None)) == []


def test_a_moved_layer_with_a_border_is_drawn_unmoved_and_reported():
    # フチ on a moved layer has not been compared with CSP
    layer = make_layer((1, 1), effects=effect_blob())
    assert unsupported_features(layer) == ["layer keyframes"]
    comp = Compositor((0, 0, 6, 4), None, None, isolated=True)
    color, _, _ = comp._get_object(layer)
    assert color[1, 2].tolist() == [1.0, 0.0, 0.0]


def test_offsets_go_only_on_rgba_raster_images():
    raster = {
        1: LayerEntry("raster", np.zeros((2, 2, 4), np.uint8)),
        2: LayerEntry("raster", np.zeros((2, 2), np.uint8)),
        5: LayerEntry("raster", np.zeros((2, 2, 4), np.float32)),
        3: LayerEntry("vector", np.zeros((2, 2, 4), np.uint8)),
    }
    attach_offsets(
        raster,
        {1: (1.5, 2.0), 2: (1.0, 1.0), 3: (1.0, 1.0), 4: (1.0, 1.0), 5: (1.0, 1.0)},
    )
    assert [raster[i].offset for i in (1, 2, 3, 5)] == [(1.5, 2.0), None, None, None]
    assert 4 not in raster
