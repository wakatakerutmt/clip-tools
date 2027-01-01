"""Layer keyframes (#104).

CSP saves a layer as it is before its keyframes; clip-tools reads from the
layer's track document what they make of it at a frame (a pose: in the span
of the timeline or not, its opacity, its move) and draws it so. What cannot
be read is not drawn and stays reported.
"""

from __future__ import annotations

import copy
import types

import numpy as np
import pandas as pd
import pytest

from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.compositor import Compositor, composite
from clip_tools.composite.placement import move_raster_on_canvas, place_raster_on_canvas
from clip_tools.composite.unsupported import unsupported_features
from clip_tools.layer_keyframes import (
    CelTrack,
    Pose,
    Timeline,
    current_timeline,
    evaluate,
    frame_showing,
    layer_motions,
    layer_poses,
    read_cel_track,
    values_at,
)
from clip_tools.processing import placed_before_keyframes
from clip_tools.structs.binc import BincDocument, BincNode
from clip_tools.types import LayerEntry
from test_layer_effect_edge import effect_blob

UUID = bytes(range(16))
TRACK_ID = "extrnlid" + "A" * 32


def curve(param, values, axis=None, frames=(0.0, 60.0), interp="Linear", slopes=None):
    children = [
        BincNode("Frame", "Double[]", list(frames)),
        BincNode("Value", "Double[]", list(values)),
    ]
    if interp is not None:
        children.append(BincNode("Interp", "String[]", [interp] * len(frames)))
    if slopes is not None:
        children += [
            BincNode(n, "Double[]", list(slopes)) for n in ("LeftSlope", "RightSlope")
        ]
    return BincNode(
        "FCurve",
        "null",
        attrs={"Type": param, **({"Axis": axis} if axis else {})},
        children=children,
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
    motion=0.0,
    interp="Linear",
    y_curve=True,
    extra=(),
):
    """A ``TrackActionMixer2`` document: keys at time 0 and 60 (= 1 s), its
    span from ``start`` to 120 showing key time ``motion`` first."""
    (x0, x1), (y0, y1) = position
    anim = [
        param("ImageAspectScale", (scale, scale)),
        param("ImageCenter", (50.0, 20.0)),
        param("ImagePosition", (x0, y0)),
        curve("ImagePosition", (x0, x1), "X", interp=interp),
        param("ImageRotation", rotation),
        *([param("Opacity", opacity)] if opacity is not None else []),
        *extra,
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
            BincNode(
                "MotionClip", "null", children=[BincNode("Start", "Double", motion)]
            ),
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


def tables(frame=0, folder=0, render_blocks=False, refreshed=70, **columns):
    layer = {
        "TimeLineOriginalLayerOpacity": 200,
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
        **columns,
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


def poses(doc=None, frame=0, **kw):
    """The poses at ``frame`` of the layer (id 7) that ``doc`` animates."""
    dfs, data = tables(**kw)
    data[TRACK_ID] = doc if doc is not None else track_doc()
    timeline = current_timeline(dfs)
    return layer_poses(layer_motions(dfs, data, timeline), frame, timeline.fps)


def pose(doc=None, frame=0, **kw) -> Pose:
    return poses(doc, frame, **kw)[7]


def test_the_image_moves_by_position_minus_centre():
    # LayerOffset + TimeLineRenderOriginalOffset + ImagePosition - ImageCenter
    assert pose().offset == (-10 - 5 + 100 - 50, -20 - 3 + 40 - 20)


def test_the_position_is_read_at_the_frame():
    # frame 12 at 24 fps is time 30 of 60: halfway between the two keys
    assert pose(frame=12).offset == (-15 + 130 - 50, -23 + 25 - 20)
    # past the last key (time 100 of the span's 120) the curve holds its last value
    assert pose(frame=40).offset == (-15 + 160 - 50, -23 + 10 - 20)


def test_a_layer_is_not_drawn_outside_its_span():
    assert pose(frame=48).shown is False  # time 120: the span's end
    late = track_doc(start=30.0)
    assert pose(late, frame=11).shown is False  # time 27.5
    assert pose(late, frame=12).shown is True


def test_the_keys_are_read_from_the_motion_start_at_the_span_start():
    # Span from 30, showing key time 0 there: at time 60 the key time is 30
    doc = track_doc(start=30.0, motion=0.0)
    assert pose(doc, frame=24).offset == pose(frame=12).offset
    # Showing key time 60 from the span's start: the last key, held
    doc = track_doc(start=0.0, motion=60.0)
    assert pose(doc, frame=0).offset == pose(frame=40).offset


def test_the_opacity_is_the_keyed_percent_of_full():
    # not of the opacity before the keyframes (200 here): a folder at 128
    # before them is drawn whole at 100% (downstream GT)
    assert pose(track_doc(opacity=50.0)).opacity == 128.0
    assert pose(track_doc(opacity=100.0)).opacity == 256.0
    assert pose(track_doc(opacity=None)).opacity is None


def test_scale_and_rotation_turn_about_the_centre_onto_the_position():
    def canvas(p, doc):
        m = pose(doc).matrix
        # the layer's own pixel (x, y) is at canvas (x - 15, y - 23)
        q = m @ np.array([p[0] + 15, p[1] + 23, 1.0])
        return q[:2].round(6).tolist()

    # Pixel centres: pixel 49.5 is on the centre (50, 20) when the centre is 50
    big = track_doc(scale=200.0)
    assert canvas((49.5, 19.5), big) == [99.5, 39.5]  # the centre onto the position
    assert canvas((50.5, 19.5), big) == [101.5, 39.5]  # 1 px right: 2 px right
    turned = track_doc(rotation=90.0)
    # y down: a positive angle turns right of the centre to below it
    assert canvas((50.5, 19.5), turned) == [99.5, 40.5]


def test_a_track_put_in_two_spans_reads_the_keys_of_the_span_the_frame_is_in():
    doc = track_doc()
    general = doc.root.children[0]
    second = copy.deepcopy(general.children[0])
    time_clip = second.children[0]
    time_clip.children[0].value, time_clip.children[1].value = 180.0, 240.0
    general.children.append(second)
    assert pose(doc, frame=12).offset == pose(track_doc(), frame=12).offset
    assert pose(doc, frame=60).shown is False  # time 150: between the spans
    # time 210 is 30 into the second span: as time 30 in the first
    assert pose(doc, frame=84).offset == pose(track_doc(), frame=12).offset


def test_a_folder_is_moved_on_the_canvas():
    m = pose(folder=1).matrix
    assert m[:2, 2].tolist() == [100 - 50, 40 - 20]


@pytest.mark.parametrize("kw", [{"render_blocks": True}, {"refreshed": None}])
def test_a_leaf_whose_stored_image_cannot_be_moved_keeps_its_span_and_opacity(kw):
    # The moved image is saved, or the offscreen was not refreshed: not compared
    assert poses(**kw) == {}
    still = track_doc(position=((50.0, 50.0), (20.0, 20.0)), opacity=50.0)
    assert pose(still, **kw).opacity == 128.0
    assert pose(still, **kw).matrix is None


@pytest.mark.parametrize(
    "c, t, value",
    [
        (curve("X", (1.0, 3.0), interp="Constant"), 30.0, 1.0),
        (curve("X", (1.0, 3.0), interp="Linear"), 30.0, 2.0),
        (curve("X", (1.0, 3.0), interp="Hermite"), 0.0, 1.0),  # on a key
        (curve("X", (1.0, 3.0), interp="Hermite"), -5.0, 1.0),  # held
        (curve("X", (1.0, 1.0), interp="Default", slopes=(0, 0)), 30.0, 1.0),
        (curve("X", (1.0, 1.0), interp=None), 30.0, 1.0),
    ],
)
def test_a_curve_is_read_where_its_join_is_known(c, t, value):
    assert evaluate(c, t) == value


@pytest.mark.parametrize(
    "doc, kw",
    [
        (track_doc(interp="Bezier"), {"frame": 12}),  # between keys joined by a curve
        (track_doc(y_curve=False), {}),  # a two-axis parameter with one curve
        (track_doc(), {"frame": float("nan")}),
        ("not a document", {}),
        # keyed with no Param to say what it is
        (track_doc(opacity=None, extra=(curve("Opacity", (100.0, 50.0)),)), {}),
    ],
)
def test_keyframes_that_are_not_read_give_no_pose(doc, kw):
    assert poses(doc, **kw) == {}


def test_a_layer_scaled_to_nothing_is_not_drawn():
    assert pose(track_doc(scale=0.0)) == Pose(shown=False)
    anim = BincNode(
        "AnimInfo",
        "null",
        children=[
            param("ImageCenter", (1.0, 1.0)),
            param("ImagePosition", (1.0, 1.0)),
            param("ImageScale", 0.0),
        ],
    )
    assert values_at(anim, 0.0)["Scale"] == (0.0, 0.0)


def test_a_timeline_that_cannot_be_read_leaves_the_file_drawn_as_stored(
    test000_clip_path, monkeypatch
):
    import clip_tools.api.clip_image as clip_image

    def unread(dfs):
        raise ValueError("cannot convert float NaN to integer")

    monkeypatch.setattr(clip_image, "current_timeline", unread)
    image = clip_image.ClipImage.open(str(test000_clip_path))
    assert image.frame_showing(image) is None


def test_keys_saved_without_a_join_ease_into_the_first_and_last():
    # 100, 94, 87 at 0, 15, 42.5 (downstream GT: drawn at 87.35-87.4 at 37.5)
    c = curve(
        "S",
        (100.0, 94.01709747314453, 86.96602630615234),
        frames=(0.0, 15.0, 42.5),
        interp=None,
    )
    assert evaluate(c, 37.5) == pytest.approx(87.352, abs=1e-3)
    # flat at the last key: the curve slows into it
    assert evaluate(c, 42.0) == pytest.approx(86.97, abs=0.01)
    # two keys only: flat at both, half way at the middle
    two = curve("S", (0.0, 10.0), interp=None)
    assert evaluate(two, 30.0) == 5.0
    assert evaluate(two, 15.0) == pytest.approx(10 * (3 * 0.25**2 - 2 * 0.25**3))


def test_a_pass_through_folder_is_moved_as_one_image_over_its_backdrop():
    # a 13 % sample downstream (GT): its layers composited on their own,
    # moved, then drawn over the layers under the folder
    folder = make_folder([make_layer(None)], moved(1, 1), composite_mode=30)
    _, _, alpha = composite(make_folder([folder], None))
    assert drawn(alpha) == [[2, 3], [2, 4], [3, 3], [3, 4]]


def test_a_curve_between_unequal_keys_or_sloped_is_not_read():
    with pytest.raises(Exception):
        evaluate(curve("X", (1.0, 1.0), interp="Default", slopes=(1, 0)), 30.0)


@pytest.mark.parametrize("columns", [{"LayerType": 512}, {"AudioLayer": 1}])
def test_a_camera_or_an_audio_layer_gets_no_pose(columns):
    # a 2D camera's keyframes move only its frame (#118); audio, its sound (#113)
    assert poses(**columns) == {}


def camera_tables(*docs, apply=1):
    """Camera folders 1, 3, 5... (one for each of ``docs``), each inside the
    one before through a plain folder (2, 4...), their
    ``Camera2DApplyTransform`` ``apply``."""
    rows, tracks, data = [], [], {}
    for i, doc in enumerate(docs):
        uuid = bytes(range(16 * i, 16 * i + 16))
        last = i == len(docs) - 1
        rows += [
            {
                "MainId": 2 * i + 1,
                "LayerType": 512,
                "LayerFolder": 1,
                "TimeLineLayerKeyFrameEnabled": 1,
                "Camera2DApplyTransform": apply,
                "LayerUuid": uuid.hex(),
                "LayerFirstChildIndex": 0 if last else 2 * i + 2,
                "LayerNextIndex": 0,
            },
            *(
                []
                if last
                else [
                    {
                        "MainId": 2 * i + 2,
                        "LayerFolder": 1,
                        "TimeLineLayerKeyFrameEnabled": 0,
                        "LayerFirstChildIndex": 2 * i + 3,
                        "LayerNextIndex": 0,
                    }
                ]
            ),
        ]
        track = f"extrnlidCAMERA{i}"
        tracks.append({"LayerUuidWithTrack": uuid, "TrackActionMixer2": track.encode()})
        data[track] = doc
    dfs = {
        "Layer": pd.DataFrame(rows),
        "TimeLine": pd.DataFrame([{"CurrentFrame": 0, "FrameRate": 24}]),
        "Track": pd.DataFrame(tracks),
    }
    return dfs, data


def camera_poses(*docs, apply=1):
    dfs, data = camera_tables(*docs, apply=apply)
    return layer_poses(layer_motions(dfs, data, current_timeline(dfs)), 0, 24.0)


def still(x, y, scale=100.0):
    """A camera (centre (50, 20)) put at (x, y), ``scale`` %, all the time."""
    return track_doc(position=((x, x), (y, y)), scale=scale)


def test_a_camera_inside_a_camera_draws_its_frame_where_the_outer_one_frames():
    # the inner camera frames half the size about (50, 20): what it holds is
    # drawn twice as big, its position put at the outer camera's (60, 30)
    poses = camera_poses(still(60.0, 30.0), still(50.0, 20.0, scale=50.0))
    assert list(poses) == [3]  # a camera alone moves nothing
    m = poses[3].matrix
    # pixel (49, 19)'s centre, the inner position, lands on the outer's
    assert (m @ [49.5, 19.5, 1.0]).tolist() == pytest.approx([59.5, 29.5, 1.0])
    assert (m @ [51.5, 19.5, 1.0]).tolist() == pytest.approx([63.5, 29.5, 1.0])


def test_a_camera_inside_a_camera_that_does_not_apply_its_transform_moves_nothing():
    # CSP draws it unmoved, as a camera alone (compared with its export)
    zoomed = (still(60.0, 30.0), still(50.0, 20.0, scale=50.0))
    assert camera_poses(*zoomed, apply=0) == {}
    assert camera_poses(*zoomed, apply=np.nan) == {}


def test_cameras_that_frame_alike_move_nothing():
    poses = camera_poses(still(60.0, 30.0), still(60.0, 30.0))
    assert poses[3] == Pose() and poses[3].matrix is None


def test_each_camera_is_viewed_through_the_nearest_camera_above_it():
    # 5 frames as 3 does: through 3 it moves nothing, whatever 1 does
    zoomed = still(60.0, 30.0, scale=50.0)
    poses = camera_poses(still(50.0, 20.0), zoomed, zoomed)
    assert poses[5].matrix is None and poses[3].matrix is not None


def test_a_camera_inside_a_camera_whose_keys_are_not_read_is_reported():
    dfs, data = camera_tables(still(60.0, 30.0), None)
    assert 3 not in layer_motions(dfs, data, current_timeline(dfs))
    outer = make_folder([], None)
    outer.metadata.layer_type = 512
    inner = make_folder([], None)
    inner.metadata.layer_type = 512
    inner.metadata.camera_2d_apply_transform = 1.0
    inner.parent = outer
    outer.parent = None
    assert unsupported_features(inner) == ["layer keyframes"]
    assert unsupported_features(outer) == []
    # one that does not apply its transform is drawn unmoved as CSP does
    inner.metadata.camera_2d_apply_transform = 0.0
    assert unsupported_features(inner) == []


def test_data_never_seen_leaves_the_layer_as_stored_instead_of_failing():
    dfs, data = tables()
    dfs["Track"] = dfs["Track"].drop(columns=["LayerUuidWithTrack"])
    data[TRACK_ID] = track_doc()
    assert layer_motions(dfs, data, current_timeline(dfs)) == {}
    doc = track_doc()
    doc.root.children[0].children[0].children[3].children[1].value = (
        float("nan"),
        20.0,
    )
    assert poses(doc) == {}  # ImageCenter, which has no curve


def test_a_layer_without_a_uuid_matches_no_track():
    dfs, data = tables()
    dfs["Layer"].loc[0, "LayerUuid"] = ""
    dfs["Track"].loc[0, "LayerUuidWithTrack"] = b""
    data[TRACK_ID] = track_doc()
    assert layer_motions(dfs, data, current_timeline(dfs)) == {}


def test_a_file_without_keyframes_has_no_motions():
    dfs = {"Layer": pd.DataFrame([{"MainId": 1}])}
    assert layer_motions(dfs, {}, Timeline(0.0, 24.0)) == {}


def test_with_several_timelines_the_cut_banks_current_one_is_read():
    dfs, data = tables()
    data[TRACK_ID] = track_doc()
    dfs["TimeLine"] = pd.DataFrame(
        [
            {
                "MainId": 1,
                "NextTimeLine": 2,
                "FirstTrack": 10,
                "CurrentFrame": 0,
                "FrameRate": 24,
            },
            {
                "MainId": 2,
                "NextTimeLine": 0,
                "FirstTrack": 20,
                "CurrentFrame": 12,
                "FrameRate": 24,
            },
        ]
    )
    dfs["AnimationCutBank"] = pd.DataFrame([{"FirstTimeLine": 1, "CurrentIndex": 1}])
    other = {
        "MainId": 10,
        "TrackNextIndex": 0,
        "LayerUuidWithTrack": UUID,
        "TrackActionMixer2": b"extrnlidOTHER",
    }
    dfs["Track"] = pd.DataFrame(
        [
            other,
            {
                "MainId": 20,
                "TrackNextIndex": 0,
                "LayerUuidWithTrack": UUID,
                "TrackActionMixer2": TRACK_ID.encode(),
            },
        ]
    )
    data["extrnlidOTHER"] = track_doc(position=((0.0, 0.0), (0.0, 0.0)))
    timeline = current_timeline(dfs)
    assert (timeline.frame, timeline.tracks) == (12, {20})
    motions = layer_motions(dfs, data, timeline)
    assert layer_poses(motions, timeline.frame, 24)[7].offset == pose(frame=12).offset


def cel_doc(keys, start=0.0, motion=0.0, end=120.0):
    """An animation folder's track: cel ``name`` from key time ``t``."""
    times, names = zip(*keys)
    cel_curve = BincNode(
        "FCurve",
        "null",
        attrs={"Type": "ImageCelName"},
        children=[
            BincNode("Frame", "Double[]", list(times)),
            BincNode("Tag", "String[]", list(names)),
        ],
    )
    clip = BincNode(
        "ActionNodeClip",
        "null",
        children=[
            BincNode(
                "TimeClip",
                "null",
                children=[
                    BincNode("Start", "Double", start),
                    BincNode("End", "Double", end),
                ],
            ),
            BincNode(
                "MotionClip", "null", children=[BincNode("Start", "Double", motion)]
            ),
            BincNode("TimeInfo", "null", children=[BincNode("Rate", "Double", 60.0)]),
            BincNode("AnimInfo", "null", children=[cel_curve]),
        ],
    )
    root = BincNode(
        "celsysdocument",
        "null",
        children=[BincNode("General", "null", children=[clip])],
    )
    return BincDocument("0110", 0, [], root)


def test_a_cel_track_moves_its_keys_by_its_placement():
    track = read_cel_track(cel_doc([(0.0, "1"), (30.0, "2")], start=50.0, motion=10.0))
    assert track.times == (40.0, 70.0) and track.names == ("1", "2")
    assert track.shows_a_cel(20, 24) is True  # time 50: key "1" from 40
    assert track.shows_a_cel(19, 24) is False  # time 47.5: before the span


def show(track, path=(1, 2, 3), animation=(2,), frame=0.0, others=None):
    tracks = {2: track, **(others or {})}
    return frame_showing(list(path), set(animation), tracks, Timeline(frame, 24.0))


def test_a_cel_is_drawn_at_the_current_frame_when_its_folder_shows_one():
    assert show(read_cel_track(cel_doc([(0.0, "1")])), frame=5.0) == 5.0


def test_otherwise_at_the_first_frame_its_folder_shows_one():
    # keys from time 105 (frame 42 at 24 fps)
    late = read_cel_track(cel_doc([(105.0, "1")], start=105.0, motion=105.0, end=240.0))
    assert show(late) == 42


def test_and_in_the_span_of_the_other_animation_folders_above_it():
    inner = read_cel_track(cel_doc([(0.0, "1")]))
    outer = CelTrack(start=50.0, end=120.0, rate=60.0)
    assert show(inner, path=(1, 2, 3), animation=(1, 2), others={1: outer}) == 20


def test_a_cel_that_is_an_animation_folder_on_no_other_is_drawn_in_its_span():
    # the cel itself is an animation folder, placed from time 135 (frame 54)
    own = CelTrack(start=135.0, end=345.0, rate=60.0)
    assert frame_showing([1], {1}, {1: own}, Timeline(0.0, 24.0)) == 54
    assert frame_showing([1], {1}, {1: own}, Timeline(60.0, 24.0)) == 60.0


def test_the_current_frame_when_no_frame_shows_the_cel():
    never = read_cel_track(cel_doc([(0.0, "")]))
    assert show(never, frame=3.0) == 3.0
    # a blank first key: no frame is looked for past it, as downstream's GT tool
    blank_first = read_cel_track(cel_doc([(0.0, ""), (60.0, "1")]))
    assert show(blank_first, frame=3.0) == 3.0
    assert show(None, frame=3.0) == 3.0  # the folder's track was not read
    assert frame_showing([1, 3], set(), {}, Timeline(3.0, 24.0)) == 3.0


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


def moved(x, y, **kw):
    return Pose(matrix=np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]]), **kw)


def make_layer(pose, keyframes=1.0, rgba=None, effects=None, layer_id=9, opacity=256):
    rgba = red_block() if rgba is None else rgba
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=keyframes,
        layer_effect_attached=1.0 if effects else None,
        layer_effect_info=effects,
        layer_folder=0,
        layer_composite=0,
        layer_clip=0,
        layer_opacity=opacity,
        layer_color_type_index=None,
    )
    return types.SimpleNamespace(
        layer_id=layer_id,
        name="L",
        visible=True,
        metadata=meta,
        _pose=pose,
        _raster={layer_id: LayerEntry("raster", rgba)},
        _canvas_size=(4, 6),
        bbox=(0, 0, 6, 4),
    )


def make_folder(children, pose, composite_mode=0):
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=1.0,
        layer_effect_attached=None,
        layer_folder=1,
        layer_composite=composite_mode,
        layer_clip=0,
        layer_opacity=256,
        layer_color_type_index=None,
    )
    return types.SimpleNamespace(
        layer_id=1,
        name="F",
        visible=True,
        metadata=meta,
        _pose=pose,
        _children=children,
        _raster={},
        _canvas_size=(4, 6),
    )


def drawn(alpha):
    return np.argwhere(alpha[..., 0] > 0.99).tolist()


def test_the_compositor_draws_a_moved_layer_at_its_offset():
    comp = Compositor((0, 0, 6, 4), None, None, isolated=True)
    _, _, alpha = comp._get_object(make_layer(moved(1, 1)))
    assert drawn(alpha) == [[2, 3], [2, 4], [3, 3], [3, 4]]
    _, _, alpha = comp._get_object(make_layer(None))
    assert drawn(alpha) == [[1, 2], [1, 3], [2, 2], [2, 3]]


def test_the_compositor_scales_a_layer_through_its_matrix():
    # a 2 x 2 image twice as big about the canvas's top-left corner: 4 x 4
    scale = Pose(matrix=np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]))
    comp = Compositor((0, 0, 6, 4), None, None, isolated=True)
    solid = np.full((2, 2, 4), 255, np.uint8)
    _, _, alpha = comp._get_object(make_layer(scale, rgba=solid))
    assert alpha[1:3, 1:3, 0].min() > 0.99 and alpha[:, 5, 0].max() == 0


def test_a_layer_off_its_span_is_not_drawn_and_the_opacity_comes_from_the_pose():
    root = make_folder([make_layer(Pose(shown=False))], None)
    root._pose = None
    _, _, alpha = composite(root)
    assert alpha.max() == 0
    half = make_layer(Pose(opacity=129.0), opacity=256)
    _, _, alpha = composite(make_folder([half], None))
    assert alpha.max() == pytest.approx(128 / 255)


def test_a_folder_is_moved_as_one_image():
    folder = make_folder([make_layer(None)], moved(1, 1))
    _, _, alpha = composite(make_folder([folder], None))
    assert drawn(alpha) == [[2, 3], [2, 4], [3, 3], [3, 4]]


def test_a_folder_moved_up_shows_what_its_layers_hold_below_the_canvas():
    # a 6 x 6 image whose lower rows lie below the 4-row canvas; its bbox
    # holds only where it is placed (CSP's offscreen box can be empty)
    tall = np.zeros((6, 6, 4), np.uint8)
    tall[4, 1:3] = (255, 0, 0, 255)
    leaf = make_layer(None, rgba=tall)
    leaf.bbox = (0, 0, 0, 0)
    folder = make_folder([leaf], moved(0, -2))
    _, _, alpha = composite(make_folder([folder], None))
    assert drawn(alpha) == [[2, 1], [2, 2]]


def test_a_border_comes_in_from_below_the_canvas_with_its_layer():
    # a line below the 4-row canvas, with a フチ, in a folder moved up 3 rows
    tall = np.zeros((8, 6, 4), np.uint8)
    tall[5, 1:5] = (255, 0, 0, 255)
    leaf = make_layer(None, rgba=tall, effects=effect_blob(width=1.0))
    leaf.bbox = (0, 0, 0, 0)
    folder = make_folder([leaf], moved(0, -3))
    _, _, alpha = composite(make_folder([folder], None))
    assert alpha[2, 2, 0] > 0.99  # the line
    assert alpha[1, 2, 0] > 0 and alpha[3, 2, 0] > 0  # its border round it


def test_a_folder_moved_off_the_canvas_draws_nothing_under_its_clipped_layer():
    clipped = make_layer(None, layer_id=8)
    clipped.metadata.layer_clip = 1
    folder = make_folder([make_layer(None)], moved(100, 0))
    _, _, alpha = composite(make_folder([folder, clipped], None))
    assert alpha.max() == 0


def test_a_layer_its_own_keys_move_off_the_canvas_shows_when_its_folder_moves_it_back():
    leaf = make_layer(moved(5, 0))  # its block at columns 7-8, past the canvas
    folder = make_folder([leaf], moved(-3, 0))
    _, _, alpha = composite(make_folder([folder], None))
    assert drawn(alpha) == [[1, 4], [1, 5], [2, 4], [2, 5]]


def test_only_keyframes_that_are_not_drawn_are_reported():
    assert unsupported_features(make_layer(moved(1, 1))) == []
    assert unsupported_features(make_layer(Pose(shown=False))) == []
    assert unsupported_features(make_layer(None)) == ["layer keyframes"]
    assert unsupported_features(make_layer(None, keyframes=None)) == []
    assert unsupported_features(make_folder([], moved(1, 1), composite_mode=30)) == []


def test_a_moved_layer_with_a_border_is_drawn_unmoved_and_reported():
    # フチ on a moved layer has not been compared with CSP
    layer = make_layer(moved(1, 1), effects=effect_blob())
    assert unsupported_features(layer) == ["layer keyframes"]
    comp = Compositor((0, 0, 6, 4), None, None, isolated=True)
    color, _, _ = comp._get_object(layer)
    assert color[1, 2].tolist() == [1.0, 0.0, 0.0]


def test_only_rgba_raster_images_are_moved():
    for entry in (
        LayerEntry("raster", np.zeros((2, 2), np.uint8)),
        LayerEntry("raster", np.zeros((2, 2, 4), np.float32)),
        LayerEntry("vector", np.zeros((2, 2, 4), np.uint8)),
    ):
        layer = make_layer(moved(1, 1))
        layer._raster[9] = entry
        assert unsupported_features(layer) == ["layer keyframes"]


def test_the_image_before_the_keyframes_lies_where_it_was_before_them():
    # Its keyframes off, the layer keeps only the image before them: placed
    # by TimeLineRenderOriginalOffset, not by the moved image's offsets
    rows = pd.DataFrame(
        [
            {
                "MainId": 7,
                "LayerOffsetX": 0,
                "LayerOffsetY": -680,
                "TimeLineRenderOriginalOffsetX": 0.0,
                "TimeLineRenderOriginalOffsetY": 168.0,
            },
            {
                "MainId": 8,
                "LayerOffsetX": 3,
                "LayerOffsetY": 4,
                "TimeLineRenderOriginalOffsetX": float("nan"),
                "TimeLineRenderOriginalOffsetY": float("nan"),
            },
        ]
    )
    assert placed_before_keyframes(rows, 7) == (0, -512)
    assert placed_before_keyframes(rows, 8) is None
    meta = types.SimpleNamespace(
        text_layer_type=None,
        text_layer_attributes=None,
        layer_offset_x=0,
        layer_offset_y=-680,
        layer_render_offscr_offset_x=0,
        layer_render_offscr_offset_y=680,
        draw_to_render_offscreen_type=70.0,
    )
    layer = types.SimpleNamespace(metadata=meta, layer_id=7, _canvas_size=(4, 6))
    layer._raster = {7: LayerEntry("raster", red_block(), placed_at=(0, -512))}
    assert ClipLayer.bbox.fget(layer) == (0, -512, 0, 0)
    layer._raster = {7: LayerEntry("raster", red_block())}
    assert ClipLayer.bbox.fget(layer) == (0, 0, 0, 0)


def test_a_border_in_a_folder_scaled_up_keeps_its_width_on_the_canvas():
    # CSP lays a 2D camera's フチ in canvas pixels: a 1 px border (reach 2.5)
    # round a layer the camera shows twice as large stays 2.5 px wide, not 5
    dot = np.zeros((12, 12, 4), np.uint8)
    dot[2, 2] = (255, 0, 0, 255)
    leaf = make_layer(None, rgba=dot, effects=effect_blob(width=1.0))
    twice = Pose(matrix=np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]))
    folder = make_folder([leaf], twice)
    root = make_folder([folder], None)
    for layer in (leaf, folder, root):
        layer._canvas_size = (12, 12)
    leaf.bbox = (0, 0, 12, 12)
    _, _, alpha = composite(root)
    row = alpha[5, :, 0]  # through the middle of the enlarged dot (x 4.5-6.5)
    # the border, enlarged by the camera as the dot is, still reaches 3 px
    # past it, but not the 5 px a border laid in the folder's own pixels
    # (then enlarged) would
    assert row[1] > 0 and row[8] > 0
    assert row[0] == 0.0 and row[9] == 0.0
