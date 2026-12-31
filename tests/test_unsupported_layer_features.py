"""Layers using CSP features clip-tools cannot draw yet (#103).

Layer keyframes (#104) and layer effects (#105) add Layer columns. A .clip
holding them must still load, and compositing such a layer logs a warning,
because the result may differ from CSP.
"""

from __future__ import annotations

import logging
import types

import numpy as np
import pytest

from clip_tools.composite import leaf
from clip_tools.composite.compositor import Compositor
from clip_tools.composite.leaf import leaf_mask
from clip_tools.composite.unsupported import (
    _CHECKS,
    UNSUPPORTED_LOG_KEY,
    Feature,
    UnsupportedLayer,
    collect_unsupported,
    drawn_from_settings,
    unsupported_features,
    warn_unsupported,
)
from clip_tools.constants import LayerKind
from clip_tools.layer_keyframes import Pose
from clip_tools.types import LayerEntry, LayerRecord

KEYFRAME_COLUMNS = {
    "TimeLineOriginalMipmap": 92629,
    "TimeLineRenderOriginalLeft": 1998,
    "TimeLineRenderOriginalTop": 2024,
    "TimeLineRenderOriginalRight": 4338,
    "TimeLineRenderOriginalBottom": 3678,
    "TimeLineRenderOriginalOffsetX": -50,
    "TimeLineRenderOriginalOffsetY": -24,
    "TimeLineRenderExtentLeft": 0,
    "TimeLineRenderExtentTop": 0,
    "TimeLineRenderExtentRight": 6336,
    "TimeLineRenderExtentBottom": 5702,
    "TimeLineOriginalLayerOpacity": 256,
}
EFFECT_COLUMNS = {
    "LayerEffectAttached": 1,
    "LayerEffectInfo": b"\x00\x00\x02\x62",
    "EffectLayerRenderType": 10,
    "EffectRenderType": 10,
    "EffectReferAreaType": 10,
    "EffectSetUpdateRectType": 10,
    "EffectOffscreenFixType": 10,
    "EffectOffscreenMoveType": 10,
}


# an audio layer (#113): the sound sits in the file's object bank
AUDIO_COLUMNS = {
    "AudioLayer": 1,
    "BankItemUuid": "2f6c1b52-0000-4000-8000-000000000000",
    "FirstLayerObject": 4,
}


# the preview colour (#114), off as on every layer seen so far
PREVIEW_COLOR_COLUMNS = {
    "UsePreviewColorType": 0,
    "PreviewColorTypeIndex": 0,
    "PreviewColorTypeBlackChecked": 1,
    "PreviewColorTypeWhiteChecked": 1,
    "PreviewColorTypeColorToAlpha": 0,
    "PreviewColorTypeApplyOpacity": 1,
    "PreviewColorTypeThresholdImage": 128,
    "PreviewColorTypeThresholdAlpha": 128,
    "PreviewColorTypeApplyOpacityNewRender": 1,
}


# a 3D layer (#116): its scene, the selected object and the data versions
THREE_D_COLUMNS = {
    "Manager3DOd": 2,
    "EnableSelectLayerObject": 1,
    "CurrentLayerObjectUUID": "6d1f0c3a-0000-4000-8000-000000000000",
    "Flag3DOdRelease": 1,
    "HasNewDessindoll": 1,
    "Has1_0_6": 1,
    "Has1_0_20": 1,
    "Has1_0_21": 1,  # a later CSP version: matched by name
    "BankItemUuid": "2f6c1b52-0000-4000-8000-000000000000",
    "FirstLayerObject": 3,
}


@pytest.mark.parametrize(
    "columns",
    [
        KEYFRAME_COLUMNS,
        EFFECT_COLUMNS,
        AUDIO_COLUMNS,
        PREVIEW_COLOR_COLUMNS,
        THREE_D_COLUMNS,
    ],
)
def test_a_layer_with_the_columns_loads(test000_clip, columns):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    for name, value in columns.items():
        row[name] = value
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_layer_effect_attached_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LayerEffectAttached"] = 1
    assert LayerRecord.from_row(row).layer_effect_attached == 1.0
    plain = LayerRecord.from_row(list(test000_clip)[0]._record.iloc[0])
    assert plain.layer_effect_attached is None


def make_layer(
    keyframes=None,
    effect=None,
    visible=True,
    layer_id=7,
    alpha=255,
    audio=None,
    preview_color=None,
    scene_3d=None,
    layer_type=0,
    mask=0,
    mask_on=True,
):
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=keyframes,
        layer_effect_attached=effect,
        audio_layer=audio,
        use_preview_color_type=preview_color,
        manager_3d_od=scene_3d,
        layer_type=layer_type,
        layer_layer_mask_mipmap=mask,
        # bit 1: the layer mask is on
        layer_visibility=3 if mask_on else 1,
        layer_folder=0,
        layer_composite=0,
    )
    rgba = np.zeros((1, 1, 4), np.uint8)
    rgba[..., 3] = alpha
    return types.SimpleNamespace(
        layer_id=layer_id,
        name="L",
        visible=visible,
        metadata=meta,
        _raster={layer_id: types.SimpleNamespace(type="raster", image=rgba)},
        _canvas_size=(1, 1),
        bbox=(0, 0, 1, 1),
    )


def test_unsupported_features_names_what_the_layer_uses():
    assert unsupported_features(make_layer()) == []
    assert unsupported_features(make_layer(keyframes=0.0, effect=float("nan"))) == []
    assert unsupported_features(make_layer(keyframes=1.0)) == ["layer keyframes"]
    assert unsupported_features(make_layer(effect=2.0)) == [
        "layer effects"
    ]  # any non-zero
    assert unsupported_features(types.SimpleNamespace()) == []


def test_an_audio_layers_keyframes_are_not_reported():
    """Keyframes on an audio layer (#113) change its sound, not the picture."""
    assert unsupported_features(make_layer(keyframes=1.0, audio=1.0)) == []
    assert unsupported_features(make_layer(keyframes=1.0, audio=0.0)) == [
        "layer keyframes"
    ]
    # only its keyframes: anything else it uses is still reported
    on = make_layer(keyframes=1.0, audio=1.0, preview_color=1.0)
    assert unsupported_features(on) == ["preview color"]


def test_the_preview_colour_is_reported_only_when_on():
    """clip-tools does not draw a layer's preview colour (#114)."""
    assert unsupported_features(make_layer(preview_color=0.0)) == []
    assert unsupported_features(make_layer(preview_color=1.0)) == ["preview color"]


def test_a_3d_layer_is_reported():
    """CSP renders a 3D layer from its scene when it exports; the file holds
    no image of it (#116)."""
    assert unsupported_features(make_layer(scene_3d=2.0)) == ["3D layer"]


def test_a_3d_layer_warns_although_nothing_is_drawn(caplog):
    layer = make_layer(scene_3d=2.0)
    layer._raster = {}  # no image of the 3D scene in the file
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    with caplog.at_level(logging.WARNING):
        comp.apply(layer)
    assert [getattr(r, UNSUPPORTED_LOG_KEY)[2] for r in warnings_of(caplog)] == [
        ["3D layer"]
    ]
    empty = make_layer(keyframes=1.0)
    empty._raster = {}
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        comp.apply(empty)
    assert warnings_of(caplog) == []  # nothing drawn: nothing to warn about


def test_a_3d_layer_clipped_onto_a_base_warns(caplog):
    base = make_layer(layer_id=1)
    layer = make_layer(scene_3d=2.0, layer_id=2)
    layer._raster = {}
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    with caplog.at_level(logging.WARNING):
        comp.apply_clipping_chain(base, [layer])
    assert ["3D layer"] in [
        getattr(r, UNSUPPORTED_LOG_KEY)[2] for r in warnings_of(caplog)
    ]


def test_manager_3d_od_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["Manager3DOd"] = 2
    assert LayerRecord.from_row(row).manager_3d_od == 2.0


def test_use_preview_color_type_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["UsePreviewColorType"] = 1
    assert LayerRecord.from_row(row).use_preview_color_type == 1.0


def test_a_2d_cameras_keyframes_are_not_reported():
    """They move the camera frame, not the drawing (#118)."""
    camera = make_layer(keyframes=1.0, layer_type=LayerKind.CAMERA_2D)
    assert unsupported_features(camera) == []
    masked = make_layer(keyframes=1.0, layer_type=LayerKind.CAMERA_2D | 2)
    assert unsupported_features(masked) == []
    folder = make_layer(keyframes=1.0, layer_type=LayerKind.OTHER)
    assert unsupported_features(folder) == ["layer keyframes"]


def test_a_layer_mask_is_reported():
    """A mask that is on and not drawn: the layer is drawn without it (#120)."""
    assert unsupported_features(make_layer(mask=1168)) == ["layer mask"]
    assert unsupported_features(make_layer(mask=0)) == []


def test_a_mask_that_is_off_is_not_reported():
    """CSP draws the layer whole while the mask is off (#221)."""
    assert unsupported_features(make_layer(mask=1168, mask_on=False)) == []


def masked_layer(**entry):
    layer = make_layer(mask=1168)
    image = layer._raster[7].image
    plane = np.full((1, 1), 255, np.uint8)
    layer._raster[7] = LayerEntry(type="raster", image=image, mask=plane, **entry)
    return layer


def test_a_drawn_mask_is_not_reported():
    layer = masked_layer()
    assert leaf_mask(layer) is not None
    assert unsupported_features(layer) == []


@pytest.mark.parametrize(
    "entry, pose",
    [
        ({}, Pose(matrix=np.array([[1.0, 0, 3], [0, 1, 0], [0, 0, 1]]))),
        ({"original": True}, None),
    ],
    ids=["keyframes", "material"],
)
def test_a_mask_on_a_moved_image_is_left_out_and_reported(entry, pose):
    # the image moves and the mask would stay where it is
    layer = masked_layer(**entry)
    layer._pose = pose
    assert leaf_mask(layer) is None
    assert unsupported_features(layer) == [Feature.LAYER_MASK]


def masked_folder_layer(blend=0):
    layer = make_layer(mask=1168)
    layer.metadata.layer_folder = 1
    layer.metadata.layer_composite = blend
    layer._children = []
    plane = np.full((1, 1), 255, np.uint8)
    layer._raster[7] = LayerEntry(type="group", image=None, mask=plane)
    return layer


def test_a_drawn_folder_mask_is_not_reported():
    assert unsupported_features(masked_folder_layer()) == []


def test_a_pass_through_folders_mask_is_reported():
    assert unsupported_features(masked_folder_layer(blend=30)) == [Feature.LAYER_MASK]


def test_a_mask_on_a_layer_with_no_images_is_reported():
    layer = make_layer(mask=1168)
    del layer._raster
    assert unsupported_features(layer) == [Feature.LAYER_MASK]


def test_a_mask_on_a_layer_with_a_border_is_drawn(monkeypatch):
    # the mask hides the フチ too (#241)
    monkeypatch.setattr(leaf, "edge_effect", lambda layer: object())
    layer = masked_layer()
    assert leaf_mask(layer) is not None
    assert Feature.LAYER_MASK not in unsupported_features(layer)


def test_audio_layer_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["AudioLayer"] = 1
    assert LayerRecord.from_row(row).audio_layer == 1.0


def warnings_of(caplog):
    return [r for r in caplog.records if hasattr(r, UNSUPPORTED_LOG_KEY)]


def test_compositing_such_a_layer_warns_once(caplog, monkeypatch):
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    monkeypatch.setattr(comp, "_get_const", lambda layer: (1.0, 1.0))
    monkeypatch.setattr(comp, "_apply_source", lambda *a: None)
    both = make_layer(keyframes=1.0, effect=1.0)
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.unsupported"):
        comp.apply(make_layer())
        comp.apply(make_layer(keyframes=1.0, visible=False))  # not composited
        assert not warnings_of(caplog)
        comp.apply(both)
        comp.apply(both)  # the same layer again (another row or cel)
    (record,) = warnings_of(caplog)
    assert getattr(record, UNSUPPORTED_LOG_KEY) == (
        7,
        "L",
        ["layer keyframes", "layer effects"],
    )
    assert "'L' (id 7)" in record.getMessage()


def test_a_layer_drawing_nothing_does_not_warn(caplog, monkeypatch):
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    monkeypatch.setattr(comp, "_get_source", lambda layer, boxed: None)
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.unsupported"):
        comp.apply(make_layer(keyframes=1.0))
    assert not warnings_of(caplog)


def test_layers_of_a_clipping_chain_warn(caplog, monkeypatch):
    # the chain path draws base and clipped layers without apply() (#103 review)
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    monkeypatch.setattr(comp, "_apply_source", lambda *a: None)
    base = make_layer(effect=1.0, layer_id=1)
    clipped = make_layer(keyframes=1.0, layer_id=2)
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.unsupported"):
        assert comp.apply_clipping_chain(base, [clipped])
    assert [getattr(r, UNSUPPORTED_LOG_KEY)[2] for r in warnings_of(caplog)] == [
        ["layer effects"],
        ["layer keyframes"],
    ]


def test_filter_layer_info_is_ignored(test000_clip):
    """A colour-correction layer keeps its settings in FilterLayerInfo (#154)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LayerType"] = LayerKind.FILTER_MASKED
    row["FilterLayerInfo"] = b"\x00\x00\x00\x03"
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


@pytest.mark.parametrize("layer_type", [LayerKind.FILTER, LayerKind.FILTER_MASKED])
def test_an_adjustment_layer_is_reported(layer_type):
    """clip-tools cannot apply a colour correction (#154)."""
    assert unsupported_features(make_layer(layer_type=layer_type)) == [
        "adjustment layer"
    ]
    assert unsupported_features(make_layer(layer_type=LayerKind.RASTER)) == []


def test_a_clipped_adjustment_layer_warns_although_nothing_is_drawn(caplog):
    """A tone curve is usually clipped onto the layer under it; it holds no
    image, so the warning comes from the attempt to draw it (#154)."""
    base = make_layer(layer_id=1)
    curve = make_layer(layer_id=2, layer_type=LayerKind.FILTER_MASKED)
    curve._raster = {}
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    with caplog.at_level(logging.WARNING):
        comp.apply_clipping_chain(base, [curve])
    assert [getattr(r, UNSUPPORTED_LOG_KEY)[2] for r in warnings_of(caplog)] == [
        ["adjustment layer"]
    ]


@pytest.mark.parametrize(
    "kind", [dict(layer_type=LayerKind.FILTER), dict(scene_3d=2.0)]
)
def test_a_hidden_layer_read_for_its_clipping_shape_does_not_warn(caplog, kind):
    """composite() reads a hidden layer's alpha as the clipping base of the
    layers above it (_own_alpha); nothing of it is drawn, so it is not
    reported (#154). Shown, it is."""
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    for visible, warned in [(False, []), (True, [1])]:
        layer = make_layer(layer_id=1, visible=visible, **kind)
        layer._raster = {}
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            comp._own_alpha(layer)
        assert [
            getattr(r, UNSUPPORTED_LOG_KEY)[0] for r in warnings_of(caplog)
        ] == warned


def test_gradation_fill_info_is_read(test000_clip):
    """A べた塗り / グラデーション layer keeps its colours in GradationFillInfo
    (#155)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["GradationFillInfo"] = b"\x00\x00\x01\x2c"
    assert LayerRecord.from_row(row).gradation_fill_info == b"\x00\x00\x01\x2c"


def test_a_gradient_layer_warns_although_nothing_is_drawn(caplog):
    """CSP draws it from its colours; the file holds no image of it (#155)."""
    layer = make_layer()
    layer.metadata.gradation_fill_info = b"\x00"
    assert unsupported_features(layer) == ["gradient layer"]
    layer._raster = {}
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    with caplog.at_level(logging.WARNING):
        comp.apply(layer)
    assert [getattr(r, UNSUPPORTED_LOG_KEY)[2] for r in warnings_of(caplog)] == [
        ["gradient layer"]
    ]


def test_a_drawn_gradient_layer_is_not_reported(caplog):
    """clip_tools.gradient_render drew it (#220)."""
    layer = make_layer()
    layer.metadata.gradation_fill_info = b"\x00"
    layer._raster[7].type = "gradient"
    assert unsupported_features(layer) == []
    assert not drawn_from_settings(layer)


def test_mask_preview_colour_columns_are_read(test000_clip):
    """A layer mask has its own preview colour settings (#156)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["UsePreviewMaskColorType"] = 0
    row["PreviewMaskBinarize"] = 0
    row["PreviewMaskThreshold"] = 2147483648
    assert LayerRecord.from_row(row).use_preview_mask_color_type == 0.0


def test_the_mask_preview_colour_is_reported_only_when_on():
    layer = make_layer()
    layer.metadata.use_preview_mask_color_type = 0.0
    assert unsupported_features(layer) == []
    layer.metadata.use_preview_mask_color_type = 1.0
    assert unsupported_features(layer) == ["preview color"]


def test_every_feature_has_one_check_in_the_order_it_is_named():
    # #161: a Feature without a check would never be reported
    assert [c.feature for c in _CHECKS] == list(Feature)


def test_a_feature_reads_as_its_name():
    assert str(Feature.LAYER_MASK) == "layer mask"
    assert f"{Feature.GRADIENT_LAYER}" == "gradient layer"
    assert Feature.LAYER_3D == "3D layer"


@pytest.mark.parametrize(
    ("layer", "expected"),
    [
        (make_layer(scene_3d=2.0), True),
        (make_layer(layer_type=LayerKind.FILTER), True),
        (make_layer(mask=1168), False),
        (make_layer(keyframes=1.0, preview_color=1.0), False),
        (make_layer(), False),
    ],
)
def test_drawn_from_settings_is_the_layers_with_no_image(layer, expected):
    assert drawn_from_settings(layer) is expected


def test_drawn_from_settings_includes_a_gradient_layer():
    layer = make_layer()
    layer.metadata.gradation_fill_info = b"\x00"
    assert drawn_from_settings(layer)


def test_collect_unsupported_lists_each_layer_once_while_in_the_block():
    with collect_unsupported() as found:
        warn_unsupported(make_layer(mask=1168))
        warn_unsupported(make_layer(mask=1168))  # the file opened again: a new object
        warn_unsupported(make_layer(mask=1168, layer_id=8))
        warn_unsupported(make_layer())  # nothing unsupported
    warn_unsupported(make_layer(mask=1168, layer_id=9))  # after the block
    assert found == [
        UnsupportedLayer(7, "L", [Feature.LAYER_MASK]),
        UnsupportedLayer(8, "L", [Feature.LAYER_MASK]),
    ]


def test_collect_unsupported_tells_layers_without_an_id_by_name_and_features():
    a, b = (
        make_layer(mask=1168, layer_id=None),
        make_layer(keyframes=1.0, layer_id=None),
    )
    with collect_unsupported() as found:
        for layer in (a, b, make_layer(mask=1168, layer_id=None)):
            warn_unsupported(layer)
    assert [f.features for f in found] == [["layer mask"], ["layer keyframes"]]
