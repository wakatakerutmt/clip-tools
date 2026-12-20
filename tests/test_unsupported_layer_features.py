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

from clip_tools.composite.compositor import (
    UNSUPPORTED_LOG_KEY,
    Compositor,
    unsupported_features,
)
from clip_tools.types import LayerRecord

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


@pytest.mark.parametrize(
    "columns", [KEYFRAME_COLUMNS, EFFECT_COLUMNS, AUDIO_COLUMNS, PREVIEW_COLOR_COLUMNS]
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
):
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=keyframes,
        layer_effect_attached=effect,
        audio_layer=audio,
        use_preview_color_type=preview_color,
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


def test_use_preview_color_type_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["UsePreviewColorType"] = 1
    assert LayerRecord.from_row(row).use_preview_color_type == 1.0


def test_audio_layer_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["AudioLayer"] = 1
    assert LayerRecord.from_row(row).audio_layer == 1.0


def warnings_of(caplog):
    return [r for r in caplog.records if hasattr(r, UNSUPPORTED_LOG_KEY)]


def test_compositing_such_a_layer_warns_once(caplog, monkeypatch):
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    monkeypatch.setattr(comp, "_get_mask", lambda layer: (1.0, 1.0))
    monkeypatch.setattr(comp, "_get_const", lambda layer: (1.0, 1.0))
    monkeypatch.setattr(comp, "_apply_source", lambda *a: None)
    both = make_layer(keyframes=1.0, effect=1.0)
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.compositor"):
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
    monkeypatch.setattr(comp, "_get_object", lambda layer: (None, None, None))
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.compositor"):
        comp.apply(make_layer(keyframes=1.0))
    assert not warnings_of(caplog)


def test_layers_of_a_clipping_chain_warn(caplog, monkeypatch):
    # the chain path draws base and clipped layers without apply() (#103 review)
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    monkeypatch.setattr(comp, "_apply_source", lambda *a: None)
    base = make_layer(effect=1.0, layer_id=1)
    clipped = make_layer(keyframes=1.0, layer_id=2)
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.compositor"):
        assert comp.apply_clipping_chain(base, [clipped])
    assert [getattr(r, UNSUPPORTED_LOG_KEY)[2] for r in warnings_of(caplog)] == [
        ["layer effects"],
        ["layer keyframes"],
    ]
