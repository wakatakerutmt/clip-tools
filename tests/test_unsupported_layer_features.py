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

from clip_tools.composite.compositor import Compositor, unsupported_features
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


@pytest.mark.parametrize("columns", [KEYFRAME_COLUMNS, EFFECT_COLUMNS])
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


def _layer(keyframes=None, effect=None, visible=True):
    meta = types.SimpleNamespace(
        timeline_layer_keyframe_enabled=keyframes,
        layer_effect_attached=effect,
        layer_folder=0,
    )
    rgba = np.zeros((1, 1, 4), np.uint8)
    return types.SimpleNamespace(
        layer_id=7,
        name="L",
        visible=visible,
        metadata=meta,
        _raster={7: types.SimpleNamespace(type="raster", image=rgba)},
        _canvas_size=(1, 1),
        bbox=(0, 0, 1, 1),
    )


def test_unsupported_features_names_what_the_layer_uses():
    assert unsupported_features(_layer()) == []
    assert unsupported_features(_layer(keyframes=0.0, effect=0.0)) == []
    assert unsupported_features(_layer(keyframes=1.0)) == ["layer keyframes"]
    assert unsupported_features(_layer(effect=1.0)) == ["layer effects"]
    assert unsupported_features(types.SimpleNamespace()) == []


def test_compositing_such_a_layer_warns(caplog, monkeypatch):
    comp = Compositor((0, 0, 1, 1), None, None, isolated=True)
    monkeypatch.setattr(comp, "_get_object", lambda layer: (None, None, None))
    with caplog.at_level(logging.WARNING, logger="clip_tools.composite.compositor"):
        comp.apply(_layer())
        assert not caplog.records
        comp.apply(_layer(keyframes=1.0, visible=False))  # not composited: no warning
        assert not caplog.records
        comp.apply(_layer(keyframes=1.0, effect=1.0))
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert (
        "layer keyframes" in message and "layer effects" in message and "'L'" in message
    )
