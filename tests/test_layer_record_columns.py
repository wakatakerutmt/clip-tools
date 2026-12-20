"""LayerRecord.from_row and the Layer columns CSP adds over time."""

from __future__ import annotations

import pytest

from clip_tools.types import LayerRecord


def test_refer_layer_is_ignored(test000_clip):
    """A layer set as a reference layer (参照レイヤー) still loads (#101).

    ReferLayer is 1 on reference layers and NULL elsewhere. It only tells
    fill tools which lines to look at, so it has no part in the composite.
    test000.clip predates the column, so graft it onto a real row.
    """
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["ReferLayer"] = 1
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_unknown_column_still_raises(test000_clip):
    """The ignore list stays narrow: a column nobody has seen still stops the load."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["NoSuchColumn"] = 1
    with pytest.raises(ValueError, match="NoSuchColumn"):
        LayerRecord.from_row(row)


def test_layer_effect_edge_new_render_is_read(test000_clip):
    """A newer CSP marks the フチ it draws the newer way (#112)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LayerEffectEdgeNewRender"] = 1
    assert LayerRecord.from_row(row).layer_effect_edge_new_render == 1.0


def test_text_layer_version_is_ignored(test000_clip):
    """A text layer saved by a newer CSP carries TextLayerVersion (#132)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["TextLayerVersion"] = 16814081
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_layer_effect_version_flags_are_ignored(test000_clip):
    """A newer CSP marks the version of a layer's effect settings (#133), one
    column per version like the 3D layer's Has1_0_<n>."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LayerEffectHas1_0_19"] = 1
    row["LayerEffectHas1_0_25"] = 1  # a later version: matched by name
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_names_like_a_version_flag_still_raise(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LayerEffectHas2"] = 1
    with pytest.raises(ValueError, match="LayerEffectHas2"):
        LayerRecord.from_row(row)


def test_layer_mask_extent_is_ignored(test000_clip):
    """A layer with a layer mask carries the box the mask covers (#134)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    for side, value in zip(("Left", "Top", "Right", "Bottom"), (990, 726, 1460, 1299)):
        row[f"TimeLineMaskExtent{side}"] = value
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_ruler_index_is_ignored(test000_clip):
    """A layer with a ruler (定規) attached points at the ruler's shape (#149)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["RulerVectorIndex"] = 264
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_a_ruler_shape_is_not_drawn():
    """The ruler's VectorObjectList row carries its host layer's id, so it would
    replace the layer's strokes if drawn (#149). Other vectors stay."""
    import pandas as pd

    from clip_tools.processing import drop_rulers

    dfs = {
        "Layer": pd.DataFrame({"MainId": [5, 6], "RulerVectorIndex": [264.0, None]}),
        "VectorObjectList": pd.DataFrame(
            {
                "MainId": [263, 264],
                "LayerId": [5, 5],
                "VectorData": [b"extrnlidA", b"extrnlidB"],
            }
        ),
    }
    clip_data = {"extrnlidA": b"strokes", "extrnlidB": b"ruler", "other": {}}
    drop_rulers(clip_data, dfs)
    assert clip_data == {"extrnlidA": b"strokes", "other": {}}
