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


def test_an_image_material_linked_to_a_file_loads(test000_clip):
    """A layer linked to an outside image file carries its link's bookkeeping
    (#234): none of it changes what the layer draws."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LinkLayerItemUUID"] = "7859dbc67b-3945-da85-9f14-a145569b00"
    row["LinkLayerLastUpdate"] = 2227649498849299
    row["LinkLayerLastModifiedCount"] = 0
    row["LinkLayerInfo"] = b"\x03\xe9"
    row["LinkLayerRenderSettings"] = b"\x03\xe8"
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_a_linked_layer_with_a_link_time_loads(test000_clip):
    """Some linked layers also carry a link time (#248): bookkeeping that does
    not change what the layer draws."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LinkLayerItemUUID"] = "2d456e4496-8549-9a82-e902-b195c90ec3"
    row["LinkLayerTime"] = 1.6666666666666667e-05
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_a_linked_layer_with_a_timeline_link_time_loads(test000_clip):
    """A linked layer can carry a second link time (#259): bookkeeping too."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LinkLayerTime"] = 2.0416833333333333
    row["LinkLayerTimeForTimeLine"] = 0.8333499999999998
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_a_masked_layer_with_keyframes_loads(test000_clip):
    """A masked layer with keyframes keeps the mask it had before them, with
    its box and offset, and how CSP refreshed the mask (#260)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    values = {
        "DrawToMaskOffscreenType": 30,
        "DrawToMaskMipmapType": 20,
        "SetMaskThumbnailInfoType": 10,
        "TimeLineOriginalMaskMipmap": 1723,
        "TimeLineMaskOriginalLeft": 1472,
        "TimeLineMaskOriginalTop": 1322,
        "TimeLineMaskOriginalRight": 3812,
        "TimeLineMaskOriginalBottom": 2976,
        "TimeLineMaskOriginalOffsetX": 0,
        "TimeLineMaskOriginalOffsetY": 0,
    }
    for column, value in values.items():
        row[column] = value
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


def test_stream_line_index_is_ignored(test000_clip):
    """A 集中線 layer points at its own strokes in VectorObjectList (#217)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["StreamLineIndex"] = 7
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_gradient_colour_mixing_and_mask_aspect_are_ignored(test000_clip):
    """A gradient layer saved by a newer CSP carries a colour-mixing setting,
    and a masked one a mask aspect flag (#218)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["GradationFillColorMixingInfo"] = "1"
    row["TimeLineMaskFixAspectRatio"] = 1
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_draw_upper_mipmap_for_line_is_ignored(test000_clip):
    """Newer CSP writes two columns on some raster layers (#195): a flag,
    0 (off) in every file seen, and a small kind number that is not an index
    into Mipmap. With the flag off the layer draws from its own pixels."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["DrawUpperMipmapForLineFlag"] = 0
    row["DrawUpperMipmapForLineIndex"] = 2
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


def test_draw_upper_mipmap_for_line_turned_on_still_raises(test000_clip):
    """Only the off state is known: a layer with the flag on stops the load
    instead of drawing without the feature."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["DrawUpperMipmapForLineFlag"] = 1
    row["DrawUpperMipmapForLineIndex"] = 2
    with pytest.raises(ValueError, match="DrawUpperMipmapForLineFlag"):
        LayerRecord.from_row(row)


def test_a_ruler_shape_is_not_drawn():
    """The ruler's VectorObjectList row carries its host layer's id, so it would
    replace the layer's strokes if drawn (#149). Other vectors stay."""
    import pandas as pd

    from clip_tools.processing import drop_rulers

    dfs = {
        "Layer": pd.DataFrame(
            {"MainId": [5, 6, 7], "RulerVectorIndex": [264.0, None, 265.0]}
        ),
        "VectorObjectList": pd.DataFrame(
            {
                "MainId": [263, 264, 265, 266],
                # 265 is not layer 7's own row: not its ruler
                "LayerId": [5, 5, 6, 7],
                "VectorData": [b"extrnlidA", b"extrnlidB", b"extrnlidC", None],
            }
        ),
    }
    clip_data = {
        "extrnlidA": b"strokes",
        "extrnlidB": b"ruler",
        "extrnlidC": b"strokes",
    }
    drop_rulers(clip_data, dfs)
    assert clip_data == {"extrnlidA": b"strokes", "extrnlidC": b"strokes"}


def test_a_stream_line_layer_keeps_its_strokes():
    """StreamLineIndex points at the layer's own strokes, not at a ruler: they
    stay to be drawn (#217)."""
    import pandas as pd

    from clip_tools.processing import drop_rulers

    dfs = {
        "Layer": pd.DataFrame(
            {"MainId": [497], "RulerVectorIndex": [None], "StreamLineIndex": [7.0]}
        ),
        "VectorObjectList": pd.DataFrame(
            {"MainId": [7], "LayerId": [497], "VectorData": [b"extrnlidS"]}
        ),
    }
    clip_data = {"extrnlidS": b"strokes"}
    drop_rulers(clip_data, dfs)
    assert clip_data == {"extrnlidS": b"strokes"}


def test_rulers_are_dropped_before_vectors_are_drawn(test000_clip_path, monkeypatch):
    """ClipImage.open leaves the rulers out before it draws the vectors (#149)."""
    import clip_tools.api.clip_image as clip_image

    calls = []
    for name in ("drop_rulers", "rasterize_vectors"):
        real = getattr(clip_image, name)
        monkeypatch.setattr(
            clip_image, name, lambda *a, _n=name, _f=real: (calls.append(_n), _f(*a))[1]
        )
    clip_image.ClipImage.open(str(test000_clip_path))
    assert calls == ["drop_rulers", "rasterize_vectors"]


def test_selection_layer_columns_are_ignored(test000_clip):
    """A selection layer (選択範囲レイヤー) marks itself with two columns (#150)."""
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["LayerType"] = 513
    row["SelectAreaLayerInfo"] = 1
    row["SelectAreaQuickMask"] = 0
    assert LayerRecord.from_row(row).layer_name == row["LayerName"]


@pytest.mark.parametrize("select_area, shown", [(1.0, False), (None, True)])
def test_a_selection_layer_is_not_drawn(select_area, shown):
    """CSP never exports a selection layer, even when it is shown (#150).
    Other layers are drawn as before."""
    from types import SimpleNamespace

    from clip_tools.composite.compositor import Compositor

    meta = SimpleNamespace(layer_type=513, select_area_layer_info=select_area)
    layer = SimpleNamespace(visible=True, metadata=meta)
    assert Compositor((0, 0, 1, 1), None, None, isolated=True).is_shown(layer) is shown


def test_the_selection_mark_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["SelectAreaLayerInfo"] = 1
    assert LayerRecord.from_row(row).select_area_layer_info == 1.0


@pytest.mark.parametrize(
    "output_attribute, shown",
    [(1.0, False), (3.0, False), (2.0, True), (0.0, True), (None, True)],
)
def test_a_layer_left_out_of_the_output_is_not_drawn(output_attribute, shown):
    """CSP leaves a layer whose output attribute has bit 0 set out of its
    export, even when it is shown (#189)."""
    from types import SimpleNamespace

    from clip_tools.composite.compositor import Compositor

    meta = SimpleNamespace(layer_type=1, output_attribute=output_attribute)
    layer = SimpleNamespace(visible=True, metadata=meta)
    assert Compositor((0, 0, 1, 1), None, None, isolated=True).is_shown(layer) is shown


def test_the_output_attribute_is_read(test000_clip):
    row = list(test000_clip)[0]._record.iloc[0].copy()
    row["OutputAttribute"] = 1
    assert LayerRecord.from_row(row).output_attribute == 1.0
