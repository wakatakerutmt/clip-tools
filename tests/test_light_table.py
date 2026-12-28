"""Light table (onion-skin) tint."""

from __future__ import annotations


import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Issue #61 — light_table_info (onion-skin) tint
# ---------------------------------------------------------------------------


def test_parse_light_table_info_empty_blob():
    """Empty / None blob returns None — nothing to apply."""
    from clip_tools.structs.blob_parsers import parse_light_table_info

    assert parse_light_table_info(None) is None
    assert parse_light_table_info(b"") is None


def test_parse_light_table_info_full_blob():
    """Full 356-byte blob from a real light-table reference cel decodes every known
    field: UUID link, transform defaults, and bool flags."""
    from clip_tools.structs.blob_parsers import parse_light_table_info

    blob = (
        b"\x01\x01\x01\x08typename\x06\x00\x01\x01I\x00\x00"
        b"\x01O\x01\x01\x01\x08typename\x06\x00\x01\x10"
        b"\x01\x0creferlayerid\x06\x00"
        b"\x01\thalfcolor\x11\x01\x00"
        b"\x01\x07opacity\x13\x02\x01\x00"
        b"\x01\rrotatecenterx\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
        b"\x01\x0clinkfilepath\x06\x00"
        b"\x01\x07centerx\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x07centery\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x06scalex\x15\x08@Y\x00\x00\x00\x00\x00\x00"
        b"\x01\x07visible\x11\x01\x01"
        b"\x01\rrotatecentery\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x08rotation\x15\x08\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x01\x0cusedrawcolor\x11\x01\x00"
        b"\x01\x06scaley\x15\x08@Y\x00\x00\x00\x00\x00\x00"
        b"\x01\rclearonregist\x11\x01\x01"
        b"\x01\x0cisselfmirror\x11\x01\x01"
    )
    info = parse_light_table_info(blob)
    assert info is not None
    assert info.link_layer_id == "9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    assert info.refer_layer_id == ""
    assert info.link_file_path == ""
    assert info.half_color is False
    assert info.use_draw_color is False
    assert info.visible is True
    assert info.clear_on_regist is True
    assert info.is_self_mirror is True
    assert info.opacity == 256
    assert info.scale_x == pytest.approx(100.0)
    assert info.scale_y == pytest.approx(100.0)
    assert info.center_x == 0.0
    assert info.rotation == 0.0


def test_parse_light_table_info_one_byte_short():
    """CSP stores a short that fits in one byte with a 1-byte length (the
    light table of a layer at opacity 51 has ``opacity`` = ``13 01 33``)."""
    from clip_tools.structs.blob_parsers import parse_light_table_info

    blob = (
        b"\x01\x01\x01\x08typename\x06\x00"
        b"\x01\x07opacity\x13\x01\x33"
        b"\x01\x0blinklayerid\x06\x01$9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"
    )
    info = parse_light_table_info(blob)
    assert info.opacity == 51
    assert info.link_layer_id == "9cf8ee5e8a-9f4a-fab7-311f-6ce38cec6f"


def test_canvas_record_onion_skin_normalizes_uint32_to_byte():
    """Canvas.OnionSkin*Color* columns are uint32 (0..0xFFFFFFFF); the
    record normalizes them to 0..255 bytes. Checks an observed real-file
    behind-color encoding: R=0xFFFFFFFF → 255, G=0 → 0, B=0 → 0 = pure red."""

    from clip_tools.sqlite_records import CanvasRecord

    row = pd.Series(
        {
            "_PW_ID": 1,
            "MainId": 1,
            "CanvasUnit": 0,
            "CanvasWidth": 2340.0,
            "CanvasHeight": 1654.0,
            "CanvasResolution": 200.0,
            "CanvasChannelBytes": 1,
            "CanvasRootFolder": 2,
            "CanvasCurrentLayer": 0,
            "BrushStyleManager": 0,
            "Canvas3DModelDataLoaderIndex": 0,
            "OnionSkinUseColor": 1,
            "OnionSkinHalfColor": 0,
            "OnionSkinBehindColorRed": 0xFFFFFFFF,
            "OnionSkinBehindColorGreen": 0,
            "OnionSkinBehindColorBlue": 0,
            "OnionSkinFrontColorRed": 0,
            "OnionSkinFrontColorGreen": 0,
            "OnionSkinFrontColorBlue": 0xFFFFFFFF,
        }
    )
    canvas = CanvasRecord.from_row(row)
    assert canvas.onion_skin_use_color == 1
    assert canvas.onion_skin_behind_color == (255, 0, 0)
    assert canvas.onion_skin_front_color == (0, 0, 255)


def test_canvas_time_lapse_columns_are_ignored():
    """A canvas that records a time-lapse still loads (#131): its manager index
    and codec say how the recording is kept, not how the canvas is drawn."""

    from clip_tools.sqlite_records import CanvasRecord

    row = pd.Series(
        {
            "_PW_ID": 1,
            "MainId": 1,
            "CanvasUnit": 0,
            "CanvasWidth": 2340.0,
            "CanvasHeight": 1654.0,
            "CanvasResolution": 200.0,
            "CanvasChannelBytes": 1,
            "CanvasRootFolder": 2,
            "CanvasCurrentLayer": 0,
            "BrushStyleManager": 0,
            "Canvas3DModelDataLoaderIndex": 0,
            "TimeLapseManagerIndex": 2,
            "TimeLapseCodec": 2,
        }
    )
    assert CanvasRecord.from_row(row).canvas_width == 2340.0


def test_canvas_nombre_flag_is_ignored():
    """A comic canvas records whether its page-number layer was made (#148)."""

    from clip_tools.sqlite_records import CanvasRecord

    row = pd.Series(
        {
            "_PW_ID": 1,
            "MainId": 1,
            "CanvasUnit": 0,
            "CanvasWidth": 2340.0,
            "CanvasHeight": 1654.0,
            "CanvasResolution": 200.0,
            "CanvasChannelBytes": 1,
            "CanvasRootFolder": 2,
            "CanvasCurrentLayer": 0,
            "BrushStyleManager": 0,
            "Canvas3DModelDataLoaderIndex": 0,
            "ComicStoryLayerCreated": 1,
            "ComicNombreLayerCreated": 0,
        }
    )
    assert CanvasRecord.from_row(row).canvas_width == 2340.0
