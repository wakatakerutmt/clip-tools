"""Text layers whose pixels are not stored in the .clip.

CSP keeps most text layers as settings only and draws the glyphs when the
file is opened. clip-tools used to composite them as transparent, so a note
written with the text tool was missing from the output.
"""

from __future__ import annotations

import struct
import types

import numpy as np
import pandas as pd
import pytest

from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.compositor import _leaf_raster
from clip_tools.constants import TextStylingType, TextWindowType
from clip_tools.structs.text_attributes import (
    FontStyleBlock,
    TextAttributes,
    process_text_attributes,
)
from clip_tools.text_render import add_text_layers, font_candidates, render_text
from clip_tools.types import LayerEntry

CANVAS = (120, 200)  # (height, width)


def _tlv(tag: int, value: bytes) -> bytes:
    return struct.pack("<II", tag, len(value)) + value


def _blob(color_u32=(0xFFFFFFFF, 0, 0x278F278F), bbox=(20, 30, 120, 60)) -> bytes:
    head = struct.pack("<IIII", 11, 4, 0, 0)  # header, fs len, 0 styles, mystery
    chunks = struct.pack("<III", 8, 0, 0)  # len 8: 0 chunks + mirror
    return (
        head
        + chunks
        + _tlv(34, struct.pack("<III", *color_u32))
        + _tlv(42, struct.pack("<iiii", *bbox))
    )


def _attrs(bbox=(20, 30, 120, 60), color=(1.0, 0.0, 0.15), window=None, styling=None):
    style = FontStyleBlock(
        num_chars_in_style=0,
        num_bytes=0,
        styling=styling or TextStylingType.NONE,
        window=window or TextWindowType.NONE,
        color=(255, 255, 255),
        color_padding=b"",
        style_flag=0,
        font_name_length=0,
        font_name="",
        tail_field=0,
    )
    return TextAttributes(
        header=11,
        font_styles_section_length=0,
        num_font_styles=1,
        mystery_a=0,
        font_styles=[style],
        chunks_section_length=0,
        num_chunks=0,
        mystery_a_mirror=0,
        chunks=[],
        tlv_records=[],
        default_font_name="ＭＳ Ｐゴシック",
        text_color=color,
        text_bbox=bbox,
    )


def test_text_color_is_read_unsigned():
    # Full red is 0xFFFFFFFF; a signed read made it -1 (no red at all).
    attrs = process_text_attributes(_blob())
    r, g, b = (round(c * 255) for c in attrs.text_color)
    assert (r, g, b) == (255, 0, 39)
    assert attrs.text_bbox == (20, 30, 120, 60)


def test_render_text_fills_the_box_in_the_text_colour():
    img = render_text("あいうABC", _attrs(), CANVAS)
    assert img.shape == (*CANVAS, 4)
    alpha = img[..., 3]
    ys, xs = np.nonzero(alpha > 64)
    assert ys.size > 50
    # Ink stays in the box (4 px of room for glyph overhang)...
    assert xs.min() >= 16 and xs.max() < 124
    assert ys.min() >= 26 and ys.max() < 64
    # ...and spans most of its width, as CSP sizes the box to the text.
    assert xs.max() - xs.min() > 80
    assert tuple(img[ys[0], xs[0], :3]) == (255, 0, 38)


def test_render_text_puts_each_line_in_its_own_band():
    img = render_text("あい\r\nうえ", _attrs(bbox=(10, 10, 110, 90)), CANVAS)
    alpha = img[..., 3] > 64
    assert alpha[10:50].any() and alpha[50:90].any()


def test_special_window_is_outlined_text_in_the_font_style_colour():
    img = render_text("ep#13", _attrs(window=TextWindowType.SPECIAL), CANVAS)
    solid = img[img[..., 3] == 255][:, :3]
    # White glyphs (the font style colour, not TLV 34's red) in a black edge.
    assert (solid.min(axis=1) == 255).sum() > 20
    assert (solid.max(axis=1) == 0).sum() > 20
    assert not ((solid[:, 0] > 200) & (solid[:, 1] < 50)).any()


def test_layer_offset_moves_the_box():
    plain = render_text("あいう", _attrs(), CANVAS)[..., 3] > 64
    moved = render_text("あいう", _attrs(), CANVAS, offset=(30, -10))[..., 3] > 64
    ys, xs = np.nonzero(plain)
    ys2, xs2 = np.nonzero(moved)
    assert (xs2.min() - xs.min(), ys2.min() - ys.min()) == (30, -10)


def test_the_font_style_font_wins_over_the_default(monkeypatch):
    import clip_tools.text_render as tr

    asked = []
    real = tr.load_font
    monkeypatch.setattr(
        tr,
        "load_font",
        lambda name, px, bold=False: asked.append(name) or real(name, px, bold),
    )
    attrs = _attrs()
    attrs.font_styles[0].font_name = "Arial Black"
    render_text("ep", attrs, CANVAS)
    assert asked == ["Arial Black"]


def test_render_text_without_box_or_text_draws_nothing():
    assert render_text("abc", _attrs(bbox=None), CANVAS) is None
    assert render_text("  ", _attrs(), CANVAS) is None


def test_font_candidates_prefer_the_named_font_then_same_kind():
    assert font_candidates("ＭＳ Ｐゴシック")[0] == ("msgothic.ttc", 1)
    assert font_candidates("ＭＳ 明朝")[0] == ("msmincho.ttc", 0)
    assert any("明朝" in f for f, _ in font_candidates("小塚明朝 Pro M"))
    assert font_candidates("x", bold=True)[0] != font_candidates("x")[0]


def _layer_df():
    return pd.DataFrame(
        {
            "MainId": [7, 8, 9],
            "TextLayerAttributes": [_blob(), _blob(), None],
            "TextLayerString": ["OK".encode(), "NG".encode(), None],
        }
    )


def test_add_text_layers_draws_only_layers_without_a_raster():
    stored = LayerEntry(type="raster", image=np.zeros((*CANVAS, 4), np.uint8))
    raster = {8: stored}
    add_text_layers(raster, _layer_df(), CANVAS)
    assert raster[7].type == "text" and raster[7].image[..., 3].any()
    assert raster[8] is stored
    assert 9 not in raster


def test_add_text_layers_respects_touched_layer_ids():
    raster = {}
    add_text_layers(raster, _layer_df(), CANVAS, touched_layer_ids=[8])
    assert set(raster) == {8}


def test_compositor_uses_text_entries():
    entry = LayerEntry(type="text", image=np.ones((*CANVAS, 4), np.uint8))
    layer = types.SimpleNamespace(layer_id=1, _raster={1: entry})
    assert _leaf_raster(layer) is entry.image


def test_drawn_text_is_placed_at_the_canvas_origin():
    # The drawn raster is canvas-sized, so the stored text offsets must not
    # move it again.
    entry = LayerEntry(type="text", image=np.ones((*CANVAS, 4), np.uint8))
    meta = types.SimpleNamespace(
        text_layer_type=0.0,
        text_layer_attributes=_blob(),
        layer_offset_x=5,
        layer_offset_y=6,
        draw_to_render_offscreen_type=40.0,
        layer_render_offscr_offset_x=0,
        layer_render_offscr_offset_y=0,
    )
    fake = types.SimpleNamespace(
        metadata=meta,
        _raster={1: entry},
        layer_id=1,
        _text_attrs=None,
        _canvas_size=CANVAS,
    )
    assert ClipLayer.bbox.fget(fake) == (0, 0, 0, 0)


def ink_box(img):
    ys, xs = np.nonzero(img[..., 3] > 64)
    return xs.min(), ys.min(), xs.max(), ys.max()


def test_a_trailing_line_break_does_not_shrink_the_text():
    # CSP's box leaves the empty last line out.
    assert ink_box(render_text("あいう\r\n", _attrs(), CANVAS)) == ink_box(
        render_text("あいう", _attrs(), CANVAS)
    )


def test_centred_lines_are_centred_in_the_box():
    from clip_tools.structs.text_attributes import ParagraphRun

    attrs = _attrs(bbox=(10, 10, 190, 90))
    attrs.paragraph_align = [ParagraphRun(start=0, length=12, unk1=0, value=2, unk2=0)]
    img = render_text("あいうえおかきく\r\nあ", attrs, CANVAS)
    x0, _, x1, _ = ink_box(img[50:])
    assert abs((x0 + x1) / 2 - 100) < 8


def test_bold_italic_is_drawn_bold(monkeypatch):
    import clip_tools.text_render as tr

    asked = []
    real = tr.load_font
    monkeypatch.setattr(
        tr,
        "load_font",
        lambda name, px, bold=False: asked.append(bold) or real(name, px, bold),
    )
    render_text("ab", _attrs(styling=TextStylingType.BOLD_ITALIC), CANVAS)
    assert asked == [True]


def test_a_missing_text_string_reads_as_nan_without_failing(caplog):
    df = _layer_df()
    df.loc[0, "TextLayerString"] = np.nan
    raster = {}
    add_text_layers(raster, df, CANVAS)
    assert 7 not in raster and 8 in raster
    assert "Could not draw" not in caplog.text


def length_prefixed_records(*items: bytes) -> bytes:
    return b"".join(struct.pack("<I", len(i)) + i for i in items)


def test_every_text_block_is_drawn(caplog):
    """The blocks after the first, each in its own box, are drawn too (#135)."""
    df = pd.DataFrame(
        {
            "MainId": [7],
            "TextLayerAttributes": [_blob(bbox=(10, 10, 60, 40))],
            "TextLayerString": ["あ".encode()],
            "TextLayerStringArray": [
                length_prefixed_records("い".encode(), "う".encode())
            ],
            "TextLayerAttributesArray": [
                length_prefixed_records(
                    _blob(bbox=(80, 10, 130, 40)), _blob(bbox=(140, 70, 190, 100))
                )
            ],
        }
    )
    raster = {}
    add_text_layers(raster, df, CANVAS)
    alpha = raster[7].image[..., 3]
    for x0, y0, x1, y1 in [(10, 10, 60, 40), (80, 10, 130, 40), (140, 70, 190, 100)]:
        assert alpha[y0:y1, x0:x1].any()
    assert not alpha[50:65].any()  # nothing between the boxes
    assert "several text blocks" not in caplog.text


def test_length_prefixed_splits_records():
    from clip_tools.structs.text_attributes import split_length_prefixed

    records = length_prefixed_records(b"ab", b"", b"cde")
    assert split_length_prefixed(records) == [b"ab", b"", b"cde"]
    with pytest.raises(ValueError):
        split_length_prefixed(records[:-1])
    with pytest.raises(ValueError):
        split_length_prefixed(records + b"\x00\x00")


def test_an_unreadable_block_leaves_the_others(caplog):
    """A block after the first that cannot be read is left out with a warning;
    the first block is still drawn."""
    df = pd.DataFrame(
        {
            "MainId": [7],
            "TextLayerAttributes": [_blob(bbox=(10, 10, 60, 40))],
            "TextLayerString": ["あ".encode()],
            "TextLayerStringArray": [
                length_prefixed_records("い".encode(), "う".encode())
            ],
            "TextLayerAttributesArray": [
                length_prefixed_records(b"broken", _blob(bbox=(140, 70, 190, 100)))
            ],
        }
    )
    raster = {}
    add_text_layers(raster, df, CANVAS)
    alpha = raster[7].image[..., 3]
    assert alpha[10:40, 10:60].any() and alpha[70:100, 140:190].any()
    assert "could not read a text block" in caplog.text


def test_a_block_that_is_not_utf8_leaves_the_others(caplog):
    df = pd.DataFrame(
        {
            "MainId": [7],
            "TextLayerAttributes": [_blob(bbox=(10, 10, 60, 40))],
            "TextLayerString": ["あ".encode()],
            "TextLayerStringArray": [length_prefixed_records(b"\xff\xfe")],
            "TextLayerAttributesArray": [
                length_prefixed_records(_blob(bbox=(80, 10, 130, 40)))
            ],
        }
    )
    raster = {}
    add_text_layers(raster, df, CANVAS)
    assert raster[7].image[10:40, 10:60, 3].any()
    assert "could not read a text block" in caplog.text


def test_a_lone_block_list_warns(caplog):
    df = pd.DataFrame(
        {
            "MainId": [7],
            "TextLayerAttributes": [_blob(bbox=(10, 10, 60, 40))],
            "TextLayerString": ["あ".encode()],
            "TextLayerStringArray": [length_prefixed_records("い".encode())],
            "TextLayerAttributesArray": [None],
        }
    )
    raster = {}
    add_text_layers(raster, df, CANVAS)
    assert raster[7].image[10:40, 10:60, 3].any()
    assert "1 texts and 0 settings" in caplog.text


def test_unequal_block_lists_warn(caplog):
    df = pd.DataFrame(
        {
            "MainId": [7],
            "TextLayerAttributes": [_blob(bbox=(10, 10, 60, 40))],
            "TextLayerString": ["あ".encode()],
            "TextLayerStringArray": [
                length_prefixed_records("い".encode(), "う".encode())
            ],
            "TextLayerAttributesArray": [
                length_prefixed_records(_blob(bbox=(80, 10, 130, 40)))
            ],
        }
    )
    raster = {}
    add_text_layers(raster, df, CANVAS)
    assert raster[7].image[10:40, 80:130, 3].any()
    assert "2 texts and 1 settings" in caplog.text


def test_over_keeps_what_the_top_does_not_cover():
    from clip_tools.text_render import over

    top = np.zeros((1, 2, 4), np.uint8)
    top[0, 0] = (255, 0, 0, 255)
    bottom = np.full((1, 2, 4), (0, 0, 255, 255), np.uint8)
    assert over(top, bottom).tolist() == [[[255, 0, 0, 255], [0, 0, 255, 255]]]
