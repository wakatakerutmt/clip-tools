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
from PIL import features

from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.leaf import leaf_raster
from clip_tools.constants import TextStylingType, TextWindowType
from clip_tools.structs.text_attributes import (
    FontStyleBlock,
    TextAttributes,
    process_text_attributes,
)
from clip_tools.text_render import (
    add_text_layers,
    find_font_file,
    font_candidates,
    line_layout,
    render_text,
)
from clip_tools.types import LayerEntry

CANVAS = (120, 200)  # (height, width)


def _tlv(tag: int, value: bytes) -> bytes:
    return struct.pack("<II", tag, len(value)) + value


# Tests of what is drawn skip where no Japanese outline font can be drawn with: none
# installed, or Pillow without FreeType. Pillow's own fallback has no Japanese glyphs (#145).
needs_font = pytest.mark.skipif(
    not features.check("freetype2")
    or not any(find_font_file(name) for name, _ in font_candidates("ＭＳ Ｐゴシック")),
    reason="no Japanese outline font to draw text with",
)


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


def empty_style_blob():
    # Both sections empty: no counts, just the chunk section's tag (26) between them,
    # as CSP saves a plain cut number. The counts used to be read from the next bytes.
    return struct.pack("<IIII", 11, 0, 26, 0) + _tlv(17, b"") + _blob()[28:]


def test_a_text_without_style_runs_is_read():
    attrs = process_text_attributes(empty_style_blob())
    assert attrs.font_styles == [] and attrs.chunks == []
    assert [r.tag for r in attrs.tlv_records] == [17, 34, 42]
    assert attrs.text_bbox == (20, 30, 120, 60)


@needs_font
def test_a_text_without_style_runs_is_drawn():
    alpha = render_text("200", process_text_attributes(empty_style_blob()), CANVAS)[
        ..., 3
    ]
    assert (alpha > 64).sum() > 50


def test_a_font_style_running_past_its_record_raises():
    # The record says 6 + 10 bytes, but its font name alone needs 60.
    record = (
        struct.pack("<IIBB", 0, 16, 0, 0)
        + bytes(12)
        + struct.pack("<HH", 0, 30)
        + bytes(60)
    )
    blob = struct.pack("<IIII", 11, 4 + len(record), 1, 0) + record + _blob()[16:]
    with pytest.raises(ValueError, match="past its end"):
        process_text_attributes(blob)


def test_records_running_past_their_section_raise():
    # One font style claimed in a 4-byte section: its record runs past the end.
    blob = struct.pack("<IIIIII", 11, 4, 1, 0, 0, 40) + bytes(40) + _blob()[16:]
    with pytest.raises(ValueError, match="past their section"):
        process_text_attributes(blob)


def test_an_empty_style_section_not_followed_by_its_tag_raises():
    blob = struct.pack("<IIII", 11, 0, 27, 0) + _tlv(17, b"") + _blob()[28:]
    with pytest.raises(ValueError, match="not 26"):
        process_text_attributes(blob)


@needs_font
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


@needs_font
def test_render_text_puts_each_line_in_its_own_band():
    img = render_text("あい\r\nうえ", _attrs(bbox=(10, 10, 110, 90)), CANVAS)
    alpha = img[..., 3] > 64
    assert alpha[10:50].any() and alpha[50:90].any()


@needs_font
def test_special_window_is_outlined_text_in_the_font_style_colour():
    img = render_text("ep#13", _attrs(window=TextWindowType.SPECIAL), CANVAS)
    solid = img[img[..., 3] == 255][:, :3]
    # White glyphs (the font style colour, not TLV 34's red) in a black edge.
    assert (solid.min(axis=1) == 255).sum() > 20
    assert (solid.max(axis=1) == 0).sum() > 20
    assert not ((solid[:, 0] > 200) & (solid[:, 1] < 50)).any()


@needs_font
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


@needs_font
def test_add_text_layers_draws_only_layers_without_a_raster():
    stored = LayerEntry(type="raster", image=np.zeros((*CANVAS, 4), np.uint8))
    raster = {8: stored}
    add_text_layers(raster, _layer_df(), CANVAS)
    assert raster[7].type == "text" and raster[7].image[..., 3].any()
    assert raster[8] is stored
    assert 9 not in raster


@needs_font
def test_add_text_layers_respects_touched_layer_ids():
    raster = {}
    add_text_layers(raster, _layer_df(), CANVAS, touched_layer_ids=[8])
    assert set(raster) == {8}


def test_compositor_uses_text_entries():
    entry = LayerEntry(type="text", image=np.ones((*CANVAS, 4), np.uint8))
    layer = types.SimpleNamespace(layer_id=1, _raster={1: entry})
    assert leaf_raster(layer) is entry.image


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


@needs_font
def test_a_trailing_line_break_does_not_shrink_the_text():
    # CSP's box leaves the empty last line out.
    assert ink_box(render_text("あいう\r\n", _attrs(), CANVAS)) == ink_box(
        render_text("あいう", _attrs(), CANVAS)
    )


@needs_font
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


@needs_font
def test_a_missing_text_string_reads_as_nan_without_failing(caplog):
    df = _layer_df()
    df.loc[0, "TextLayerString"] = np.nan
    raster = {}
    add_text_layers(raster, df, CANVAS)
    assert 7 not in raster and 8 in raster
    assert "Could not draw" not in caplog.text


def length_prefixed_records(*items: bytes) -> bytes:
    return b"".join(struct.pack("<I", len(i)) + i for i in items)


@needs_font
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


@needs_font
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


@needs_font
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


@needs_font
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


@needs_font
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


def turned_quad(w, h, degrees):
    """quad_verts of a w x h box turned by ``degrees`` about its centre. Like
    CSP's, they are in canvas pixels about another origin."""
    t = np.radians(degrees)
    c, s = np.cos(t), np.sin(t)
    corners = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return tuple(
        v for x, y in corners for v in (500 + x * c - y * s, 300 + x * s + y * c)
    )


@needs_font
def test_a_level_quad_draws_as_without_one():
    attrs = _attrs(bbox=(20, 30, 120, 60))
    plain = render_text("あいう", attrs, CANVAS)
    attrs.quad_verts = (3.0, 7.0, 103.0, 7.0, 103.0, 37.0, 3.0, 37.0)
    assert np.array_equal(render_text("あいう", attrs, CANVAS), plain)


@needs_font
def test_a_turned_box_is_drawn_turned_about_the_box_centre(caplog):
    """A box turned a quarter is as tall as the level one is wide (#136)."""
    attrs = _attrs(bbox=(50, 45, 150, 75))  # 100 x 30, centre (100, 60)
    attrs.quad_verts = turned_quad(100, 30, 90)
    img = render_text("あいうえお", attrs, CANVAS)
    x0, y0, x1, y1 = ink_box(img)
    assert x1 - x0 < 35 and y1 - y0 > 80
    assert abs((x0 + x1) / 2 - 100) <= 2 and abs((y0 + y1) / 2 - 60) <= 3
    assert "rotated" not in caplog.text


def test_a_skewed_box_still_warns(caplog):
    attrs = _attrs()
    attrs.skew_angle_1 = 800
    from clip_tools.text_render import warn_unsupported

    warn_unsupported(attrs, 7)
    assert "skewed" in caplog.text


@needs_font
def test_a_half_turned_box_is_not_level():
    """A box turned half round has the edges of a level one, in the other
    order: it is drawn turned, not upright (#136)."""
    from clip_tools.text_render import is_level

    assert is_level((0.0, 0.0, 100.0, 0.0, 100.0, 30.0, 0.0, 30.0))
    assert not is_level((100.0, 30.0, 0.0, 30.0, 0.0, 0.0, 100.0, 0.0))
    attrs = _attrs(bbox=(50, 45, 150, 75))
    upright = render_text("あいうえお", attrs, CANVAS)
    attrs.quad_verts = turned_quad(100, 30, 180)
    turned = render_text("あいうえお", attrs, CANVAS)
    flipped = upright[45:75, 50:150, 3][::-1, ::-1].astype(int)
    assert np.abs(turned[45:75, 50:150, 3].astype(int) - flipped).mean() < 8


@needs_font
def test_a_box_off_the_canvas_turned_onto_it_is_whole():
    """The level box runs past the left edge of the canvas; turned a quarter
    it lies inside, and none of it is cut."""
    attrs = _attrs(bbox=(-40, 90, 120, 110))  # 160 x 20, centre (40, 100)
    attrs.quad_verts = turned_quad(160, 20, 90)
    inside = _attrs(bbox=(20, 90, 180, 110))  # the same box, centre (100, 100)
    inside.quad_verts = turned_quad(160, 20, 90)
    edge = render_text("あいうえおかき", attrs, (200, 200))
    middle = render_text("あいうえおかき", inside, (200, 200))
    assert edge[..., 3].sum() > 0.97 * middle[..., 3].sum()


@needs_font
def test_corners_that_make_no_box_draw_level():
    """quad_verts all zero (or on a line) cannot turn the text: it is drawn level."""
    attrs = _attrs(bbox=(20, 30, 120, 60))
    level = render_text("あいう", attrs, CANVAS)
    attrs.quad_verts = (0.0,) * 8
    assert np.array_equal(render_text("あいう", attrs, CANVAS), level)


def test_only_mirrored_or_reshaped_boxes_warn(caplog):
    from clip_tools.text_render import warn_unsupported

    attrs = _attrs(bbox=(50, 45, 150, 75))
    attrs.quad_verts = turned_quad(100, 30, 30)
    warn_unsupported(attrs, 1)
    assert "mirrored" not in caplog.text
    q = turned_quad(100, 30, 0)
    attrs.quad_verts = (q[2], q[3], q[0], q[1], q[6], q[7], q[4], q[5])  # mirrored
    warn_unsupported(attrs, 2)
    attrs.quad_verts = turned_quad(140, 30, 10)  # wider than its box
    warn_unsupported(attrs, 3)
    assert "Text layer 2 is mirrored" in caplog.text
    assert "Text layer 3 is mirrored" in caplog.text


@needs_font
def test_line_spacing_is_kept_out_of_the_glyph_size():
    # 20 pt at 72 dpi is a 20 px line; three lines 30 px apart make a box
    # 20 + 2 * 30 = 80 px tall. The glyphs stay 20 px and the space between
    # the lines stays blank (#180).
    attrs = _attrs(bbox=(10, 10, 190, 90))
    attrs.font_size = 2000
    img = render_text("あいう\r\nあいう\r\nあいう", attrs, CANVAS, resolution=72)
    rows = np.nonzero((img[..., 3] > 64).any(axis=1))[0]
    bands = np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)
    assert len(bands) == 3
    for top, band in zip((10, 40, 70), bands):
        assert top <= band[0] and band[-1] < top + 20


def test_a_box_of_one_line_is_one_line_height():
    assert line_layout(2000, 1, 30, 1.0, 72) == (30, 30)
    # without the canvas resolution the lines share the box evenly, as before
    assert line_layout(2000, 3, 90, 1.0, None) == (30, 30)


@pytest.mark.parametrize("box_h", [50, 120], ids=["lines overlap", "box scaled up"])
def test_a_pitch_out_of_the_checked_range_shares_the_box_evenly(box_h):
    # 20 px lines: a 50 px box of three would overlap them (pitch 15), a 120 px
    # one would space them 50 px apart; neither is a box CSP was seen to make
    assert line_layout(2000, 3, box_h, 1.0, 72) == (box_h / 3, box_h / 3)
