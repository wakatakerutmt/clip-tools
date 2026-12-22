"""Draw CSP text layers whose pixels are not stored in the .clip.

CSP keeps most text layers as settings only (string, font, size, colour,
box) and draws the glyphs again when it opens the file; the layer's
Offscreen rows point at chunk ids that the file does not contain. Without
this module those layers composite as transparent, so a director's note
written with the text tool vanishes from the export.

What was checked against CSP (text layers that do keep a raster, and CSP
"flatten and export" images):

- ``TextAttributes.text_bbox``, moved by the layer offset, is the box the
  text sits in, in canvas pixels. A box of one line is one line height
  (the font's ascent + descent): 1.0 em for the MS fonts, 1.41 em for Arial
  Black. A box of several lines adds one line pitch per further line; the
  pitch takes the line spacing too (#180). The em is ``font_size`` (1/100
  pt) at the canvas resolution.
- The fill colour is TLV 34 (``text_color``). Window type SPECIAL is
  outlined text: fill in the font style's colour, black edge.
- The font style's font name, when set, is the one drawn (outlined titles
  name Arial Black there and a mincho as the default).
- A trailing line break does not add a line to the box.

A layer can hold several text blocks, each with its own box (#135): the
first in ``TextLayerString`` / ``TextLayerAttributes``, the others in
``TextLayerStringArray`` / ``TextLayerAttributesArray``, as records of a
u32 little-endian length and that many bytes. Each block is drawn as above
and laid over the ones before it.

A rotated box (#136) is drawn level first, then turned onto
``quad_verts``: its corners (top-left, top-right, bottom-right,
bottom-left), with their centre put on the centre of ``text_bbox``, which
is the box before the turn. For a level box that puts them on the corners
of ``text_bbox``. Checked against CSP for turns of 2.5 and 8.5 degrees.
Corners that are not ``text_bbox`` turned (mirrored, or of another size or
shape) are drawn onto as well, with a warning; corners that make no box are
ignored and the text is drawn level.

Not handled (no sample yet): skewed (italic-angle) boxes are drawn upright,
and only the first font style's font, weight and colour are used. Each of
these logs a warning.

Glyph shapes follow whichever font is installed. The CSP font is used when
the system has it (the Japanese Windows fonts on the machines that export);
otherwise a Japanese font of the same kind (gothic / mincho) stands in, and
each line is stretched to the box width so the note covers the same area.
Ink extents then match CSP's within 2 px; the glyph shapes do not.
"""

from __future__ import annotations

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import pandas as pd

from clip_tools.composite.placement import warp_raster_on_canvas
from clip_tools.constants import TextAlignmentType, TextStylingType, TextWindowType
from clip_tools.structs.text_attributes import (
    TextAttributes,
    process_text_attributes,
    split_length_prefixed,
)
from clip_tools.types import LayerEntry

logger = logging.getLogger(__name__)

# CSP font name -> the font's files (Windows name first), as
# (file name, index in the collection).
MS_PGOTHIC = [("msgothic.ttc", 1)]
MS_GOTHIC = [("msgothic.ttc", 0)]
MS_PMINCHO = [("msmincho.ttc", 1)]
MS_MINCHO = [("msmincho.ttc", 0)]
KNOWN_FONTS = {
    "ＭＳ Ｐゴシック": MS_PGOTHIC,
    "MS PGothic": MS_PGOTHIC,
    "ＭＳ ゴシック": MS_GOTHIC,
    "MS Gothic": MS_GOTHIC,
    "ＭＳ Ｐ明朝": MS_PMINCHO,
    "MS PMincho": MS_PMINCHO,
    "ＭＳ 明朝": MS_MINCHO,
    "MS Mincho": MS_MINCHO,
    "メイリオ": [("meiryo.ttc", 0)],
    "Meiryo": [("meiryo.ttc", 0)],
    "Arial Black": [("ariblk.ttf", 0), ("Arial Black.ttf", 0)],
}
# (ascent, descent) per em of CSP's fonts. CSP's text box is one line
# height (ascent + descent) per line, so this turns the box into a font size
# and a baseline even when another font stands in. MS fonts are 0.859 /
# 0.141 (hhea); fonts not listed use the metrics of the file that is drawn.
MS_METRICS = (0.859, 0.141)
FONT_METRICS = {
    name: MS_METRICS
    for name, files in KNOWN_FONTS.items()
    if files[0][0] in ("msgothic.ttc", "msmincho.ttc")
}

# Hiragino W4 (regular) and W5 (bold) are the weights whose ink coverage
# came closest to CSP's own text rasters (MS ゴシック / MS Pゴシック, within
# about 0.01-0.03 of the box area); W3 was 20-30% light.
GOTHIC_FALLBACK = [
    ("msgothic.ttc", 1),
    ("YuGothM.ttc", 0),
    ("meiryo.ttc", 0),
    ("ヒラギノ角ゴシック W4.ttc", 0),
    ("Hiragino Sans GB.ttc", 0),
    ("NotoSansCJK-Regular.ttc", 0),
]
GOTHIC_BOLD_FALLBACK = [
    ("ヒラギノ角ゴシック W5.ttc", 0),
    ("YuGothB.ttc", 0),
    ("meiryob.ttc", 0),
]
MINCHO_FALLBACK = [
    ("msmincho.ttc", 1),
    ("yumin.ttf", 0),
    ("ヒラギノ明朝 ProN.ttc", 0),
    ("NotoSerifCJK-Regular.ttc", 0),
]

# Room around the box for glyphs that reach past it.
PAD = 4
# Outline width over font size, fitted to a CSP-stored outlined text.
OUTLINE_RATIO = 0.065
# CSP stores skew angles in 1/10 degree; 900 is upright.
UPRIGHT = 900

warned_fonts: set = set()


def font_dirs() -> List[Path]:
    if sys.platform.startswith("win"):
        dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"]
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
        return dirs
    if sys.platform == "darwin":
        return [
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library" / "Fonts",
        ]
    return [Path("/usr/share/fonts"), Path.home() / ".fonts"]


@lru_cache(maxsize=None)
def find_font_file(name: str) -> Optional[Path]:
    for d in font_dirs():
        p = d / name
        if p.is_file():
            return p
        if d.is_dir():
            for hit in d.rglob(name):
                return hit
    return None


def font_candidates(font_name: str, bold: bool = False) -> List[Tuple[str, int]]:
    """Files to try for ``font_name``, best first."""
    out: List[Tuple[str, int]] = list(KNOWN_FONTS.get(font_name, []))
    if "明朝" in font_name or "mincho" in font_name.lower():
        return out + MINCHO_FALLBACK
    return out + (GOTHIC_BOLD_FALLBACK if bold else []) + GOTHIC_FALLBACK


def warn_once(key, msg: str, *args) -> None:
    if key not in warned_fonts:
        warned_fonts.add(key)
        logger.warning(msg, *args)


def load_font(
    font_name: str, px: int, bold: bool = False
) -> Optional[ImageFont.FreeTypeFont]:
    """The font to draw ``font_name`` with, or None when no outline font at
    all can be found."""
    for file_name, index in font_candidates(font_name, bold):
        path = find_font_file(file_name)
        if path is None:
            continue
        try:
            font = ImageFont.truetype(str(path), px, index=index)
        except OSError:
            continue
        if (file_name, index) not in KNOWN_FONTS.get(font_name, []):
            warn_once(
                (font_name, path.name),
                "Text layer font %r not installed; drawing with %s",
                font_name,
                path.name,
            )
        return font
    font = ImageFont.load_default(px)
    if not isinstance(font, ImageFont.FreeTypeFont):
        warn_once(font_name, "No font found for text layers (%r); not drawn", font_name)
        return None
    warn_once(font_name, "No Japanese font found for %r; using Pillow's", font_name)
    return font


def text_colors(attrs: TextAttributes):
    """(fill, outline) RGB; outline is None for text without one.

    SPECIAL is CSP's outlined text (縁取り): the font style holds the fill
    colour and the edge is black in every sample. Plain text is filled with
    TLV 34.
    """
    styles = attrs.font_styles
    if styles and styles[0].window == TextWindowType.SPECIAL:
        return tuple(styles[0].color), (0, 0, 0)
    if attrs.text_color is not None:
        return tuple(int(round(c * 255)) for c in attrs.text_color), None
    return (0, 0, 0), None


def split_lines(text: str) -> List[Tuple[int, str]]:
    """(offset in ``text``, line) per line. Offsets count ``\\r\\n`` as two
    characters, as the paragraph runs do. Trailing empty lines are dropped:
    CSP's box does not count them."""
    out, pos = [], 0
    for line in text.replace("\r\n", "\n").split("\n"):
        out.append((pos, line.replace("\r", "")))
        pos += len(line) + (2 if "\r\n" in text else 1)
    while len(out) > 1 and not out[-1][1].strip():
        out.pop()
    return out


def line_alignment(attrs: TextAttributes, offset: int) -> int:
    for run in attrs.paragraph_align or []:
        if run.start <= offset < run.start + max(run.length, 1):
            return run.value
    return TextAlignmentType.LEFT.value


def font_metrics(font_name: str, font) -> Tuple[float, float]:
    if font_name in FONT_METRICS:
        return FONT_METRICS[font_name]
    ascent, descent = font.getmetrics()
    return ascent / font.size, descent / font.size


def warn_unsupported(attrs: TextAttributes, layer_label) -> None:
    upright = attrs.skew_angle_1 in (None, UPRIGHT) and attrs.skew_angle_2 in (
        None,
        UPRIGHT,
    )
    if not upright:
        logger.warning("Text layer %s is skewed; drawn upright", layer_label)
    if quad_transform(attrs, (0, 0)) is not None and not is_turn(attrs):
        logger.warning(
            "Text layer %s is mirrored or distorted; drawn onto its corners",
            layer_label,
        )
    if len({(s.font_name, s.styling, s.color) for s in attrs.font_styles}) > 1:
        logger.warning(
            "Text layer %s mixes font styles; drawn in the first one", layer_label
        )


def line_layout(font_size, n_lines, box_h, height_em, resolution):
    """(line height, line pitch) in canvas pixels. The box is one line height
    tall plus one pitch per further line; the pitch takes the line spacing,
    so it is longer than the line height. The line height comes from the
    font size (1/100 pt at the canvas resolution) when the box has several
    lines; a box of one line is one line height (#180).

    Checked boxes have a pitch of 1.19 to 1.28 line heights. A pitch shorter
    than the line height or over twice it means a case not checked (line
    spacing under 100%, a scaled box, another unit): the lines then share
    the box evenly, as before."""
    even = box_h / n_lines, box_h / n_lines
    if n_lines == 1 or not resolution or not font_size:
        return even
    line_h = font_size / 100 * resolution / 72 * height_em
    pitch = (box_h - line_h) / (n_lines - 1)
    return (line_h, pitch) if line_h <= pitch <= 2 * line_h else even


def render_text(
    text: str,
    attrs: TextAttributes,
    canvas_size: Tuple[int, int],
    offset: Tuple[int, int] = (0, 0),
    resolution: Optional[float] = None,
) -> Optional[np.ndarray]:
    """``text`` drawn into a canvas-sized RGBA uint8 array, or None when
    there is nothing to draw. ``canvas_size`` is ``(height, width)``;
    ``offset`` is the layer's ``(LayerOffsetX, LayerOffsetY)``, which moves
    the box (a text layer moved with the move tool keeps its box and gets
    an offset). ``resolution`` is the canvas resolution (dpi); without it a
    box of several lines is shared evenly between them."""
    if attrs.text_bbox is None or not text.strip():
        return None
    x0, y0, x1, y1 = attrs.text_bbox
    x0, y0 = x0 + offset[0], y0 + offset[1]
    box_w, box_h = x1 - attrs.text_bbox[0], y1 - attrs.text_bbox[1]
    if box_w <= 0 or box_h <= 0:
        return None
    lines = split_lines(text)
    style = attrs.font_styles[0] if attrs.font_styles else None
    font_name = (style.font_name if style else "") or attrs.default_font_name or ""
    # CSP's bold is only a weight step (coverage like the next heavier
    # Hiragino weight), so it picks a heavier file rather than stroking.
    bold = style is not None and style.styling in (
        TextStylingType.BOLD,
        TextStylingType.BOLD_ITALIC,
    )
    font = load_font(font_name, 100, bold)
    if font is None:
        return None
    asc, desc = font_metrics(font_name, font)
    line_h, pitch = line_layout(
        attrs.font_size, len(lines), box_h, asc + desc, resolution
    )
    px = max(1, int(round(line_h / (asc + desc))))
    font = font.font_variant(size=px)
    fill_rgb, outline_rgb = text_colors(attrs)
    # The outline is drawn outside the glyphs; the box spans it sideways.
    stroke = max(1, int(round(px * OUTLINE_RATIO))) if outline_rgb else 0

    widths = [font.getlength(line) for _, line in lines]
    widest = max(widths) or 1.0
    # Everything is drawn at the font's own width, then the whole block is
    # stretched sideways so its widest line (with outline) fills the box.
    sx = box_w / (widest + 2 * stroke)
    size = (int(np.ceil(widest)) + 2 * (PAD + stroke), box_h + 2 * PAD)
    out_w = max(1, int(round(size[0] * sx)))

    def mask(stroke_width: int) -> np.ndarray:
        img = Image.new("L", size, 0)
        draw = ImageDraw.Draw(img)
        for i, ((start, line), width) in enumerate(zip(lines, widths)):
            align = line_alignment(attrs, start)
            shift = {
                TextAlignmentType.RIGHT.value: widest - width,
                TextAlignmentType.CENTER.value: (widest - width) / 2,
            }.get(align, 0.0)
            draw.text(
                (PAD + stroke + shift, PAD + i * pitch + asc * px),
                line,
                font=font,
                anchor="ls",
                fill=255,
                stroke_width=stroke_width,
                stroke_fill=255,
            )
        img = img.resize((out_w, size[1]), Image.LANCZOS)
        return np.asarray(img, dtype=np.float32)

    fill = mask(0)
    if outline_rgb:
        alpha = np.maximum(mask(stroke), fill)
        f = (fill / np.maximum(alpha, 1.0))[..., None]
        rgb = (
            np.asarray(outline_rgb, np.float32) * (1 - f)
            + np.asarray(fill_rgb, np.float32) * f
        )
    else:
        alpha = fill
        rgb = np.broadcast_to(np.asarray(fill_rgb, np.float32), (*fill.shape, 3))
    patch = np.concatenate([rgb, alpha[..., None]], axis=2)
    patch = np.clip(np.round(patch), 0, 255).astype(np.uint8)

    h, w = canvas_size
    ox, oy = x0 - int(round(PAD * sx)), y0 - PAD
    turn = quad_transform(attrs, offset)
    if turn is not None:
        # turn the whole patch: a part off the canvas may turn onto it
        at = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], dtype=np.float64)
        turned = warp_raster_on_canvas(patch, canvas_size, turn @ at)
        return np.clip(np.round(turned * 255), 0, 255).astype(np.uint8)
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw = min(patch.shape[1] - sx0, w - dx0)
    ch = min(patch.shape[0] - sy0, h - dy0)
    if cw > 0 and ch > 0:
        canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = patch[sy0 : sy0 + ch, sx0 : sx0 + cw]
    return canvas


def is_level(q) -> bool:
    """``quad_verts`` (top-left, top-right, bottom-right, bottom-left) are an
    upright box: axis-aligned, and not turned half round or mirrored."""
    return (
        q[1] == q[3]
        and q[5] == q[7]
        and q[0] == q[6]
        and q[2] == q[4]
        and q[0] < q[2]
        and q[1] < q[5]
    )


def quad_area(q) -> float:
    xs, ys = q[0::2], q[1::2]
    return abs(sum(xs[i] * ys[i - 1] - xs[i - 1] * ys[i] for i in range(4))) / 2


def is_turn(attrs: TextAttributes) -> bool:
    """``quad_verts`` are ``text_bbox`` turned, not mirrored or reshaped: the
    edges from the top-left corner have the box's width and height (within
    1 px), at a right angle, in the same order. Only such turns were checked
    against CSP."""
    q = attrs.quad_verts
    x0, y0, x1, y1 = attrs.text_bbox
    top = np.subtract(q[2:4], q[0:2])
    left = np.subtract(q[6:8], q[0:2])
    width, height = np.hypot(*top), np.hypot(*left)
    return bool(
        abs(width - (x1 - x0)) <= 1
        and abs(height - (y1 - y0)) <= 1
        and abs(np.dot(top, left)) <= 0.01 * width * height
        and top[0] * left[1] - top[1] * left[0] > 0
    )


def quad_transform(
    attrs: TextAttributes, offset: Tuple[int, int]
) -> Optional[np.ndarray]:
    """The 3 x 3 matrix (on pixel centres) that turns the level box onto
    ``quad_verts`` (#136); None for a level box or without corners. The
    corners are in canvas pixels about another origin: their centre is put
    on the centre of the level box."""
    q = attrs.quad_verts
    if q is None or is_level(q) or quad_area(q) < 1:
        return None  # level, or corners that make no box: drawn level
    x0, y0, x1, y1 = attrs.text_bbox
    x0, x1, y0, y1 = x0 + offset[0], x1 + offset[0], y0 + offset[1], y1 + offset[1]
    xs, ys = q[0::2], q[1::2]
    dx = (x0 + x1) / 2 - sum(xs) / 4
    dy = (y0 + y1) / 2 - sum(ys) / 4
    level = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    turned = np.float32([[x + dx, y + dy] for x, y in zip(xs, ys)])
    corners = cv2.getPerspectiveTransform(level, turned).astype(np.float64)
    to_corner = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
    return np.linalg.inv(to_corner) @ corners @ to_corner


def text_blocks(row, layer_label) -> List[Tuple[str, TextAttributes]]:
    """(text, attributes) of each text block of a text layer row (#135). A
    block after the first that cannot be read is left out with a warning."""
    text = cell(row, "TextLayerString", b"")
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    blocks = [(text, process_text_attributes(row["TextLayerAttributes"]))]
    strings = cell(row, "TextLayerStringArray")
    attributes = cell(row, "TextLayerAttributesArray")
    if strings is None and attributes is None:
        return blocks
    try:
        texts = split_length_prefixed(strings or b"")
        settings = split_length_prefixed(attributes or b"")
    except ValueError:
        logger.warning("Text layer %s: could not split its text blocks", layer_label)
        return blocks
    if len(texts) != len(settings):
        logger.warning(
            "Text layer %s has %d texts and %d settings for its other blocks",
            layer_label,
            len(texts),
            len(settings),
        )
    for t, a in zip(texts, settings):
        try:
            blocks.append((t.decode("utf-8"), process_text_attributes(a)))
        except Exception:
            logger.warning(
                "Text layer %s: could not read a text block", layer_label, exc_info=True
            )
    return blocks


def over(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """RGBA uint8 ``top`` laid over ``bottom`` (straight alpha), in place in
    ``bottom``; only the box where ``top`` has ink is blended."""
    ys, xs = np.nonzero(top[..., 3])
    if len(ys) == 0:
        return bottom
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    t, b = top[box], bottom[box]
    ta = t[..., 3:].astype(np.float32) / 255
    ba = b[..., 3:].astype(np.float32) / 255
    alpha = ta + ba * (1 - ta)
    rgb = (t[..., :3] * ta + b[..., :3] * ba * (1 - ta)) / np.maximum(alpha, 1e-6)
    out = np.concatenate([rgb, alpha * 255], axis=2)
    bottom[box] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return bottom


def cell(row, column, default=None):
    value = row.get(column)
    if value is None or (not isinstance(value, (bytes, str)) and pd.isna(value)):
        return default
    return value


def add_text_layers(
    raster, layer_df, canvas_size, touched_layer_ids=None, resolution=None
) -> None:
    """Put a drawn raster into ``raster`` for each text layer that has none.

    Layers outside ``touched_layer_ids`` (when given) are skipped, as
    :func:`clip_tools.processing.process_clip_data` skips their rasters.
    """
    if "TextLayerAttributes" not in layer_df:
        return
    touched = set(touched_layer_ids) if touched_layer_ids is not None else None
    rows = layer_df[layer_df["TextLayerAttributes"].notna()]
    for _, row in rows.iterrows():
        lid = int(row["MainId"])
        if lid in raster or (touched is not None and lid not in touched):
            continue
        try:
            offset = (
                int(cell(row, "LayerOffsetX", 0)),
                int(cell(row, "LayerOffsetY", 0)),
            )
            image = None
            for text, attrs in text_blocks(row, lid):
                warn_unsupported(attrs, lid)
                drawn = render_text(text, attrs, canvas_size, offset, resolution)
                if drawn is not None:
                    image = drawn if image is None else over(drawn, image)
        except Exception:
            logger.warning("Could not draw text layer %s", lid, exc_info=True)
            continue
        if image is not None:
            raster[lid] = LayerEntry(type="text", image=image)
