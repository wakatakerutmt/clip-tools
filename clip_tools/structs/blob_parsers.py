"""Parsers for small SQLite-cell binary blobs.

Each parser is pure: bytes in, structured data out. Larger / more complex
blobs (Offscreen.Attribute, TextLayerAttributes, vector data, binc) live in
their own modules.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Optional, Tuple


def format_uuid(b: Optional[bytes]) -> Optional[str]:
    """Standard 8-4-4-4-12 hex formatting for a 16-byte UUID."""
    if b is None or len(b) != 16:
        return None
    h = b.hex()
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def format_external_id(value) -> Optional[str]:
    """An ``extrnlid…`` reference from a SQLite cell (bytes or str) as the
    str key of the chunk dict; None for anything else."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("ascii", errors="replace")
    return value if isinstance(value, str) else None


@dataclass
class SmallObjectFlag:
    """Decoded 12B blob: `(size=12, magic=0, value)` triplet from
    `SmallObjectInfo.SmallObject*` columns."""

    size: int
    magic: int
    value: int


def parse_vanish_point_guide(
    blob: bytes, guide_number: int
) -> List[Tuple[float, float, float, float]]:
    """Decode `RulerVanishPoint.Guide`: `guide_number` x (x0,y0,x1,y1) f64 BE.

    Each guide is a line segment given by two endpoints in canvas coords.
    The blob is `guide_number * 32` bytes; we skip parsing if the size
    doesn't match (returns an empty list).
    """
    if guide_number <= 0:
        return []
    expected = guide_number * 32
    if len(blob) < expected:
        return []
    out: List[Tuple[float, float, float, float]] = []
    for i in range(guide_number):
        off = i * 32
        x0, y0, x1, y1 = struct.unpack(">4d", blob[off : off + 32])
        out.append((x0, y0, x1, y1))
    return out


def parse_effector_control_points(
    blob: bytes, control_number: int
) -> List[Tuple[float, float]]:
    """Decode `BrushEffectorGraphData.ControlPoints`: `control_number` x
    (x, y) f64 BE pairs, monotonically rising x in [0, 1] (curve domain)
    with y in [0, 1] (curve range)."""
    if control_number <= 0:
        return []
    expected = control_number * 16
    if len(blob) < expected:
        return []
    return [
        struct.unpack(">2d", blob[i * 16 : i * 16 + 16]) for i in range(control_number)
    ]


def parse_small_object_flag(blob: Optional[bytes]) -> Optional[SmallObjectFlag]:
    """Decode `SmallObjectInfo.SmallObject*` 12-byte flag triplets:
    `(size_u32=12, magic_u32=0, value_u32)`. Returns a `SmallObjectFlag`."""
    if blob is None or len(blob) != 12:
        return None
    size, magic, value = struct.unpack(">3I", blob)
    return SmallObjectFlag(size=size, magic=magic, value=value)


# ---------------------------------------------------------------------------
# BrushStyle.*Effector — per-stamp parameter modulator blobs
# ---------------------------------------------------------------------------
#
# Layout: 4-byte flags + variable-size modulator blocks in flag-bit order.
# Each set bit pulls in its modulator block at a fixed size:
#
#   Bit 0x10  Pressure : f32 min + u32 curve_id      (8B)
#   Bit 0x20  Velocity : f32 min + u32 curve_id + f32 max  (12B)
#   Bit 0x40  Smooth   : f32 min                     (4B)
#   Bit 0x80  Random   : f32 min                     (4B)
#   Bit 0x100 Tilt     : f32 min                     (4B)
#   Bit 0x01  master "effector enabled" flag (always set in observed blobs)
#
# `curve_id` is a foreign key into `BrushEffectorGraphData.MainId` whose
# `control_points` define the input→output curve for that modulator. NULL /
# missing curve falls back to identity linear `[(0,0), (1,1)]`.


EFFECTOR_FLAG_ENABLED = 0x01
EFFECTOR_FLAG_PRESSURE = 0x10
EFFECTOR_FLAG_VELOCITY = 0x20
EFFECTOR_FLAG_SMOOTH = 0x40
EFFECTOR_FLAG_RANDOM = 0x80
EFFECTOR_FLAG_TILT = 0x100


@dataclass
class EffectorPressure:
    min: float  # output multiplier at pressure=0  (curve_y * (1-min) + min)
    curve_id: int  # FK into BrushEffectorGraphData.MainId; 0 = identity


@dataclass
class EffectorVelocity:
    min: float
    curve_id: int
    # `max` lives after the trailing version field in the blob, gated by a
    # version check inside `LoadEffector`. Defaults to 1.0 when the version
    # check fails or the blob is too short to include it.
    max: float = 1.0


@dataclass
class EffectorSmooth:
    min: float


@dataclass
class EffectorRandom:
    min: float


@dataclass
class EffectorTilt:
    min: float


@dataclass
class BrushEffector:
    """A decoded `BrushStyle.*Effector` blob.

    Each modulator is `None` if its flag bit is unset. Render-time evaluation
    chains the present modulators in flag-bit order; missing ones contribute
    an identity multiplier (1.0).
    """

    flags: int  # raw flag bits (per-modulator + low version/init bits)
    pressure: Optional[EffectorPressure] = None
    velocity: Optional[EffectorVelocity] = None
    smooth: Optional[EffectorSmooth] = None
    random: Optional[EffectorRandom] = None
    tilt: Optional[EffectorTilt] = None
    version: int = 0  # trailing `version_or_size` field; gates velocity_max
    raw: bytes = b""

    @property
    def is_no_op(self) -> bool:
        """True if the effector has no enabled modulators (just a stub)."""
        return (
            self.pressure is None
            and self.velocity is None
            and self.smooth is None
            and self.random is None
            and self.tilt is None
        )


def parse_brush_effector(blob: Optional[bytes]) -> Optional[BrushEffector]:
    """Decode a ``BrushStyle.*Effector`` blob to a ``BrushEffector`` dataclass.

    Layout::

        flags                  : BE u32
        if flags & 0x10:       # Pressure
            pressure_min       : BE f32
            pressure_curve_id  : BE u32
        if flags & 0x20:       # Velocity
            velocity_min       : BE f32
            velocity_curve_id  : BE u32
        if flags & 0x40:       # Smooth
            smooth_min         : BE f32
        if flags & 0x80:       # Random
            random_min         : BE f32
        if flags & 0x100:      # Tilt
            tilt_min           : BE f32
        version_or_size        : BE u32 (optional, present in observed samples)
        if (version_check) and (flags & 0x20):
            velocity_max       : BE f32 (else defaults to 1.0)

    Returns `None` on empty / too-short input. A 4-byte stub (just flags)
    decodes to an effector with all modulators `None`.
    """
    if blob is None or len(blob) < 4:
        return None
    raw = bytes(blob)
    flags = struct.unpack(">I", raw[:4])[0]
    pos = 4

    pressure = None
    velocity = None
    smooth = None
    random_ = None
    tilt = None
    version = 0

    if flags & EFFECTOR_FLAG_PRESSURE and pos + 8 <= len(raw):
        p_min, p_curve = struct.unpack(">fI", raw[pos : pos + 8])
        pressure = EffectorPressure(min=p_min, curve_id=p_curve)
        pos += 8

    if flags & EFFECTOR_FLAG_VELOCITY and pos + 8 <= len(raw):
        v_min, v_curve = struct.unpack(">fI", raw[pos : pos + 8])
        velocity = EffectorVelocity(min=v_min, curve_id=v_curve)
        pos += 8

    if flags & EFFECTOR_FLAG_SMOOTH and pos + 4 <= len(raw):
        (s_min,) = struct.unpack(">f", raw[pos : pos + 4])
        smooth = EffectorSmooth(min=s_min)
        pos += 4

    if flags & EFFECTOR_FLAG_RANDOM and pos + 4 <= len(raw):
        (r_min,) = struct.unpack(">f", raw[pos : pos + 4])
        random_ = EffectorRandom(min=r_min)
        pos += 4

    if flags & EFFECTOR_FLAG_TILT and pos + 4 <= len(raw):
        (t_min,) = struct.unpack(">f", raw[pos : pos + 4])
        tilt = EffectorTilt(min=t_min)
        pos += 4

    # ``velocity_max`` is read directly after ``tilt_min`` (no separate
    # version field; for short blobs this read short-circuits via the
    # bounds check).
    version = 0
    if velocity is not None and pos + 4 <= len(raw):
        (v_max,) = struct.unpack(">f", raw[pos : pos + 4])
        velocity.max = v_max
        pos += 4

    return BrushEffector(
        flags=flags,
        pressure=pressure,
        velocity=velocity,
        smooth=smooth,
        random=random_,
        tilt=tilt,
        version=version,
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Track.TrackValueMap — typed property map keyed by UTF-16BE strings
# ---------------------------------------------------------------------------


@dataclass
class TrackValueEntry:
    """One entry of a `TrackValueMap` typed property dict."""

    key: str  # UTF-16BE-decoded name
    value_type: int  # 1=u32, 2=f64, 3=string, ... (observed; not exhaustive)
    raw_value: bytes  # bytes of the value field (post-key)


@dataclass
class TrackValueMap:
    magic: int  # observed always 8
    entries: List[TrackValueEntry]


def parse_track_value_map(blob: Optional[bytes]) -> Optional[TrackValueMap]:
    """Skeleton parser for `Track.TrackValueMap`.

    Format (TLV map):
      `magic : u32` (=8)
      `count : u32`
      For each of `count` entries:
        `entry_size : u32` (length of the rest of this entry, in bytes)
        `key_chars : u32`
        UTF-16BE key (`key_chars * 2` bytes)
        `value_type : u32`
        `raw_value : entry_size - 4 - 4 - key_chars*2 - 4` bytes

    The exact `value_type` codes (1, 2, 3, …) aren't fully pinned down —
    the dataclass keeps the value bytes raw so consumers can decode per
    type once those are known.
    """
    if blob is None or len(blob) < 8:
        return None
    magic, count = struct.unpack(">2I", blob[:8])
    pos = 8
    entries: List[TrackValueEntry] = []
    for _ in range(count):
        if pos + 8 > len(blob):
            break
        entry_size, key_chars = struct.unpack(">2I", blob[pos : pos + 8])
        pos += 8
        key_bytes = key_chars * 2
        if pos + key_bytes + 4 > len(blob):
            break
        key = blob[pos : pos + key_bytes].decode("utf-16-be", errors="replace")
        pos += key_bytes
        (value_type,) = struct.unpack(">I", blob[pos : pos + 4])
        pos += 4
        # Remaining bytes inside this entry: entry_size accounts for the
        # whole entry minus its own size prefix (= entry_size - 4 already
        # consumed before the key_chars field). Bound conservatively.
        consumed_in_entry = 4 + key_bytes + 4  # key_chars + key + value_type
        value_len = max(0, entry_size - consumed_in_entry)
        if pos + value_len > len(blob):
            value_len = len(blob) - pos
        raw_value = bytes(blob[pos : pos + value_len])
        pos += value_len
        entries.append(
            TrackValueEntry(key=key, value_type=value_type, raw_value=raw_value)
        )
    return TrackValueMap(magic=magic, entries=entries)


# ---------------------------------------------------------------------------
# LayerComp.CompLayerInfo — saved per-layer state snapshots
# ---------------------------------------------------------------------------


@dataclass
class CompLayerInfoEntry:
    layer_uuid: Optional[str]
    raw_payload: bytes  # tail bytes within this entry after the UUID


@dataclass
class CompLayerInfo:
    magic: int  # observed always 8
    entry_count: int
    entries: List[CompLayerInfoEntry]


def parse_comp_layer_info(blob: Optional[bytes]) -> Optional[CompLayerInfo]:
    """Skeleton parser for `LayerComp.CompLayerInfo`.

    Format (observed on the one wn sample):
      `magic : u32` (=8)
      `entry_count : u32`
      For each entry:
        `entry_size : u32` (=32 in the sample)
        `entry_type : u32` (=16, = a 16-byte UUID payload follows)
        `layer_uuid : 16 bytes`
        `tail : entry_size - 16 - 8` bytes (8B payload in the sample)

    Variable per-entry payload shapes are passed through as `raw_payload`.
    """
    if blob is None or len(blob) < 8:
        return None
    magic, count = struct.unpack(">2I", blob[:8])
    pos = 8
    entries: List[CompLayerInfoEntry] = []
    for _ in range(count):
        if pos + 8 > len(blob):
            break
        entry_size, entry_type = struct.unpack(">2I", blob[pos : pos + 8])
        pos += 8
        # entry_size covers everything after itself (entry_type + payload).
        payload_len = max(0, entry_size - 4)
        if pos + payload_len > len(blob):
            break
        body = blob[pos : pos + payload_len]
        pos += payload_len
        if entry_type == 16 and len(body) >= 16:
            uuid = format_uuid(bytes(body[:16]))
            tail = bytes(body[16:])
        else:
            uuid = None
            tail = bytes(body)
        entries.append(CompLayerInfoEntry(layer_uuid=uuid, raw_payload=tail))
    return CompLayerInfo(magic=magic, entry_count=count, entries=entries)


# ---------------------------------------------------------------------------
# LayerRecord.light_table_info — CSP onion-skin / light-table reference tag
# ---------------------------------------------------------------------------
#
# Marker metadata on a layer indicating it participates in CSP's light-table
# (トレース台) / onion-skin display. When the canvas has
# `OnionSkinUseColor=1`, CSP renders these layers with a color tint from
# the canvas-level `OnionSkinBehindColor*` or `OnionSkinFrontColor*`. CSP
# bakes this tint into PSD export rasters, so clip-tools must apply it to
# match (see Issue #61).
#
# Wire format — repeated typed key-value fields:
#
#   0x01                       field separator
#   key_len (u8)
#   key (ascii)
#   type_tag (u8):
#     0x06  string  — u8 outer length (0=empty); else u8 inner_len + bytes
#     0x11  bool    — u8 val_len (always 1), 1 byte
#     0x13  short   — u8 val_len (1 or 2: small values are stored in 1 byte), BE
#     0x15  double  — u8 val_len (always 8), f64 BE
#   value
#
# The blob begins with a small nested marker block (`typename`=="") the
# parser tolerates by skipping unparseable bytes. Observed field set
# (across 692 layers in 6 fixtures):
#
#   linklayerid    string   referenced layer's UUID (self-reference common)
#   referlayerid   string   secondary UUID reference
#   linkfilepath   string   external file path (empty in observed data)
#   halfcolor      bool     half-transparency display flag
#   usedrawcolor   bool     use the layer's own draw_color (otherwise canvas onion color)
#   visible        bool
#   clearonregist  bool
#   isselfmirror   bool
#   opacity        short
#   scalex/scaley  double
#   centerx/centery double
#   rotatecenterx/rotatecentery double
#   rotation       double


@dataclass
class LightTableInfo:
    """Decoded `LayerRecord.light_table_info` payload.

    Only the fields clip-tools consults are exposed as named attributes;
    everything else is kept in ``extra`` for callers that want to peek.
    """

    link_layer_id: Optional[str] = None
    refer_layer_id: Optional[str] = None
    link_file_path: Optional[str] = None
    half_color: Optional[bool] = None
    use_draw_color: Optional[bool] = None
    visible: Optional[bool] = None
    clear_on_regist: Optional[bool] = None
    is_self_mirror: Optional[bool] = None
    opacity: Optional[int] = None
    scale_x: Optional[float] = None
    scale_y: Optional[float] = None
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    rotate_center_x: Optional[float] = None
    rotate_center_y: Optional[float] = None
    rotation: Optional[float] = None
    extra: dict = None

    def __post_init__(self):
        if self.extra is None:
            self.extra = {}


_LTI_TYPE_BOOL = 0x11
_LTI_TYPE_SHORT = 0x13
_LTI_TYPE_DOUBLE = 0x15
_LTI_TYPE_STRING = 0x06
_LTI_FIELD_SEP = 0x01

_LTI_FIELD_MAP = {
    "linklayerid": "link_layer_id",
    "referlayerid": "refer_layer_id",
    "linkfilepath": "link_file_path",
    "halfcolor": "half_color",
    "usedrawcolor": "use_draw_color",
    "visible": "visible",
    "clearonregist": "clear_on_regist",
    "isselfmirror": "is_self_mirror",
    "opacity": "opacity",
    "scalex": "scale_x",
    "scaley": "scale_y",
    "centerx": "center_x",
    "centery": "center_y",
    "rotatecenterx": "rotate_center_x",
    "rotatecentery": "rotate_center_y",
    "rotation": "rotation",
}


def _lti_parse_field(blob: bytes, off: int):
    """Parse one `\\x01` + key + type + value field at ``off``.

    Returns (key, value, next_off) or None on failure. Unknown type tags
    or truncated reads yield None so the caller can skip past the byte
    and retry — the blob has a small nested header the simple scan can't
    decode but which isn't needed for rendering.
    """
    if off >= len(blob) or blob[off] != _LTI_FIELD_SEP:
        return None
    off += 1
    if off >= len(blob):
        return None
    key_len = blob[off]
    off += 1
    if off + key_len > len(blob):
        return None
    try:
        key = blob[off : off + key_len].decode("ascii")
    except UnicodeDecodeError:
        return None
    off += key_len
    if off >= len(blob):
        return None
    type_tag = blob[off]
    off += 1
    if off >= len(blob):
        return None
    val_len = blob[off]
    off += 1
    if off + val_len > len(blob):
        return None
    if type_tag == _LTI_TYPE_BOOL and val_len >= 1:
        return (key, bool(blob[off]), off + val_len)
    if type_tag == _LTI_TYPE_SHORT and val_len in (1, 2):
        return (key, int.from_bytes(blob[off : off + val_len], "big"), off + val_len)
    if type_tag == _LTI_TYPE_DOUBLE and val_len == 8:
        return (key, struct.unpack(">d", blob[off : off + 8])[0], off + val_len)
    if type_tag == _LTI_TYPE_STRING:
        # val_len is the OUTER length-prefix byte: 0 ⇒ empty string,
        # otherwise the next byte is the inner UTF-8 byte count.
        if val_len == 0:
            return (key, "", off)
        if off >= len(blob):
            return None
        inner_len = blob[off]
        off += 1
        if off + inner_len > len(blob):
            return None
        s = blob[off : off + inner_len].decode("utf-8", errors="replace")
        return (key, s, off + inner_len)
    return None


def parse_light_table_info(blob: Optional[bytes]) -> Optional[LightTableInfo]:
    """Decode `LayerRecord.light_table_info` into a :class:`LightTableInfo`.

    ``None`` / empty input returns ``None``. Unknown sections at the head
    of the blob are tolerated — the parser scans for the next field-sep
    byte and resumes.
    """
    if blob is None or len(blob) == 0:
        return None
    info = LightTableInfo()
    off = 0
    while off < len(blob):
        if blob[off] != _LTI_FIELD_SEP:
            off += 1
            continue
        res = _lti_parse_field(blob, off)
        if res is None:
            off += 1
            continue
        key, value, new_off = res
        if not key or new_off <= off:
            off += 1
            continue
        attr = _LTI_FIELD_MAP.get(key)
        if attr is not None:
            setattr(info, attr, value)
        else:
            info.extra[key] = value
        off = new_off
    return info


# ---------------------------------------------------------------------------
# LayerEffectInfo (#105)
# ---------------------------------------------------------------------------
#
# ``Layer.LayerEffectInfo`` holds the settings of CSP's layer effects (フチ,
# トーン, テクスチャ, 水彩境界, 線の抽出). Layout, big-endian: ``u32 total
# length, u32 version (2)``, then records ``u32 name length, UTF-16BE name,
# payload``. ``EffectEdge`` and ``EffectTone`` have fixed-size payloads; every
# later record starts with its own size (the size field included). The first
# u32 of each effect's payload is its on/off flag. The records are followed by
# a trailer of unknown meaning, which has no name: 12 bytes, or 20 on a layer
# a newer CSP marks with ``LayerEffectHas1_0_19`` (#133), whose records are
# laid out as before. The longer trailer is not read and has not been compared
# with that CSP's export. Only one layout (version 2) has been seen, so
# anything else is rejected.

_EFFECT_FIXED_SIZE = {"EffectEdge": 24, "EffectTone": 76}
# effects clip-tools does not draw: named here so a layer using one keeps the warning
_EFFECT_NOT_DRAWN = ("EffectTone", "EffectTextureMap", "EffectWaterEdge", "EffectLine")
# settings of other effects, not effects themselves
_EFFECT_SETTINGS = ("EffectApplyOpacity", "EffectToneAreaColor", "EffectTonePosterize")


@dataclass(frozen=True)
class EdgeEffect:
    """CSP's フチ effect: a border of ``width`` px in ``color`` (RGB, 0-1)."""

    width: float
    color: Tuple[float, float, float]


@dataclass(frozen=True)
class LayerEffects:
    """The layer effects that are on: ``edge`` (or None) and the names of the
    other effects, which clip-tools does not draw."""

    edge: Optional[EdgeEffect]
    others: Tuple[str, ...]


def parse_layer_effect_info(blob: Optional[bytes]) -> Optional[LayerEffects]:
    """Decode ``LayerRecord.layer_effect_info``; None when empty or when the
    layout is not the one known (another version, an unknown record, a size
    that does not fit)."""
    if not blob or len(blob) < 8:
        return None
    total, version = struct.unpack_from(">II", blob, 0)
    if total != len(blob) or version != 2:
        return None
    off, edge, others = 8, None, []
    while off < len(blob):
        if off + 4 > len(blob):
            return None
        (n,) = struct.unpack_from(">I", blob, off)
        name_end = off + 4 + 2 * n
        name = blob[off + 4 : name_end].decode("utf-16-be", errors="replace")
        if name_end > len(blob) or not name.startswith("Effect"):
            break  # the trailer
        off = name_end
        if name in _EFFECT_FIXED_SIZE:
            size = _EFFECT_FIXED_SIZE[name]
            payload = blob[off : off + size]
        else:
            if off + 4 > len(blob):
                return None
            (size,) = struct.unpack_from(">I", blob, off)
            if size < 8:
                return None
            payload = blob[off + 4 : off + size]
        if off + size > len(blob):
            return None
        off += size
        if name == "EffectEdge":
            on, width, r, g, b = struct.unpack(">IdIII", payload)
            if on and not (0.0 < width < 1000.0):  # NaN, inf, or not a width
                return None
            if on:
                full = float(0xFFFFFFFF)
                edge = EdgeEffect(width, (r / full, g / full, b / full))
        elif name in _EFFECT_NOT_DRAWN:
            if struct.unpack_from(">I", payload, 0)[0]:
                others.append(name)
        elif name not in _EFFECT_SETTINGS:
            return None
    return LayerEffects(edge, tuple(others))


@dataclass(frozen=True)
class GradientStop:
    """One colour of a gradient: ``position`` along it (0 to 1), ``color``
    (RGB, 0-1) and ``opacity`` (0-1)."""

    position: float
    color: Tuple[float, float, float]
    opacity: float


@dataclass(frozen=True)
class GradationFill:
    """A gradient layer's ``GradationFillInfo``: its colours, and the line from
    ``start`` to ``end`` (canvas pixels) that position 0 and 1 lie at."""

    stops: Tuple[GradientStop, ...]
    start: Tuple[float, float]
    end: Tuple[float, float]


# The GradationSetting values seen and compared with CSP (#220): three ints,
# then three doubles before the line's start and end. Others are not known.
_GRADATION_SETTING_INTS = (0, 0, 1)
_GRADATION_SETTING_DOUBLES = (100.0, 100.0, 0.0)
# A stop's colour type: 0 seen with its own colour, 3 on a stop CSP drew
# from the same RGB fields (#220)
_GRADATION_STOP_TYPES = (0, 3)


def parse_gradation_fill_info(blob: Optional[bytes]) -> Optional[GradationFill]:
    """Decode ``LayerRecord.gradation_fill_info``; None when the layout or a
    setting is not one compared with CSP's export (#220).

    The blob is a total size and a version (2), then named records:
    ``GradationData`` (a size, a 24-byte header with the stop size and count,
    then per stop: colour type, R, G, B, opacity, an unused field and the
    position, as u32; colours and opacity are fractions of 0xFFFFFFFF, the
    position of 0x8000; then a u32 0), ``GradationSetting`` (three ints and seven doubles,
    the last four the line's start and end), and ``GradationSettingAdd0001``
    (a size, then values all 0 in every file seen)."""
    if not blob or len(blob) < 8:
        return None
    total, version = struct.unpack_from(">II", blob, 0)
    if total != len(blob) or version != 2:
        return None
    off, stops, line = 8, None, None
    full = float(0xFFFFFFFF)
    try:
        while off + 4 <= len(blob):
            (n,) = struct.unpack_from(">I", blob, off)
            name_end = off + 4 + 2 * n
            name = blob[off + 4 : name_end].decode("utf-16-be", errors="replace")
            if name_end > len(blob) or not name.startswith("Gradation"):
                break  # the trailer
            off = name_end
            if name == "GradationData":
                size, header, stop_size, count = struct.unpack_from(">4I", blob, off)
                if stop_size != 28 or header + stop_size * count != size:
                    return None
                stops = []
                for i in range(count):
                    kind, r, g, b, a, _unused, pos = struct.unpack_from(
                        ">7I", blob, off + header + stop_size * i
                    )
                    if kind not in _GRADATION_STOP_TYPES:
                        return None
                    stops.append(
                        GradientStop(
                            pos / 0x8000, (r / full, g / full, b / full), a / full
                        )
                    )
                off += size
                # then a u32, 0 in every file seen
                if struct.unpack_from(">I", blob, off)[0] != 0:
                    return None
                off += 4
            elif name == "GradationSetting":
                ints = struct.unpack_from(">3I", blob, off)
                doubles = struct.unpack_from(">7d", blob, off + 12)
                if (
                    ints != _GRADATION_SETTING_INTS
                    or doubles[:3] != _GRADATION_SETTING_DOUBLES
                ):
                    return None
                line = doubles[3:]
                off += 12 + 56
            elif name == "GradationSettingAdd0001":
                (size,) = struct.unpack_from(">I", blob, off)
                if size < 4 or any(blob[off + 4 : off + size]):
                    return None
                off += size
            else:
                return None
    except struct.error:
        return None
    if not stops or line is None:
        return None
    return GradationFill(tuple(stops), (line[0], line[1]), (line[2], line[3]))
