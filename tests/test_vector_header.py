"""Vector stroke header: 88-byte (older CSP) and 92-byte (newer CSP) layouts.

Newer CSP writes vector blobs whose stroke header is 92 bytes: the magic
reads ``(92, 76, ctrl_size, 88)`` instead of ``(88, 72, ctrl_size, 88)`` and
one extra u32 sits between ``stroke_opacity`` and ``brush_id``. Before the
fix, both the chunk-stream detector (``process_chunk_binary``) and the stroke
parser (``parse_vector_binary``) only accepted the 88-byte magic, so every
vector layer saved by newer CSP came out empty.
"""

from __future__ import annotations

import struct

import pandas as pd
import pytest

from clip_tools.constants import ChunkMagic, VectorType
from clip_tools.structs.chunk import process_chunk_binary
from clip_tools.structs.vector import parse_vector_binary
from clip_tools.types import ExternalIdEntry

CTRL_SIZE = {VectorType.STANDARD: 88, VectorType.CURVE: 104, VectorType.BEZIER: 120}


def stroke_blob(
    header_size: int,
    vtype: VectorType = VectorType.STANDARD,
    points=((10.0, 20.0, 0.5), (30.0, 40.0, 1.0)),
    color=(0xFF00, 0x8000, 0x0000),
    opacity: float = 0.75,
    brush_id: int = 1234,
    half_size: float = 3.5,
    seed: int = 77,
    extra_u32: int = 0,
    flags: int = 33,
) -> bytes:
    """Serialize one stroke in the on-disk layout described in vector.py."""
    out = struct.pack(">IIII", header_size, header_size - 16, CTRL_SIZE[vtype], 88)
    out += struct.pack(">II", len(points), flags)
    out += struct.pack(">iiii", 0, 0, 100, 100)
    out += struct.pack(">III", *color)
    out += struct.pack(">III", 0, 0, 0)
    out += struct.pack(">d", opacity)
    if header_size == 92:
        out += struct.pack(">I", extra_u32)
    out += struct.pack(">I", brush_id)
    out += struct.pack(">d", half_size)
    out += struct.pack(">I", seed)
    assert len(out) == header_size
    for x, y, pressure in points:
        out += struct.pack(
            ">dd iiii I fffffffffff I i",
            x, y, 0, 0, 0, 0, 0,
            pressure, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0, 0,
        )  # fmt: skip
        if vtype == VectorType.CURVE:
            out += struct.pack(">dd", x + 1.0, y + 1.0)
        elif vtype == VectorType.BEZIER:
            out += struct.pack(">dddd", x, y, x, y)
    return out


def stroke_summary(s):
    return (
        s.vtype,
        s.color,
        s.stroke_opacity,
        s.brush_id,
        s.brush_size,
        s.random_seed,
        [(p.x, p.y, p.pressure, p.curve) for p in s.points],
    )


@pytest.mark.parametrize("vtype", list(CTRL_SIZE))
def test_92_byte_header_parses_like_88_byte_header(vtype):
    old = parse_vector_binary(stroke_blob(88, vtype) * 2)
    new = parse_vector_binary(stroke_blob(92, vtype, extra_u32=5) * 2)
    assert len(old) == 2
    assert [stroke_summary(s) for s in new] == [stroke_summary(s) for s in old]


def test_92_byte_header_fields_are_not_shifted():
    (s,) = parse_vector_binary(stroke_blob(92))
    assert s.vtype == VectorType.STANDARD
    assert s.color == (0xFF, 0x80, 0x00)
    assert s.stroke_opacity == 0.75
    assert s.brush_id == 1234
    assert s.brush_size == 7.0
    assert s.random_seed == 77
    assert [(p.x, p.y, p.pressure) for p in s.points] == [
        (10.0, 20.0, 0.5),
        (30.0, 40.0, 1.0),
    ]


@pytest.mark.parametrize(
    "magic",
    [(92, 72, 88, 88), (88, 76, 88, 88), (96, 80, 88, 88), (92, 76, 96, 88)],
)
def test_unknown_magic_stops_parsing(magic):
    blob = struct.pack(">IIII", *magic) + stroke_blob(92)[16:]
    assert parse_vector_binary(blob) == []


def chunk_stream(external_id: str, payload: bytes) -> bytes:
    ext = struct.pack(">Q40sQ", 0, external_id.encode(), len(payload)) + payload
    body = struct.pack(">8sQ", ChunkMagic.EXTERNAL, len(ext)) + ext
    head = struct.pack(">8sQQ", ChunkMagic.FILE, 0, 0)
    total = len(head) + len(body)
    return struct.pack(">8sQQ", ChunkMagic.FILE, total, 0) + body


@pytest.mark.parametrize("header_size", [88, 92])
def test_chunk_stream_keeps_vector_blob_raw(header_size):
    eid = "extrnlid" + "0" * 32
    payload = stroke_blob(header_size)
    id_map = {eid: ExternalIdEntry(table_name="VectorObjectList", column_name="X")}
    chunk_dict, *_ = process_chunk_binary(
        chunk_stream(eid, payload), (100, 100), id_map, pd.DataFrame()
    )
    assert chunk_dict[eid] == payload
    assert len(parse_vector_binary(chunk_dict[eid])) == 1
