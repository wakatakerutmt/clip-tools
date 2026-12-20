"""Layer keyframes (#104): where CSP draws a layer that its timeline keyframes move.

A layer with ``Layer.TimeLineLayerKeyFrameEnabled`` keeps its image before the
move (``TimeLineOriginalMipmap``); the moved image (``LayerRenderMipmap``) is
not saved in the file, CSP draws it when it exports. The move is in the
layer's ``Track.TrackActionMixer2`` binc document::

    General / ActionNodeClip / TimeInfo / Rate       time units per second
    General / ActionNodeClip / AnimInfo
        Param  {Name: <param>}                         value, when no FCurve
        FCurve {Type: <param>, Axis: X|Y}              Frame[], Value[], Interp[]

with ``<param>`` one of ImageAspectScale (%), ImageCenter, ImagePosition,
ImageRotation and Opacity (%).

Only a move is drawn: the image goes ``ImagePosition - ImageCenter`` from
``LayerOffset + TimeLineRenderOriginalOffset``. A CSP export of a layer moved
this way matches it to 0.1 / 255 on average. A scale other than 100 %, a
rotation, an opacity other than 100 %, a curve that is not linear, a clip
that does not start at 0 or a frame outside it, and a layer whose offscreen
was not refreshed (DrawToRenderOffscreenType unset) have not been compared
with CSP: such a layer gets no offset, so it is drawn unmoved and still
reported as unsupported.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .structs.binc import BincDocument, BincNode, find_child
from .structs.blob_parsers import format_external_id, format_uuid

logger = logging.getLogger(__name__)

PARAMS = (
    "ImageAspectScale",
    "ImageCenter",
    "ImagePosition",
    "ImageRotation",
    "Opacity",
)


class Unsupported(Exception):
    pass


def layer_keyframe_offsets(
    dfs: Dict[str, pd.DataFrame], clip_data: dict
) -> Dict[int, Tuple[float, float]]:
    """Canvas position of the top-left of each keyframed layer's stored image,
    at the timeline's current frame. Layers whose keyframes do more than move
    them are left out (see the module docstring)."""
    layers = dfs.get("Layer")
    if layers is None or "TimeLineLayerKeyFrameEnabled" not in layers:
        return {}
    keyed = layers[layers["TimeLineLayerKeyFrameEnabled"].fillna(0) != 0]
    if keyed.empty:
        return {}
    offsets: Dict[int, Tuple[float, float]] = {}
    for _, row in keyed.iterrows():
        try:
            offsets[int(row["MainId"])] = move_offset(row, dfs, clip_data)
        # Any data not seen before, not only Unsupported: the layer is then
        # drawn unmoved and warned about at composite, as before.
        except Exception as e:
            logger.debug("Layer %s: keyframes not drawn: %r", row["MainId"], e)
    return offsets


def attach_offsets(raster: dict, offsets: Dict[int, Tuple[float, float]]) -> None:
    """Set each offset on its layer's image in ``raster`` (layer id → LayerEntry).
    Only RGBA uint8 raster images: the compositor moves no other kind."""
    for layer_id, offset in offsets.items():
        entry = raster.get(layer_id)
        if (
            entry is not None
            and entry.type == "raster"
            and entry.image.dtype == np.uint8
            and entry.image.ndim == 3
            and entry.image.shape[2] == 4
        ):
            raster[layer_id] = dataclasses.replace(entry, offset=offset)


def move_offset(row, dfs, clip_data) -> Tuple[float, float]:
    if number(row, "LayerFolder") != 0:
        raise Unsupported("a folder")
    # Only a refreshed layer (DrawToRenderOffscreenType set) was compared with CSP.
    if row.get("DrawToRenderOffscreenType") is None or pd.isna(
        row.get("DrawToRenderOffscreenType")
    ):
        raise Unsupported("offscreen not refreshed")
    if has_blocks(row.get("LayerRenderMipmap"), dfs, clip_data):
        raise Unsupported("the moved image is saved too")
    timelines = dfs.get("TimeLine")
    if timelines is None or len(timelines) != 1:
        raise Unsupported("not one timeline")
    frame = number(timelines.iloc[0], "CurrentFrame")
    fps = number(timelines.iloc[0], "FrameRate")

    clip = track_clip(row, dfs, clip_data)
    for name in ("TimeClip", "MotionClip"):
        start = child_value(clip, name, "Start")
        if start != 0:
            raise Unsupported(f"{name} starts at {start}")
    t = frame * child_value(clip, "TimeInfo", "Rate") / fps
    end = child_value(clip, "TimeClip", "End")
    if not 0 <= t < end:
        raise Unsupported(f"time {t} outside the clip (0 to {end})")

    values = values_at(child(clip, "AnimInfo"), t)
    if tuple(values["ImageAspectScale"]) != (100.0, 100.0):
        raise Unsupported(f"scale {values['ImageAspectScale']}")
    if values["ImageRotation"] != 0:
        raise Unsupported(f"rotation {values['ImageRotation']}")
    if values["Opacity"] != 100:
        raise Unsupported(f"opacity {values['Opacity']}")
    (px, py), (cx, cy) = values["ImagePosition"], values["ImageCenter"]
    offset = (
        number(row, "LayerOffsetX")
        + number(row, "TimeLineRenderOriginalOffsetX")
        + px
        - cx,
        number(row, "LayerOffsetY")
        + number(row, "TimeLineRenderOriginalOffsetY")
        + py
        - cy,
    )
    if not all(math.isfinite(v) for v in offset):
        raise Unsupported(f"offset {offset}")
    return offset


def number(row, column: str) -> float:
    value = row.get(column)
    if value is None or pd.isna(value) or not math.isfinite(float(value)):
        raise Unsupported(f"no {column}")
    return float(value)


def has_blocks(mipmap_id, dfs, clip_data) -> bool:
    """Whether the full-size image of ``mipmap_id`` has pixel data in the file."""
    if mipmap_id is None or pd.isna(mipmap_id):
        return False
    mipmaps, infos, offscreens = (
        dfs.get("Mipmap"),
        dfs.get("MipmapInfo"),
        dfs.get("Offscreen"),
    )
    if mipmaps is None or infos is None or offscreens is None:
        return False
    base = mipmaps.loc[mipmaps["MainId"] == mipmap_id, "BaseMipmapInfo"]
    offscreen = infos.loc[infos["MainId"].isin(base), "Offscreen"]
    block_ids = offscreens.loc[offscreens["MainId"].isin(offscreen), "BlockData"]
    return any(bool(clip_data.get(format_external_id(b))) for b in block_ids)


def track_clip(row, dfs, clip_data) -> BincNode:
    """The ``ActionNodeClip`` of the layer's one track that has keyframes."""
    tracks = dfs.get("Track")
    if tracks is None or "TrackActionMixer2" not in tracks:
        raise Unsupported("no tracks")
    # CSP writes LayerUuid with its dashes in odd places (10-4-4-4-10): compare
    # the hex digits only.
    uuid = str(row.get("LayerUuid") or "").replace("-", "").lower()
    if not uuid:  # would match every track without a 16-byte uuid
        raise Unsupported("no LayerUuid")
    clips = [
        animated_clip(clip_data.get(format_external_id(t["TrackActionMixer2"])))
        for _, t in tracks.iterrows()
        if isinstance(t["LayerUuidWithTrack"], (bytes, bytearray))
        and (format_uuid(bytes(t["LayerUuidWithTrack"])) or "").replace("-", "") == uuid
    ]
    clips = [c for c in clips if c is not None]
    if len(clips) != 1:
        raise Unsupported(f"{len(clips)} keyframe tracks")
    return clips[0]


def animated_clip(doc) -> Optional[BincNode]:
    """``General / ActionNodeClip`` of a track document, if it has AnimInfo."""
    if not isinstance(doc, BincDocument):
        return None
    general = find_child(doc.root, "General")
    clip = general and find_child(general, "ActionNodeClip")
    return (
        clip if clip is not None and find_child(clip, "AnimInfo") is not None else None
    )


def child(node: BincNode, name: str) -> BincNode:
    found = find_child(node, name)
    if found is None:
        raise Unsupported(f"no {name}")
    return found


def child_value(node: BincNode, name: str, value_name: str) -> float:
    return float(child(child(node, name), value_name).value)


def values_at(anim: BincNode, t: float) -> dict:
    """Each parameter's value at time ``t``: its FCurves where it has them,
    else its Param. Two-axis parameters are (x, y)."""
    values = {}
    for name in PARAMS:
        params = [
            c
            for c in anim.children
            if c.name == "Param" and c.attrs.get("Name") == name
        ]
        curves = [
            c
            for c in anim.children
            if c.name == "FCurve" and c.attrs.get("Type") == name
        ]
        if len(params) != 1:
            raise Unsupported(f"{len(params)} {name} params")
        value = params[0].value
        if curves:
            by_axis = {c.attrs.get("Axis", ""): evaluate(c, t) for c in curves}
            axes = ("X", "Y") if isinstance(value, tuple) else ("",)
            if len(curves) != len(axes) or set(by_axis) != set(axes):
                raise Unsupported(f"{name} curves on axes {sorted(by_axis)}")
            value = tuple(by_axis[a] for a in axes) if len(axes) == 2 else by_axis[""]
        values[name] = value
    return values


def evaluate(curve: BincNode, t: float) -> float:
    """A linear FCurve at time ``t``, held at its first and last keys."""
    frames, vals, interp = (child(curve, n).value for n in ("Frame", "Value", "Interp"))
    if any(i != "Linear" for i in interp):
        raise Unsupported(f"interpolation {sorted(set(interp))}")
    if not frames or len(frames) != len(vals) or list(frames) != sorted(frames):
        raise Unsupported("malformed curve")
    return float(np.interp(t, frames, vals))
