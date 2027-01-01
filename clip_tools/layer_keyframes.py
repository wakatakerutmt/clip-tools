"""Layer keyframes (#104): how CSP draws a layer that its timeline keyframes
animate, at one frame of the timeline.

A layer with ``Layer.TimeLineLayerKeyFrameEnabled`` keeps what it is before
the keyframes: a leaf its image (``TimeLineOriginalMipmap``). What the
keyframes make of it at a frame is not saved; CSP works it out when it
draws. The keyframes are in the layer's ``Track.TrackActionMixer2`` binc
document, one ``ActionNodeClip`` for each span of the timeline the layer is
put in::

    General / ActionNodeClip
        TimeClip   {Start, End}   the span of the timeline the layer shows in
        MotionClip {Start}        the key time shown at the span's start
        TimeInfo   {Rate}         time units per second
        AnimInfo
            Param  {Name: <param>}             value, when no FCurve
            FCurve {Type: <param>, Axis: X|Y}  Frame[], Value[], Interp[]

At frame ``f`` of the timeline (time ``t = f * Rate / FrameRate``):

- outside every ``[TimeClip.Start, TimeClip.End)`` the layer is not drawn
- the keys of the span ``t`` is in are read at
  ``t - TimeClip.Start + MotionClip.Start``
- ``Opacity`` (%) is the layer's opacity (100: 256), whatever it is before
  the keyframes (``TimeLineOriginalLayerOpacity``) or when saved
- what the layer draws (a folder: what its layers draw) is scaled by
  ``ImageAspectScale`` (x, y) or ``ImageScale`` %, rotated by
  ``ImageRotation`` degrees about ``ImageCenter``, and that centre is put at
  ``ImagePosition``

A 2D camera's keyframes move only its frame, not the drawing, and an audio
layer's only its sound: neither gets a pose. A layer whose keyframes cannot
be read here (a key read between two keys joined by a curve other than the
smooth one of keys saved without ``Interp``, data not seen
before) gets none either: it is drawn as it is stored, and reported as
unsupported.
"""

from __future__ import annotations

import bisect
import dataclasses
import logging
import math
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from .constants import LayerFolderBit, LayerKind
from .structs.binc import BincDocument, BincNode, find_child
from .structs.blob_parsers import format_external_id, format_uuid

logger = logging.getLogger(__name__)


class Unsupported(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Pose:
    """A layer at one frame of the timeline.

    ``shown``: the frame is in the layer's span. ``opacity``: its
    ``LayerOpacity`` there (0..256), None when its keyframes leave it as
    stored. ``matrix``: the 3 x 3 transform, on pixel indices, from where the
    layer draws when not moved (a leaf: its image's own pixels; a folder: the
    canvas its layers draw on) to the canvas; None when not moved."""

    shown: bool = True
    opacity: Optional[float] = None
    matrix: Optional[np.ndarray] = dataclasses.field(default=None, compare=False)

    @property
    def offset(self) -> Optional[Tuple[float, float]]:
        """The move, when ``matrix`` only moves."""
        m = self.matrix
        if m is None or not np.array_equal(m[:2, :2], np.eye(2)) or m[2, 0] or m[2, 1]:
            return None
        return float(m[0, 2]), float(m[1, 2])


@dataclasses.dataclass(frozen=True)
class Timeline:
    """The timeline CSP shows: its current frame, frames per second, and the
    ids of its tracks (None: every track, the file has one timeline)."""

    frame: float
    fps: float
    tracks: Optional[Set[int]] = None


@dataclasses.dataclass(frozen=True)
class Motion:
    """What a layer's keyframes do, read from its track document."""

    clips: Tuple[BincNode, ...]  # ActionNodeClip, one for each span
    folder: bool
    # A leaf's image's top-left on the canvas before the keyframes move it
    origin: Tuple[float, float] = (0.0, 0.0)
    # Why a leaf's moved image cannot be drawn from its stored one
    unmovable: Optional[str] = None

    def pose(self, frame: float, fps: float) -> Pose:
        """The layer at ``frame``. Raises Unsupported for what is not read."""
        for clip in self.clips:
            start = child_value(clip, "TimeClip", "Start")
            end = child_value(clip, "TimeClip", "End")
            t = frame * child_value(clip, "TimeInfo", "Rate") / fps
            if not math.isfinite(t):
                raise Unsupported(f"time {t}")
            if start <= t < end:
                break
        else:
            return Pose(shown=False)
        values = values_at(
            child(clip, "AnimInfo"),
            t - start + child_value(clip, "MotionClip", "Start"),
        )
        opacity = None
        if values["Opacity"] is not None:
            opacity = 256.0 * values["Opacity"] / 100.0
        matrix = canvas_matrix(values)
        if matrix is not None and abs(np.linalg.det(matrix[:2, :2])) < 1e-12:
            return Pose(shown=False)  # scaled to nothing
        if matrix is not None and not self.folder:
            if self.unmovable:
                raise Unsupported(self.unmovable)
            matrix = matrix @ translate(*self.origin)
        if matrix is not None and not np.isfinite(matrix).all():
            raise Unsupported(f"matrix {matrix}")
        return Pose(shown=True, opacity=opacity, matrix=matrix)


@dataclasses.dataclass(frozen=True)
class CameraView:
    """A 2D camera folder inside another one's (``nested_cameras``), its
    ``Camera2DApplyTransform`` on (``applies_transform``): CSP draws
    what it holds as the inner camera frames it, put where the outer camera
    frames: through ``outer · inner⁻¹``, each camera's transform being its
    keyframes' (``canvas_matrix``). One camera alone moves nothing (its frame
    only), and through each camera's view the transforms of folders nested
    deeper add up to the outermost's times the innermost's inverse."""

    outer: Motion
    inner: Motion
    folder: bool = True

    @property
    def clips(self) -> Tuple[BincNode, ...]:
        return self.outer.clips + self.inner.clips

    def pose(self, frame: float, fps: float) -> Pose:
        outer, inner = self.outer.pose(frame, fps), self.inner.pose(frame, fps)
        if not (outer.shown and inner.shown):
            raise Unsupported("a camera outside its span or scaled to nothing")
        to_canvas = np.eye(3) if outer.matrix is None else outer.matrix
        to_frame = np.eye(3) if inner.matrix is None else np.linalg.inv(inner.matrix)
        matrix = to_canvas @ to_frame
        if np.allclose(matrix, np.eye(3)):
            return Pose()
        return Pose(matrix=matrix)


Moves = Union[Motion, CameraView]


def translate(x: float, y: float) -> np.ndarray:
    # As composite.placement.translate (same import layer, so not shared).
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def canvas_matrix(values: dict) -> Optional[np.ndarray]:
    """The keyframes' transform of the canvas's pixel indices; None when the
    layer stays where it is."""
    (cx, cy), (px, py) = values["ImageCenter"], values["ImagePosition"]
    sx, sy = (s / 100.0 for s in values["Scale"])
    angle = math.radians(values["ImageRotation"])
    if (sx, sy) == (1.0, 1.0) and angle == 0:
        # A move alone: exact, as before scale and rotation were drawn (#111)
        return None if (px, py) == (cx, cy) else translate(px - cx, py - cy)
    cos, sin = math.cos(angle), math.sin(angle)
    turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    scale = np.diag([sx, sy, 1.0])
    # Pixel i covers [i, i + 1): its centre is at i + 0.5.
    return translate(px - 0.5, py - 0.5) @ turn @ scale @ translate(0.5 - cx, 0.5 - cy)


def current_timeline(dfs: Dict[str, pd.DataFrame]) -> Timeline:
    """The timeline CSP shows. A file with several timelines (one per cut,
    each with its own tracks for the same layers) shows the cut bank's
    current one: ``AnimationCutBank.CurrentIndex`` steps along
    ``FirstTimeLine`` / ``NextTimeLine``, and its tracks run from
    ``FirstTrack`` along ``TrackNextIndex``."""
    timelines = dfs.get("TimeLine")
    if timelines is None or timelines.empty:
        raise Unsupported("no timeline")
    if len(timelines) == 1:
        row = timelines.iloc[0]
        return Timeline(number(row, "CurrentFrame"), number(row, "FrameRate"))
    bank = dfs.get("AnimationCutBank")
    if bank is None or len(bank) != 1:
        raise Unsupported(f"{len(timelines)} timelines without one cut bank")
    by_id = timelines.set_index("MainId")
    timeline = int(bank.iloc[0]["FirstTimeLine"])
    for _ in range(int(bank.iloc[0]["CurrentIndex"])):
        if timeline not in by_id.index:
            break
        timeline = int(by_id.loc[timeline].get("NextTimeLine") or 0)
    if timeline not in by_id.index:
        raise Unsupported("the current cut is not a timeline")
    row = by_id.loc[timeline]
    nexts = dict(zip(dfs["Track"]["MainId"], dfs["Track"]["TrackNextIndex"]))
    tracks: Set[int] = set()
    track = row.get("FirstTrack")
    while track and not pd.isna(track) and int(track) not in tracks:
        tracks.add(int(track))
        track = nexts.get(int(track))
    return Timeline(number(row, "CurrentFrame"), number(row, "FrameRate"), tracks)


def layer_motions(
    dfs: Dict[str, pd.DataFrame], clip_data: dict, timeline: Timeline
) -> Dict[int, Moves]:
    """The motion of each layer whose keyframes may change how it is drawn.
    Layers whose keyframes cannot be read are left out (see the module
    docstring)."""
    layers = dfs.get("Layer")
    if layers is None or "TimeLineLayerKeyFrameEnabled" not in layers:
        return {}
    keyed = layers[layers["TimeLineLayerKeyFrameEnabled"].fillna(0) != 0]
    motions: Dict[int, Moves] = {}
    for _, row in keyed.iterrows():
        try:
            if moves_no_drawing(row):
                continue
            motions[int(row["MainId"])] = read_motion(row, dfs, clip_data, timeline)
        # Any data not seen before, not only Unsupported: the layer is then
        # drawn as stored and warned about at composite, as before.
        except Exception as e:
            logger.debug("Layer %s: keyframes not read: %r", row["MainId"], e)
    try:
        motions.update(nested_cameras(dfs, clip_data, timeline))
    except Exception as e:  # the cameras drawn unmoved, and reported
        logger.debug("Camera views not read: %r", e)
    return motions


def nested_cameras(
    dfs: Dict[str, pd.DataFrame], clip_data: dict, timeline: Timeline
) -> Dict[int, CameraView]:
    """The view of each 2D camera folder inside another one's that applies
    its transform (``applies_transform``), through the nearest camera folder
    above it (``CameraView``)."""
    layers = dfs["Layer"]
    rows = {
        int(row["MainId"]): row
        for _, row in layers.iterrows()
        if pd.notna(row.get("LayerType"))
        and int(row["LayerType"]) & ~2 == LayerKind.CAMERA_2D
        and pd.notna(row.get("TimeLineLayerKeyFrameEnabled"))
        and row["TimeLineLayerKeyFrameEnabled"] != 0
    }
    if len(rows) < 2:
        return {}
    parent = layer_parents(layers)
    views: Dict[int, CameraView] = {}
    for camera in rows:
        if not applies_transform(rows[camera]):
            continue
        outer = parent.get(camera)
        while outer is not None and outer not in rows:
            outer = parent.get(outer)
        if outer is None:
            continue
        try:
            views[camera] = CameraView(
                read_motion(rows[outer], dfs, clip_data, timeline),
                read_motion(rows[camera], dfs, clip_data, timeline),
            )
        except Exception as e:  # drawn unmoved, and reported
            logger.debug("Camera %s: view not read: %r", camera, e)
    return views


def applies_transform(row) -> bool:
    """A 2D camera folder whose ``Camera2DApplyTransform`` is on: CSP draws
    what it holds through its view when it is inside another camera's folder
    (``CameraView``). With it off, CSP draws it unmoved, as a camera alone."""
    flag = row.get("Camera2DApplyTransform")
    return bool(pd.notna(flag) and flag)


def layer_parents(layers: pd.DataFrame) -> Dict[int, int]:
    """Each layer's folder, from ``LayerFirstChildIndex`` / ``LayerNextIndex``."""

    def index(value) -> int:
        return int(value) if pd.notna(value) else 0

    ids = [int(i) for i in layers["MainId"]]
    nexts = dict(zip(ids, map(index, layers["LayerNextIndex"])))
    parent: Dict[int, int] = {}
    for layer_id, first in zip(ids, layers["LayerFirstChildIndex"]):
        child_id = index(first)
        while child_id and child_id not in parent:
            parent[child_id] = layer_id
            child_id = nexts.get(child_id, 0)
    return parent


def layer_poses(motions: Dict[int, Moves], frame: float, fps: float) -> Dict[int, Pose]:
    """Each motion's pose at ``frame``; layers whose pose cannot be read are
    left out (drawn as stored, and reported)."""
    poses: Dict[int, Pose] = {}
    for layer_id, motion in motions.items():
        try:
            poses[layer_id] = motion.pose(frame, fps)
        except Exception as e:
            logger.debug("Layer %s: keyframes not drawn: %r", layer_id, e)
    return poses


Box = Tuple[int, int, int, int]  # x0, y0, x1, y1


def layer_reaches(
    dfs: Dict[str, pd.DataFrame],
    motions: Dict[int, Moves],
    timeline: Optional[Timeline],
    canvas_size: Tuple[int, int],
) -> Dict[int, Box]:
    """The box, in canvas pixels, that each layer inside folders its keyframes
    move must draw over for the canvas to show all of it at every frame of
    the timeline: the canvas, and what the folders bring onto it from beyond.

    Layers drawn from data rather than an image of their own (vectors) are
    drawn the canvas's size otherwise, so what a folder moves in from
    beyond the canvas would be missing. Every whole frame up to the end of
    the folders' spans is tried, but those whose poses are not read (drawn
    unmoved). A box is at most one canvas beyond each side. Layers inside no
    moved folder, or folders that bring nothing in, are left out."""
    h, w = canvas_size
    layers = dfs.get("Layer")
    if layers is None or timeline is None or not motions:
        return {}
    parent = layer_parents(layers)
    boxes: Dict[Tuple[int, ...], Optional[Box]] = {}
    reaches: Dict[int, Box] = {}
    for layer_id in parent:
        chain = []  # moved folders, outermost first
        up = parent.get(layer_id)
        while up is not None:
            motion = motions.get(up)
            if motion is not None and motion.folder:
                chain.insert(0, up)
            up = parent.get(up)
        if not chain:
            continue
        key = tuple(chain)
        if key not in boxes:
            boxes[key] = chain_reach([motions[i] for i in chain], timeline.fps, h, w)
        if boxes[key] is not None:
            reaches[layer_id] = boxes[key]
    return reaches


def chain_reach(chain: List[Moves], fps: float, h: int, w: int) -> Optional[Box]:
    """``layer_reaches`` for one chain of moved folders, over the frames whose
    poses are read; None when nothing comes in from beyond the canvas."""
    last = max(
        child_value(c, "TimeClip", "End") * fps / child_value(c, "TimeInfo", "Rate")
        for m in chain
        for c in m.clips
    )
    corners = np.array([[0.0, w, 0.0, w], [0.0, 0.0, h, h], [1.0, 1.0, 1.0, 1.0]])
    x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
    for frame in range(int(min(last, 100_000)) + 1):
        matrix = np.eye(3)
        try:
            poses = [m.pose(frame, fps) for m in chain]
        except Exception:
            continue  # drawn unmoved at this frame (layer_poses)
        if not all(p.shown for p in poses):
            continue
        for p in poses:
            if p.matrix is not None:
                matrix = matrix @ p.matrix
        xs, ys, _ = np.linalg.inv(matrix) @ corners
        x0, y0 = min(x0, xs.min()), min(y0, ys.min())
        x1, y1 = max(x1, xs.max()), max(y1, ys.max())
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return None  # nothing comes in from beyond the canvas
    # A pixel beyond the corners for the warp's sampling
    return (
        max(-w, math.floor(x0) - 1),
        max(-h, math.floor(y0) - 1),
        min(2 * w, math.ceil(x1) + 1),
        min(2 * h, math.ceil(y1) + 1),
    )


def moves_no_drawing(row) -> bool:
    """A 2D camera (#118) or an audio layer (#113)."""
    kind = int(row.get("LayerType") or 0) & ~2
    audio = row.get("AudioLayer")
    return kind == LayerKind.CAMERA_2D or bool(audio and not pd.isna(audio))


def read_motion(row, dfs, clip_data, timeline: Timeline) -> Motion:
    folder = bool(int(number(row, "LayerFolder")) & LayerFolderBit.IS_FOLDER)
    clips = track_clips(row, dfs, clip_data, timeline.tracks)
    if folder:
        return Motion(clips, True)
    unmovable = None
    # Only a refreshed layer (DrawToRenderOffscreenType set) was compared with CSP.
    refreshed = row.get("DrawToRenderOffscreenType")
    if refreshed is None or pd.isna(refreshed):
        unmovable = "offscreen not refreshed"
    elif has_blocks(row.get("LayerRenderMipmap"), dfs, clip_data):
        unmovable = "the moved image is saved too"
    origin = (0.0, 0.0)
    if unmovable is None:
        origin = (
            number(row, "LayerOffsetX") + number(row, "TimeLineRenderOriginalOffsetX"),
            number(row, "LayerOffsetY") + number(row, "TimeLineRenderOriginalOffsetY"),
        )
    return Motion(clips, False, origin, unmovable)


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


def track_clips(
    row, dfs, clip_data, tracks: Optional[Set[int]] = None
) -> Tuple[BincNode, ...]:
    """The ``ActionNodeClip`` nodes of the layer's one track with keyframes,
    among ``tracks`` (None: all)."""
    table = dfs.get("Track")
    if table is None or "TrackActionMixer2" not in table:
        raise Unsupported("no tracks")
    # CSP writes LayerUuid with its dashes in odd places (10-4-4-4-10): compare
    # the hex digits only.
    uuid = str(row.get("LayerUuid") or "").replace("-", "").lower()
    if not uuid:  # would match every track without a 16-byte uuid
        raise Unsupported("no LayerUuid")
    clips = [
        animated_clips(clip_data.get(format_external_id(t["TrackActionMixer2"])))
        for _, t in table.iterrows()
        if (tracks is None or int(t.get("MainId", -1)) in tracks)
        and isinstance(t["LayerUuidWithTrack"], (bytes, bytearray))
        and (format_uuid(bytes(t["LayerUuidWithTrack"])) or "").replace("-", "") == uuid
    ]
    clips = [c for c in clips if c]
    if len(clips) != 1:
        raise Unsupported(f"{len(clips)} keyframe tracks")
    return clips[0]


def animated_clips(doc) -> Tuple[BincNode, ...]:
    """The ``General / ActionNodeClip`` nodes of a track document, if they
    have AnimInfo."""
    if not isinstance(doc, BincDocument):
        return ()
    general = find_child(doc.root, "General")
    clips = tuple(
        c
        for c in (general.children if general is not None else ())
        if c.name == "ActionNodeClip"
    )
    if not clips or any(find_child(c, "AnimInfo") is None for c in clips):
        return ()
    return clips


def child(node: BincNode, name: str) -> BincNode:
    found = find_child(node, name)
    if found is None:
        raise Unsupported(f"no {name}")
    return found


def child_value(node: BincNode, name: str, value_name: str) -> float:
    return float(child(child(node, name), value_name).value)


def values_at(anim: BincNode, t: float) -> dict:
    """The value of each parameter at key time ``t``: its FCurves where it
    has them, else its Param. Two-axis parameters are (x, y). ``Scale`` is
    ``ImageAspectScale``, or ``ImageScale`` on both axes; ``Opacity`` is None
    when the layer has none."""

    def value(name: str):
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
        if not params:
            if curves:
                raise Unsupported(f"{name} curves without a Param")
            return None
        if len(params) != 1:
            raise Unsupported(f"{len(params)} {name} params")
        value = params[0].value
        if curves:
            by_axis = {c.attrs.get("Axis", ""): evaluate(c, t) for c in curves}
            axes = ("X", "Y") if isinstance(value, tuple) else ("",)
            if len(curves) != len(axes) or set(by_axis) != set(axes):
                raise Unsupported(f"{name} curves on axes {sorted(by_axis)}")
            value = tuple(by_axis[a] for a in axes) if len(axes) == 2 else by_axis[""]
        return value

    values = {name: value(name) for name in ("ImageCenter", "ImagePosition")}
    if None in values.values():
        raise Unsupported("no ImageCenter or ImagePosition")
    aspect, scale = value("ImageAspectScale"), value("ImageScale")
    values["Scale"] = (
        aspect if aspect is not None else (scale if scale is not None else 100.0,) * 2
    )
    values["ImageRotation"] = value("ImageRotation") or 0.0
    values["Opacity"] = value("Opacity")
    return values


def evaluate(curve: BincNode, t: float) -> float:
    """An FCurve at key time ``t``, held at its first and last keys. Between
    two keys are read: a straight line (Linear), a step (Constant: the first
    key's value), the smooth curve of a curve with no ``Interp`` (``smooth``)
    and any join of two equal keys with flat slopes."""
    frames = list(child(curve, "Frame").value)
    vals = list(child(curve, "Value").value)
    if not frames or len(frames) != len(vals) or frames != sorted(frames):
        raise Unsupported("malformed curve")
    if t <= frames[0]:
        return float(vals[0])
    if t >= frames[-1]:
        return float(vals[-1])
    i = bisect.bisect_right(frames, t) - 1
    if t == frames[i]:
        return float(vals[i])
    interp = find_child(curve, "Interp")
    if interp is None:
        return smooth(frames, vals, i, t)
    kind = interp.value[i] if i < len(interp.value) else None
    if kind == "Linear":
        return float(np.interp(t, frames, vals))
    if kind == "Constant":
        return float(vals[i])
    slopes = [find_child(curve, n) for n in ("LeftSlope", "RightSlope")]
    flat = all(s is None or s.value[i] == 0 == s.value[i + 1] for s in slopes)
    if vals[i] == vals[i + 1] and flat:
        return float(vals[i])
    raise Unsupported(f"interpolation {kind}")


def smooth(frames: List[float], vals: List[float], i: int, t: float) -> float:
    """The curve CSP draws through keys saved without ``Interp``, between
    keys ``i`` and ``i + 1``: a cubic Hermite whose slope at a key between two
    others is that of the line through them (Catmull-Rom), and flat at the
    first and last keys, so that it eases into them. Fitted to one GT (a
    folder scaled 100, 94.0, 87.0 % at 0, 15, 42.5, drawn at 37.5): a straight
    line overlaps it 0.52, this 0.93; other slopes at the middle key 0.92-0.93."""

    def slope(k: int) -> float:
        if k == 0 or k == len(frames) - 1:
            return 0.0
        return (vals[k + 1] - vals[k - 1]) / (frames[k + 1] - frames[k - 1])

    span = frames[i + 1] - frames[i]
    u = (t - frames[i]) / span
    h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
    h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
    return float(
        h00 * vals[i]
        + h10 * span * slope(i)
        + h01 * vals[i + 1]
        + h11 * span * slope(i + 1)
    )


@dataclasses.dataclass(frozen=True)
class CelTrack:
    """An animation folder's track on the timeline: the span it shows in
    and, from each key time on (timeline time units), the cel it shows by
    name ('' shows none)."""

    start: float
    end: float
    rate: float
    times: Tuple[float, ...] = ()
    names: Tuple[str, ...] = ()

    def first_frame(self, fps: float) -> float:
        return math.ceil(self.start * fps / self.rate - 1e-9)

    def in_span(self, frame: float, fps: float) -> bool:
        return self.start <= frame * self.rate / fps < self.end

    def shows_a_cel(self, frame: float, fps: float) -> bool:
        if not self.in_span(frame, fps):
            return False
        now = frame * self.rate / fps
        shown = [name for t, name in zip(self.times, self.names) if t <= now]
        return bool(shown and shown[-1])


def cel_tracks(
    dfs: Dict[str, pd.DataFrame], clip_data: dict, timeline: Timeline
) -> Dict[int, CelTrack]:
    """The track of each animation folder on ``timeline`` (TrackKind 2000,
    its ``TrackActionMixer``): its ``TimeClip`` and the ``ImageCelName``
    keys, moved by the placement (``TimeClip.Start - MotionClip.Start``)."""
    layers, table = dfs.get("Layer"), dfs.get("Track")
    if layers is None or table is None or "AnimationFolder" not in layers:
        return {}
    by_uuid = {}
    for _, t in table.iterrows():
        if (
            t.get("TrackKind") == 2000
            and (timeline.tracks is None or int(t["MainId"]) in timeline.tracks)
            and isinstance(t.get("LayerUuidWithTrack"), (bytes, bytearray))
        ):
            uuid = (format_uuid(bytes(t["LayerUuidWithTrack"])) or "").replace("-", "")
            by_uuid[uuid] = t.get("TrackActionMixer")
    tracks: Dict[int, CelTrack] = {}
    for _, row in layers[layers["AnimationFolder"].fillna(0) != 0].iterrows():
        uuid = str(row.get("LayerUuid") or "").replace("-", "").lower()
        doc = (
            clip_data.get(format_external_id(by_uuid[uuid]))
            if uuid in by_uuid
            else None
        )
        try:
            tracks[int(row["MainId"])] = read_cel_track(doc)
        except Exception as e:
            logger.debug("Layer %s: timeline not read: %r", row["MainId"], e)
    return tracks


def read_cel_track(doc) -> CelTrack:
    if not isinstance(doc, BincDocument):
        raise Unsupported("no track document")
    clip = child(child(doc.root, "General"), "ActionNodeClip")
    start = child_value(clip, "TimeClip", "Start")
    shift = start - child_value(clip, "MotionClip", "Start")
    track = CelTrack(
        start,
        child_value(clip, "TimeClip", "End"),
        child_value(clip, "TimeInfo", "Rate"),
    )
    anim = find_child(clip, "AnimInfo")
    curve = next(
        (
            c
            for c in (anim.children if anim is not None else [])
            if c.name == "FCurve" and c.attrs.get("Type") == "ImageCelName"
        ),
        None,
    )
    if curve is None:
        return track
    times = [t + shift for t in child(curve, "Frame").value]
    names = list(child(curve, "Tag").value)
    if len(times) != len(names):
        raise Unsupported("cel keys do not match")
    return dataclasses.replace(track, times=tuple(times), names=tuple(names))


def frame_showing(
    path: List[int],
    animation: Set[int],
    tracks: Dict[int, CelTrack],
    timeline: Timeline,
) -> float:
    """The frame at which CSP shows the cel at the end of ``path`` (layer ids
    from the top down): the current frame, when the track of its nearest
    animation folder shows a cel there, else the first frame it does; and in
    the span of every other animation folder on the way, the cel itself
    included when it is one. The frame CSP's own
    export of that cel is made at (``tests/local/csp_ground_truth.py``
    downstream, which shows the cel by giving it the shown cel's name).
    The current frame when this cannot be worked out."""
    frame, fps = timeline.frame, timeline.fps
    folders = [p for p, _ in zip(path, path[1:]) if p in animation]
    nearest = tracks.get(folders[-1]) if folders else None
    moved = False
    if nearest is not None and nearest.times and not nearest.shows_a_cel(frame, fps):
        first = nearest.first_frame(fps)
        frame = max(first, math.ceil(nearest.times[0] * fps / nearest.rate - 1e-9))
        if not nearest.shows_a_cel(frame, fps):
            return timeline.frame
        moved = True
    # The cel itself too, when it is an animation folder (ADR 0044 downstream)
    others = [
        tracks[p]
        for p in path
        if p in animation and p not in folders[-1:] and p in tracks
    ]
    if all(t.in_span(frame, fps) for t in others):
        return frame
    if moved:
        return timeline.frame
    frame = max(t.first_frame(fps) for t in others)
    return frame if all(t.in_span(frame, fps) for t in others) else timeline.frame
