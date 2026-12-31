import logging
import math
import os
from contextlib import nullcontext
from typing import ContextManager, Iterable, Optional

from clip_tools.adjustment_layers import add_adjustment_layers
from clip_tools.api.clip_layer import ClipLayer
from clip_tools.composite.leaf import drawn_with_poses
from clip_tools.constants import DEBUG
from clip_tools.gradient_render import add_gradient_layers
from clip_tools.io import load_sqlite, split_clip_binary
from clip_tools.layer_keyframes import (
    cel_tracks,
    current_timeline,
    frame_showing,
    layer_motions,
    layer_reaches,
    layer_poses,
)
from clip_tools.layer_masks import attach_masks, layer_masks
from clip_tools.processing import (
    augment_layer_df,
    build_external_id_map,
    drop_rulers,
    drop_vectors_with_stored_images,
    dump_dfs_csv,
    process_clip_data,
    rasterize_vectors,
)
from clip_tools.sqlite_records import CanvasRecord
from clip_tools.structs import process_chunk_binary
from clip_tools.text_render import add_text_layers

logger = logging.getLogger(__name__)


class ClipImage(ClipLayer):
    # Read by ``open`` (clip_tools.layer_keyframes); none without rasters.
    _motions: dict = {}
    _cel_tracks: dict = {}
    _timeline = None

    @classmethod
    def open(
        cls,
        path: str,
        touched_layer_ids: Optional[Iterable[int]] = None,
    ) -> ClipLayer:
        """Open a .clip file and return the root :class:`ClipImage`.

        :param touched_layer_ids: Optional set of layer MainIds that will
            actually participate in composite. When given, layers whose id
            is not in the set skip the per-layer raster buffer allocation
            inside :func:`process_clip_data`: ``leaf_raster`` returns
            ``None`` for them during composite, which renders transparent
            (the compositor's existing safe fallback).

            ``None`` (the default) preserves pre-ADR-0016 behaviour: every
            layer gets its raster built, byte-identical to prior output.

            Consumers that want this saving typically do a cheap first
            :meth:`open_metadata` pass to walk the layer tree and compute
            the touched set, then call ``open(path, touched_layer_ids=...)``
            for the real load.
        """
        base_name = os.path.splitext(os.path.basename(path))[0]

        with open(path, "rb") as f:
            clip_str = f.read()

        clip_binary, sqlite_binary = split_clip_binary(clip_str)
        dfs = load_sqlite(sqlite_binary)
        logger.debug("Loaded CLIP SQLite database")

        if DEBUG:
            dump_dfs_csv(dfs, base_name)

        external_id_map = build_external_id_map(dfs)
        canvas = CanvasRecord.from_row(dfs["Canvas"].iloc[0])
        canvas_size = (int(canvas.canvas_height), int(canvas.canvas_width))
        brush_style = dfs.get("BrushStyle")

        clip_data, _num_skipped_chunks, _file_header, _block_metadata = (
            process_chunk_binary(clip_binary, canvas_size, external_id_map, brush_style)
        )
        drop_rulers(clip_data, dfs)
        drop_vectors_with_stored_images(clip_data, dfs)

        for key, value in external_id_map.items():
            if not value.found:
                logger.debug(
                    f"External ID: {key} not found in {value.table_name} {value.column_name}"
                )

        # Read before process_clip_data, which consumes clip_data.
        # A timeline not read is drawn as stored, as layers whose keyframes
        # are not read are (any data not seen before, not only Unsupported).
        try:
            timeline = current_timeline(dfs)
            motions = layer_motions(dfs, clip_data, timeline)
            tracks = cel_tracks(dfs, clip_data, timeline)
        except Exception as e:
            logger.debug("Timeline not read: %r", e)
            timeline, motions, tracks = None, {}, {}
        try:
            reaches = layer_reaches(dfs, motions, timeline, canvas_size)
            if touched_layer_ids is not None:  # the rest is not drawn
                touched = set(touched_layer_ids)
                reaches = {k: v for k, v in reaches.items() if k in touched}
        except Exception as e:  # drawn the canvas's size, as before
            logger.debug("Reaches beyond the canvas not read: %r", e)
            reaches = {}

        # Vectors are now stored as raw bytes in clip_data; rasterize them now
        # that brush patterns (also in clip_data) are available. Those inside
        # moved folders are drawn as far beyond the canvas as the folders
        # bring onto it.
        rasterize_vectors(clip_data, dfs, canvas_size, reaches, touched_layer_ids)

        logger.debug("Processed CLIP binary data")

        # Before process_clip_data, which would drop the masks' blocks.
        masks = layer_masks(clip_data, dfs, touched_layer_ids, canvas_size)

        record = augment_layer_df(dfs["Layer"])
        raster, _auxillary_list = process_clip_data(
            base_name,
            clip_data,
            dfs,
            record,
            external_id_map,
            touched_layer_ids=touched_layer_ids,
        )
        place_beyond_canvas(raster, reaches, masks, canvas_size)
        add_text_layers(
            raster,
            dfs["Layer"],
            canvas_size,
            touched_layer_ids,
            canvas.canvas_resolution,
        )
        add_gradient_layers(raster, dfs["Layer"], canvas_size, touched_layer_ids)
        add_adjustment_layers(raster, dfs["Layer"], touched_layer_ids)
        attach_masks(raster, masks, dfs["Layer"], canvas_size)

        image = cls(record, 0, raster, canvas_size)
        image._motions, image._timeline, image._cel_tracks = motions, timeline, tracks
        image.set_frame()
        return image

    def frame_showing(self, layer) -> Optional[float]:
        """The frame of the timeline at which CSP shows ``layer``, a cel
        (clip_tools.layer_keyframes.frame_showing); None without a timeline."""
        if self._timeline is None:
            return None
        path = []
        while layer is not None and layer is not self:
            path.append(layer.layer_id)
            layer = layer.parent
        animation = {
            i
            for i, item in self._instance_map.items()
            if item.metadata.animation_folder
            and not math.isnan(item.metadata.animation_folder)
        }
        return frame_showing(path[::-1], animation, self._cel_tracks, self._timeline)

    def set_frame(self, frame: Optional[float] = None) -> None:
        """Draw the layers as the timeline's keyframes make them at ``frame``
        (clip_tools.layer_keyframes); None: the timeline's current frame, as
        ``open`` draws them."""
        if self._timeline is None:
            return
        if frame is None:
            frame = self._timeline.frame
        poses = layer_poses(self._motions, frame, self._timeline.fps)
        for layer_id, layer in self._instance_map.items():
            layer._pose = poses.get(layer_id)

    def at_frame(self, frame: float) -> ContextManager[None]:
        """Draw the layers at ``frame`` in the block, as ``set_frame`` makes
        them, but in this thread only: the image is not changed, and other
        threads may composite it at other frames meanwhile."""
        if self._timeline is None:
            return nullcontext()
        return drawn_with_poses(layer_poses(self._motions, frame, self._timeline.fps))

    @classmethod
    def open_metadata(cls, path: str) -> ClipLayer:
        """Open a .clip file and return the layer tree WITHOUT loading rasters.

        Fast first-pass for discovering layer structure (``find`` /
        ``descendants`` / ``find_deepest_same_named`` / etc.) when the
        caller plans to compute a touched layer id set and re-open with
        :meth:`open(path, touched_layer_ids=...)`.

        Internally this skips :func:`process_chunk_binary`,
        :func:`rasterize_vectors` and :func:`process_clip_data`: only the
        SQLite side (``dfs`` + ``augment_layer_df``) is parsed. ``_raster``
        is an empty dict, so ``composite()`` on the returned tree would
        yield fully-transparent output — the metadata-only tree is for
        traversal, not rendering.

        See ADR 0016 for the 2-pass open contract.
        """
        base_name = os.path.splitext(os.path.basename(path))[0]

        with open(path, "rb") as f:
            clip_str = f.read()

        _clip_binary, sqlite_binary = split_clip_binary(clip_str)
        # Drop the raw bytes right after splitting — the metadata-only path
        # never touches the clip_binary half, so there's no reason to keep
        # it alive for the lifetime of this method.
        del clip_str
        dfs = load_sqlite(sqlite_binary)
        logger.debug("Loaded CLIP SQLite database (metadata-only open)")

        if DEBUG:
            dump_dfs_csv(dfs, base_name)

        canvas = CanvasRecord.from_row(dfs["Canvas"].iloc[0])
        canvas_size = (int(canvas.canvas_height), int(canvas.canvas_width))

        record = augment_layer_df(dfs["Layer"])
        return cls(record, 0, {}, canvas_size)


def place_beyond_canvas(raster: dict, reaches: dict, masks: dict, canvas_size) -> None:
    """Place each vector render drawn over its box (``rasterize_vectors``) at
    the box's top-left. A layer with a mask, which is the canvas's size, is
    cut back to the canvas (not compared with CSP beyond it)."""
    h, w = canvas_size
    for layer_id, (x0, y0, _, _) in reaches.items():
        entry = raster.get(layer_id)
        if entry is None or entry.type != "vector":
            continue
        if layer_id in masks:
            entry.image = entry.image[-y0 : h - y0, -x0 : w - x0]
        else:
            entry.placed_at = (x0, y0)
