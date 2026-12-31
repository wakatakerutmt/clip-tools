"""Vector layers: turn each layer's raw vector binary into its rendered
RGBA image, in worker processes when there are many.

Integration point: :func:`rasterize_vectors` mutates ``clip_data`` in place,
replacing each raw-bytes vector entry with its rendered ``np.ndarray``. Call it
after ``process_chunk_binary`` and before ``process_clip_data``.

Split out of ``rendering.py`` (ADR 0087 of the downstream project), which
keeps the drawing of one layer's strokes (``render_vector_line_stamp``).
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import psutil

from clip_tools.brush_pattern import extract_brush_pattern_images
from clip_tools.layer_buffer import TILE_CANVAS_PX
from clip_tools.rendering import (
    ANTI_ALIAS_TO_SS,
    default_brush,
    render_vector_line_stamp,
    resolve_brushes,
)
from clip_tools.structs.vector import parse_vector_binary
from clip_tools.types import VectorStroke


logger = logging.getLogger(__name__)

# Shared per-worker context for ProcessPoolExecutor. Populated once by
# ``_rasterize_vectors_worker_init``, consumed by ``_rasterize_one``. Keeping
# ``brush_styles`` / ``pattern_images`` / ``dfs`` in globals avoids pickling
# them with every task (DataFrame pickling is the dominant per-task cost).
_WORKER_CTX: Dict[str, Any] = {}


GIB = 1024**3
# Share of the free memory the workers may take; the main process keeps
# the composite and the other layers.
_WORKER_MEMORY_SHARE = 0.8
# A worker's own memory once its initializer has run (measured ~0.1 GiB on
# two large pages), counted for every worker process the pool may start.
_WORKER_BASE_BYTES = GIB // 4
# How far a stroke's alpha plane reaches past its points, in brush sizes
# (the stamp bound in ``render_vector_line_stamp``), and how many float32
# planes of that size a stroke holds at once (its alpha, and its coverage
# or paper grain).
_STROKE_PLANE_REACH = 4
_STROKE_PLANES = 2


def _padded_area(
    box: Tuple[float, float, float, float], pad: float, h: int, w: int
) -> int:
    x0, y0, x1, y1 = box
    bw = min(w, x1 + pad) - max(0.0, x0 - pad)
    bh = min(h, y1 + pad) - max(0.0, y0 - pad)
    return int(max(0.0, bw) * max(0.0, bh))


def vector_layer_peak_bytes(
    strokes: List[VectorStroke],
    canvas_shape: Tuple[int, int],
    brush_styles: Optional[pd.DataFrame],
) -> int:
    """Estimated peak memory to render one vector layer.

    ``render_vector_line_stamp`` draws into ``ss``-supersampled float32
    RGBA tiles where strokes composite, so the tiles fit in the box of the
    strokes' points widened by the largest brush and a tile. Each stroke
    also holds float32 planes over its own box, widened further for its
    stamps; the layer's box bounds them. The uint8 result is canvas-sized.
    A spray stroke still holds two full-canvas planes (``render_spray_stroke``:
    its uint16 alpha and a float32 scratch for particles without a pattern).
    """
    h, w = canvas_shape
    out = h * w * 4
    points = [(p.x, p.y) for st in strokes for p in st.points]
    points += [p.curve for st in strokes for p in st.points if p.curve is not None]
    if not points:
        return out
    brushes = resolve_brushes(strokes, brush_styles)
    ss = max(
        (ANTI_ALIAS_TO_SS.get(b.anti_alias, 2) for b in brushes.values()), default=2
    )
    xs, ys = zip(*points)
    box = (min(xs), min(ys), max(xs), max(ys))
    size = max(st.brush_size for st in strokes)
    tiles = _padded_area(box, size + TILE_CANVAS_PX, h, w) * ss * ss * 16
    plane = _padded_area(box, size * _STROKE_PLANE_REACH, h, w) * ss * ss * 4
    spray = any(
        (brushes.get(st.brush_id) or default_brush(st.brush_id)).spray_flag != 0
        for st in strokes
    )
    spray_planes = h * w * ss * ss * (2 + 4) if spray else 0
    return out + tiles + plane * _STROKE_PLANES + spray_planes


def fast_cpus() -> int:
    """CPUs worth a worker each: on a Mac with two kinds of cores the fast
    ones. Workers beyond them made a page of many layers slower (10 fast + 4
    slow cores: 13 workers took 1.1 times as long as 10). All CPUs elsewhere,
    but on Windows no more than ``ProcessPoolExecutor`` takes there (61)."""
    cpus = os.cpu_count() or 1
    if sys.platform == "win32":
        return min(cpus, 61)
    if sys.platform != "darwin":
        return cpus
    try:
        out = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "hw.perflevel0.logicalcpu"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        return min(cpus, max(1, int(out)))
    except (OSError, ValueError, subprocess.SubprocessError):
        return cpus  # an Intel Mac has no such levels


def vector_worker_budget(
    n_tasks: int, available_bytes: int, cpus: int, mean_peak: float = GIB
) -> Tuple[int, int]:
    """Worker processes for ``n_tasks`` vector layers, and the bytes their
    layers may take at once.

    No more workers than CPUs, nor than leave room for each one's own
    memory and a layer of ``mean_peak`` bytes (1 GiB at most: the budget
    holds larger ones back) in ``_WORKER_MEMORY_SHARE`` of the free memory.
    The budget is that share less the workers' own memory.
    """
    share = int(available_bytes * _WORKER_MEMORY_SHARE)
    by_memory = share // (_WORKER_BASE_BYTES + min(GIB, int(mean_peak)))
    workers = max(1, min(n_tasks, cpus, by_memory))
    return workers, share - workers * _WORKER_BASE_BYTES


def _run_within_budget(pool, tasks, peaks, workers, budget):
    """Yield ``(key, rendered)`` for every task, keeping the estimated peaks
    of the layers in flight within ``budget``. Layers start in the given
    order; one that does not fit waits and a later one that fits goes
    first. A layer larger than the whole budget runs alone."""
    pending = list(tasks)
    running: Dict[Future, int] = {}
    used = 0
    while pending or running:
        i = 0
        while i < len(pending) and len(running) < workers:
            peak = peaks[pending[i][0]]
            if running and used + peak > budget:
                i += 1
                continue
            running[pool.submit(_rasterize_one, pending.pop(i))] = peak
            used += peak
        done, _ = wait(running, return_when=FIRST_COMPLETED)
        for fut in [f for f in running if f in done]:  # in the order started
            used -= running.pop(fut)
            yield fut.result()


def _rasterize_vectors_worker_init(
    canvas_shape,
    brush_styles,
    pattern_images,
    dfs,
    multiply_cascade_depths,
    layer_offsets,
    boxes=None,
) -> None:
    _WORKER_CTX["canvas_shape"] = canvas_shape
    _WORKER_CTX["boxes"] = boxes or {}
    _WORKER_CTX["brush_styles"] = brush_styles
    _WORKER_CTX["pattern_images"] = pattern_images
    _WORKER_CTX["dfs"] = dfs
    _WORKER_CTX["multiply_cascade_depths"] = multiply_cascade_depths
    _WORKER_CTX["layer_offsets"] = layer_offsets


def _rasterize_one(args):
    """Rasterize a single vector blob. Called in a worker process; reads shared
    state (canvas / brush_styles / pattern_images / dfs) from ``_WORKER_CTX``.
    """
    key, value = args
    canvas_shape = _WORKER_CTX["canvas_shape"]
    brush_styles = _WORKER_CTX["brush_styles"]
    pattern_images = _WORKER_CTX["pattern_images"]
    dfs = _WORKER_CTX["dfs"]
    multiply_cascade_depths = _WORKER_CTX.get("multiply_cascade_depths", {})
    depth = multiply_cascade_depths.get(key, 0)

    offset = _WORKER_CTX.get("layer_offsets", {}).get(key)
    box = _WORKER_CTX.get("boxes", {}).get(key)
    offset = box_offset(offset, box)
    strokes = parse_layer_strokes(value, offset)
    rendered = render_vector_line_stamp(
        strokes,
        box_shape(box, canvas_shape),
        brush_styles,
        pattern_images,
        dfs,
        multiply_cascade_depth=depth,
        layer_offset=offset,
    )
    return key, rendered


def box_offset(
    offset: Optional[Tuple[int, int]], box: Optional[Tuple[int, int, int, int]]
) -> Optional[Tuple[int, int]]:
    """The layer ``offset`` a vector is drawn with over its box: strokes and
    paper grain alike moved by the box's top-left, so the canvas part is
    drawn as on the canvas."""
    if box is None:
        return offset
    ox, oy = offset or (0, 0)
    return (ox - box[0], oy - box[1])


def box_shape(
    box: Optional[Tuple[int, int, int, int]], canvas_shape: Tuple[int, int]
) -> Tuple[int, int]:
    """(height, width) of a vector render: its box's, or the canvas's."""
    if box is None:
        return canvas_shape
    x0, y0, x1, y1 = box
    return (y1 - y0, x1 - x0)


def vector_layer_boxes(
    dfs: Dict[str, pd.DataFrame], reaches: Dict[int, Tuple[int, int, int, int]]
) -> Dict[str, Tuple[int, int, int, int]]:
    """``{vector_data_key: box}`` for the vectors of the layers in
    ``reaches`` (see ``rasterize_vectors``)."""
    vector_df = dfs.get("VectorObjectList")
    if not reaches or vector_df is None or len(vector_df) == 0:
        return {}
    out: Dict[str, Tuple[int, int, int, int]] = {}
    for key, lid in zip(vector_df["VectorData"], vector_df["LayerId"]):
        if key is None or pd.isna(lid) or int(lid) not in reaches:
            continue
        try:
            out[key.decode("ascii") if isinstance(key, bytes) else str(key)] = reaches[
                int(lid)
            ]
        except UnicodeDecodeError:
            continue
    return out


def vector_layer_offsets(dfs: Dict[str, pd.DataFrame]) -> Dict[str, Tuple[int, int]]:
    """Return ``{vector_data_key: (LayerOffsetX, LayerOffsetY)}`` for vectors
    whose owning layer has been moved.

    Stroke coordinates are stored in layer space; moving a vector layer
    only updates the layer's offset, which CSP adds when it draws the
    strokes (``LayerRenderOffscrOffsetX/Y`` describes the cached raster
    and does not move them). ``ClipLayer.bbox`` places the resulting
    canvas-sized vector render unshifted. Zero offsets are omitted.
    """
    layer_df = dfs.get("Layer")
    vector_df = dfs.get("VectorObjectList")
    if layer_df is None or vector_df is None or len(vector_df) == 0:
        return {}
    if "LayerOffsetX" not in layer_df or "LayerOffsetY" not in layer_df:
        return {}
    offsets: Dict[int, Tuple[int, int]] = {}
    for mid, ox, oy in zip(
        layer_df["MainId"], layer_df["LayerOffsetX"], layer_df["LayerOffsetY"]
    ):
        if pd.isna(mid) or pd.isna(ox) or pd.isna(oy) or (ox, oy) == (0, 0):
            continue
        offsets[int(mid)] = (int(ox), int(oy))
    out: Dict[str, Tuple[int, int]] = {}
    for key, lid in zip(vector_df["VectorData"], vector_df["LayerId"]):
        if key is None or pd.isna(lid):
            continue
        off = offsets.get(int(lid))
        if off is None:
            continue
        try:
            out[key.decode("ascii") if isinstance(key, bytes) else str(key)] = off
        except UnicodeDecodeError:
            continue
    return out


def drop_untouched_vectors(
    clip_data: Dict[str, Any],
    dfs: Dict[str, pd.DataFrame],
    touched_layer_ids: Iterable[int],
) -> None:
    """Remove the vector blobs of the layers not in ``touched_layer_ids``:
    ``process_clip_data`` would throw their renders away (ADR 0016 of the
    downstream project). A blob that no layer row names is kept."""
    vector_df = dfs.get("VectorObjectList")
    if vector_df is None:
        return
    touched = set(touched_layer_ids)
    for key, lid in zip(vector_df["VectorData"], vector_df["LayerId"]):
        if not isinstance(key, bytes) or pd.isna(lid) or int(lid) in touched:
            continue
        name = key.decode("ascii", "replace")
        if isinstance(clip_data.get(name), bytes):
            del clip_data[name]


def equal_vectors(
    tasks: List[Tuple[str, bytes]],
    depths: Dict[str, int],
    offsets: Dict[str, Tuple[int, int]],
    boxes: Dict[str, Tuple[int, int, int, int]],
) -> Dict[str, List[str]]:
    """``{key: the later keys drawn exactly as it}``, for the first of each
    set of equal tasks: the same blob and everything else ``_rasterize_one``
    looks up by the key. Copied cels hold the same strokes."""
    first: Dict[Tuple, str] = {}
    same: Dict[str, List[str]] = {}
    for key, value in tasks:
        drawn_by = (value, depths.get(key, 0), offsets.get(key), boxes.get(key))
        original = first.setdefault(drawn_by, key)
        if original == key:
            same[key] = []
        else:
            same[original].append(key)
    return same


def parse_layer_strokes(
    blob: bytes, offset: Optional[Tuple[int, int]] = None
) -> List[VectorStroke]:
    """Parse a vector blob and move its strokes to canvas space by the
    owning layer's ``offset`` (see ``vector_layer_offsets``). A CURVE point's
    handle (``curve``) is a position too, so it moves with the point."""
    strokes = parse_vector_binary(blob)
    if offset:
        dx, dy = offset
        for stroke in strokes:
            for p in stroke.points:
                p.x += dx
                p.y += dy
                if p.curve is not None:
                    p.curve = (p.curve[0] + dx, p.curve[1] + dy)
    return strokes


def _compute_multiply_cascade_depths(
    dfs: Dict[str, pd.DataFrame],
) -> Dict[str, int]:
    """Return ``{vector_data_key: number of MULTIPLY blend ancestors}``.

    Keys are the ``clip_data`` dict keys that ``rasterize_vectors``
    iterates (``VectorObjectList.VectorData`` external-id strings).
    Depth counts MULTIPLY (``LayerComposite == 2``) on the vector's
    owning layer itself and every ancestor group. A leaf under
    ``LOSS[MUL] -> A[MUL]`` returns 2; under a single MULTIPLY group
    returns 1; otherwise 0.

    Used by ``soft_pen_multiply_or_fallback`` to dampen colored stroke
    saturation under MULTIPLY cascades, countering the compositor's
    hue-amplification effect on non-black sources (a cyan LOSS line
    appeared over-saturated vs CSP GT; Issue #44 Phase B3).

    Returns ``{}`` on missing tables; callers treat a miss as depth 0.
    """
    layer_df = dfs.get("Layer")
    vector_df = dfs.get("VectorObjectList")
    if (
        layer_df is None
        or len(layer_df) == 0
        or vector_df is None
        or len(vector_df) == 0
    ):
        return {}

    main_ids = layer_df["MainId"].to_list()
    layer_folder = layer_df["LayerFolder"].to_list()
    first_child = layer_df["LayerFirstChildIndex"].to_list()
    next_idx = layer_df["LayerNextIndex"].to_list()
    composite = layer_df["LayerComposite"].to_list()

    id_to_pos = {mid: i for i, mid in enumerate(main_ids)}
    parent_of: Dict[int, int] = {}
    for i, mid in enumerate(main_ids):
        if not (int(layer_folder[i]) & 0x10):  # LayerFolderBit.IS_FOLDER
            continue
        child_id = int(first_child[i])
        while child_id != 0:
            parent_of[child_id] = mid
            pos = id_to_pos.get(child_id)
            if pos is None:
                break
            child_id = int(next_idx[pos])

    MULTIPLY_VALUE = 2  # LayerComposite.MULTIPLY

    def count_cascade(mid: int) -> int:
        n = 0
        pos = id_to_pos.get(mid)
        if pos is not None and int(composite[pos]) == MULTIPLY_VALUE:
            n += 1
        parent = parent_of.get(mid, 0)
        while parent != 0:
            p_pos = id_to_pos.get(parent)
            if p_pos is None:
                break
            if int(composite[p_pos]) == MULTIPLY_VALUE:
                n += 1
            parent = parent_of.get(parent, 0)
        return n

    layer_id_to_depth = {mid: count_cascade(mid) for mid in main_ids}
    result: Dict[str, int] = {}
    for vdata, lid in zip(
        vector_df["VectorData"].to_list(), vector_df["LayerId"].to_list()
    ):
        if vdata is None:
            continue
        try:
            key = (
                vdata.decode("ascii")
                if isinstance(vdata, (bytes, bytearray))
                else str(vdata)
            )
        except UnicodeDecodeError:
            continue
        result[key] = layer_id_to_depth.get(int(lid), 0)
    return result


def rasterize_vectors(
    clip_data: Dict[str, Union[Dict[int, bytes], bytes, np.ndarray]],
    dfs: Dict[str, pd.DataFrame],
    canvas_shape: Tuple[int, int],
    reaches: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
    touched_layer_ids: Optional[Iterable[int]] = None,
) -> None:
    """Mutate ``clip_data`` in place: each raw-bytes vector entry becomes an
    ``np.ndarray`` render.

    With ``touched_layer_ids`` the vectors of other layers are removed
    undrawn. Vectors that would be drawn alike are drawn once and share one
    array (``equal_vectors``): it must not be written to.

    A layer in ``reaches`` (layer id: box x0, y0, x1, y1 in canvas pixels,
    ``layer_keyframes.layer_reaches``) is drawn over its box rather than the
    canvas, its render's top-left at the box's (``vector_layer_boxes``).

    Vectors are independent (each raw-bytes entry maps to a single output
    ndarray on its own key), so when there are enough of them to amortize
    the process-pool startup cost, we fan them out across worker
    processes. Thresholds + worker count are tuned on one downstream file
    (18 vectors, ~8 s sequential). Below the threshold we stay on the
    original serial path to avoid pickling the ``dfs`` DataFrames when
    we would not recover the cost.

    Every stroke goes through ``render_vector_line_stamp``, which hands
    spray brushes (``SprayFlag != 0``) to ``spray.render_spray_stroke``.
    """
    if touched_layer_ids is not None:
        drop_untouched_vectors(clip_data, dfs, touched_layer_ids)
    brush_styles = dfs.get("BrushStyle")
    pattern_images = extract_brush_pattern_images(clip_data, dfs)
    multiply_cascade_depths = _compute_multiply_cascade_depths(dfs)
    layer_offsets = vector_layer_offsets(dfs)
    boxes = vector_layer_boxes(dfs, reaches or {})

    # Collect vector tasks up front so we know whether to parallelize.
    tasks = [
        (key, value)
        for key, value in list(clip_data.items())
        if isinstance(value, bytes)
    ]
    if not tasks:
        return
    same = equal_vectors(tasks, multiply_cascade_depths, layer_offsets, boxes)
    tasks = [(key, value) for key, value in tasks if key in same]

    def drawn(key: str, rendered: np.ndarray) -> None:
        for k in (key, *same[key]):
            clip_data[k] = rendered

    # Serial path for small vector counts: process spawn + dfs pickling
    # dominates that bench once vector count drops below ~4.
    #
    # Also force serial when we are *already* inside a spawned worker:
    # on macOS Python 3.13+ ``multiprocessing`` defaults to the ``spawn``
    # start method, which re-imports the caller's script. If a caller
    # that invokes ``rasterize_vectors`` lacks an ``if __name__ ==
    # "__main__":`` guard, each worker would recursively spawn more
    # workers and the whole run deadlocks or thrashes. The MainProcess
    # check keeps the parallel path reachable from top-level scripts
    # (the standard Python multiprocessing contract) while making the
    # recursion impossible even when a caller script is malformed.
    is_main_process = multiprocessing.current_process().name == "MainProcess"
    use_parallel = (
        is_main_process
        and len(tasks) >= 4
        and os.environ.get("CLIP_TOOLS_NO_PARALLEL_VECTORS") != "1"
    )
    ctx_args = (
        canvas_shape,
        brush_styles,
        pattern_images,
        dfs,
        multiply_cascade_depths,
        layer_offsets,
        boxes,
    )

    if use_parallel:
        # Layers run side by side while their estimated peaks fit in the
        # free memory (``vector_layer_peak_bytes``).
        peaks = {
            key: vector_layer_peak_bytes(
                parse_layer_strokes(
                    value, box_offset(layer_offsets.get(key), boxes.get(key))
                ),
                box_shape(boxes.get(key), canvas_shape),
                brush_styles,
            )
            for key, value in tasks
        }
        available = psutil.virtual_memory().available
        cpus = fast_cpus()
        workers, budget = vector_worker_budget(
            len(tasks), available, cpus, sum(peaks.values()) / len(peaks)
        )
        logger.info(
            "vector layers: %d, workers: %d (cpus %d, available %.1f GiB, "
            "about %.2f-%.2f GiB per layer, %.1f GiB in all)",
            len(tasks),
            workers,
            cpus,
            available / GIB,
            min(peaks.values()) / GIB,
            max(peaks.values()) / GIB,
            sum(peaks.values()) / GIB,
        )
        if workers > 1:
            try:
                # Workers share ``brush_styles`` / ``pattern_images`` / ``dfs``
                # via the initializer so each task payload is just the
                # per-vector bytes blob (cheap to pickle).
                with ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_rasterize_vectors_worker_init,
                    initargs=ctx_args,
                ) as pool:
                    try:
                        for key, rendered in _run_within_budget(
                            pool, tasks, peaks, workers, budget
                        ):
                            drawn(key, rendered)
                    except BaseException:
                        # Leaving the ``with`` would otherwise wait for every
                        # queued layer, still short of memory.
                        pool.shutdown(cancel_futures=True)
                        raise
                return
            except (MemoryError, BrokenProcessPool) as e:
                tasks = [(k, v) for k, v in tasks if isinstance(clip_data[k], bytes)]
                logger.warning(
                    "parallel vector rendering failed (%s: %s); rendering the "
                    "remaining %d layers in this process",
                    type(e).__name__,
                    e,
                    len(tasks),
                )

    # Serial path: the same per-layer function as the workers, run here.
    _rasterize_vectors_worker_init(*ctx_args)
    try:
        for task in tasks:
            drawn(*_rasterize_one(task))
    finally:
        _WORKER_CTX.clear()
