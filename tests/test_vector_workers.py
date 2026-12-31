"""Worker count by free memory and the serial retry (issue #92)."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clip_tools import vector_layers
import clip_tools.rendering as R
from tests.test_csp_stroke_model import brush, line, offset_tables

GIB = 1024**3
CANVAS = (60, 170)


def test_workers_are_the_smallest_limit():
    base = vector_layers._WORKER_BASE_BYTES
    share = vector_layers._WORKER_MEMORY_SHARE
    assert vector_layers.vector_worker_budget(8, 100 * GIB, cpus=4)[0] == 4  # CPUs
    assert vector_layers.vector_worker_budget(3, 100 * GIB, cpus=16)[0] == 3  # layers
    # 80 % of 5 GiB holds three workers with a 1 GiB layer each
    workers, budget = vector_layers.vector_worker_budget(8, 5 * GIB, cpus=16)
    assert workers == int(5 * GIB * share) // (base + GIB) == 3
    assert budget == int(5 * GIB * share) - 3 * base
    assert vector_layers.vector_worker_budget(8, GIB // 2, cpus=16)[0] == 1  # never 0


def test_small_layers_get_more_workers_and_large_ones_no_fewer():
    base = vector_layers._WORKER_BASE_BYTES
    share = int(10 * GIB * vector_layers._WORKER_MEMORY_SHARE)

    def workers(mean_peak):
        return vector_layers.vector_worker_budget(100, 10 * GIB, 64, mean_peak)[0]

    assert workers(GIB) == share // (base + GIB) == 6
    assert workers(GIB / 4) == share // (base + GIB // 4) == 16
    assert workers(3 * GIB) == 6


@pytest.mark.parametrize(
    "platform, out, want",
    [
        ("darwin", "10\n", 10),
        ("darwin", "", 14),  # an Intel Mac: the name is unknown
        ("darwin", "99\n", 14),
        ("win32", "10\n", 14),
    ],
)
def test_only_the_fast_cores_of_a_mac_count(platform, out, want, monkeypatch):
    monkeypatch.setattr(vector_layers.sys, "platform", platform)
    monkeypatch.setattr(vector_layers.os, "cpu_count", lambda: 14)
    monkeypatch.setattr(
        vector_layers.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out)
    )
    assert vector_layers.fast_cpus() == want


@pytest.mark.parametrize("platform, want", [("win32", 61), ("linux", 128)])
def test_windows_gets_no_more_workers_than_a_pool_takes(platform, want, monkeypatch):
    monkeypatch.setattr(vector_layers.sys, "platform", platform)
    monkeypatch.setattr(vector_layers.os, "cpu_count", lambda: 128)
    assert vector_layers.fast_cpus() == want


def test_the_pool_is_sized_by_the_layers_of_the_file(four_layers, monkeypatch):
    seen = []
    monkeypatch.setattr(vector_layers, "vector_layer_peak_bytes", lambda *a: 4000)
    monkeypatch.setattr(vector_layers, "fast_cpus", lambda: 3)
    monkeypatch.setattr(
        vector_layers, "vector_worker_budget", lambda *a: seen.append(a) or (1, 0)
    )
    fake_memory(monkeypatch, 100 * GIB)
    vector_layers.rasterize_vectors(four_layers(), offset_tables((0, 0)), CANVAS)
    assert seen == [(4, 100 * GIB, 3, 4000)]


def strokes_at(x0, x1, y0, y1):
    return [line(x0=x0, x1=x1, y=y0, bsize=6.0), line(x0=x0, x1=x1, y=y1, bsize=6.0)]


@pytest.mark.parametrize("level, ss", [(0, 1), (2, 4)])
def test_peak_estimate_follows_the_strokes_box(level, ss, monkeypatch):
    """The estimate covers the tiles and stroke planes over the strokes'
    box, so it grows with the box and with the supersampling, and stays
    within the full-canvas buffer."""
    pen = brush(anti_alias=level)
    monkeypatch.setattr(vector_layers, "resolve_brushes", lambda strokes, df: {1: pen})
    styles = None
    canvas = (2000, 3000)
    small = vector_layers.vector_layer_peak_bytes(
        strokes_at(100, 200, 100, 150), canvas, styles
    )
    large = vector_layers.vector_layer_peak_bytes(
        strokes_at(100, 1800, 100, 1500), canvas, styles
    )
    full = canvas[0] * ss * canvas[1] * ss * 16
    out = canvas[0] * canvas[1] * 4  # the uint8 result
    assert vector_layers.vector_layer_peak_bytes([], canvas, styles) == out
    assert small < large <= out + full * 1.5
    assert small - out < full / 20


def test_peak_estimate_counts_the_full_canvas_spray_planes(monkeypatch):
    """A spray stroke holds a uint16 alpha and a float32 scratch over the
    whole supersampled canvas, however small the stroke."""
    canvas = (2000, 3000)
    strokes = strokes_at(100, 200, 100, 150)

    def estimate(**kw):
        pen = brush(anti_alias=2, **kw)
        monkeypatch.setattr(vector_layers, "resolve_brushes", lambda s, df: {1: pen})
        return vector_layers.vector_layer_peak_bytes(strokes, canvas, None)

    spray = estimate(spray_flag=1)
    assert spray - estimate() == canvas[0] * canvas[1] * 16 * (2 + 4)


def test_layers_run_side_by_side_within_the_budget(monkeypatch):
    """Layers start in order while their peaks fit; one that does not fit
    waits and a later one that fits goes first; the in-flight peaks never
    exceed the budget; a layer over the whole budget runs alone."""
    started, in_flight = [], []

    class Pool:
        def submit(self, fn, task):
            fut = Future()
            fut.task = task
            started.append(task[0])
            return fut

    def finish_first(fs, return_when):
        fut = next(iter(fs))
        fut.set_result((fut.task[0], None))
        return {fut}, set(fs) - {fut}

    monkeypatch.setattr(vector_layers, "wait", finish_first)
    peaks = {"a": 6, "b": 6, "c": 2, "d": 6, "huge": 30, "e": 1}
    tasks = [(k, b"") for k in peaks]
    real = vector_layers._run_within_budget

    def watch(pool, tasks, peaks, workers, budget):
        for out in real(pool, tasks, peaks, workers, budget):
            in_flight.append(out[0])
            yield out

    done = [k for k, _ in watch(Pool(), tasks, peaks, 3, 10)]
    assert sorted(done) == sorted(peaks)
    assert started == ["a", "c", "e", "b", "d", "huge"]
    assert in_flight == done


@pytest.fixture
def four_layers(monkeypatch):
    """Four vector layers: enough for the parallel path."""
    pen = brush()  # built before default_brush is replaced: brush() uses it
    monkeypatch.setattr(R, "default_brush", lambda bid: pen)
    monkeypatch.setattr(
        vector_layers,
        "parse_vector_binary",
        lambda blob: [line(x0=10, x1=150, y=30.0, bsize=6.0)],
    )
    monkeypatch.delenv("CLIP_TOOLS_NO_PARALLEL_VECTORS", raising=False)
    return lambda: {f"v{i}": bytes([i]) for i in range(4)}  # no two equal


def serial(make, monkeypatch):
    monkeypatch.setenv("CLIP_TOOLS_NO_PARALLEL_VECTORS", "1")
    clip_data = make()
    vector_layers.rasterize_vectors(clip_data, offset_tables((0, 0)), CANVAS)
    monkeypatch.delenv("CLIP_TOOLS_NO_PARALLEL_VECTORS")
    return clip_data


class InProcessPool:
    """Stands in for ProcessPoolExecutor: runs each task as it is submitted;
    the ``fail_after``-th and later fail with MemoryError, unrun."""

    created = 0
    cancelled = False

    def __init__(self, max_workers, initializer, initargs, fail_after):
        InProcessPool.created += 1
        self.max_workers = max_workers
        initializer(*initargs)
        self.fail_after = fail_after
        self.submitted = 0

    def shutdown(self, cancel_futures=False):
        InProcessPool.cancelled = cancel_futures

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, task):
        fut = Future()
        if self.fail_after is not None and self.submitted >= self.fail_after:
            fut.set_exception(MemoryError("Unable to allocate 945. MiB"))
        else:
            fut.set_result(fn(task))
        self.submitted += 1
        return fut


def use_pool(monkeypatch, fail_after):
    InProcessPool.created = 0
    InProcessPool.cancelled = False
    monkeypatch.setattr(
        vector_layers,
        "ProcessPoolExecutor",
        lambda **kw: InProcessPool(fail_after=fail_after, **kw),
    )


def fake_memory(monkeypatch, available):
    monkeypatch.setattr(
        vector_layers.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=available),
    )


def test_little_free_memory_renders_in_one_process(four_layers, monkeypatch, caplog):
    use_pool(monkeypatch, fail_after=None)
    fake_memory(monkeypatch, 1)
    clip_data = four_layers()
    with caplog.at_level(logging.INFO, logger="clip_tools.vector_layers"):
        vector_layers.rasterize_vectors(clip_data, offset_tables((0, 0)), CANVAS)
    assert InProcessPool.created == 0
    assert "vector layers: 4, workers: 1" in caplog.text
    want = serial(four_layers, monkeypatch)
    assert want["v0"][..., 3].max() > 0
    for key in want:
        np.testing.assert_array_equal(clip_data[key], want[key])


def test_memory_error_in_the_pool_retries_the_rest_in_one_process(
    four_layers, monkeypatch, caplog
):
    use_pool(monkeypatch, fail_after=2)
    fake_memory(monkeypatch, 100 * GIB)
    rendered = []
    one = vector_layers._rasterize_one
    monkeypatch.setattr(
        vector_layers, "_rasterize_one", lambda t: rendered.append(t[0]) or one(t)
    )
    clip_data = four_layers()
    with caplog.at_level(logging.INFO, logger="clip_tools.vector_layers"):
        vector_layers.rasterize_vectors(clip_data, offset_tables((0, 0)), CANVAS)
    assert InProcessPool.created == 1
    assert InProcessPool.cancelled  # queued layers are not left to run
    assert rendered == ["v0", "v1", "v2", "v3"]  # v0, v1 by the pool; the rest once
    assert "MemoryError" in caplog.text and "remaining 2 layers" in caplog.text
    assert vector_layers._WORKER_CTX == {}
    want = serial(four_layers, monkeypatch)
    assert want["v0"][..., 3].max() > 0
    for key in want:
        np.testing.assert_array_equal(clip_data[key], want[key])


def vector_tables(rows, **layer):
    """Tables of the layers in ``rows``: (VectorData key, layer id)."""
    ids = [lid for _, lid in rows]
    n = len(ids)
    columns = dict(
        LayerFolder=[0] * n,
        LayerFirstChildIndex=[0] * n,
        LayerNextIndex=[0] * n,
        LayerComposite=[0] * n,
        LayerOffsetX=[0] * n,
        LayerOffsetY=[0] * n,
    )
    columns.update(layer)
    return {
        "Layer": pd.DataFrame({"MainId": ids, **columns}),
        "VectorObjectList": pd.DataFrame(
            {"VectorData": [k.encode() for k, _ in rows], "LayerId": ids}
        ),
    }


@pytest.fixture
def drawn_keys(monkeypatch):
    """The keys rendered, each to an array of its own."""
    keys = []

    def one(task):
        keys.append(task[0])
        return task[0], np.full((2, 2, 4), len(keys), np.uint8)

    monkeypatch.setattr(vector_layers, "_rasterize_one", one)
    monkeypatch.setenv("CLIP_TOOLS_NO_PARALLEL_VECTORS", "1")
    return keys


ROWS = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]


def test_equal_vectors_are_drawn_once(drawn_keys):
    clip_data = {"a": b"x", "b": b"y", "c": b"x", "d": b"x"}
    vector_layers.rasterize_vectors(clip_data, vector_tables(ROWS), CANVAS)
    assert drawn_keys == ["a", "b"]
    assert clip_data["c"] is clip_data["a"] and clip_data["d"] is clip_data["a"]
    assert clip_data["b"][0, 0, 0] == 2


@pytest.mark.parametrize(
    "layer, reaches",
    [
        ({"LayerOffsetX": [0, 5, 0, 0]}, None),  # moved
        ({"LayerComposite": [0, 2, 0, 0]}, None),  # under MULTIPLY
        ({}, {2: (-10, 0, 170, 60)}),  # drawn over another box
    ],
)
def test_the_same_strokes_drawn_otherwise_are_drawn_again(drawn_keys, layer, reaches):
    clip_data = dict.fromkeys("abcd", b"x")
    vector_layers.rasterize_vectors(
        clip_data, vector_tables(ROWS, **layer), CANVAS, reaches
    )
    assert drawn_keys == ["a", "b"]
    assert clip_data["c"] is clip_data["a"] and clip_data["b"] is not clip_data["a"]


def test_vectors_of_layers_not_used_are_not_drawn(drawn_keys):
    clip_data = {"a": b"x", "b": b"y", "c": b"x", "loose": b"z", "raster": {0: b""}}
    tables = vector_tables(ROWS)
    vector_layers.rasterize_vectors(clip_data, tables, CANVAS, touched_layer_ids={3})
    assert drawn_keys == ["c", "loose"]  # not "a", though it is equal to "c"
    assert set(clip_data) == {"c", "loose", "raster"}


def test_equal_vectors_share_the_render_of_a_worker(four_layers, monkeypatch):
    use_pool(monkeypatch, fail_after=None)
    fake_memory(monkeypatch, 100 * GIB)
    clip_data = {f"v{i}": bytes([i % 5]) for i in range(7)}
    vector_layers.rasterize_vectors(clip_data, offset_tables((0, 0)), CANVAS)
    assert InProcessPool.created == 1
    assert clip_data["v5"] is clip_data["v0"] and clip_data["v6"] is clip_data["v1"]
    assert all(isinstance(v, np.ndarray) for v in clip_data.values())
