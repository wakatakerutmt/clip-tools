"""Worker count by free memory and the serial retry (issue #92)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clip_tools import vector_layers
import clip_tools.rendering as R
from tests.test_csp_stroke_model import brush, line, offset_tables

GIB = 1024**3
CANVAS = (60, 170)


def test_worker_count_is_the_smallest_limit():
    assert vector_layers.vector_worker_count(8, GIB, 100 * GIB, cpus=4) == 4  # CPUs
    assert vector_layers.vector_worker_count(3, GIB, 100 * GIB, cpus=16) == 3  # layers
    assert (
        vector_layers.vector_worker_count(8, GIB, 5 * GIB, cpus=16) == 4
    )  # 80 % of 5 GiB
    assert vector_layers.vector_worker_count(8, 2 * GIB, GIB, cpus=16) == 1  # never 0


@pytest.mark.parametrize("level, ss", [(0, 1), (2, 4)])
def test_peak_estimate_follows_the_supersampling(level, ss):
    styles = pd.DataFrame({"AntiAlias": [level]})
    want = 100 * ss * 200 * ss * 16 * vector_layers._VECTOR_PEAK_OVER_BUFFER
    assert vector_layers.vector_layer_peak_bytes((100, 200), styles) == int(want)
    assert vector_layers.vector_layer_peak_bytes((100, 200), None) == int(
        100 * 2 * 200 * 2 * 16 * vector_layers._VECTOR_PEAK_OVER_BUFFER
    )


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
    return lambda: {f"v{i}": b"" for i in range(4)}


def serial(make, monkeypatch):
    monkeypatch.setenv("CLIP_TOOLS_NO_PARALLEL_VECTORS", "1")
    clip_data = make()
    vector_layers.rasterize_vectors(clip_data, offset_tables((0, 0)), CANVAS)
    monkeypatch.delenv("CLIP_TOOLS_NO_PARALLEL_VECTORS")
    return clip_data


class InProcessPool:
    """Stands in for ProcessPoolExecutor; ``fail_after`` results, then MemoryError."""

    created = 0
    cancelled = False

    def __init__(self, max_workers, initializer, initargs, fail_after):
        InProcessPool.created += 1
        self.max_workers = max_workers
        initializer(*initargs)
        self.fail_after = fail_after

    def shutdown(self, cancel_futures=False):
        InProcessPool.cancelled = cancel_futures

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, tasks):
        for i, task in enumerate(tasks):
            if i == self.fail_after:
                raise MemoryError("Unable to allocate 945. MiB")
            yield fn(task)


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
