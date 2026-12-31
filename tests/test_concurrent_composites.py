"""One image is composited from several threads at once (#266): the kernels
release the GIL, each thread draws at its own frame, and a layer is warned
about once."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from clip_tools.api import clip_image
from clip_tools.api.clip_image import ClipImage
from clip_tools.composite import _composite_fast as fast
from clip_tools.composite import unsupported
from clip_tools.composite.compositor import composite
from clip_tools.composite.leaf import drawn_with_poses, keyframe_pose
from tests.test_layer_keyframes import make_folder, make_layer, moved


def plane(channels, value=0.5):
    return np.full((2500, 2500, channels), value, np.float32)


KERNELS = {
    "merge_transparent": lambda: (
        fast.merge_transparent,
        (plane(3), plane(1), plane(1), plane(1), 0, 0, 2500, 2500, 0, 0, 0, 0),
    ),
    "apply_source_normal": lambda: (
        fast.apply_source_normal,
        (plane(3), *(plane(1) for _ in range(4)), plane(3), plane(1), plane(1), 0, 0),
    ),
    "apply_source_multiply": lambda: (
        fast.apply_source_multiply,
        (plane(3), *(plane(1) for _ in range(4)), plane(3), plane(1), plane(1), 0, 0),
    ),
    "finalize_color": lambda: (
        fast.finalize_color,
        (plane(3), plane(3), plane(1), plane(1)),
    ),
    "to_rgba8": lambda: (fast.to_rgba8, (plane(3), plane(1))),
}


@pytest.mark.parametrize("name", KERNELS)
def test_other_threads_run_during_a_kernel(name):
    kernel, args = KERNELS[name]()
    span = []

    def run():
        start = time.perf_counter()
        kernel(*args)
        span.extend((start, time.perf_counter()))

    ticks = []
    thread = threading.Thread(target=run)
    thread.start()
    while thread.is_alive():
        ticks.append(time.perf_counter())
        time.sleep(0.0002)
    # Holding the GIL, the kernel lets no tick in between its two ends.
    start, end = span
    middle = [
        t for t in ticks if start + (end - start) / 4 < t < end - (end - start) / 4
    ]
    assert middle


def test_threads_draw_one_image_at_their_own_frames():
    layer = make_layer(None)
    root = make_folder([layer], None)
    poses = [{}, *({layer.layer_id: moved(x, 0)} for x in (1, 2, -1, -2))]

    def draw(p):
        with drawn_with_poses(p):
            return [composite(root)[2].tobytes() for _ in range(30)]

    alone = [draw(p)[0] for p in poses]
    assert len(set(alone)) == len(poses)
    with ThreadPoolExecutor(len(poses)) as pool:
        for want, got in zip(alone, pool.map(draw, poses)):
            assert set(got) == {want}


def test_at_frame_draws_as_set_frame_and_changes_nothing(monkeypatch):
    layer = make_layer(moved(0, 0))
    by_frame = {
        5.0: {layer.layer_id: moved(1, 1)},
        7.0: {},
    }
    monkeypatch.setattr(clip_image, "layer_poses", lambda motions, f, fps: by_frame[f])
    image = SimpleNamespace(_timeline=SimpleNamespace(fps=24), _motions={})
    before = layer._pose
    for frame, poses in by_frame.items():
        with ClipImage.at_frame(image, frame):
            assert keyframe_pose(layer) is poses.get(layer.layer_id)
        assert keyframe_pose(layer) is before
    image._timeline = None
    with ClipImage.at_frame(image, 5.0):
        assert keyframe_pose(layer) is before


def test_a_layer_drawn_by_many_threads_is_warned_about_once(monkeypatch):
    class Layer:
        name, layer_id = "L", 1
        _warned = ()

        @property
        def unsupported_warned(self):
            seen = self._warned
            time.sleep(0.01)  # lets the other threads read the same value
            return seen

        @unsupported_warned.setter
        def unsupported_warned(self, value):
            self._warned = value

    logged = []
    monkeypatch.setattr(
        unsupported, "unsupported_features", lambda _: [unsupported.Feature.LAYER_MASK]
    )
    monkeypatch.setattr(unsupported.logger, "warning", lambda *a, **k: logged.append(a))
    layer = Layer()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(unsupported.warn_unsupported, [layer] * 8))
    assert len(logged) == 1
