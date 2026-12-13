"""A layer whose blocks fail to decode is left out; it must not take the
pixels of the layer decoded before it (issue #78)."""

from __future__ import annotations

from clip_tools import ClipImage
from clip_tools import processing as processing_module

# test000.clip: raster layer 3 is decoded before raster layer 5.
EARLIER, FAILING = 3, 5


def test_both_layers_are_read_when_nothing_fails(test000_clip_path):
    raster = ClipImage.open(str(test000_clip_path))._raster
    assert EARLIER in raster and FAILING in raster


def test_failed_layer_is_left_out(test000_clip_path, monkeypatch):
    real = processing_module.process_layer_blocks
    order = []

    def fail_one(blocks, offscreen):
        order.append(int(offscreen["LayerId"]))
        if order[-1] == FAILING:
            raise ValueError("corrupt chunk")
        return real(blocks, offscreen)

    monkeypatch.setattr(processing_module, "process_layer_blocks", fail_one)
    raster = ClipImage.open(str(test000_clip_path))._raster

    assert order.index(EARLIER) < order.index(FAILING)
    assert EARLIER in raster
    assert FAILING not in raster
