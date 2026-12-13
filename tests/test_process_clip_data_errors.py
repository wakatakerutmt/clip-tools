"""A layer whose blocks fail to decode is left out; it must not take the
pixels of the layer decoded before it (issue #78)."""

from __future__ import annotations

from clip_tools import ClipImage
from clip_tools import processing as processing_module


def test_failed_layer_is_left_out(test000_clip_path, monkeypatch):
    real = processing_module.process_layer_blocks
    calls = []

    def fail_second(blocks, offscreen):
        calls.append(int(offscreen["LayerId"]))
        if len(calls) == 2:
            raise ValueError("corrupt chunk")
        return real(blocks, offscreen)

    monkeypatch.setattr(processing_module, "process_layer_blocks", fail_second)
    raster = ClipImage.open(str(test000_clip_path))._raster

    assert calls[0] in raster
    assert calls[1] not in raster
