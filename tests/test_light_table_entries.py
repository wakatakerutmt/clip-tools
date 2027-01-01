"""Light-table entries (LayerType 10016) are not layers of the canvas (#298).

CSP chains a layer registered to cels' light tables after the last layer of
the canvas root, but shows it only in the light table and never draws it in an
export. Here one is chained into a real file's root, with the name of a layer
of the canvas and visible, through the same open path as any file."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import clip_tools.api.clip_image as clip_image
from clip_tools import ClipImage


def _open_with_entry(path, monkeypatch, layer_type=10016):
    real = clip_image.load_sqlite

    def with_entry(binary):
        dfs = real(binary)
        layers = dfs["Layer"]
        root = layers.loc[layers["LayerFirstChildIndex"] != 0].iloc[0]
        ids = set(layers["MainId"])
        # The last of the root's chain.
        last = int(root["LayerFirstChildIndex"])
        while True:
            nxt = int(layers.loc[layers["MainId"] == last, "LayerNextIndex"].iloc[0])
            if nxt == 0:
                break
            last = nxt
        entry = layers.loc[layers["MainId"] == last].iloc[0].copy()
        entry["MainId"] = max(ids) + 1
        entry["LayerType"] = layer_type
        entry["LayerNextIndex"] = 0
        layers.loc[layers["MainId"] == last, "LayerNextIndex"] = entry["MainId"]
        dfs["Layer"] = pd.concat(
            [layers, entry.to_frame().T], ignore_index=True
        ).astype(layers.dtypes.to_dict())
        return dfs

    monkeypatch.setattr(clip_image, "load_sqlite", with_entry)
    return ClipImage.open(str(path))


def test_a_light_table_entry_is_not_a_child_of_the_canvas(
    test000_clip_path, monkeypatch
):
    plain = ClipImage.open(str(test000_clip_path))
    with_entry = _open_with_entry(test000_clip_path, monkeypatch)
    assert [l.layer_id for l in with_entry] == [l.layer_id for l in plain]
    assert np.array_equal(
        np.asarray(with_entry.composite()), np.asarray(plain.composite())
    )


@pytest.mark.parametrize("layer_type", [1, 0])
def test_an_ordinary_layer_chained_the_same_way_is_a_child(
    test000_clip_path, monkeypatch, layer_type
):
    # The walk is unchanged for the other kinds: the same row as a raster or
    # folder kind is the root's top child.
    plain = ClipImage.open(str(test000_clip_path))
    with_layer = _open_with_entry(test000_clip_path, monkeypatch, layer_type)
    assert len(list(with_layer)) == len(list(plain)) + 1
