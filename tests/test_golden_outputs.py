"""Golden outputs of clip-tools' entry points, to guard refactors.

The other tests check one behaviour each and import the module that holds
it. These pin whole outputs instead, so moving code between modules must
leave every byte the same:

- ``ClipImage`` on the sample file: the layer tree, the whole composite,
  a viewport, ``layer_filter``, each layer alone, and the 2-pass open with
  ``touched_layer_ids``
- the vector line-stamp renderer on a grid of brushes and strokes. The
  brushes are given as a ``BrushStyle`` table shaped like the one read from
  a file, so a refactor that changes that table's columns changes
  ``_BASE`` too

Not covered: brush effectors (pressure curves), textures, spray and
direction-dependent tips.

To record them again after an intended change of the output::

    rm tests/golden/outputs.json
    CLIP_TOOLS_UPDATE_GOLDEN=1 uv run python -m pytest tests/test_golden_outputs.py
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clip_tools import ClipImage
from clip_tools.constants import VectorType
from clip_tools.rendering import render_vector_line_stamp
from clip_tools.types import VectorPoint, VectorStroke

GOLDEN = Path(__file__).parent / "golden" / "outputs.json"
UPDATE = os.environ.get("CLIP_TOOLS_UPDATE_GOLDEN") == "1"


def digest(value) -> str:
    """md5 of an image (PIL or ndarray) or of any JSON-able value."""
    if hasattr(value, "mode") and hasattr(value, "tobytes"):  # PIL image
        value = np.asarray(value)
    if isinstance(value, np.ndarray):
        head = f"{value.dtype}{value.shape}".encode()
        return hashlib.md5(head + np.ascontiguousarray(value).tobytes()).hexdigest()
    return hashlib.md5(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check(name: str, value) -> None:
    got = digest(value)
    if not UPDATE:
        assert got == json.loads(GOLDEN.read_text())[name], name
        return
    data = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    data[name] = got
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# ClipImage on the sample file
# ---------------------------------------------------------------------------


def test_layer_tree(test000_clip):
    tree = [
        (
            layer.layer_id,
            layer.name,
            layer.is_group(),
            bool(layer.visible),
            float(layer.opacity),
            int(layer.metadata.layer_composite or 0),
            list(layer.bbox),
        )
        for layer in test000_clip.descendants()
    ]
    assert [name for _, name, *_ in tree] == ["用紙", "layer1", "layer2"]
    check("tree", tree)
    check("size", list(test000_clip.size))


def test_composite(test000_clip):
    check("composite", test000_clip.composite(force=True))
    check(
        "composite_viewport",
        test000_clip.composite(viewport=(100, 50, 700, 400), force=True),
    )


@pytest.mark.parametrize("names", [("用紙", "layer2"), ()])
def test_composite_filtered(test000_clip, names):
    result = test000_clip.composite(
        force=True, layer_filter=lambda layer: layer.name in names
    )
    check(f"composite_filter={'+'.join(names)}", result)


def test_each_layer_alone(test000_clip):
    for layer in test000_clip.descendants():
        check(f"layer={layer.name}", layer.composite(force=True))


def test_two_pass_open_draws_the_same(test000_clip, test000_clip_path):
    metadata = ClipImage.open_metadata(str(test000_clip_path))
    wanted = {
        layer.layer_id for layer in metadata.descendants() if layer.name == "layer1"
    }
    partial = ClipImage.open(str(test000_clip_path), touched_layer_ids=wanted)

    only = lambda layer: layer.name == "layer1"  # noqa: E731
    assert digest(partial.composite(force=True, layer_filter=only)) == digest(
        test000_clip.composite(force=True, layer_filter=only)
    )


# ---------------------------------------------------------------------------
# vector line-stamp renderer
# ---------------------------------------------------------------------------

_EFFECTORS = (
    "SizeEffector OpacityEffector FlowEffector ThicknessEffector IntervalEffector "
    "TextureDensityEffector SpraySizeEffector SprayDensityEffector SubColorEffector "
    "HueChangeEffector SaturationChangeEffector ValueChangeEffector MixColorEffector "
    "MixAlphaEffector"
).split()

_BASE = {
    "MainId": 1,
    "PatternStyle": 0,
    "TexturePattern": 0,
    "Hardness": 1.0,
    "ThicknessBase": 1.0,
    "AntiAlias": 2,
    "FlowBase": 1.0,
    "IntervalBase": 1.0,
    "AutoIntervalType": 0,
    "RotationBase": 0.0,
    "RotationRandom": 0.0,
    "RotationEffector": 0,
    "RotationInSprayBase": 0.0,
    "RotationEffectorInSpray": 0,
    "RotationRandomInSpray": 0.0,
    "TextureScale": 1.0,
    "TextureRotate": 0.0,
    "TextureOffsetX": 0.0,
    "TextureOffsetY": 0.0,
    "TextureDensityBase": 1.0,
    "CompositeMode": 0,
    "SprayFlag": 0,
    "SpraySizeBase": 0.0,
    "SprayDensityBase": 0.0,
    "SprayBias": 0.0,
    "StyleFlag": 0,
    "TextureComposite": 0,
    **{name: b"" for name in _EFFECTORS},
}

BRUSHES = {
    "hard": {},
    "soft": {"Hardness": 0.3},
    "no_aa": {"AntiAlias": 0},
    "aa_1": {"AntiAlias": 1},
    "flat": {"ThicknessBase": 0.4, "RotationBase": 30.0},
    "low_flow": {"FlowBase": 0.3},
    "wide_interval": {"IntervalBase": 3.0},
    "erase": {"CompositeMode": 27},
}

_XS = np.linspace(10.0, 150.0, 9)
PATHS = {
    "line": [(x, 30.0) for x in _XS],
    "wave": [(x, 30.0 + 15.0 * np.sin(x / 20.0)) for x in _XS],
}


def _stroke(path: str, size: float, brush_id: int = 1) -> VectorStroke:
    return VectorStroke(
        vtype=VectorType.STANDARD,
        color=(30, 60, 200),
        stroke_opacity=0.9,
        brush_size=size,
        brush_id=brush_id,
        points=[
            VectorPoint(x=float(x), y=float(y), pressure=1.0, size=1.0)
            for x, y in PATHS[path]
        ],
    )


@pytest.mark.parametrize("brush", sorted(BRUSHES))
@pytest.mark.parametrize("path", sorted(PATHS))
@pytest.mark.parametrize("size", [3.0, 12.0])
def test_line_stamp(brush, path, size):
    styles = pd.DataFrame([{**_BASE, **BRUSHES[brush]}])
    strokes = [_stroke(path, size)]
    if brush == "erase":  # erase from a wide line drawn first with brush 2
        styles = pd.DataFrame([{**_BASE, "MainId": 2}, {**_BASE, **BRUSHES[brush]}])
        strokes.insert(0, _stroke("line", 30.0, brush_id=2))
    rendered, skipped = render_vector_line_stamp(strokes, (60, 170), styles, {}, {})
    assert skipped == []
    check(f"line_stamp brush={brush} path={path} size={size}", rendered)
