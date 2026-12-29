"""A vector layer that keeps a stored image is drawn from that image (#313)."""

import pandas as pd

from clip_tools.processing import drop_vectors_with_stored_images


def _dfs():
    """Layers 5 and 6 are vector layers. Layer 5's stored image has blocks
    (extrnlidR5), layer 6's has none (extrnlidR6); layer 7 is a raster layer."""
    return {
        "Layer": pd.DataFrame(
            {"MainId": [5, 6, 7], "LayerRenderMipmap": [50.0, 60.0, 70.0]}
        ),
        "Mipmap": pd.DataFrame(
            {"MainId": [50, 60, 70], "BaseMipmapInfo": [51, 61, 71]}
        ),
        "MipmapInfo": pd.DataFrame({"MainId": [51, 61, 71], "Offscreen": [52, 62, 72]}),
        "Offscreen": pd.DataFrame(
            {
                "MainId": [52, 62, 72],
                "LayerId": [5, 6, 7],
                "BlockData": [b"extrnlidR5", b"extrnlidR6", b"extrnlidR7"],
            }
        ),
        "VectorObjectList": pd.DataFrame(
            {
                "MainId": [1, 2],
                "LayerId": [5, 6],
                "VectorData": [b"extrnlidV5", b"extrnlidV6"],
            }
        ),
    }


def test_the_strokes_of_a_vector_layer_with_a_stored_image_are_not_drawn():
    """CSP exports the stored image, not the strokes: layer 5's strokes go.
    Layer 6 has no stored blocks, so its strokes stay to be drawn."""
    clip_data = {
        "extrnlidR5": {0: b"block"},
        "extrnlidR6": {},
        "extrnlidR7": {0: b"block"},
        "extrnlidV5": b"strokes",
        "extrnlidV6": b"strokes",
    }
    drop_vectors_with_stored_images(clip_data, _dfs())
    assert set(clip_data) == {"extrnlidR5", "extrnlidR6", "extrnlidR7", "extrnlidV6"}


def test_a_file_without_vectors_is_left_alone():
    dfs = _dfs()
    del dfs["VectorObjectList"]
    clip_data = {"extrnlidR7": {0: b"block"}}
    drop_vectors_with_stored_images(clip_data, dfs)
    assert clip_data == {"extrnlidR7": {0: b"block"}}


def test_strokes_are_dropped_before_vectors_are_drawn(test000_clip_path, monkeypatch):
    """ClipImage.open leaves the strokes out before it draws the vectors, so
    they are neither drawn nor put in place of the stored image."""
    import clip_tools.api.clip_image as clip_image

    calls = []
    for name in ("drop_vectors_with_stored_images", "rasterize_vectors"):
        real = getattr(clip_image, name)
        monkeypatch.setattr(
            clip_image, name, lambda *a, _n=name, _f=real: (calls.append(_n), _f(*a))[1]
        )
    clip_image.ClipImage.open(str(test000_clip_path))
    assert calls == ["drop_vectors_with_stored_images", "rasterize_vectors"]
