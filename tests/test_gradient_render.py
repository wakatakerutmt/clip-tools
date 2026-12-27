"""Gradient layers drawn from their GradationFillInfo (#220)."""

from __future__ import annotations

import math
import struct

import numpy as np
import pandas as pd
import pytest

from clip_tools.gradient_render import (
    add_gradient_layers,
    gradient_color,
    render_gradient,
)
from clip_tools.structs.blob_parsers import (
    GradationFill,
    GradientStop,
    parse_gradation_fill_info,
)

FULL = 0xFFFFFFFF
BLACK_TO_CLEAR = ((3, 0, 0, 0, FULL, 0, 0), (0, FULL, FULL, FULL, 0, 0, 0x8000))


def _name(name: str) -> bytes:
    return struct.pack(">I", len(name)) + name.encode("utf-16-be")


def gradation_blob(
    stops=BLACK_TO_CLEAR,
    line=(0.0, 0.0, 100.0, 0.0),
    ints=(0, 0, 1),
    doubles=(100.0, 100.0, 0.0),
    add=b"\x00" * 16,
    version=2,
) -> bytes:
    """A GradationFillInfo laid out as CSP writes it (the layout of the
    gradient layers in the files seen)."""
    data = b"".join(struct.pack(">7I", *s) for s in stops)
    body = (
        _name("GradationData")
        + struct.pack(">6I", 24 + len(data), 24, 28, len(stops), 16, 1)
        + data
        + struct.pack(">I", 0)
        + _name("GradationSetting")
        + struct.pack(">3I", *ints)
        + struct.pack(">7d", *doubles, *line)
        + _name("GradationSettingAdd0001")
        + struct.pack(">I", 4 + len(add))
        + add
        + struct.pack(">I", 1)
    )
    return struct.pack(">II", 8 + len(body), version) + body


def test_the_layout_seen_is_read():
    fill = parse_gradation_fill_info(gradation_blob(line=(1.5, -2.0, 30.0, 40.25)))
    assert fill == GradationFill(
        (
            GradientStop(0.0, (0.0, 0.0, 0.0), 1.0),
            GradientStop(1.0, (1.0, 1.0, 1.0), 0.0),
        ),
        (1.5, -2.0),
        (30.0, 40.25),
    )


def test_a_stop_position_is_a_fraction_of_0x8000():
    stops = (BLACK_TO_CLEAR[0], (0, 0, 0, 0, 0, 0, 0x4000))
    fill = parse_gradation_fill_info(gradation_blob(stops=stops))
    assert fill.stops[1].position == 0.5


@pytest.mark.parametrize(
    "blob",
    [
        gradation_blob(version=3),
        gradation_blob(ints=(1, 0, 1)),  # another shape or setting
        gradation_blob(doubles=(100.0, 50.0, 0.0)),
        gradation_blob(add=b"\x00" * 15 + b"\x01"),
        gradation_blob(stops=((2, 0, 0, 0, FULL, 0, 0), BLACK_TO_CLEAR[1])),
        gradation_blob()[:-30],  # cut short
        b"",
        None,
    ],
)
def test_a_layout_or_setting_not_compared_with_csp_is_not_read(blob):
    assert parse_gradation_fill_info(blob) is None


def fill(stops, start=(0.0, 0.0), end=(100.0, 0.0)) -> GradationFill:
    return GradationFill(tuple(GradientStop(*s) for s in stops), start, end)


BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    ("stops", "expected"),
    [
        (((0.0, BLACK, 1.0), (1.0, WHITE, 0.0)), BLACK),  # the files seen
        (((0.0, WHITE, 0.0), (1.0, BLACK, 0.5)), BLACK),
        (((0.0, WHITE, 1.0), (1.0, WHITE, 0.2)), WHITE),
        (((0.0, BLACK, 1.0), (1.0, WHITE, 1.0)), None),  # two colours mixed
        (((0.0, BLACK, 1.0), (0.0, WHITE, 0.0)), None),  # no length
        (((0.0, BLACK, 1.0),), None),
    ],
)
def test_only_a_gradient_of_one_colour_is_drawn(stops, expected):
    assert gradient_color(fill(stops)) == expected


def test_opacity_follows_the_curve_compared_with_csp():
    """Black opaque to clear along x, as CSP's export measured: clamped
    outside the stops, ``u - sin(2 pi u) / (4 pi)`` between them."""
    image = render_gradient(
        fill(((0.25, BLACK, 1.0), (0.75, WHITE, 0.0)), end=(400.0, 0.0)), (2, 400)
    )
    assert image.shape == (2, 400, 4)
    assert (image[..., :3] == 0).all()
    alpha = image[0, :, 3].astype(int)
    assert (alpha[:100] == 255).all() and (alpha[300:] == 0).all()
    for x in (125, 150, 199, 250, 275):
        u = (x + 0.5 - 100) / 200
        s = u - math.sin(2 * math.pi * u) / (4 * math.pi)
        assert alpha[x] == round((1 - s) * 255)
    assert (image[0] == image[1]).all()  # constant across the line


def test_the_line_may_point_any_way():
    image = render_gradient(
        fill(((0.0, BLACK, 1.0), (1.0, WHITE, 0.0)), start=(0.0, 10.0), end=(0.0, 0.0)),
        (10, 3),
    )
    alpha = image[:, 0, 3]
    assert alpha[0] < alpha[-1]  # opaque at the start, the bottom
    assert (image[:, 0, 3] == image[:, 2, 3]).all()


def test_a_gradient_not_drawn_gives_none():
    assert render_gradient(fill(((0.0, BLACK, 1.0), (1.0, WHITE, 1.0))), (2, 2)) is None
    assert (
        render_gradient(
            fill(((0.0, BLACK, 1.0), (1.0, WHITE, 0.0)), end=(0.0, 0.0)), (2, 2)
        )
        is None
    )


def layer_rows(**columns) -> pd.DataFrame:
    row = {"MainId": 5, "LayerOffsetX": 0, "LayerOffsetY": 0}
    row.update(columns)
    return pd.DataFrame([row])


def test_a_gradient_layer_gets_a_drawn_image():
    raster = {}
    add_gradient_layers(raster, layer_rows(GradationFillInfo=gradation_blob()), (3, 4))
    assert raster[5].type == "gradient"
    assert raster[5].image.shape == (3, 4, 4)


@pytest.mark.parametrize(
    ("columns", "touched"),
    [
        ({"GradationFillInfo": gradation_blob(), "LayerOffsetX": 3}, None),  # moved
        # placed elsewhere while its image is not refreshed
        ({"GradationFillInfo": gradation_blob(), "LayerRenderOffscrOffsetY": -7}, None),
        ({"GradationFillInfo": gradation_blob(ints=(1, 0, 1))}, None),  # unknown
        ({"GradationFillInfo": gradation_blob()}, {6}),  # not touched
        ({"GradationFillInfo": None}, None),
    ],
)
def test_other_layers_get_none(columns, touched):
    raster = {}
    add_gradient_layers(raster, layer_rows(**columns), (3, 4), touched)
    assert raster == {}


def test_no_gradient_column_does_nothing():
    raster = {}
    add_gradient_layers(raster, layer_rows(), (3, 4))
    assert raster == {}
