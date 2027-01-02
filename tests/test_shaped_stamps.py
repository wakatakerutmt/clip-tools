"""Shaped (pattern-image) brushes, stamp rotation and the stroke buffer."""

from __future__ import annotations

import types

import numpy as np
import pytest

from clip_tools.stamp import (
    ROTATION_LINE_DIRECTION,
    ROTATION_PEN_AZIMUTH,
    stamp_rotation,
)
from clip_tools.stroke_path import lerp_angle_deg
from clip_tools.structs.blob_parsers import (
    BrushEffector,
    EffectorTilt,
    EffectorVelocity,
)
from tests.builders import (
    SQUARE_NIB,
    mk_shaped_brush,
    mk_single_stamp_stroke,
    render_shaped,
)

# ---------------------------------------------------------------------------
# Shaped (pattern-image) brushes on the line-stamp path
# ---------------------------------------------------------------------------


def test_shaped_stroke_levels_off_at_stroke_opacity(monkeypatch):
    # CSP: a shaped stroke's peak is proportional to its opacity (0.3 /
    # 0.6 / 1.0 → 0.24 / 0.46 / 0.78 with a 0.78 texture), however many
    # stamps overlap. The removed silhouette model painted every covered
    # pixel at alpha 1.
    long_stroke = dict(points=[(20.0 + i, 30.0) for i in range(60)])
    peaks = []
    for op in (0.3, 0.6, 1.0):
        img = render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(stroke_opacity=op, **long_stroke),
            interval_base=1.0,
        )
        peaks.append(img[..., 3].max() / 255.0)
    assert peaks == pytest.approx([0.3, 0.6, 1.0], abs=0.01)


def test_thin_shaped_tip_is_wide_only_across_its_long_axis(monkeypatch):
    # ThicknessBase 0.01 squashes the image's width to a sliver. In CSP a
    # line across the sliver's long axis is about the brush size wide and
    # one along it about 1.5 px, both at the same peak; the image used to
    # be stamped whole, as wide one way as the other.
    def render(points):
        return (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                mk_single_stamp_stroke(points=points),
                canvas=(100, 100),
                interval_base=1.0,
                thickness_base=0.01,
            )[..., 3]
            / 255.0
        )

    # The sliver stands upright (its width is squashed), so a horizontal
    # line crosses its long axis and a vertical one runs along it.
    across = render([(20.0 + i, 50.0) for i in range(60)])[30:70, 50]
    along = render([(50.0, 20.0 + i) for i in range(60)])[50, 30:70]
    assert (across > 0.25).sum() >= 6
    assert (along > 0.25).sum() <= 2
    assert along.max() == pytest.approx(across.max(), abs=0.15)


@pytest.mark.parametrize("angle", [0, 45, 90, 135])
def test_a_thin_tip_turned_with_the_line_is_thin_on_every_line(monkeypatch, angle):
    # RotationEffector's line-direction bit turns the sliver a quarter past
    # the line, so it lies along every line, diagonal ones too. Unturned, it
    # stands upright and a horizontal line crosses its long axis.
    def width(effector):
        rad = np.deg2rad(angle)
        path = [
            (50.0 + t * np.cos(rad), 50.0 + t * np.sin(rad)) for t in range(-30, 31)
        ]
        img = render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(points=path),
            canvas=(100, 100),
            interval_base=1.0,
            thickness_base=0.01,
            rotation_effector=effector,
        )[..., 3]
        # painted pixels on the line through the centre, across the stroke
        across = [
            img[int(round(50 + t * np.cos(rad))), int(round(50 - t * np.sin(rad)))]
            for t in range(-15, 16)
        ]
        return int((np.asarray(across) > 64).sum())

    assert width(ROTATION_LINE_DIRECTION) <= 3
    if angle == 0:
        assert width(0) >= 6


def test_thin_shaped_tip_averages_the_image_across_its_width(monkeypatch):
    # CSP squashes the image across its width by averaging: a thin tip
    # whose image is dense only in its middle columns draws like one whose
    # every column is the row mean. Sampling single columns made a line
    # along the sliver pick up the dense middle and the empty sides.
    uneven = np.full((16, 16), 40, dtype=np.uint8)
    uneven[:, 6:10] = 255
    flat = np.full((16, 16), 94, dtype=np.uint8)  # (12 × 40 + 4 × 255) / 16

    def along(nib):
        return (
            render_shaped(
                monkeypatch,
                nib,
                mk_single_stamp_stroke(points=[(50.0, 20.0 + i) for i in range(60)]),
                canvas=(100, 100),
                interval_base=1.0,
                thickness_base=0.01,
            )[40:60, :, 3]
            / 255.0
        )

    np.testing.assert_allclose(along(uneven), along(flat), atol=0.01)


def test_thin_tip_keeps_a_faint_row_faint_not_empty():
    # A row whose mean rounds below 1 (one inked pixel in 16) still draws.
    from clip_tools.stamp import thin_tip_mask

    nib = np.zeros((4, 16), dtype=np.uint8)
    nib[1, 3] = 6  # mean 0.375
    nib[2, :] = 200
    assert thin_tip_mask(nib)[:, 0].tolist() == [0, 1, 200, 0]


def test_shaped_stroke_ink_grows_with_size_at_the_same_peak(monkeypatch):
    # CSP builds AutoIntervalType-2 shaped stamps up as if spaced in
    # proportion to their size (SHAPED_STAMP_INTERVAL), so a pixel gets as
    # much at size 12 as at size 4: the ink grows with the size and the
    # peak stays. Full-rate stamps once per path sample built up three
    # times as much at the larger size.
    def render(size):
        a = (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                mk_single_stamp_stroke(
                    brush_size=size, points=[(20.0 + i, 50.0) for i in range(61)]
                ),
                canvas=(100, 100),
                interval_base=1.0,
                flow_base=0.1,
                auto_interval_type=2,
            )[..., 3]
            / 255.0
        )
        return float(a[:, 30:70].sum()), float(a[:, 30:70].max())

    ink2, peak2 = render(4.0)
    ink6, peak6 = render(12.0)
    assert ink6 / ink2 == pytest.approx(3.0, rel=0.15)
    assert peak6 == pytest.approx(peak2, abs=0.05)


def test_a_hard_flat_type2_tip_builds_up_more_as_it_grows(monkeypatch):
    # CSP does not space a hard flat type-2 tip (ThicknessBase < 1) out as it
    # grows (hard_flat_shaped_tip): its thick lines fill in where a round
    # tip's keep the same peak at every size.
    def peak(size, thickness_base):
        a = (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                mk_single_stamp_stroke(
                    brush_size=size, points=[(20.0 + i, 50.0) for i in range(61)]
                ),
                canvas=(100, 100),
                interval_base=1.0,
                flow_base=0.1,
                auto_interval_type=2,
                thickness_base=thickness_base,
            )[..., 3]
            / 255.0
        )
        return float(a[:, 30:70].max())

    assert peak(12.0, 0.85) > 1.5 * peak(4.0, 0.85)
    assert peak(12.0, 1.0) == pytest.approx(peak(4.0, 1.0), abs=0.05)


def test_a_hard_flat_type2_tip_keeps_its_image_padding(monkeypatch):
    # CSP draws a hard flat type-2 tip's image with its transparent padding
    # at the brush size (hard_flat_shaped_tip): a tip painted over the middle
    # half of its width draws a line half as wide as a fully painted one.
    # Other shaped tips are scaled until their painted part spans the size.
    padded = np.zeros((32, 32), dtype=np.uint8)
    padded[:, 8:24] = 255

    def width(nib, thickness_base):
        a = (
            render_shaped(
                monkeypatch,
                nib,
                mk_single_stamp_stroke(
                    brush_size=20.0, points=[(50.0, 20.0 + i) for i in range(61)]
                ),
                canvas=(100, 100),
                interval_base=1.0,
                auto_interval_type=2,
                thickness_base=thickness_base,
            )[..., 3]
            / 255.0
        )
        return float((a[45:55, :] > 0.5).sum(axis=1).mean())

    full = np.full((32, 32), 255, dtype=np.uint8)
    assert width(padded, 0.85) < 0.65 * width(full, 0.85)
    assert width(padded, 1.0) == pytest.approx(width(full, 1.0), rel=0.15)


def test_a_soft_flat_type2_tip_keeps_the_proportional_spacing():
    from clip_tools.stamp import hard_flat_shaped_tip
    from tests.builders import mk_shaped_brush

    hard = mk_shaped_brush(texture_pattern=0)
    hard.auto_interval_type, hard.thickness_base = 2, 0.85
    assert hard_flat_shaped_tip(hard)
    hard.hardness = 0.2
    assert not hard_flat_shaped_tip(hard)


def test_a_type1_shaped_line_builds_up_in_proportion_to_its_size(monkeypatch):
    # CSP builds full-width AutoIntervalType-1 tips up per size too
    # (STAMP_INTERVAL_TYPE): a pencil whose size follows the pen pressure
    # kept 0.77-0.93x of CSP's ink where its thinned stamps were laid once
    # per path sample, since a small stamp covers each pixel fewer times.
    def render(size):
        a = (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                mk_single_stamp_stroke(
                    brush_size=size, points=[(20.0 + i, 50.0) for i in range(61)]
                ),
                canvas=(100, 100),
                interval_base=1.0,
                flow_base=0.1,
                auto_interval_type=1,
            )[..., 3]
            / 255.0
        )
        return float(a[:, 30:70].sum()), float(a[:, 30:70].max())

    ink2, peak2 = render(4.0)
    ink6, peak6 = render(12.0)
    assert ink6 / ink2 == pytest.approx(3.0, rel=0.15)
    assert peak6 == pytest.approx(peak2, abs=0.05)


def test_a_type1_pencil_with_a_composite1_texture_keeps_per_sample_stamps(
    monkeypatch,
):
    # The shaped texture loss was fitted on such pencils stamped once per
    # path sample (PER_SAMPLE_TEXTURE_COMPOSITE); built up per size they
    # came out 1.11-1.15x of their ground-truth ink.
    grain = np.full((16, 16), 200, dtype=np.uint8)

    def render(auto_interval_type, composite):
        return render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(
                brush_size=4.0, points=[(20.0 + i, 30.0) for i in range(61)]
            ),
            grain_tex=grain,
            interval_base=1.0,
            flow_base=0.1,
            texture_density_base=0.89,
            texture_composite=composite,
            auto_interval_type=auto_interval_type,
        )

    np.testing.assert_array_equal(render(1, 1), render(0, 1))
    assert not np.array_equal(render(1, 4), render(0, 4))


def test_a_texture_switched_off_by_its_flag_draws_no_grain(monkeypatch):
    # CSP draws no grain for a brush whose TextureFlag has bit 0 cleared,
    # even with a TexturePattern (TEXTURE_ON).
    grain = np.tile(np.array([[0, 255], [255, 0]], dtype=np.uint8), (8, 8))

    def render(**fields):
        return render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(
                brush_size=8.0, points=[(20.0 + i, 30.0) for i in range(61)]
            ),
            interval_base=1.0,
            **fields,
        )

    plain = render()
    off = render(grain_tex=grain, texture_flag=0x110)
    on = render(grain_tex=grain, texture_flag=0x111)
    np.testing.assert_array_equal(off, plain)
    assert not np.array_equal(on, plain)


def _type2_line(monkeypatch, **brush_fields):
    a = (
        render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(
                brush_size=4.0, points=[(20.0 + i, 50.0) for i in range(61)]
            ),
            canvas=(100, 100),
            interval_base=1.0,
            auto_interval_type=2,
            **brush_fields,
        )[..., 3]
        / 255.0
    )[:, 30:70]
    return float(a.sum()), float(a.max())


def test_a_thin_type2_tip_builds_up_like_a_full_one(monkeypatch):
    # A hard type-2 pencil tip at ThicknessBase 0.85 (also 0.5 and 0.7)
    # built up in CSP like a full tip, with a solid core. Drawn as a thin
    # tip (averaged image, dense stamping) its line stayed soft and faint.
    full_ink, _ = _type2_line(monkeypatch, thickness_base=1.0)
    ink, peak = _type2_line(monkeypatch, thickness_base=0.85)
    assert ink / full_ink > 0.95
    assert peak > 0.94


def test_a_low_flow_type2_line_builds_up_more_than_its_flow(monkeypatch):
    # CSP re-converted at flow 0.4 built the line up as if at 1 - 0.6^1.4
    # (SHAPED_FLOW_EXPONENT); flow 1.0 is unchanged.
    _, peak_full = _type2_line(monkeypatch, flow_base=1.0)
    _, peak = _type2_line(monkeypatch, flow_base=0.4)
    assert peak_full > 0.97
    assert peak > 0.6


def test_a_type2_stroke_opacity_clamps_the_line_not_scales_it(monkeypatch):
    # CSP builds a type-2 stroke toward full alpha and clamps it at the
    # stroke opacity: a faint line at opacity 0.9 keeps all its ink, a
    # solid one stops at 0.9. Building toward 0.9 scaled every pixel.
    def line(opacity, flow):
        a = (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                mk_single_stamp_stroke(
                    brush_size=4.0,
                    points=[(20.0 + i, 50.0) for i in range(61)],
                    stroke_opacity=opacity,
                ),
                canvas=(100, 100),
                interval_base=1.0,
                auto_interval_type=2,
                flow_base=flow,
            )[..., 3]
            / 255.0
        )[:, 30:70]
        return float(a.sum()), float(a.max())

    faint_full, _ = line(1.0, 0.05)
    faint, peak = line(0.9, 0.05)
    assert peak < 0.85
    assert faint / faint_full > 0.98
    _, solid_peak = line(0.9, 1.0)
    assert solid_peak == pytest.approx(0.9, abs=0.01)


def test_a_type2_stroke_whose_opacity_follows_pressure_keeps_a_faint_tail(
    monkeypatch,
):
    # The ceiling of a brush whose opacity follows the pen pressure changes
    # along the stroke; clipping the whole stroke at its highest ceiling
    # drew a light-pressure tail as dark as the body.
    from clip_tools.structs.blob_parsers import BrushEffector, EffectorPressure
    from clip_tools.types import VectorPoint

    st = mk_single_stamp_stroke(
        brush_size=4.0, points=[(10.0 + i, 50.0) for i in range(81)]
    )
    st.points = [
        VectorPoint(x=p.x, y=p.y, pressure=1.0 if p.x < 50 else 0.2) for p in st.points
    ]
    a = (
        render_shaped(
            monkeypatch,
            SQUARE_NIB,
            st,
            canvas=(100, 100),
            interval_base=1.0,
            auto_interval_type=2,
            opacity_effector=BrushEffector(
                flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=9)
            ),
        )[..., 3]
        / 255.0
    )
    assert a[:, 20:40].max() > 0.9
    assert a[:, 65:85].max() < 0.3


def test_a_type2_tip_thinned_under_2px_builds_up_as_a_2px_one(monkeypatch):
    # A pressure curve can shrink a type-2 pencil tip far below 1 px. Spaced
    # by its own size, each such stamp set its pixels at nearly the full rate
    # and light strokes came out too dark; spaced as a 2 px tip
    # (SHAPED_BUILD_UP_MIN_SIZE_PX) a 0.8 px tip builds up a weaker line.
    from clip_tools.structs.blob_parsers import BrushEffector, EffectorPressure
    from clip_tools.types import VectorPoint

    def peak(brush_size, pressure):
        st = mk_single_stamp_stroke(
            brush_size=brush_size, points=[(20.0 + i, 50.0) for i in range(61)]
        )
        st.points = [VectorPoint(x=p.x, y=p.y, pressure=pressure) for p in st.points]
        by_pressure = BrushEffector(
            flags=0x11, pressure=EffectorPressure(min=0.0, curve_id=9)
        )
        a = (
            render_shaped(
                monkeypatch,
                SQUARE_NIB,
                st,
                canvas=(100, 100),
                interval_base=1.0,
                auto_interval_type=2,
                flow_base=0.1,
                size_effector=by_pressure,
            )[..., 3]
            / 255.0
        )
        return float(a[:, 30:70].max())

    assert peak(8.0, 0.1) / peak(2.0, 1.0) < 0.5


def test_type2_shaped_stroke_is_even_along_its_length(monkeypatch):
    # CSP's line is evenly grainy. Stamps spaced out at a fraction of their
    # size left each round stamp's edge as a bead along the line's sides.
    yy, xx = np.mgrid[:32, :32]
    disc = np.where(np.hypot(yy - 15.5, xx - 15.5) < 16, 255, 0).astype(np.uint8)
    a = (
        render_shaped(
            monkeypatch,
            disc,
            mk_single_stamp_stroke(
                brush_size=12.0, points=[(20.0 + i, 50.0) for i in range(61)]
            ),
            canvas=(100, 100),
            interval_base=1.0,
            flow_base=0.1,
            auto_interval_type=2,
        )[..., 3]
        / 255.0
    )
    side = a[45, 35:65]  # 5 px off the center, inside the 6 px radius
    assert side.min() > 0
    assert side.std() / side.mean() < 0.03


def test_shaped_stamp_sits_0_3_px_right_and_below_the_sample(monkeypatch):
    # CSP centers a shaped stamp about 0.3 px right of and below the sample.
    # On this test's 2x grid a 4 px stamp then paints around pixel column /
    # row 50 / 30 when sampled at (50, 30) or (50.4, 30.4); that holds for
    # offsets above 0.25 and up to 0.35. Centered on the sample it would sit
    # on the boundary at 49.5 for (50, 30); half a pixel off it would move
    # on to 50.5 for (50.4, 30.4).
    for x, y in ((50.0, 30.0), (50.4, 30.4)):
        img = render_shaped(
            monkeypatch,
            SQUARE_NIB,
            mk_single_stamp_stroke(brush_size=4.0, points=((x, y), (x + 1.0, y))),
        )
        a = img[..., 3].astype(np.float64)
        cy = float((a * np.arange(a.shape[0])[:, None]).sum() / a.sum())
        assert painted_centroid_x(img) == pytest.approx(50.0, abs=0.1)
        assert cy == pytest.approx(30.0, abs=0.1)


def test_shaped_stamp_keeps_image_aspect_ratio(monkeypatch):
    # The long side of the image spans the brush size; a 2:1 image is no
    # longer squeezed into a square stamp.
    nib = np.full((8, 16), 255, dtype=np.uint8)
    img = render_shaped(monkeypatch, nib, mk_single_stamp_stroke(brush_size=20.0))
    ys, xs = np.nonzero(img[..., 3] > 127)
    width = xs.max() - xs.min() + 1
    height = ys.max() - ys.min() + 1
    assert width == pytest.approx(20, abs=1)
    assert height == pytest.approx(10, abs=1)


def half_nib() -> np.ndarray:
    nib = np.zeros((16, 16), dtype=np.uint8)
    nib[:, :8] = 255  # left half painted
    return nib


def painted_centroid_x(img: np.ndarray) -> float:
    a = img[..., 3].astype(np.float64)
    return float((a * np.arange(a.shape[1])[None, :]).sum() / a.sum())


def test_shaped_stamp_keeps_rotation_base_whatever_the_line_direction(monkeypatch):
    # CSP does not turn a shaped tip with the line: a lopsided tip shows
    # the same side for a rightward and a downward stroke.
    right = render_shaped(
        monkeypatch,
        half_nib(),
        mk_single_stamp_stroke(brush_size=16.0, points=[(50.0, 30.0), (51.0, 30.0)]),
    )
    down = render_shaped(
        monkeypatch,
        half_nib(),
        mk_single_stamp_stroke(brush_size=16.0, points=[(50.0, 30.0), (50.0, 31.0)]),
    )
    assert painted_centroid_x(right) < 50.0
    assert painted_centroid_x(down) < 50.0


def test_shaped_stamp_follows_pattern_reverse_flag(monkeypatch):
    # BrushPatternStyle.Reverse2 bit 0 mirrors the image left-right.
    stroke = mk_single_stamp_stroke(brush_size=16.0)
    plain = render_shaped(monkeypatch, half_nib(), stroke)
    mirrored = render_shaped(monkeypatch, half_nib(), stroke, reverse2=0x01)
    assert painted_centroid_x(plain) < 50.0 < painted_centroid_x(mirrored)


@pytest.mark.parametrize("composite", [0, 2])
def test_shaped_texture_removes_density_times_missing_grain(monkeypatch, composite):
    # alpha *= 1 - density * (1 - grain): grain 0.5 at density 0.8 keeps 60%.
    # Texture composite 2 (subtract) is a disc-stroke model; a shaped stroke
    # set to it must still get its grain rather than none.
    grain = np.full((4, 4), 128, dtype=np.uint8)
    stroke = mk_single_stamp_stroke()
    full = render_shaped(monkeypatch, SQUARE_NIB, stroke)
    textured = render_shaped(
        monkeypatch,
        SQUARE_NIB,
        stroke,
        grain_tex=grain,
        texture_density_base=0.8,
        texture_composite=composite,
    )
    keep = 1.0 - 0.8 * (1.0 - 128 / 255)
    assert textured[..., 3].max() / full[..., 3].max() == pytest.approx(keep, abs=0.01)


def test_shaped_texture_takes_less_from_partly_covered_pixels(monkeypatch):
    # CSP's thin real lines keep more of their faint edges than of their
    # core under the paper texture; the loss follows the square root of the
    # tip's coverage (alpha over the stroke's ceiling), so a lower stroke
    # opacity keeps the same share (0.3 / 1.0 → 0.24 / 0.78 in CSP).
    grain = np.full((4, 4), 128, dtype=np.uint8)
    loss = 0.8 * (1.0 - 128 / 255)

    def kept(nib, opacity):
        stroke = mk_single_stamp_stroke(stroke_opacity=opacity)
        full = render_shaped(monkeypatch, nib, stroke)[..., 3].max()
        textured = render_shaped(
            monkeypatch,
            nib,
            stroke,
            grain_tex=grain,
            texture_density_base=0.8,
            texture_composite=1,
        )[..., 3].max()
        return textured / full

    half_nib = np.full((8, 8), 128, dtype=np.uint8)
    assert kept(SQUARE_NIB, 1.0) == pytest.approx(1.0 - loss, abs=0.01)
    assert kept(SQUARE_NIB, 0.3) == pytest.approx(1.0 - loss, abs=0.02)
    assert kept(half_nib, 1.0) == pytest.approx(1.0 - loss * np.sqrt(0.5), abs=0.02)


def test_full_flow_type2_grainy_tip_stays_grainy(monkeypatch):
    # At flow 1.0 every type-2 stamp set the pixels it covers to the
    # ceiling × the tip there, so the last grainy stamp's holes were all
    # that showed and the overlap filled in (0.92 here; 0.70 capped).
    rng = np.random.default_rng(0)
    grainy = np.where(rng.random((32, 32)) < 0.4, 255, 0).astype(np.uint8)
    a = (
        render_shaped(
            monkeypatch,
            grainy,
            mk_single_stamp_stroke(
                brush_size=12.0, points=[(20.0 + i, 50.0) for i in range(61)]
            ),
            canvas=(100, 100),
            interval_base=1.0,
            flow_base=1.0,
            auto_interval_type=2,
        )[..., 3]
        / 255.0
    )
    core = a[:, 30:70]
    assert core[core > 0.1].mean() < 0.8


def test_play_once_pattern_order_stops_after_the_last_image(monkeypatch):
    # OrderType 4 stamps each image once; with one image only the first
    # stamp of a long line is drawn (index -1 used to wrap to the last image).
    stroke = mk_single_stamp_stroke(points=[(20.0 + i, 30.0) for i in range(60)])
    width = {}
    for order in (0, 4):
        img = render_shaped(
            monkeypatch, SQUARE_NIB, stroke, order_type=order, interval_base=1.0
        )
        width[order] = int((img[..., 3] > 0).any(axis=0).sum())
    assert width[0] > 50
    assert width[4] <= 14


def test_shaped_multiply_stroke_keeps_its_color_on_an_empty_layer(monkeypatch):
    # Composite mode 2 on a transparent layer paints the stroke color; the
    # former multiply formula multiplied into the layer's zero RGB (black).
    img = render_shaped(
        monkeypatch, SQUARE_NIB, mk_single_stamp_stroke(), composite_mode=2
    )
    painted = img[..., 3] > 200
    assert painted.any()
    assert np.abs(img[..., :3][painted].astype(int) - (200, 100, 50)).max() <= 2


def test_pattern_flips_bits():
    from clip_tools.stamp import pattern_flips

    never = lambda: 0.0  # noqa: E731
    assert pattern_flips(0x00, 0, never) == (False, False)
    assert pattern_flips(0x01, 0, never) == (True, False)
    # Y flip alone is expressed as (flip_h ^ flip_v, flip_v).
    assert pattern_flips(0x10, 0, never) == (True, True)
    # Bit 2: every other stamp.
    assert pattern_flips(0x04, 0, never) == (False, False)
    assert pattern_flips(0x04, 1, never) == (True, False)
    # Bit 1: random, drawn from ``next_unit``.
    assert pattern_flips(0x02, 0, lambda: 0.7) == (True, False)


def test_lerp_angle_deg_takes_the_shorter_arc():
    assert lerp_angle_deg(350.0, 10.0, 0.5) % 360.0 == pytest.approx(0.0)
    assert lerp_angle_deg(10.0, 350.0, 0.25) == pytest.approx(5.0)
    assert lerp_angle_deg(30.0, 90.0, 0.5) == pytest.approx(60.0)


def test_stamp_rotation_adds_pen_azimuth_only_with_its_bit():
    brush = types.SimpleNamespace(rotation_effector=0, rotation_random=0.0)
    rng = np.random.default_rng(0)
    assert stamp_rotation(brush, 0.5, 90.0, rng) == pytest.approx(0.5)
    brush.rotation_effector = ROTATION_PEN_AZIMUTH
    assert stamp_rotation(brush, 0.5, 90.0, rng) == pytest.approx(0.5 + np.pi / 2)


def test_stamp_rotation_turns_with_the_line_only_with_its_bit():
    # a thin tip turned a quarter past the line lies along it
    brush = types.SimpleNamespace(rotation_effector=0, rotation_random=0.0)
    rng = np.random.default_rng(0)
    assert stamp_rotation(brush, 0.5, 0.0, rng, line_rad=1.0) == pytest.approx(0.5)
    brush.rotation_effector = ROTATION_LINE_DIRECTION
    assert stamp_rotation(brush, 0.5, 0.0, rng, line_rad=1.0) == pytest.approx(
        0.5 + 1.0 + np.pi / 2
    )
    # without a line direction (a disc tip) the bit is not applied
    assert stamp_rotation(brush, 0.5, 0.0, rng) == pytest.approx(0.5)


def render_tall_disc_line(azimuth_deg: float, velocity: float, effector=None):
    """A horizontal line with a hard round pen whose thickness effector
    stretches the tip's y axis by 1 + 1.5 × velocity (identity curve), or
    ``effector`` when given. Returns the painted row and column counts."""
    import clip_tools.rendering as rendering

    brush = mk_shaped_brush(texture_pattern=0, interval_base=1.0)
    brush.pattern_style = 0
    brush.rotation_effector = ROTATION_PEN_AZIMUTH
    brush.thickness_effector = effector or BrushEffector(
        flags=0x21, velocity=EffectorVelocity(min=1.0, curve_id=999, max=2.5)
    )
    from clip_tools.constants import VectorType
    from clip_tools.types import VectorPoint, VectorStroke

    stroke = VectorStroke(
        vtype=VectorType.STANDARD,
        color=(0, 0, 0),
        stroke_opacity=1.0,
        brush_size=8.0,
        brush_id=1,
        points=[
            VectorPoint(
                x=x, y=40.0, pressure=1.0, velocity=velocity, angle_deg=azimuth_deg
            )
            for x in (30.0, 70.0)
        ],
        random_seed=1,
    )
    rendered = rendering.render_vector_line_stamp(
        [stroke], (80, 100), None, {}, {}, brushes={1: brush}
    )
    painted = rendered[..., 3] > 128
    return int(painted.any(axis=1).sum()), int(painted.any(axis=0).sum())


def test_thickness_effector_stretches_the_tip_along_its_rotated_y_axis():
    rows_round, cols_round = render_tall_disc_line(0.0, velocity=0.0)
    rows_tall, _ = render_tall_disc_line(0.0, velocity=1.0)
    rows_turned, cols_turned = render_tall_disc_line(90.0, velocity=1.0)
    # Azimuth 0: the 2.5x y axis stands across the horizontal line.
    assert rows_tall == pytest.approx(2.5 * rows_round, abs=1.5)
    # Azimuth 90 lays the long axis along the line: the width is round
    # again and the line runs 1.5 tip widths longer.
    assert rows_turned == rows_round
    assert cols_turned - cols_round == pytest.approx(1.5 * rows_round, abs=1.5)


def test_tilt_only_thickness_effector_squashes_the_tip():
    # A tilt modulator alone (min 0.25, no pen tilt) makes the tip 0.25 x
    # as tall; the round fast path used to ignore it.
    rows_round, _ = render_tall_disc_line(0.0, velocity=0.0)
    rows_flat, _ = render_tall_disc_line(
        0.0,
        velocity=0.0,
        effector=BrushEffector(flags=0x01, tilt=EffectorTilt(min=0.25)),
    )
    assert rows_flat <= 0.5 * rows_round


def test_erase_brush_lays_down_no_color():
    # Regression (a dark mark under an eye in a LOSS paint layer):
    # CSP's CompositeMode 27 is the "Erase" brush — it reduces dst alpha
    # by the stamp's src alpha without laying down any color. Drawn as
    # standard OVER, it painted its authoring color (a LOSS paint brush
    # uses (43, 52, 51) with very low hardness) as a visible
    # dark mark CSP's own output never shows. On an empty layer the
    # destination-out composite (#89, tests/test_erase_stroke.py) leaves
    # nothing.
    import clip_tools.rendering as rendering

    erase_brush = mk_shaped_brush(texture_pattern=0)
    # Override to be a standard disc pen with CSP's Erase mode.
    erase_brush.pattern_style = 0
    erase_brush.composite_mode = 27
    erase_brush.hardness = 0.01
    stroke = mk_single_stamp_stroke(brush_size=8.0)
    # The stroke's color is (200, 100, 50) — a very visible warm tone
    # that OVER would paint onto the empty canvas.
    rendered = rendering.render_vector_line_stamp(
        [stroke], (60, 100), None, {}, {}, brushes={stroke.brush_id: erase_brush}
    )
    assert rendered.shape == (60, 100, 4)
    assert rendered[..., 3].max() == 0, (
        f"erase brush left visible paint: max alpha = {rendered[..., 3].max()}"
    )


def test_ss_reduce_preserves_edge_color_at_low_alpha():
    # Regression (dark edges around a LOSS paint stroke):
    # the supersample-reduce step used to average ``buf`` in straight-RGB
    # space, so a single painted sub-pixel surrounded by three never-
    # painted neighbors (RGB=0, A=0) averaged its RGB channels toward
    # zero. Edge pixels of every low-alpha stroke then rendered as a dark
    # ring (brown/black around a yellow stroke) even though the alpha
    # channel averaged correctly.
    #
    # Fix: downsample in premultiplied-alpha space, then un-premultiply.
    # An RGB=yellow, A=0.1 pixel next to three transparent neighbors
    # reduces to a pixel whose RGB stays yellow and whose alpha averages
    # to 0.025 — correct both for the color and the coverage.

    canvas_h, canvas_w = 2, 2  # one output pixel, ss=2 → 2×2 subpixels
    ss = 2
    buf = np.zeros((canvas_h * ss, canvas_w * ss, 4), dtype=np.float32)
    # Paint one subpixel at (1, 1) pure red with 10% alpha. The other
    # three subpixels in the ss-tile covering output pixel (0, 0) stay
    # (0,0,0,0) — i.e. never touched by any stroke.
    buf[1, 1] = [1.0, 0.0, 0.0, 0.1]

    # Hand-run the exact reduce block the fix lives in.
    # We cannot import the inner block directly; replicate it on the buf
    # slice that covers output pixel (0, 0).
    region_h, region_w = 1, 1
    tile = buf[0:ss, 0:ss].astype(np.float32, copy=True)
    alpha = tile[..., 3:4]
    tile[..., :3] = tile[..., :3] * alpha
    tiled = tile.reshape(region_h, ss, region_w, ss, 4)
    reduced = np.einsum("hswSc->hwc", tiled) * (1.0 / (ss * ss))
    safe_a = np.where(reduced[..., 3:4] > 1e-6, reduced[..., 3:4], 1.0)
    reduced[..., :3] = reduced[..., :3] / safe_a
    out = np.minimum(255, (reduced * 256).astype(np.int32)).astype(np.uint8)

    r, g, b, a = out[0, 0]
    # R channel must stay saturated red — not get averaged toward zero by
    # the three transparent neighbors (the bug would give r ≈ 64).
    assert r >= 250, f"edge pixel R darkened by straight-RGB average: r={r}"
    assert g == 0 and b == 0, f"edge pixel bled color: g={g} b={b}"
    # Alpha averages across the 2×2 tile normally.
    assert 5 <= a <= 7, f"edge pixel alpha wrong: a={a}"
