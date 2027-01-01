# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Cython batched inner kernels for the vector rasterizer.

Five kernels, each replacing a hot numpy loop in
``clip_tools.rendering.render_vector_line_stamp`` with a single
native pass over its data:

* ``stamp_discs_circular`` — circular disc stamps (round 4).
* ``composite_alpha_onto`` — per-stroke Porter-Duff alpha-over of a
  stroke's accumulated alpha plane onto the supersampled float32
  buffer (round 5). Called once per stroke on the stroke's bbox slice.
* ``reduce_and_cast`` — final ss-reduce + uint8 quantization pass on
  the union-bbox region of the supersampled buffer (round 5).
* ``stamp_discs_elliptical`` — elliptical / turned disc stamps.
* ``stamp_patterns`` — shaped-brush (pattern image) stamps of one
  stroke, built up toward each stamp's ceiling.

Every kernel has a numpy reference in ``rendering.py`` / ``stamp.py``, which runs
when the compiled module is missing or stale.

Semantics match the numpy references within float32 LSB (< 1 unit at
uint8 output on the files the project tracks).
"""

from libc.math cimport sqrt, floor, ceil, cos, sin, exp, fabs
import numpy as np
cimport numpy as cnp

ctypedef cnp.float32_t f32_t
ctypedef cnp.uint8_t u8_t


def stamp_discs_circular(
    cnp.ndarray[f32_t, ndim=2] stroke_alpha,
    cnp.ndarray[cnp.float64_t, ndim=1] cxs,
    cnp.ndarray[cnp.float64_t, ndim=1] cys,
    cnp.ndarray[cnp.float64_t, ndim=1] radii,
    cnp.ndarray[cnp.float64_t, ndim=1] opacities,
    double hardness,
    bint accumulate,
    cnp.ndarray[cnp.float64_t, ndim=1] caps=None,
    cnp.ndarray[f32_t, ndim=2] cut_plane=None,
    cnp.ndarray[cnp.float64_t, ndim=1] cuts=None,
):
    """Apply a batch of circular stamps.

    - ``hardness >= 1.0``: inside the circle, src_a = min(r + 0.5 - dist, 1).
      Matches ``disc_alpha_into``'s hard path.
    - ``hardness < 1.0``: inner ``hardness * r`` is full opacity, falls off
      linearly to 0 at ``r``. Matches the soft path.
    - ``accumulate=False``: MAX accumulation (hard pens).
    - ``accumulate=True``: within-stroke build-up toward a per-stamp
      ceiling, ``a += src * (cap - a)`` while ``a < cap``, where ``src``
      is coverage × the stamp's ``opacities`` value (its flow) and
      ``cap`` is ``caps[i]`` (1.0 when ``caps`` is None, which is plain
      Porter-Duff OVER).
    - ``cut_plane`` / ``cuts``: each stamp's alpha loses
      ``cuts[i] × cut_plane[py, px]`` before it is laid (floored at 0), the
      per-stamp texture cut of ``disc_alpha_into``'s ``cut``.
    """
    cdef Py_ssize_t n = cxs.shape[0]
    cdef Py_ssize_t buf_h = stroke_alpha.shape[0]
    cdef Py_ssize_t buf_w = stroke_alpha.shape[1]
    cdef Py_ssize_t i, py, px, x0, y0, x1, y1
    cdef double cx, cy, r, alpha, outer, dx, dy, dist, src_a, inner_r, falloff_span
    cdef f32_t src_f, old, cap
    cdef bint hard = hardness >= 1.0
    cdef bint have_caps = caps is not None
    cdef bint have_cut = cut_plane is not None and cuts is not None
    cdef double cut_k = 0.0

    for i in range(n):
        cx = cxs[i]
        cy = cys[i]
        r = radii[i]
        if r < 0.5:
            r = 0.5
        alpha = opacities[i]
        cap = <f32_t>(caps[i] if have_caps else 1.0)
        if have_cut:
            cut_k = cuts[i]
        outer = r + 2.0
        x0 = <Py_ssize_t>floor(cx - outer)
        y0 = <Py_ssize_t>floor(cy - outer)
        x1 = <Py_ssize_t>ceil(cx + outer)
        y1 = <Py_ssize_t>ceil(cy + outer)
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > buf_w:
            x1 = buf_w
        if y1 > buf_h:
            y1 = buf_h
        if x1 <= x0 or y1 <= y0:
            continue

        if hard:
            for py in range(y0, y1):
                dy = <double>py + 0.5 - cy
                for px in range(x0, x1):
                    dx = <double>px + 0.5 - cx
                    dist = sqrt(dx * dx + dy * dy)
                    src_a = r + 0.5 - dist
                    if src_a <= 0.0:
                        continue
                    if src_a > 1.0:
                        src_a = 1.0
                    if have_cut:
                        src_a = src_a * alpha - cut_k * cut_plane[py, px]
                        if src_a <= 0.0:
                            continue
                        src_f = <f32_t>src_a
                    else:
                        src_f = <f32_t>(src_a * alpha)
                    if accumulate:
                        old = stroke_alpha[py, px]
                        if old < cap:
                            stroke_alpha[py, px] = old + src_f * (cap - old)
                    else:
                        old = stroke_alpha[py, px]
                        if src_f > old:
                            stroke_alpha[py, px] = src_f
        else:
            # Soft: inner_r full-opacity, linear falloff to 0 at r.
            inner_r = (hardness if hardness > 0.0 else 0.0) * r
            falloff_span = r - inner_r
            if falloff_span < 1e-3:
                falloff_span = 1e-3
            for py in range(y0, y1):
                dy = <double>py + 0.5 - cy
                for px in range(x0, x1):
                    dx = <double>px + 0.5 - cx
                    dist = sqrt(dx * dx + dy * dy)
                    if dist > r:
                        continue
                    if dist <= inner_r:
                        src_a = 1.0
                    else:
                        src_a = (r - dist) / falloff_span
                        if src_a < 0.0:
                            src_a = 0.0
                        elif src_a > 1.0:
                            src_a = 1.0
                    if have_cut:
                        src_a = src_a * alpha - cut_k * cut_plane[py, px]
                        if src_a <= 0.0:
                            continue
                        src_f = <f32_t>src_a
                    else:
                        src_f = <f32_t>(src_a * alpha)
                    if accumulate:
                        old = stroke_alpha[py, px]
                        if old < cap:
                            stroke_alpha[py, px] = old + src_f * (cap - old)
                    else:
                        old = stroke_alpha[py, px]
                        if src_f > old:
                            stroke_alpha[py, px] = src_f




def stamp_discs_elliptical(
    cnp.ndarray[f32_t, ndim=2] stroke_alpha,
    cnp.ndarray[cnp.float64_t, ndim=2] params,
    double hardness,
    bint accumulate,
):
    """Apply a batch of elliptical stamps in order (the numpy
    ``disc_alpha_into``). Row ``i`` of ``params`` is ``(cx, cy, radius_x,
    radius_y, rotation, opacity, cap)``."""
    cdef Py_ssize_t n = params.shape[0]
    cdef Py_ssize_t buf_h = stroke_alpha.shape[0]
    cdef Py_ssize_t buf_w = stroke_alpha.shape[1]
    cdef Py_ssize_t i, py, px, x0, y0, x1, y1
    cdef double cx, cy, rx, ry, alpha, outer, dx, dy, lx, ly, dist, src_a
    cdef double cos_r, sin_r, aa_half, inner, inner_r, span
    cdef f32_t src_f, old, cap
    cdef bint hard = hardness >= 1.0
    cdef bint circle

    inner = hardness if hardness > 0.0 else 0.0
    for i in range(n):
        cx = params[i, 0]
        cy = params[i, 1]
        rx = params[i, 2] if params[i, 2] > 0.5 else 0.5
        ry = params[i, 3] if params[i, 3] > 0.5 else 0.5
        cos_r = cos(params[i, 4])
        sin_r = sin(params[i, 4])
        alpha = params[i, 5]
        cap = <f32_t>params[i, 6]
        circle = rx == ry
        outer = (rx if rx > ry else ry) + 2.0
        x0 = <Py_ssize_t>floor(cx - outer)
        y0 = <Py_ssize_t>floor(cy - outer)
        x1 = <Py_ssize_t>ceil(cx + outer)
        y1 = <Py_ssize_t>ceil(cy + outer)
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > buf_w:
            x1 = buf_w
        if y1 > buf_h:
            y1 = buf_h
        if x1 <= x0 or y1 <= y0:
            continue
        aa_half = 0.5 / (rx if rx < ry else ry)
        inner_r = inner * rx
        span = rx - inner_r if circle else 1.0 - inner
        if span < 1e-3:
            span = 1e-3

        for py in range(y0, y1):
            dy = <double>py + 0.5 - cy
            for px in range(x0, x1):
                dx = <double>px + 0.5 - cx
                if circle:
                    dist = sqrt(dx * dx + dy * dy)
                    if hard:
                        src_a = rx + 0.5 - dist
                    elif dist <= inner_r:
                        src_a = 1.0
                    else:
                        src_a = (rx - dist) / span
                else:
                    lx = dx * cos_r + dy * sin_r
                    ly = -dx * sin_r + dy * cos_r
                    dist = sqrt((lx / rx) * (lx / rx) + (ly / ry) * (ly / ry))
                    if hard:
                        src_a = (1.0 + aa_half - dist) / (2.0 * aa_half)
                    elif dist <= inner:
                        src_a = 1.0
                    else:
                        src_a = (1.0 - dist) / span
                if src_a <= 0.0:
                    continue
                if src_a > 1.0:
                    src_a = 1.0
                src_f = <f32_t>(src_a * alpha)
                old = stroke_alpha[py, px]
                if accumulate:
                    if old < cap:
                        stroke_alpha[py, px] = old + src_f * (cap - old)
                elif src_f > old:
                    stroke_alpha[py, px] = src_f

cdef inline int sample_pattern_texel(
    const u8_t[:, ::1] pat,
    double xx,
    double yy,
    double cos_r,
    double sin_r,
    double scale_x,
    double scale_y,
    bint flip_h,
    bint flip_v,
) noexcept nogil:
    """Nearest texel under a buffer pixel, 0 outside the image (the
    numpy ``sample_pattern_stamp``)."""
    cdef Py_ssize_t th = pat.shape[0]
    cdef Py_ssize_t tw = pat.shape[1]
    cdef double u_x = (xx * cos_r + yy * sin_r) * scale_x + <double>tw / 2.0
    cdef double u_y = (-xx * sin_r + yy * cos_r) * scale_y + <double>th / 2.0
    cdef Py_ssize_t sx, sy
    if u_x < 0.0 or u_x >= tw or u_y < 0.0 or u_y >= th:
        return 0
    sx = <Py_ssize_t>u_x
    sy = <Py_ssize_t>u_y
    if flip_h:
        sx = tw - 1 - sx
    if flip_v:
        sy = th - 1 - sy
    return pat[sy, sx]


def stamp_patterns(
    cnp.ndarray[f32_t, ndim=2] stroke_alpha,
    list patterns,
    cnp.ndarray[cnp.int64_t, ndim=1] pattern_idx,
    cnp.ndarray[cnp.float64_t, ndim=2] params,
    cnp.ndarray[cnp.uint8_t, ndim=2] flips,
    cnp.ndarray[f32_t, ndim=2] cut=None,
):
    """Apply a batch of shaped-brush stamps in order (the numpy
    ``pattern_alpha_into``). Row ``i`` of ``params`` is ``(cx, cy,
    size_x, size_y, rate, cap, rotation, k_line, gap, tangent[, k_cut])``;
    a ``k_line`` of 0 means no line normalization. With ``cut`` (aligned
    with ``stroke_alpha``), each stamp's coverage loses ``k_cut × cut``
    first. ``flips[i]`` is ``(flip_h, flip_v)``."""
    cdef Py_ssize_t n = params.shape[0]
    cdef Py_ssize_t buf_h = stroke_alpha.shape[0]
    cdef Py_ssize_t buf_w = stroke_alpha.shape[1]
    cdef Py_ssize_t i, py, px, x0, y0, x1, y1
    cdef double cx, cy, size_x, size_y, rate, cos_r, sin_r, half_x, half_y
    cdef double k_line, gap, cos_t, sin_t, through, xx, yy, off
    cdef double scale_x, scale_y
    cdef f32_t cap, cover, rate_f, old
    cdef bint flip_h, flip_v
    cdef const u8_t[:, ::1] pat
    cdef int v
    cdef bint has_cut = cut is not None and params.shape[1] > 10
    cdef f32_t k_cut = 0

    for i in range(n):
        cx = params[i, 0]
        cy = params[i, 1]
        size_x = params[i, 2]
        size_y = params[i, 3]
        if size_x < 1.0 or size_y < 1.0:
            continue
        rate = params[i, 4]
        cap = <f32_t>params[i, 5]
        cos_r = cos(params[i, 6])
        sin_r = sin(params[i, 6])
        k_line = params[i, 7]
        gap = params[i, 8]
        flip_h = flips[i, 0] != 0
        flip_v = flips[i, 1] != 0
        if has_cut:
            k_cut = <f32_t>params[i, 10]
        pat = patterns[pattern_idx[i]]
        scale_x = pat.shape[1] / size_x
        scale_y = pat.shape[0] / size_y
        half_x = (fabs(size_x * cos_r) + fabs(size_y * sin_r)) / 2.0
        half_y = (fabs(size_x * sin_r) + fabs(size_y * cos_r)) / 2.0
        x0 = <Py_ssize_t>floor(cx - half_x) - 1
        y0 = <Py_ssize_t>floor(cy - half_y) - 1
        x1 = <Py_ssize_t>ceil(cx + half_x) + 1
        y1 = <Py_ssize_t>ceil(cy + half_y) + 1
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > buf_w:
            x1 = buf_w
        if y1 > buf_h:
            y1 = buf_h
        if x1 <= x0 or y1 <= y0:
            continue

        if k_line > 0.0:
            cos_t = cos(params[i, 9])
            sin_t = sin(params[i, 9])
            through = 0.0
            for py in range(y0, y1):
                yy = <double>py + 0.5 - cy
                for px in range(x0, x1):
                    xx = <double>px + 0.5 - cx
                    off = 1.0 - fabs(yy * cos_t - xx * sin_t)
                    if off <= 0.0:
                        continue
                    v = sample_pattern_texel(
                        pat, xx, yy, cos_r, sin_r, scale_x, scale_y, flip_h, flip_v
                    )
                    if v:
                        cover = <f32_t>v / <f32_t>255.0
                        if has_cut:
                            cover = cover - k_cut * cut[py, px]
                            if cover <= 0:
                                continue
                        through += <double>cover * off
            if through <= 0.0:
                continue
            rate = 1.0 - exp(-rate * k_line * gap / through)

        rate_f = <f32_t>rate
        for py in range(y0, y1):
            yy = <double>py + 0.5 - cy
            for px in range(x0, x1):
                xx = <double>px + 0.5 - cx
                v = sample_pattern_texel(
                    pat, xx, yy, cos_r, sin_r, scale_x, scale_y, flip_h, flip_v
                )
                if v == 0:
                    continue
                old = stroke_alpha[py, px]
                if old < cap:
                    cover = <f32_t>v / <f32_t>255.0
                    if has_cut:
                        cover = cover - k_cut * cut[py, px]
                        if cover <= 0:
                            continue
                    stroke_alpha[py, px] = old + (cover * rate_f) * (cap - old)

def composite_alpha_onto(
    cnp.ndarray[f32_t, ndim=3] buffer,
    cnp.ndarray[f32_t, ndim=2] stroke_alpha,
    double color_r,
    double color_g,
    double color_b,
):
    """Porter-Duff alpha-over a stroke's accumulated alpha plane onto the
    supersampled RGBA buffer.

    Equivalent to the numpy version in ``stamp.composite_alpha_onto``:

        dst_a = buffer[..., 3]
        out_a = stroke_alpha + dst_a * (1.0 - stroke_alpha)
        safe_a = where(out_a > 1e-6, out_a, 1.0)
        for ch in 0..2:
            buffer[..., ch] = (color[ch]/255 * stroke_alpha
                               + buffer[..., ch] * dst_a * (1 - stroke_alpha)) / safe_a
        buffer[..., 3] = out_a

    The three channels share ``dst_a`` and ``stroke_alpha``, read once
    per pixel. Writes land in place; a scratch allocation the size of
    the stroke bbox is avoided (numpy allocates ``out_a``, ``safe_a``
    and three temporaries per channel). Caller passes
    ``color[ch] / 255.0`` so no divide happens inside the kernel.
    """
    cdef Py_ssize_t h = buffer.shape[0]
    cdef Py_ssize_t w = buffer.shape[1]
    cdef Py_ssize_t py, px
    cdef f32_t sa, da, inv_sa, out_a, safe_a
    cdef f32_t r = <f32_t>color_r
    cdef f32_t g = <f32_t>color_g
    cdef f32_t b = <f32_t>color_b
    cdef f32_t one = <f32_t>1.0
    cdef f32_t eps = <f32_t>1e-6

    for py in range(h):
        for px in range(w):
            sa = stroke_alpha[py, px]
            da = buffer[py, px, 3]
            inv_sa = one - sa
            out_a = sa + da * inv_sa
            safe_a = out_a if out_a > eps else one
            buffer[py, px, 0] = (r * sa + buffer[py, px, 0] * da * inv_sa) / safe_a
            buffer[py, px, 1] = (g * sa + buffer[py, px, 1] * da * inv_sa) / safe_a
            buffer[py, px, 2] = (b * sa + buffer[py, px, 2] * da * inv_sa) / safe_a
            buffer[py, px, 3] = out_a


def reduce_and_cast(
    cnp.ndarray[f32_t, ndim=3] buf,
    cnp.ndarray[u8_t, ndim=3] rendered,
    Py_ssize_t ub_y0,
    Py_ssize_t ub_x0,
    Py_ssize_t region_h,
    Py_ssize_t region_w,
    Py_ssize_t ss,
    double inv_ss2,
):
    """Supersample reduce + uint8 quantize in one pass over the painted region.

    Equivalent to the numpy version in ``render_vector_line_stamp``:

        tiled = buf[ub_y0:ub_y1, ub_x0:ub_x1].reshape(region_h, ss, region_w, ss, 4)
        reduced = einsum("hswSc->hwc", tiled) * (1 / ss²)
        rendered[dst] = minimum(255, (reduced * 256).astype(int32)).astype(uint8)

    Rather than materializing the ``reduced`` float32 buffer (~¼ of
    the supersampled region's bytes but still large for big files) and then
    reading it back for the uint8 cast, write each output pixel from
    the ``ss²`` subpixel accumulator in a single tight loop. ``inv_ss2``
    is passed in to avoid a per-pixel divide; passing it from Python
    also matches numpy's float32 scalar casting behaviour.

    Output rows cover ``[ub_y0//ss, ub_y0//ss + region_h)`` and columns
    ``[ub_x0//ss, ub_x0//ss + region_w)``. ``ub_y0`` and ``ub_x0`` are
    pre-aligned to ``ss`` tile boundaries by the caller.
    """
    cdef Py_ssize_t out_y0 = ub_y0 // ss
    cdef Py_ssize_t out_x0 = ub_x0 // ss
    cdef Py_ssize_t oy, ox, c, sy, sx
    cdef Py_ssize_t base_y, base_x
    cdef f32_t acc0, acc1, acc2, acc3
    cdef f32_t inv_f = <f32_t>inv_ss2
    cdef int v0, v1, v2, v3

    if ss == 1:
        # No reduction — straight cast.
        for oy in range(region_h):
            base_y = ub_y0 + oy
            for ox in range(region_w):
                base_x = ub_x0 + ox
                v0 = <int>(buf[base_y, base_x, 0] * <f32_t>256.0)
                v1 = <int>(buf[base_y, base_x, 1] * <f32_t>256.0)
                v2 = <int>(buf[base_y, base_x, 2] * <f32_t>256.0)
                v3 = <int>(buf[base_y, base_x, 3] * <f32_t>256.0)
                rendered[out_y0 + oy, out_x0 + ox, 0] = <u8_t>(255 if v0 > 255 else v0)
                rendered[out_y0 + oy, out_x0 + ox, 1] = <u8_t>(255 if v1 > 255 else v1)
                rendered[out_y0 + oy, out_x0 + ox, 2] = <u8_t>(255 if v2 > 255 else v2)
                rendered[out_y0 + oy, out_x0 + ox, 3] = <u8_t>(255 if v3 > 255 else v3)
        return

    for oy in range(region_h):
        base_y = ub_y0 + oy * ss
        for ox in range(region_w):
            base_x = ub_x0 + ox * ss
            acc0 = <f32_t>0.0
            acc1 = <f32_t>0.0
            acc2 = <f32_t>0.0
            acc3 = <f32_t>0.0
            for sy in range(ss):
                for sx in range(ss):
                    acc0 = acc0 + buf[base_y + sy, base_x + sx, 0]
                    acc1 = acc1 + buf[base_y + sy, base_x + sx, 1]
                    acc2 = acc2 + buf[base_y + sy, base_x + sx, 2]
                    acc3 = acc3 + buf[base_y + sy, base_x + sx, 3]
            v0 = <int>(acc0 * inv_f * <f32_t>256.0)
            v1 = <int>(acc1 * inv_f * <f32_t>256.0)
            v2 = <int>(acc2 * inv_f * <f32_t>256.0)
            v3 = <int>(acc3 * inv_f * <f32_t>256.0)
            rendered[out_y0 + oy, out_x0 + ox, 0] = <u8_t>(255 if v0 > 255 else v0)
            rendered[out_y0 + oy, out_x0 + ox, 1] = <u8_t>(255 if v1 > 255 else v1)
            rendered[out_y0 + oy, out_x0 + ox, 2] = <u8_t>(255 if v2 > 255 else v2)
            rendered[out_y0 + oy, out_x0 + ox, 3] = <u8_t>(255 if v3 > 255 else v3)
