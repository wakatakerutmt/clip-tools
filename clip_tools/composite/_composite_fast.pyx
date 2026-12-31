# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Cython inner kernels for the composite engine.

Replaces the hottest numpy expression in
``clip_tools.composite.compositor.Compositor._apply_source`` with a
single native pass. Scope is deliberately narrow:

* NORMAL and MULTIPLY blend modes
* non-knockout (``knockout=False``) — all CSP leaf layers currently

Everything else (SCREEN/DARKEN/… blends, knockout) stays on the numpy
expression, which ``_apply_source`` dispatches to. ``merge_transparent``
merges the transparent rest of any source outside its box. The paths remain
byte-equivalent because the kernel transcribes numpy's per-element
expression order one-for-one (same ``*`` associativity, same float32
intermediate rounding).

The numpy expression (specialized to NORMAL non-knockout) is:

    shape_g'  = shape_g + shape - shape_g * shape
    alpha_g'  = alpha_g + alpha - alpha_g * alpha
    alpha'    = alpha_0 + alpha_g' - alpha_0 * alpha_g'
    color_t   = (shape - alpha) * alpha_prev * color_state
              + alpha * ((1 - alpha_prev) * color + alpha_prev * color)
    numerator = (1 - shape) * alpha_prev * color_state + color_t
    color'    = clip(numerator / alpha')   # divide fallback: 1.0 where alpha' == 0

Shapes:
* ``color_state`` (self._color):  (H, W, 3) float32  — mutated in place
* ``shape_g``, ``alpha_g``, ``alpha_state``, ``alpha_0``:  (H, W, 1) float32
* ``src_shape``, ``src_alpha``:  (h, w, 1) float32, the source's box
* ``src_color``:  (h, w, 3) float32

The kernels release the GIL over their pixel loops, so composites called
from several threads run side by side (#266).

``alpha_state`` is mutated so the caller does not need to assign the
new value; ``shape_g`` and ``alpha_g`` are mutated too.
"""

import numpy as np
cimport numpy as cnp
from libc.math cimport rintf

ctypedef cnp.float32_t f32_t
ctypedef cnp.uint8_t u8_t


def merge_transparent(
    cnp.ndarray[f32_t, ndim=3] color_state,
    cnp.ndarray[f32_t, ndim=3] alpha_g,
    cnp.ndarray[f32_t, ndim=3] alpha_state,
    cnp.ndarray[f32_t, ndim=3] alpha_0,
    Py_ssize_t r_top,
    Py_ssize_t r_left,
    Py_ssize_t r_bottom,
    Py_ssize_t r_right,
    Py_ssize_t hole_top,
    Py_ssize_t hole_left,
    Py_ssize_t hole_bottom,
    Py_ssize_t hole_right,
):
    """Merge a transparent source (shape and alpha 0) over the region
    ``(r_top, r_left, r_bottom, r_right)``, except the hole, where the
    caller merges the real source.

    Any blend mode's expression in ``_apply_source`` (non-knockout) reduces
    there to ``color' = clip(alpha_prev * color / alpha')``, shape and alpha
    unchanged, as long as the blend function is finite: each dropped term
    is an exact +0. It is not the identity in float32 (``a * c / a`` misses
    ``c`` by one ULP for about one value in ten), so it is not skipped.

    Outside the region it changes nothing when the region holds every pixel
    whose alpha is strictly between 0 and 1: where alpha is 1 it gives
    ``clip(c)``, and the colour is already in [0, 1]; where it is 0 it gives
    1, which the colour already is once any source has been merged.

    Returns the box of the visited pixels left strictly between 0 and 1
    (``(0, 0, 0, 0)`` when none).
    """
    cdef Py_ssize_t h = color_state.shape[0]
    cdef Py_ssize_t w = color_state.shape[1]
    if (
        r_top < 0 or r_left < 0 or r_bottom > h or r_right > w
        or alpha_g.shape[0] != h or alpha_g.shape[1] != w
        or alpha_state.shape[0] != h or alpha_state.shape[1] != w
        or alpha_0.shape[0] != h or alpha_0.shape[1] != w
    ):
        raise ValueError("region does not fit the state")
    cdef Py_ssize_t py, px, x0, x1
    cdef Py_ssize_t p_top = h, p_left = w, p_bottom = 0, p_right = 0
    cdef f32_t a_prev, a0, ag, a_new, t_a0_ag, out_r, out_g, out_b
    cdef f32_t one = <f32_t>1.0
    cdef f32_t zero = <f32_t>0.0
    with nogil:
        for py in range(r_top, r_bottom):
            if hole_top <= py < hole_bottom:
                x0 = hole_left
                x1 = hole_right
            else:
                x0 = x1 = r_right
            for px in range(r_left, r_right):
                if x0 <= px < x1:
                    continue
                a_prev = alpha_state[py, px, 0]
                a0 = alpha_0[py, px, 0]
                ag = alpha_g[py, px, 0]
                t_a0_ag = a0 * ag
                a_new = a0 + ag
                a_new = a_new - t_a0_ag
                if a_new == zero:
                    out_r = one
                    out_g = one
                    out_b = one
                else:
                    out_r = (a_prev * color_state[py, px, 0]) / a_new
                    out_g = (a_prev * color_state[py, px, 1]) / a_new
                    out_b = (a_prev * color_state[py, px, 2]) / a_new
                    if out_r < zero:
                        out_r = zero
                    elif out_r > one:
                        out_r = one
                    if out_g < zero:
                        out_g = zero
                    elif out_g > one:
                        out_g = one
                    if out_b < zero:
                        out_b = zero
                    elif out_b > one:
                        out_b = one
                color_state[py, px, 0] = out_r
                color_state[py, px, 1] = out_g
                color_state[py, px, 2] = out_b
                alpha_state[py, px, 0] = a_new
                if zero < a_new < one:
                    if py < p_top:
                        p_top = py
                    if py >= p_bottom:
                        p_bottom = py + 1
                    if px < p_left:
                        p_left = px
                    if px >= p_right:
                        p_right = px + 1
    if p_bottom == 0:
        return (0, 0, 0, 0)
    return (p_top, p_left, p_bottom, p_right)


cdef _apply_source_box(
    cnp.ndarray[f32_t, ndim=3] color_state,
    cnp.ndarray[f32_t, ndim=3] shape_g,
    cnp.ndarray[f32_t, ndim=3] alpha_g,
    cnp.ndarray[f32_t, ndim=3] alpha_state,
    cnp.ndarray[f32_t, ndim=3] alpha_0,
    cnp.ndarray[f32_t, ndim=3] src_color,
    cnp.ndarray[f32_t, ndim=3] src_shape,
    cnp.ndarray[f32_t, ndim=3] src_alpha,
    Py_ssize_t top,
    Py_ssize_t left,
    bint multiply,
):
    """The pass of ``apply_source_normal`` and ``apply_source_multiply``."""
    cdef Py_ssize_t h = color_state.shape[0]
    cdef Py_ssize_t w = color_state.shape[1]
    cdef Py_ssize_t bh = src_shape.shape[0]
    cdef Py_ssize_t bw = src_shape.shape[1]
    cdef Py_ssize_t py, px, sy, sx
    cdef Py_ssize_t p_top = h, p_left = w, p_bottom = 0, p_right = 0
    if (
        top < 0 or left < 0 or top + bh > h or left + bw > w
        or src_alpha.shape[0] != bh or src_alpha.shape[1] != bw
        or src_color.shape[0] != bh or src_color.shape[1] != bw
        or shape_g.shape[0] != h or shape_g.shape[1] != w
        or alpha_g.shape[0] != h or alpha_g.shape[1] != w
        or alpha_state.shape[0] != h or alpha_state.shape[1] != w
        or alpha_0.shape[0] != h or alpha_0.shape[1] != w
    ):
        raise ValueError("source box does not fit the state")

    cdef f32_t s, a_src, a_prev, a0, sg, ag
    cdef f32_t cr, cg, cb, br, bg, bb
    cdef f32_t cr_state, cg_state, cb_state
    cdef f32_t sg_new, ag_new, a_new
    cdef f32_t one_minus_s, s_minus_a, one_minus_a_prev
    cdef f32_t inner_r, inner_g, inner_b
    cdef f32_t color_t_r, color_t_g, color_t_b
    cdef f32_t num_r, num_g, num_b
    cdef f32_t out_r, out_g, out_b
    # Explicit per-step temporaries. Each is a distinct f32 round-trip
    # that mirrors numpy's per-array materialization order; writing the
    # intermediates to typed locals prevents the C compiler from fusing
    # the multiply-add into a single FMA (which has infinite internal
    # precision and would silently diverge from numpy by 1 ULP every op).
    cdef f32_t t_sg_s, t_ag_a, t_a0_ag_new
    cdef f32_t t_sma_ap, t_oms_ap
    cdef f32_t t_inner_a_r, t_inner_a_g, t_inner_a_b
    cdef f32_t t_inner_b_r, t_inner_b_g, t_inner_b_b
    cdef f32_t t_ct_a_r, t_ct_a_g, t_ct_a_b
    cdef f32_t t_num_a_r, t_num_a_g, t_num_a_b
    cdef f32_t one = <f32_t>1.0
    cdef f32_t zero = <f32_t>0.0

    with nogil:
        for sy in range(bh):
            py = sy + top
            for sx in range(bw):
                px = sx + left
                # Read inputs for this pixel.
                s = src_shape[sy, sx, 0]
                a_src = src_alpha[sy, sx, 0]
                cr = src_color[sy, sx, 0]
                cg = src_color[sy, sx, 1]
                cb = src_color[sy, sx, 2]

                sg = shape_g[py, px, 0]
                ag = alpha_g[py, px, 0]
                a_prev = alpha_state[py, px, 0]
                a0 = alpha_0[py, px, 0]
                cr_state = color_state[py, px, 0]
                cg_state = color_state[py, px, 1]
                cb_state = color_state[py, px, 2]

                # Group accumulators via Porter-Duff union: a + b - a*b.
                # Numpy evaluates each binary op as its own array temp, so we
                # mirror that: materialize `a*b` into an f32 before subtract.
                t_sg_s = sg * s
                sg_new = sg + s
                sg_new = sg_new - t_sg_s

                t_ag_a = ag * a_src
                ag_new = ag + a_src
                ag_new = ag_new - t_ag_a

                # a_new = union(a0, ag_new) = a0 + ag_new - a0 * ag_new.
                t_a0_ag_new = a0 * ag_new
                a_new = a0 + ag_new
                a_new = a_new - t_a0_ag_new

                # Derived scalars (shared across 3 color channels).
                s_minus_a = s - a_src
                one_minus_a_prev = one - a_prev
                one_minus_s = one - s
                t_sma_ap = s_minus_a * a_prev   # f32 ("shape - alpha" * alpha_prev)
                t_oms_ap = one_minus_s * a_prev   # f32 ("(1 - shape)" * alpha_prev)

                # The blend function's value: the source, times the state for
                # MULTIPLY (blend.multiply(Cb, Cs) = Cb * Cs).
                br = cr
                bg = cg
                bb = cb
                if multiply:
                    br = cr_state * cr
                    bg = cg_state * cg
                    bb = cb_state * cb

                # For NORMAL and MULTIPLY, non-knockout:
                #   inner  = (1 - alpha_prev) * color + alpha_prev * blend
                #   color_t = (shape - alpha) * alpha_prev * color_state
                #           + alpha * inner
                #   num = (1 - shape) * alpha_prev * color_state + color_t
                # Each * and + is an independent f32 statement, stored into a
                # typed local, matching numpy's per-op precision exactly.
                t_inner_a_r = one_minus_a_prev * cr
                t_inner_b_r = a_prev * br
                inner_r = t_inner_a_r + t_inner_b_r

                t_inner_a_g = one_minus_a_prev * cg
                t_inner_b_g = a_prev * bg
                inner_g = t_inner_a_g + t_inner_b_g

                t_inner_a_b = one_minus_a_prev * cb
                t_inner_b_b = a_prev * bb
                inner_b = t_inner_a_b + t_inner_b_b

                t_ct_a_r = t_sma_ap * cr_state
                color_t_r = a_src * inner_r
                color_t_r = t_ct_a_r + color_t_r

                t_ct_a_g = t_sma_ap * cg_state
                color_t_g = a_src * inner_g
                color_t_g = t_ct_a_g + color_t_g

                t_ct_a_b = t_sma_ap * cb_state
                color_t_b = a_src * inner_b
                color_t_b = t_ct_a_b + color_t_b

                t_num_a_r = t_oms_ap * cr_state
                num_r = t_num_a_r + color_t_r

                t_num_a_g = t_oms_ap * cg_state
                num_g = t_num_a_g + color_t_g

                t_num_a_b = t_oms_ap * cb_state
                num_b = t_num_a_b + color_t_b

                # divide + clip. cu.divide replaces non-finite (0/0, x/0) with 1.0,
                # then cu.clip clamps to [0, 1]; 1.0 is in-range so the fallback
                # path short-circuits to 1.0 directly.
                if a_new == zero:
                    out_r = one
                    out_g = one
                    out_b = one
                else:
                    out_r = num_r / a_new
                    out_g = num_g / a_new
                    out_b = num_b / a_new
                    # Clip.
                    if out_r < zero:
                        out_r = zero
                    elif out_r > one:
                        out_r = one
                    if out_g < zero:
                        out_g = zero
                    elif out_g > one:
                        out_g = one
                    if out_b < zero:
                        out_b = zero
                    elif out_b > one:
                        out_b = one

                # Write back.
                color_state[py, px, 0] = out_r
                color_state[py, px, 1] = out_g
                color_state[py, px, 2] = out_b
                shape_g[py, px, 0] = sg_new
                alpha_g[py, px, 0] = ag_new
                alpha_state[py, px, 0] = a_new
                if zero < a_new < one:
                    if py < p_top:
                        p_top = py
                    if py >= p_bottom:
                        p_bottom = py + 1
                    if px < p_left:
                        p_left = px
                    if px >= p_right:
                        p_right = px + 1

    if p_bottom == 0:
        return (0, 0, 0, 0)
    return (p_top, p_left, p_bottom, p_right)


def apply_source_normal(
    cnp.ndarray[f32_t, ndim=3] color_state,
    cnp.ndarray[f32_t, ndim=3] shape_g,
    cnp.ndarray[f32_t, ndim=3] alpha_g,
    cnp.ndarray[f32_t, ndim=3] alpha_state,
    cnp.ndarray[f32_t, ndim=3] alpha_0,
    cnp.ndarray[f32_t, ndim=3] src_color,
    cnp.ndarray[f32_t, ndim=3] src_shape,
    cnp.ndarray[f32_t, ndim=3] src_alpha,
    Py_ssize_t top,
    Py_ssize_t left,
):
    """Inner kernel for NORMAL + non-knockout path of ``_apply_source``.

    Caller guarantees ``blend_mode == NORMAL``, ``knockout == False``. The
    source covers the box of its own size at ``(top, left)`` of the state,
    and only that box is merged (``merge_transparent`` does the rest). On
    return, ``color_state``, ``shape_g``, ``alpha_g`` and ``alpha_state``
    reflect the post-apply state there. Returns the box of the pixels it
    left with alpha strictly between 0 and 1 (``(0, 0, 0, 0)`` when none).
    """
    return _apply_source_box(
        color_state,
        shape_g,
        alpha_g,
        alpha_state,
        alpha_0,
        src_color,
        src_shape,
        src_alpha,
        top,
        left,
        False,
    )


def apply_source_multiply(
    cnp.ndarray[f32_t, ndim=3] color_state,
    cnp.ndarray[f32_t, ndim=3] shape_g,
    cnp.ndarray[f32_t, ndim=3] alpha_g,
    cnp.ndarray[f32_t, ndim=3] alpha_state,
    cnp.ndarray[f32_t, ndim=3] alpha_0,
    cnp.ndarray[f32_t, ndim=3] src_color,
    cnp.ndarray[f32_t, ndim=3] src_shape,
    cnp.ndarray[f32_t, ndim=3] src_alpha,
    Py_ssize_t top,
    Py_ssize_t left,
):
    """``apply_source_normal`` for a MULTIPLY source (non-knockout): the same
    pass, blending ``color_state * color`` where there is a backdrop."""
    return _apply_source_box(
        color_state,
        shape_g,
        alpha_g,
        alpha_state,
        alpha_0,
        src_color,
        src_shape,
        src_alpha,
        top,
        left,
        True,
    )


def finalize_color(
    cnp.ndarray[f32_t, ndim=3] color_state,
    cnp.ndarray[f32_t, ndim=3] color_0,
    cnp.ndarray[f32_t, ndim=3] alpha_0,
    cnp.ndarray[f32_t, ndim=3] alpha_g,
):
    """Compute the ``Compositor.color`` property in a single pass.

    Replaces the numpy expression:

        clip(color_state + (color_state - color_0)
                           * (divide(alpha_0, alpha_g) - alpha_0))

    which materializes 5 float32 arrays (two subtracts, one divide,
    one multiply, one add) plus the clip's own output. Each call is
    `H * W * 4` float32 bytes of churn per intermediate; for a 2 MP
    viewport that is ~30 MB of allocation per finalize, times 53-80
    group calls per export.

    ``cu.divide``'s fallback (replace non-finite with 1.0) is honored
    by checking ``alpha_g == 0`` and emitting 1.0 directly; everything
    else is a plain float32 ``a / b``.

    Allocates and returns a new ``(H, W, 3)`` float32 ndarray so the
    Python signature of ``Compositor.color`` is unchanged (property
    callers still receive a fresh buffer they can mutate).
    """
    cdef Py_ssize_t h = color_state.shape[0]
    cdef Py_ssize_t w = color_state.shape[1]
    cdef Py_ssize_t py, px

    cdef cnp.ndarray[f32_t, ndim=3] out = np.empty((h, w, 3), dtype=np.float32)

    cdef f32_t a0, ag, divided, delta_a
    cdef f32_t cr, cg, cb, c0r, c0g, c0b
    cdef f32_t delta_r, delta_g, delta_b
    cdef f32_t vr, vg, vb
    cdef f32_t t_mul_r, t_mul_g, t_mul_b
    cdef f32_t one = <f32_t>1.0
    cdef f32_t zero = <f32_t>0.0

    with nogil:
        for py in range(h):
            for px in range(w):
                a0 = alpha_0[py, px, 0]
                ag = alpha_g[py, px, 0]

                # Safe divide: numpy's cu.divide returns 1.0 wherever the
                # result is non-finite (0/0, x/0). For in-range alpha
                # values in [0, 1] the only non-finite path is ag == 0.
                if ag == zero:
                    divided = one
                else:
                    divided = a0 / ag

                delta_a = divided - a0

                cr = color_state[py, px, 0]
                cg = color_state[py, px, 1]
                cb = color_state[py, px, 2]
                c0r = color_0[py, px, 0]
                c0g = color_0[py, px, 1]
                c0b = color_0[py, px, 2]

                # Store each product/add in its own typed local so the C
                # compiler cannot fuse into a single FMA (which would
                # silently diverge from numpy's per-array float32 rounding
                # by 1 ULP per op). Round 2a's PR has the full writeup on
                # why -ffp-contract=off alone isn't sufficient without
                # these explicit intermediates.
                delta_r = cr - c0r
                delta_g = cg - c0g
                delta_b = cb - c0b

                t_mul_r = delta_r * delta_a
                t_mul_g = delta_g * delta_a
                t_mul_b = delta_b * delta_a

                vr = cr + t_mul_r
                vg = cg + t_mul_g
                vb = cb + t_mul_b

                # Clip to [0, 1] (matches cu.clip).
                if vr < zero:
                    vr = zero
                elif vr > one:
                    vr = one
                if vg < zero:
                    vg = zero
                elif vg > one:
                    vg = one
                if vb < zero:
                    vb = zero
                elif vb > one:
                    vb = one

                out[py, px, 0] = vr
                out[py, px, 1] = vg
                out[py, px, 2] = vb

    return out


cdef inline u8_t _to_u8(f32_t v) noexcept nogil:
    # numpy: multiply by 255 in float32, clip to [0, 255], rint (half to
    # even), astype(uint8). ``not (v > 0)`` sends NaN to 0 as numpy's cast
    # does on the supported platforms.
    cdef f32_t scaled = v * <f32_t>255.0
    if not (scaled > <f32_t>0.0):
        return 0
    if scaled > <f32_t>255.0:
        return 255
    return <u8_t>rintf(scaled)


def to_rgba8(
    cnp.ndarray[f32_t, ndim=3] color,
    cnp.ndarray[f32_t, ndim=3] alpha,
):
    """``(H, W, 4)`` uint8 RGBA from float32 ``color`` (H, W, 3) and
    ``alpha`` (H, W, 1) in one pass. Replaces the numpy expression

        rgba = concatenate([color, alpha], axis=2)
        rint(clip(rgba * 255, 0, 255)).astype(uint8)

    which goes over the image five times (#213).
    """
    cdef Py_ssize_t h = color.shape[0]
    cdef Py_ssize_t w = color.shape[1]
    cdef Py_ssize_t py, px
    if (
        color.shape[2] != 3
        or alpha.shape[0] != h
        or alpha.shape[1] != w
        or alpha.shape[2] != 1
    ):
        raise ValueError(
            f"color {np.shape(color)} and alpha {np.shape(alpha)} do not match"
        )
    cdef cnp.ndarray[u8_t, ndim=3] out = np.empty((h, w, 4), dtype=np.uint8)

    with nogil:
        for py in range(h):
            for px in range(w):
                out[py, px, 0] = _to_u8(color[py, px, 0])
                out[py, px, 1] = _to_u8(color[py, px, 1])
                out[py, px, 2] = _to_u8(color[py, px, 2])
                out[py, px, 3] = _to_u8(alpha[py, px, 0])
    return out
