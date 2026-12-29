"""Rasterize hw-space outlines with cairo."""
from __future__ import annotations

import cairo
import numpy as np

from .svg_io import HW_BASE, HW_EM, Seg

# hw frame: x in [0, 1024], y in [-124, 900] (y up)
X0, Y_TOP, SPAN = 0.0, HW_BASE, HW_EM


def _trace(ctx: cairo.Context, loop: list[Seg]) -> None:
    ctx.move_to(*loop[0].p0)
    for s in loop:
        p = s.pts
        if s.kind == "L":
            ctx.line_to(*p[1])
        elif s.kind == "C":
            ctx.curve_to(*p[1], *p[2], *p[3])
        else:  # Q -> exact cubic control points inline
            p0, p1, p2 = p[0], p[1], p[2]
            c1 = p0 + (2.0 / 3.0) * (p1 - p0)
            c2 = p2 + (2.0 / 3.0) * (p1 - p2)
            ctx.curve_to(*c1, *c2, *p2)
    ctx.close_path()


def render_u8(loops: list[list[Seg]], size: int = 256, even_odd: bool = False) -> np.ndarray:
    """Fill the given closed loops together (one fill), return uint8 coverage in [0, 255], shape (size, size)."""
    surf = cairo.ImageSurface(cairo.FORMAT_A8, size, size)
    ctx = cairo.Context(surf)
    s = size / SPAN
    ctx.set_matrix(cairo.Matrix(s, 0, 0, -s, -X0 * s, Y_TOP * s))
    ctx.set_fill_rule(cairo.FILL_RULE_EVEN_ODD if even_odd else cairo.FILL_RULE_WINDING)
    for loop in loops:
        if loop:
            _trace(ctx, loop)
    ctx.fill()
    surf.flush()
    stride = surf.get_stride()
    buf = np.frombuffer(surf.get_data(), np.uint8).reshape(size, stride)[:, :size]
    return buf.copy()


def render(loops: list[list[Seg]], size: int = 256, even_odd: bool = False) -> np.ndarray:
    """Fill the given closed loops together (one fill), return float32 coverage in [0, 1], shape (size, size)."""
    return render_u8(loops, size=size, even_odd=even_odd).astype(np.float32) * (1.0 / 255.0)


def render_union(strokes: list[list[list[Seg]]], size: int = 256) -> np.ndarray:
    """Union of separately filled strokes; each stroke is a list of loops, filled with nonzero winding."""
    out = np.zeros((size, size), np.float32)
    for loops in strokes:
        if loops:
            out = np.maximum(out, render(loops, size))
    return out


def iou(a: np.ndarray, b: np.ndarray, thr: float = 0.5) -> float:
    A, B = a > thr, b > thr
    u = np.logical_or(A, B).sum()
    return float(np.logical_and(A, B).sum() / u) if u else 1.0
