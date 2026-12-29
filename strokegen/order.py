"""Stroke-level features and decoding for the order/direction model (Stage C)."""
from __future__ import annotations

import numpy as np

from .medians import resample, stroke_median, stroke_polygon
from .svg_io import NORM_CX, NORM_CY, NORM_SC

# Bumped whenever stroke_record / stroke_features / pair_features / order_inputs change meaning.
# 1: original. 2: stroke shapes keep their counters (nonzero winding) for area, bbox and median.
# 3: glyph raster + probe points along each median (order_inputs).
FEATURE_VERSION = 3

N_MED = 16
ORDER_IMG = 128  # glyph raster size for the order model
N_OPROBE = 8  # raster probe points per stroke, evenly spaced along its median
CX, CY, SC = NORM_CX, NORM_CY, NORM_SC


def canonical(median: np.ndarray) -> np.ndarray:
    """Deterministic orientation (start = the more top-left end); the model predicts whether to flip it."""
    a, b = median[0], median[-1]
    return median if (a[0] - a[1]) <= (b[0] - b[1]) else median[::-1]


def stroke_record(loops) -> dict:
    """Geometry the order model needs for one stroke."""
    poly = stroke_polygon(loops)
    med = canonical(stroke_median(loops, poly=poly))
    area = poly.area if poly is not None else 1.0
    if poly is not None:
        x0, y0, x1, y1 = poly.bounds
    else:
        x0, y0 = med.min(0)
        x1, y1 = med.max(0)
    return dict(median=med, area=float(area), bbox=np.array([x0, y0, x1, y1], float))


def stroke_features(strokes: list[dict]) -> np.ndarray:
    """(S, F) float32 features for a glyph's strokes (records from stroke_record)."""
    out = []
    for st in strokes:
        m = st["median"].astype(float)
        r = resample(m, N_MED)
        rn = np.stack([(r[:, 0] - CX) / SC, (r[:, 1] - CY) / SC], 1)
        seg = np.linalg.norm(np.diff(m, axis=0), axis=1)
        L = max(seg.sum(), 1.0)
        d0 = r[1] - r[0]
        d1 = r[-1] - r[-2]
        d0 = d0 / (np.hypot(*d0) + 1e-9)
        d1 = d1 / (np.hypot(*d1) + 1e-9)
        x0, y0, x1, y1 = st["bbox"]
        bb = np.array([(x0 - CX) / SC, (y0 - CY) / SC, (x1 - CX) / SC, (y1 - CY) / SC, (x1 - x0) / SC, (y1 - y0) / SC])
        width = st["area"] / L
        scalars = [L / 1024.0, width / 100.0, np.log1p(st["area"]) / 12.0, len(m) / 10.0]
        out.append(np.concatenate([rn.reshape(-1), d0, d1, bb, scalars]))
    return np.array(out, np.float32)


N_SFEAT = 2 * N_MED + 4 + 6 + 4


def random_affine(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) for x -> A x + b: small rotation and per-axis scale about the glyph centre, plus a shift."""
    ang = np.radians(rng.uniform(-6, 6))
    sx, sy = rng.uniform(0.85, 1.15, 2)
    A = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.diag([sx, sy])
    c = np.array([CX, CY])
    return A, c - A @ c + rng.uniform(-25, 25, 2)


def augment_strokes(strokes: list[dict], rng: np.random.Generator, A: np.ndarray | None = None,
                    b: np.ndarray | None = None, end_jitter: float = 0.0) -> list[dict]:
    """Stroke records under the affine map (A, b) (random_affine when not given), medians jittered.

    end_jitter: optional random tangential shift of stroke endpoints (simulates Voronoi skeleton end
    variation at flush/sans junctions)."""
    if A is None or b is None:
        A, b = random_affine(rng)
    out = []
    for st in strokes:
        m = st["median"] @ A.T + b + rng.normal(0, 2.0, st["median"].shape)
        if end_jitter > 0 and len(m) >= 2:
            for end, nbr in ((0, 1), (-1, -2)):
                if rng.random() < 0.5:
                    d = m[end] - m[nbr]
                    L = float(np.hypot(*d))
                    if L > 15.0:
                        shift = float(rng.uniform(-min(end_jitter, 0.35 * L), end_jitter))
                        m[end] = m[end] + (d / L) * shift
        bb = st["bbox"].reshape(2, 2)
        corners = np.array([[bb[0, 0], bb[0, 1]], [bb[1, 0], bb[0, 1]], [bb[0, 0], bb[1, 1]], [bb[1, 0], bb[1, 1]]])
        corners = corners @ A.T + b
        out.append(dict(median=m, area=st["area"] * abs(np.linalg.det(A)), bbox=np.r_[corners.min(0), corners.max(0)]))
    return out


def order_inputs(strokes: list[dict], contours, img: np.ndarray | None = None) -> dict:
    """Everything Stage C sees for one glyph: x (S, N_SFEAT), pair (S, S, N_PFEAT), the glyph raster
    img (1, ORDER_IMG, ORDER_IMG) uint8, and probe (S, N_OPROBE, 2) grid_sample coordinates along each median."""
    from .features import img_xy
    from .raster import render_u8

    if img is None:
        img = render_u8(contours, ORDER_IMG)[None]
    probe = np.stack([img_xy(resample(st["median"].astype(float), N_OPROBE)) for st in strokes]).astype(np.float32) \
        if strokes else np.zeros((0, N_OPROBE, 2), np.float32)
    return dict(x=stroke_features(strokes), pair=pair_features(strokes), img=img, probe=probe)


def decode_order(prec_logits: np.ndarray, refine: bool = True) -> np.ndarray:
    """Most likely total order under pairwise precedence probabilities.

    Starts from a soft Borda count, then improves sum_{i before j} log P(i before j) by
    moving single strokes (insertion local search)."""
    P = 1.0 / (1.0 + np.exp(-np.clip(prec_logits, -50, 50)))
    np.fill_diagonal(P, 0.0)
    order = list(np.argsort(-P.sum(1), kind="stable"))
    if not refine or len(order) < 3:
        return np.array(order)
    L = np.log(np.clip(P, 1e-6, 1.0))
    np.fill_diagonal(L, 0.0)
    D = L - L.T  # gain of putting i before j instead of j before i
    n = len(order)
    improved = True
    while improved:
        improved = False
        for a in range(n):
            x = order[a]
            rest = order[:a] + order[a + 1:]
            # score of inserting x at position p relative to inserting at the front:
            # each element placed before x flips its pair from (x, y) to (y, x)
            gains = np.concatenate([[0.0], np.cumsum([-D[x, y] for y in rest])])
            p = int(np.argmax(gains))
            if p != a and gains[p] > gains[a] + 1e-9:
                order = rest[:p] + [x] + rest[p:]
                improved = True
    return np.array(order)


def kendall_tau(pred_order: np.ndarray, gt_rank: np.ndarray) -> float:
    """pred_order: list of stroke ids in predicted order; gt_rank: GT position of each stroke id."""
    r = gt_rank[pred_order]
    n = len(r)
    if n < 2:
        return 1.0
    s = 0
    for i in range(n):
        s += np.sign(r[i + 1:] - r[i]).sum()
    return float(s / (n * (n - 1) / 2))


def _seg_cross(p, q) -> bool:
    """Do polylines p and q properly intersect?"""
    def cr(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    a, b = p[:-1, None], p[1:, None]
    c, d = q[None, :-1], q[None, 1:]
    d1, d2 = cr(b - a, c - a), cr(b - a, d - a)
    d3, d4 = cr(d - c, a - c), cr(d - c, b - c)
    return bool(((d1 * d2 < 0) & (d3 * d4 < 0)).any())


def pair_features(strokes: list[dict]) -> np.ndarray:
    """(S, S, N_PFEAT) relational features between strokes (zero on the diagonal)."""
    S = len(strokes)
    if S == 0:
        return np.zeros((0, 0, N_PFEAT), np.float32)
    meds = np.stack([resample(st["median"].astype(float), 12) for st in strokes])  # (S, 12, 2)
    cen, st_, en_ = meds.mean(1), meds[:, 0], meds[:, -1]
    bb = np.array([st["bbox"] for st in strokes], float)
    x0, y0, x1, y1 = bb.T
    ox = np.maximum(0.0, np.minimum(x1[:, None], x1[None]) - np.maximum(x0[:, None], x0[None]))
    oy = np.maximum(0.0, np.minimum(y1[:, None], y1[None]) - np.maximum(y0[:, None], y0[None]))
    w, h = x1 - x0 + 1, y1 - y0 + 1
    area = w * h
    dmin = np.linalg.norm(meds[:, None, :, None] - meds[None, :, None, :], axis=-1).min((2, 3))
    cross = np.zeros((S, S))
    for i in range(S):
        for j in range(i + 1, S):
            if ox[i, j] > 0.0 and oy[i, j] > 0.0:
                cross[i, j] = cross[j, i] = _seg_cross(strokes[i]["median"], strokes[j]["median"])

    def diff(a, b):
        return (a[:, None] - b[None]) / SC

    out = np.concatenate([
        diff(cen, cen), diff(st_, st_), diff(en_, en_), diff(st_, en_), diff(en_, st_),
        np.stack([dmin / 256.0, ox / np.minimum(w[:, None], w[None]), oy / np.minimum(h[:, None], h[None]),
                  ox * oy / (area[:, None] + area[None] - ox * oy), cross], -1),
    ], -1).astype(np.float32)
    out[np.arange(S), np.arange(S)] = 0.0
    return out


N_PFEAT = 15
