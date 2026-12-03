"""Per-segment features for the cutting model, plus training-time augmentation."""
from __future__ import annotations

import numpy as np

from .raster import render
from .svg_io import HW_BASE, HW_EM, NORM_CX, NORM_CY, NORM_SC, contour_polygon, signed_area

# Bumped whenever glyph_features changes meaning; checkpoints record the version they were trained on.
# 1: original. 2: real inward normal (was the raw left normal), Fourier features on segment ends too.
# 3: computed on the outline wound one fixed way (fonts differ), no segment-kind one-hot (TrueType vs CFF
#    curves), attention buckets for cross-contour distance and for the segment across the stroke.
FEATURE_VERSION = 3

IMG = 256
MASK_RES = 512
CX, CY, SC = NORM_CX, NORM_CY, NORM_SC  # hw -> normalized coords
# relative-position buckets: 0-6 same contour |delta| <= 3, 7-9 same contour farther, 10-13 other contour by
# midpoint distance, 14 the segment across the stroke (hit by the inward thickness ray)
N_BUCKETS = 15
CROSS_DIST = (80.0, 200.0, 400.0)  # hw units
B_OPPOSITE = 14
OPPOSITE_TOL = 12.0  # max distance of the ray's exit point from the segment it hits


def norm_xy(p: np.ndarray) -> np.ndarray:
    return np.stack([(p[..., 0] - CX) / SC, (p[..., 1] - CY) / SC], -1)


def img_xy(p: np.ndarray) -> np.ndarray:
    """hw -> grid_sample coords in [-1, 1] (x right, y down)."""
    h = HW_EM / 2
    return np.stack([p[..., 0] / h - 1.0, (HW_BASE - p[..., 1]) / h - 1.0], -1)


# ---------------------------------------------------------------- augmentation
def augment(contours, labels: np.ndarray, rng: np.random.Generator):
    """Random affine + random curve subdivision. Returns (contours, labels)."""
    ang = np.radians(rng.uniform(-8, 8))
    sx, sy = rng.uniform(0.8, 1.2, 2)
    sh = rng.uniform(-0.15, 0.15)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    A = R @ np.array([[sx, sh], [0, sy]])
    c = np.array([CX, CY])
    b = c - A @ c + rng.uniform(-40, 40, 2)
    out, lab_out, off = [], [], 0
    p_split = rng.choice([0.0, 0.1, 0.25, 0.5])
    for cont in contours:
        new = []
        for s in cont:
            t = s.transformed(A, b)
            if p_split and rng.random() < p_split and t.length() > 12:
                a1, a2 = t.split(rng.uniform(0.35, 0.65))
                new += [a1, a2]
                lab_out += [labels[off], labels[off]]
            else:
                new.append(t)
                lab_out.append(labels[off])
            off += 1
        # random rotation of the contour start (keeps labels aligned)
        k = int(rng.integers(len(new)))
        n0 = len(lab_out) - len(new)
        seg_l = lab_out[n0:]
        out.append(new[k:] + new[:k])
        lab_out[n0:] = seg_l[k:] + seg_l[:k]
    return out, np.array(lab_out)


# ---------------------------------------------------------------- features
def _lookup(mask: np.ndarray, p_hw: np.ndarray) -> np.ndarray:
    s = MASK_RES / HW_EM
    x = np.clip((p_hw[..., 0] * s).astype(int), 0, MASK_RES - 1)
    y = np.clip(((HW_BASE - p_hw[..., 1]) * s).astype(int), 0, MASK_RES - 1)
    return mask[y, x]


def _thickness(mask, pts, normals, max_d=420.0, step=4.0, auto_inward=True):
    """Distance from boundary points along a direction until leaving the glyph.

    With auto_inward the direction is flipped to point into the glyph."""
    if auto_inward:
        inside = _lookup(mask, pts + 4 * normals) >= _lookup(mask, pts - 4 * normals)
        n = np.where(inside[:, None], normals, -normals)
    else:
        n = normals
    ts = np.arange(step, max_d + step, step)
    ray = pts[:, None, :] + ts[None, :, None] * n[:, None, :]
    occ = _lookup(mask, ray) > 0.5
    occ[:, 0] = True  # we start on the boundary
    out = np.argmin(occ, axis=1).astype(float)
    out[occ.all(1)] = len(ts)
    return out * step / HW_EM, n


def winding_sign(contours) -> int:
    """Sign of the signed area of the largest contour (+1: counter-clockwise in hw, y up)."""
    areas = [signed_area(contour_polygon(c, 4.0)) for c in contours]
    return 1 if areas[int(np.argmax(np.abs(areas)))] >= 0 else -1


def glyph_features(contours) -> dict:
    """Compute model inputs for one glyph (contours already in hw coords).

    The features are computed on the outline wound counter-clockwise (fonts wind their contours either
    way; TrueType and CFF disagree), so a glyph and its reversed copy give the model the same input. The
    rows stay in the order of the given segments; "nxt" is the next segment in the canonical direction,
    and token i's cut output means a cut between segments i and nxt[i]. cut_to_original turns that into
    "cut after segment k" of the given outline, as the decoder expects.
    """
    flat_nxt = _contour_next(contours)
    if winding_sign(contours) >= 0:
        f = _features(contours)
        f["cut_src"] = np.arange(len(flat_nxt))
        return f
    rev = [[s.reversed() for s in c[::-1]] for c in contours]
    f = _features(rev)
    # perm[j]: original index of canonical segment j (contour-local j <-> n - 1 - j); pos is its inverse
    perm = np.concatenate([off + len(c) - 1 - np.arange(len(c))
                           for c, off in zip(contours, np.cumsum([0] + [len(c) for c in contours])[:-1])])
    pos = np.argsort(perm)
    f.update(feat=f["feat"][pos], probe=f["probe"][pos], bucket=f["bucket"][np.ix_(pos, pos)],
             nxt=perm[f["nxt"][pos]], prv=perm[f["prv"][pos]])
    # the boundary after original segment k (k -> flat_nxt[k]) is token flat_nxt[k]'s cut (its canonical next is k)
    f["cut_src"] = flat_nxt
    return f


def cut_to_original(cut_p: np.ndarray, f: dict) -> np.ndarray:
    """Model cut outputs (per token, canonical direction) -> cut after each segment of the given outline."""
    return np.asarray(cut_p)[f["cut_src"]]


def _contour_next(contours) -> np.ndarray:
    offs = np.cumsum([0] + [len(c) for c in contours])[:-1]
    return np.concatenate([off + (np.arange(len(c)) + 1) % len(c) for c, off in zip(contours, offs)])


def _opposite(segs, mid, inward, th_mid) -> np.ndarray:
    """Per segment, the segment its inward thickness ray leaves the glyph through (-1: none / too far)."""
    from scipy.spatial import cKDTree

    pts = np.concatenate([s.sample(9) for s in segs])
    owner = np.repeat(np.arange(len(segs)), 9)
    hit = mid + inward * (th_mid * HW_EM)[:, None]
    d, k = cKDTree(pts).query(hit)
    opp = owner[k]
    exited = th_mid * HW_EM < 420.0 - 1e-6  # _thickness max_d: the ray never left the glyph
    return np.where(exited & (d <= OPPOSITE_TOL) & (opp != np.arange(len(segs))), opp, -1)


def _features(contours) -> dict:
    segs = [s for c in contours for s in c]
    N = len(segs)
    cid = np.concatenate([np.full(len(c), i) for i, c in enumerate(contours)])
    idx = np.concatenate([np.arange(len(c)) for c in contours])
    clen = np.concatenate([np.full(len(c), len(c)) for c in contours])
    offs = np.cumsum([0] + [len(c) for c in contours])[:-1]
    nxt = offs[cid] + (idx + 1) % clen
    prv = offs[cid] + (idx - 1) % clen

    cub = np.stack([s.cubic() for s in segs])  # (N, 4, 2)
    s5 = np.stack([s.sample(5) for s in segs])  # (N, 5, 2): t = 0, .25, .5, .75, 1
    mid = s5[:, 2]
    lens = np.array([s.length() for s in segs])
    t0 = np.stack([s.tangent_start() for s in segs])
    t1 = np.stack([s.tangent_end() for s in segs])

    # turning at the start vertex (prev end -> this start) and at the end vertex
    def turn(a, b):
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        dot = (a * b).sum(1)
        return np.stack([cross, dot], 1)

    turn_s = turn(t1[prv], t0)
    turn_e = turn(t1, t0[nxt])

    # contour-level
    polys = [contour_polygon(c, 4.0) for c in contours]
    areas = np.array([signed_area(p) for p in polys])
    outer_sign = np.sign(areas[np.argmax(np.abs(areas))]) or 1.0
    hole = (np.sign(areas) != outer_sign).astype(float)[cid]
    carea = np.log1p(np.abs(areas))[cid] / 14.0
    perim = np.array([lens[o:o + len(c)].sum() for c, o in zip(contours, offs)])
    # arclength position of each segment start along its contour, as a fraction of the perimeter
    start = np.cumsum(lens) - lens  # arclength from the first contour's start
    cum = (start - np.repeat(start[offs], clen[offs])) / np.maximum(perim, 1e-6)[cid]
    per = perim[cid] / 4096.0

    # thickness probes from the raster
    mask = render(contours, MASK_RES)
    nrm_mid = s5[:, 3] - s5[:, 1]
    nrm_mid = nrm_mid / (np.linalg.norm(nrm_mid, axis=1, keepdims=True) + 1e-9)
    nrm_mid = np.stack([-nrm_mid[:, 1], nrm_mid[:, 0]], 1)
    th_mid, inward = _thickness(mask, mid, nrm_mid)
    # at the start vertex: probe along the bisector of the two inward normals
    n_prev = np.stack([-t1[prv][:, 1], t1[prv][:, 0]], 1)
    n_this = np.stack([-t0[:, 1], t0[:, 0]], 1)
    sgn = np.sign((inward * nrm_mid).sum(1))[:, None]
    bis = (n_prev + n_this) * sgn
    bis = bis / (np.linalg.norm(bis, axis=1, keepdims=True) + 1e-9)
    th_vtx, _ = _thickness(mask, cub[:, 0], bis)
    # tangential probes from the start vertex (does the glyph continue straight on?)
    th_fwd, _ = _thickness(mask, cub[:, 0], t1[prv], auto_inward=False)
    th_bwd, _ = _thickness(mask, cub[:, 0], -t0, auto_inward=False)

    f = np.concatenate(
        [
            norm_xy(cub).reshape(N, 8),
            norm_xy(mid),
            (lens / 1024.0)[:, None],
            np.log(lens + 1.0)[:, None] / 7.0,
            t0, t1, turn_s, turn_e,
            hole[:, None], carea[:, None], per[:, None], (clen / 100.0)[:, None],
            np.stack([np.sin(2 * np.pi * cum), np.cos(2 * np.pi * cum)], 1),
            th_mid[:, None], th_vtx[:, None], th_fwd[:, None], th_bwd[:, None],
            inward,  # normal at the midpoint, pointing into the glyph (orientation-free)
        ],
        1,
    ).astype(np.float32)

    # relative position buckets
    same = cid[:, None] == cid[None, :]
    delta = (idx[None, :] - idx[:, None]) % clen[:, None]
    delta = np.where(delta > clen[:, None] / 2, delta - clen[:, None], delta)
    ad = np.abs(delta)
    b = np.where(ad <= 3, delta + 3, np.where(ad <= 6, 7, np.where(ad <= 12, 8, 9)))
    dist = np.linalg.norm(mid[:, None] - mid[None], axis=-1)
    cross = 10 + np.searchsorted(np.array(CROSS_DIST), dist)
    bucket = np.where(same, b, cross)
    opp = _opposite(segs, mid, inward, th_mid)
    i = np.nonzero(opp >= 0)[0]
    o = np.zeros((N, N), bool)
    o[i, opp[i]] = True
    o |= o.T
    bucket = np.where(o & ~(same & (ad <= 3)), B_OPPOSITE, bucket).astype(np.int8)

    img = render(contours, IMG)
    probe = img_xy(np.stack([cub[:, 0], mid, cub[:, 3], mid + inward * th_mid[:, None] * 512.0], 1)).astype(np.float32)
    return dict(feat=f, bucket=bucket, img=img[None].astype(np.float32), probe=probe, nxt=nxt, prv=prv)


N_FEAT = 32


def targets(contours, labels: np.ndarray, nxt: np.ndarray) -> dict:
    lab = np.asarray(labels)
    valid = lab >= 0
    cut = (lab != lab[nxt]).astype(np.float32)
    cut_mask = (valid & valid[nxt]).astype(np.float32)
    return dict(lab=lab.astype(np.int64), cut=cut, cut_mask=cut_mask)
