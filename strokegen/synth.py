"""Synthetic glyphs with exact stroke labels, in font styles the training fonts do not have.

Every training record has GT medians. Drawing each median with a pen (a constant-width buffer, optionally
thinner when horizontal, as in Song/Ming faces) and taking the union of the strokes gives a sans- or
serif-like glyph outline. Each edge of that outline lies on the boundary of exactly one stroke's own
shape, which is its label; the parts of a stroke's boundary inside the union are what the stroke's
bridges close. Order and direction come with the medians.

The current model, trained on Kai fonts, fails on these glyphs the same way it fails on Noto Sans CJK
(the 口 component left uncut), so they serve both as training data and as an out-of-distribution benchmark.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry.polygon import orient

from .medians import rdp
from .svg_io import Seg, segs_to_path

MAX_SEGS = 380  # CutDataset drops glyphs above 400 segments


def random_style(rng: np.random.Generator, snap: bool = False, clean_sans: bool = False) -> dict:
    """Pen and outline parameters for one synthetic glyph.

    snap: also draw a junction-snapping probability (see synth_glyph). Off by default so the random stream,
    and with it the synth_records benchmark, stays what it was before snapping existed.
    clean_sans: mix in clean geometric sans outlines (simplified medians, mitre joins, flush snapped
    corners, merged collinear edges) whose segment count & length distribution match Noto Sans CJK."""
    if clean_sans and rng.random() < 0.35:
        return dict(
            width=float(rng.uniform(45, 105)),
            contrast=0.0 if rng.random() < 0.8 else float(rng.uniform(0.1, 0.35)),
            cap=str(rng.choice(["flat", "flat", "square"])),
            join="mitre",
            quad_segs=2,
            smooth=0,
            jitter=float(rng.uniform(0.0, 0.3)),
            simplify=float(rng.uniform(3.5, 8.0)),
            snap=float(rng.uniform(0.7, 1.0)) if snap else 0.0,
            med_simplify=float(rng.uniform(14.0, 32.0)),
            merge_collinear=float(rng.uniform(4.0, 8.0)),
        )
    style = dict(
        width=float(rng.uniform(45, 115)),
        contrast=0.0 if rng.random() < 0.6 else float(rng.uniform(0.3, 0.6)),
        cap=str(rng.choice(["flat", "square", "round"])),
        join=str(rng.choice(["mitre", "round"])),
        smooth=int(rng.integers(0, 3)),
        jitter=2.0,
        simplify=float(rng.uniform(0.3, 2.5)),
        snap=0.0,
    )
    if snap and rng.random() < 0.6:
        style["snap"] = float(rng.uniform(0.5, 1.0))
    return style


def _ray_hit(p: np.ndarray, u: np.ndarray, line: np.ndarray, reach: float) -> float | None:
    """Signed distance t (|t| <= reach) along p + t u to the nearest crossing of polyline `line`, or None."""
    a, b = line[:-1], line[1:]
    d = b - a
    den = u[0] * d[:, 1] - u[1] * d[:, 0]
    ok = np.abs(den) > 1e-9
    if not ok.any():
        return None
    w = a - p
    t = (w[:, 0] * d[:, 1] - w[:, 1] * d[:, 0]) / np.where(ok, den, 1)
    sp = (w[:, 0] * u[1] - w[:, 1] * u[0]) / np.where(ok, den, 1)
    hit = ok & (sp >= 0) & (sp <= 1) & (np.abs(t) <= reach)
    return float(t[hit][np.argmin(np.abs(t[hit]))]) if hit.any() else None


def _snap_ends(meds: list[np.ndarray], widths: list[float], prob: float, rng: np.random.Generator) -> None:
    """Move stroke ends onto nearby strokes, in place: the end lands on the other stroke's centre line (a
    T-junction whose end is hidden) or on its far edge (a flush corner, as sans fonts draw 口). Kai skeletons
    overlap or overshoot at junctions, so without this the synthetic glyphs never show flush junctions."""
    for k, m in enumerate(meds):
        for end in (0, -1):
            if rng.random() >= prob:
                continue
            p, q = m[end], m[1] if end == 0 else m[-2]
            u = p - q
            L = np.hypot(*u)
            if L < 1e-6:
                continue
            u = u / L
            best = None
            for j, o in enumerate(meds):
                if j == k:
                    continue
                t = _ray_hit(p, u, o, max(widths[k], widths[j]))
                if t is not None and (best is None or abs(t) < abs(best[0])):
                    best = (t, j)
            if best is None:
                continue
            t, j = best
            t += widths[j] / 2 if rng.random() < 0.5 else 0.0  # far edge or centre line
            if t < 0 and L + t < 0.5 * widths[k]:  # would eat the stroke's own last piece
                continue
            m[end] = np.round(p + t * u)


def _chaikin(m: np.ndarray, iters: int) -> np.ndarray:
    for _ in range(iters):
        if len(m) < 3:
            break
        q = 0.75 * m[:-1] + 0.25 * m[1:]
        r = 0.25 * m[:-1] + 0.75 * m[1:]
        mid = np.stack([q, r], 1).reshape(-1, 2)
        m = np.vstack([m[:1], mid[1:-1], m[-1:]])
    return m


def _ring_segs(ring) -> list[Seg]:
    xy = np.asarray(ring.coords)[:-1]
    return [Seg("L", np.stack([xy[i], xy[(i + 1) % len(xy)]])) for i in range(len(xy))]


def _loops(poly) -> list[list[Seg]]:
    out = []
    for part in shapely.get_parts(poly):
        if part.geom_type != "Polygon" or part.is_empty:
            continue
        part = orient(part, 1.0)
        out += [_ring_segs(r) for r in [part.exterior, *part.interiors] if len(r.coords) >= 4]
    return out


def _merge_collinear(contours: list[list[Seg]], lab: np.ndarray, max_angle_deg: float = 4.0):
    """Merge consecutive same-label line segments that are nearly collinear (keeps >= 3 segs/contour)."""
    cos_thr = float(np.cos(np.radians(max_angle_deg)))
    out_c: list[list[Seg]] = []
    out_l: list[int] = []
    off = 0
    for c in contours:
        n = len(c)
        segs = list(c)
        clab = lab[off:off + n].tolist()
        off += n
        changed = True
        while changed and len(segs) > 3:
            changed = False
            i = 0
            while i < len(segs) and len(segs) > 3:
                j = (i + 1) % len(segs)
                a, b = segs[i], segs[j]
                if clab[i] == clab[j] and a.kind == "L" and b.kind == "L":
                    va = a.p1 - a.p0
                    vb = b.p1 - b.p0
                    la, lb = float(np.hypot(*va)), float(np.hypot(*vb))
                    if la > 1e-6 and lb > 1e-6 and float(np.dot(va, vb)) / (la * lb) >= cos_thr:
                        merged = Seg("L", np.stack([a.p0, b.p1]))
                        if j > i:
                            segs[i:j + 1] = [merged]
                            clab[i:j + 1] = [clab[i]]
                        else:  # wrap-around merge of last segment with first
                            segs[0] = merged
                            segs.pop()
                            clab.pop()
                        changed = True
                        continue
                i += 1
        out_c.append(segs)
        out_l.extend(clab)
    return out_c, np.array(out_l, dtype=np.int64)


def synth_glyph(medians, style: dict, rng: np.random.Generator | None = None):
    """(contours, seg_stroke, stroke_loops, medians_used) for GT medians drawn in `style`, or None.

    rng drives the median jitter (none without it). seg_stroke is -1 for an edge that lies on no stroke's
    boundary (only possible after simplification).
    """
    meds, widths, polys = [], [], []
    med_simp = float(style.get("med_simplify", 0.0))
    for m in medians:
        m = np.asarray(m, float)
        if len(m) < 2:
            return None
        if med_simp > 0 and len(m) >= 3:
            m = rdp(m, med_simp)
        m = _chaikin(m, style["smooth"])
        if rng is not None and style["jitter"] > 0:
            m = m + rng.normal(0, style["jitter"], m.shape)
        m = np.round(m)
        d = m[-1] - m[0]
        horiz = abs(d[0]) / (np.hypot(*d) + 1e-9)
        meds.append(m)
        widths.append(style["width"] * (1 - style["contrast"] * horiz**4))
    if rng is not None and style.get("snap", 0.0) > 0:
        _snap_ends(meds, widths, style["snap"], rng)
    for m, w in zip(meds, widths):
        if np.hypot(*np.diff(m, axis=0).T).sum() < 5:
            return None
        p = LineString(m).buffer(w / 2, quad_segs=int(style.get("quad_segs", 4)),
                                 cap_style=style["cap"], join_style=style["join"], mitre_limit=3.0)
        if p.is_empty:
            return None
        polys.append(p)
    if not polys:
        return None
    union = shapely.union_all(polys).simplify(style["simplify"])
    contours = _loops(union)
    n = sum(len(c) for c in contours)
    if not contours or n > MAX_SEGS:
        return None
    segs = [s for c in contours for s in c]
    mids = shapely.points([(s.p0 + s.p1) / 2 for s in segs])
    d = np.stack([shapely.distance(mids, p.boundary) for p in polys], 1)
    lab = d.argmin(1)
    lab[d.min(1) > style["simplify"] + 1.5] = -1
    if len(np.unique(lab[lab >= 0])) != len(polys):  # a stroke hidden inside the others
        return None
    merge_deg = float(style.get("merge_collinear", 0.0))
    if merge_deg > 0:
        contours, lab = _merge_collinear(contours, lab, max_angle_deg=merge_deg)
    stroke_loops = [_loops(p) for p in polys]
    return contours, lab.astype(np.int64), stroke_loops, meds


def synth_record(rec: dict, seed: int, style: dict | None = None, snap: bool = False,
                 clean_sans: bool = False) -> dict | None:
    """A build_dataset-shaped record for rec's medians in a random style (deterministic per seed)."""
    from .build_dataset import outline_hash

    rng = np.random.default_rng(seed)
    style = style or random_style(rng, snap=snap, clean_sans=clean_sans)
    g = synth_glyph(rec["medians"], style, rng)
    if g is None:
        return None
    contours, lab, loops, meds = g
    return dict(
        char=rec["char"], font="synth", style=style, contours=contours, seg_stroke=lab,
        medians=[m.astype(float) for m in meds],
        strokes_gt=[" ".join(segs_to_path(loop) for loop in ls) for ls in loops],
        stroke_loops=loops, exact=True, hash=outline_hash(contours),
    )


def synth_records(recs: list[dict], seed: int = 0, snap: bool = False, clean_sans: bool = False) -> list[dict]:
    """One synthetic record per input record that can be drawn; seeded by position, so stable across runs."""
    out = []
    for i, r in enumerate(recs):
        s = synth_record(r, seed * 1_000_003 + i, snap=snap, clean_sans=clean_sans)
        if s is not None:
            out.append(s)
    return out
