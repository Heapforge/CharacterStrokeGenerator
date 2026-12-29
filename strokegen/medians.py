"""Stroke medians from stroke outlines (no learning).

Voronoi skeleton of the densely sampled outline -> longest path through the skeleton ->
ends extended toward the stroke tips -> Ramer-Douglas-Peucker simplification.
The result is unoriented; the order model decides which end is the start.
"""
from __future__ import annotations

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import Voronoi
from shapely.geometry import LineString, Polygon
from shapely.validation import make_valid

from .svg_io import Seg, contour_polygon, signed_area

SAMPLE_STEP = 6.0
RDP_EPS = 3.0
SPUR_FRAC = 0.3  # trim path ends whose clearance < SPUR_FRAC * median clearance (corner spurs)
TIP_FRAC = 0.0  # extension toward the tip (fraction of gap); GT medians stop at the skeleton end


def _winding(x: float, y: float, rings: list[np.ndarray]) -> int:
    """Winding number of the point (x, y) with respect to closed polylines."""
    w = 0
    for a in rings:
        b = np.roll(a, -1, 0)
        cross = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])
        w += int(((a[:, 1] <= y) & (b[:, 1] > y) & (cross > 0)).sum())
        w -= int(((a[:, 1] > y) & (b[:, 1] <= y) & (cross < 0)).sum())
    return w


def stroke_geometry(loops: list[list[Seg]], tol: float = 2.0):
    """The area a stroke covers, its loops filled together with nonzero winding.

    That is how hanzi-writer and raster.render fill a stroke, so a loop wound against the
    outer one (the counter of 口-like or O-like strokes) stays a hole. Returns a shapely
    geometry (possibly a MultiPolygon), or None for a stroke without area.
    """
    rings = [p for p in (contour_polygon(loop, tol) for loop in loops if loop) if len(p) >= 3]
    if not rings:
        return None
    if len(rings) == 1:
        g = make_valid(Polygon(rings[0]))
    else:
        g = None
        if len(rings) == 2:
            a0, a1 = signed_area(rings[0]), signed_area(rings[1])
            if a0 * a1 < 0:  # opposite winding: common single-counter fast path
                r_out, r_in = (rings[0], rings[1]) if abs(a0) >= abs(a1) else (rings[1], rings[0])
                p_out, p_in = Polygon(r_out), Polygon(r_in)
                if p_out.is_valid and p_in.is_valid and p_out.contains_properly(p_in):
                    g = Polygon(r_out, [r_in])
        if g is None:
            # node all loops against each other, then keep the faces with nonzero winding
            lines = shapely.union_all([shapely.LinearRing(r) for r in rings])
            faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
            keep = [f for f in faces if f.area > 1e-9 and _winding(*f.representative_point().coords[0], rings) != 0]
            if not keep:
                return None
            g = shapely.union_all(keep)
    return g if not g.is_empty else None


def polygon_parts(g) -> list[Polygon]:
    if g is None:
        return []
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]


def stroke_polygon(loops: list[list[Seg]]):
    """Largest polygon of stroke_geometry (with its counters as interiors), or None."""
    polys = polygon_parts(stroke_geometry(loops))
    if not polys:
        return None
    g = max(polys, key=lambda p: p.area)
    return g if g.area > 1 else None


def _boundary_samples(poly: Polygon, step: float) -> np.ndarray:
    pts = []
    for ring in [poly.exterior, *poly.interiors]:
        seg = shapely.segmentize(ring, step)
        pts.append(np.asarray(seg.coords)[:-1])
    return np.concatenate(pts)


def _skeleton_graph_compact(poly: Polygon, step: float = SAMPLE_STEP):
    """Compacted Voronoi skeleton: (V, G_upper_csr, site_pts), or None.

    V contains only inside vertices that participate in at least one skeleton edge, G is an upper-
    triangular CSR adjacency matrix (use with directed=False), and site_pts[v] is one generating
    boundary sample point equidistant to V[v] (so norm(V[v] - site_pts[v]) is v's exact clearance)."""
    pts = _boundary_samples(poly, step)
    if len(pts) < 4:
        return None
    vor = Voronoi(pts + np.random.default_rng(0).normal(0, 1e-3, pts.shape))
    V = vor.vertices
    inside = shapely.contains_xy(poly, V[:, 0], V[:, 1])
    rv = np.asarray(vor.ridge_vertices)
    ok = (rv >= 0).all(1)
    rv = rv[ok]
    rp = np.asarray(vor.ridge_points)[ok]
    keep = inside[rv[:, 0]] & inside[rv[:, 1]]
    E = rv[keep]
    if len(E) == 0:
        return None
    rp_keep = rp[keep]
    used, inv = np.unique(E, return_inverse=True)
    Ec = inv.reshape(-1, 2)
    Vc = V[used]
    m = len(used)
    site_idx = np.empty(m, dtype=np.int64)
    site_idx[Ec[:, 0]] = rp_keep[:, 0]
    site_idx[Ec[:, 1]] = rp_keep[:, 0]
    w = np.linalg.norm(Vc[Ec[:, 0]] - Vc[Ec[:, 1]], axis=1) + 1e-6
    G = coo_matrix((w, (Ec[:, 0], Ec[:, 1])), shape=(m, m)).tocsr()
    return Vc, G, pts[site_idx]


def skeleton_graph(poly: Polygon, step: float = SAMPLE_STEP):
    """Voronoi skeleton of a polygon (counters respected).

    Returns (V, G, used): vertex coordinates, symmetric CSR graph weighted by edge length, and
    the indices of vertices that lie on a skeleton edge; or None when there is no skeleton.
    """
    sk = _skeleton_graph_compact(poly, step)
    if sk is None:
        return None
    Vc, Gu, _ = sk
    G = Gu + Gu.T
    return Vc, G.tocsr(), np.arange(len(Vc), dtype=np.int64)


def _ring_cycle(poly: Polygon, V: np.ndarray, G, nodes: np.ndarray, site_pts: np.ndarray) -> np.ndarray | None:
    """For a pure single-hole ring (O / 0 / ө without long tails), trace its closed midline cycle
    counter-clockwise starting from the topmost vertex; return None for tailed or non-ring shapes."""
    if len(poly.interiors) != 1 or len(nodes) < 6:
        return None
    sym = (G + G.T).tocsr()
    node_set = set(nodes.tolist())
    adj: dict[int, set[int]] = {}
    for u in node_set:
        nbrs = sym.indices[sym.indptr[u]:sym.indptr[u + 1]]
        adj[u] = {int(v) for v in nbrs if int(v) in node_set and int(v) != u}
    # Iteratively prune degree-1 leaves to obtain the 2-core (cycle).
    core = set(node_set)
    leaves = [u for u in core if len(adj[u]) <= 1]
    pruned = 0
    while leaves:
        u = leaves.pop()
        if u not in core:
            continue
        core.remove(u)
        pruned += 1
        for v in adj[u]:
            if v in core:
                adj[v].discard(u)
                if len(adj[v]) <= 1:
                    leaves.append(v)
    if len(core) < 6 or any(len(adj[u]) != 2 for u in core):
        return None
    # Trace the unique simple cycle in the 2-core.
    start = next(iter(core))
    cyc = [start]
    prev, cur = -1, start
    while True:
        nxts = [v for v in adj[cur] if v != prev]
        if not nxts:
            return None
        nxt = nxts[0]
        if nxt == start:
            break
        cyc.append(nxt)
        prev, cur = cur, nxt
        if len(cyc) > len(core):
            return None
    if len(cyc) != len(core):
        return None
    pts = V[np.array(cyc, dtype=np.int64)]
    # Must enclose the interior hole.
    hole_pt = Polygon(poly.interiors[0]).representative_point().coords[0]
    if _winding(hole_pt[0], hole_pt[1], [pts]) == 0:
        return None
    # Reject tailed rings (b, d, p, q, a, 6, 9): check max distance from any pruned node to the cycle.
    if pruned:
        core_arr = np.array(cyc, dtype=np.int64)
        half_w = float(np.median(np.linalg.norm(V[core_arr] - site_pts[core_arr], axis=1)))
        d_core = dijkstra(G, directed=False, indices=core_arr, min_only=True)
        pruned_nodes = np.array(list(node_set - core), dtype=np.int64)
        if float(np.max(d_core[pruned_nodes])) > max(2.2 * half_w, 45.0):
            return None
    # Orient counter-clockwise (hw y-up -> signed_area > 0) and start at the topmost vertex.
    if signed_area(pts) < 0:
        pts = pts[::-1]
    top = int(np.argmax(pts[:, 1]))
    pts = np.roll(pts, -top, axis=0)
    return np.vstack([pts, pts[:1]])


def _skeleton_path_with_clearance(poly: Polygon,
                                  step: float = SAMPLE_STEP) -> tuple[np.ndarray, np.ndarray, bool] | None:
    sk = _skeleton_graph_compact(poly, step)
    if sk is None:
        return None
    V, G, site_pts = sk
    n_comp, comp = connected_components(G, directed=False)
    if n_comp > 1:
        big = int(np.bincount(comp).argmax())
        nodes = np.nonzero(comp == big)[0]
    else:
        nodes = np.arange(len(V))
    ring = _ring_cycle(poly, V, G, nodes, site_pts)
    if ring is not None:
        return ring, np.ones(len(ring), dtype=np.float64), True
    # tree diameter by double sweep
    d0 = dijkstra(G, directed=False, indices=int(nodes[0]))
    a = int(nodes[int(np.argmax(np.where(np.isfinite(d0[nodes]), d0[nodes], -1)))])
    da, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
    b = int(nodes[int(np.argmax(np.where(np.isfinite(da[nodes]), da[nodes], -1)))])
    path_idx = [b]
    while path_idx[-1] != a and pred[path_idx[-1]] >= 0:
        path_idx.append(int(pred[path_idx[-1]]))
    idx = np.array(path_idx[::-1], dtype=np.int64)
    path = V[idx]
    clearance = np.linalg.norm(path - site_pts[idx], axis=1)
    return path, clearance, False


def skeleton_path(poly: Polygon, step: float = SAMPLE_STEP) -> np.ndarray | None:
    res = _skeleton_path_with_clearance(poly, step)
    return None if res is None else res[0]


def _extend(path: np.ndarray, poly: Polygon, frac: float) -> np.ndarray:
    """Push both ends toward the outline along the local end direction."""
    out = path.copy()
    for end in (0, -1):
        seq = path if end == 0 else path[::-1]  # seq[0] is the end being extended
        p = seq[0]
        # end direction: from a point ~25 units along the path toward the end
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seq, axis=0), axis=1))]
        q_idx = min(int(np.searchsorted(dist, min(25.0, dist[-1] * 0.3))), len(seq) - 1)
        d = p - seq[q_idx]
        L = np.hypot(*d)
        if L < 1e-6:
            continue
        d /= L
        ray = LineString([p, p + d * 400])
        hit = ray.intersection(poly.exterior)
        if hit.is_empty:
            continue
        hits = shapely.get_coordinates(hit)
        gap = float(np.linalg.norm(hits - p, axis=1).min())
        out[end] = p + d * gap * frac
    return out


def trim_spurs(path: np.ndarray, poly: Polygon, frac: float = SPUR_FRAC,
               clearance: np.ndarray | None = None) -> np.ndarray:
    """Drop the skeleton's end branches into sharp outline corners (low clearance)."""
    c = shapely.distance(shapely.points(path), poly.boundary) if clearance is None else clearance
    keep = np.where(c >= frac * np.median(c))[0]
    if len(keep) < 2:
        return path
    return path[keep[0]:keep[-1] + 1]


def rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    if np.hypot(*(pts[-1] - pts[0])) > 1e-6:
        return np.asarray(shapely.simplify(LineString(pts), eps, preserve_topology=False).coords)
    a, b = pts[0], pts[-1]
    d = np.linalg.norm(pts - a, axis=1)
    i = int(np.argmax(d))
    if d[i] > eps:
        left = rdp(pts[: i + 1], eps)
        return np.vstack([left[:-1], rdp(pts[i:], eps)])
    return np.vstack([a, b])


def stroke_median(loops: list[list[Seg]], eps: float = RDP_EPS, tip_frac: float = TIP_FRAC,
                  poly: Polygon | None = None) -> np.ndarray:
    """Unoriented median polyline (k, 2) in hw coords, rounded to integers.

    poly: stroke_polygon(loops), when the caller already has it.
    """
    if poly is None:
        poly = stroke_polygon(loops)
    if poly is None:
        pts = np.concatenate([s.pts for loop in loops for s in loop])
        c = pts.mean(0)
        return np.round(np.stack([c - 1, c + 1]))
    res = _skeleton_path_with_clearance(poly)
    if res is None or len(res[0]) < 2:
        c = np.array(poly.centroid.coords[0])
        return np.round(np.stack([c - 1, c + 1]))
    path, clearance, is_ring = res
    if not is_ring:
        path = trim_spurs(path, poly, clearance=clearance)
        if tip_frac > 0:
            path = _extend(path, poly, tip_frac)
    return np.round(rdp(path, eps))


def resample(poly: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    if cum[-1] < 1e-9:
        return np.repeat(poly[:1], n, 0)
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, poly[:, 0]), np.interp(t, cum, poly[:, 1])], 1)


def median_distance(a: np.ndarray, b: np.ndarray, n: int = 32) -> float:
    """Mean distance between two polylines resampled by arclength (same orientation)."""
    return float(np.linalg.norm(resample(a, n) - resample(b, n), axis=1).mean())
