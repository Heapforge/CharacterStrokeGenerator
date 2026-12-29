"""Out-of-distribution benchmark: how the model does on font styles it was not trained on.

usage: python -m strokegen.eval_ood [--n 500] [--out NAME] [--fonts noto-sans-cjk-sc,noto-serif-cjk-sc]

1. Synthetic: test-split medians drawn as sans/Song-like glyphs (strokegen.synth), scored exactly like
   strokegen.evaluate (the labels are exact); "synthetic_flush" adds junction snapping (flush T/L joints).
2. Cross-font: CJK characters of the test and val splits, taken from other fonts that have no labels.
   A character has the same strokes in every font, so the prediction is compared with the labelled
   glyph's medians: stroke count, and "structure" (every stroke matches a GT stroke after normalizing
   both glyphs' median bounding boxes per axis, Hungarian match, mean distance < STRUCT_TOL of the
   box). This is a lower bound: real design differences between fonts also fail it. "+order/dir" also
   requires the matched strokes in GT order and direction.
Writes outputs/eval_ood[_NAME].json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import load_split
from .evaluate import evaluate
from .medians import median_distance
from .paths import GLYPHS, OUTPUTS
from .predict import StrokeGenerator
from .svg_io import load_svg_glyph
from .synth import synth_records

STRUCT_TOL = 0.12
CROSS_FONTS = ("noto-sans-cjk-sc", "noto-serif-cjk-sc")


def _is_cjk(ch: str) -> bool:
    return len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF


def _norm(ms: list[np.ndarray]) -> list[np.ndarray]:
    p = np.concatenate(ms)
    lo, hi = p.min(0), p.max(0)
    span = np.maximum(hi - lo, 0.25 * (hi - lo).max())
    return [(m - (lo + hi) / 2) / np.maximum(span, 1.0) for m in ms]


def structure(pred_meds, gt_meds, tol: float = STRUCT_TOL) -> tuple[bool, bool]:
    """(strokes match, strokes match in GT order and direction) between two glyphs' medians."""
    if len(pred_meds) != len(gt_meds) or not len(pred_meds):
        return False, False
    a = _norm([np.asarray(m, float) for m in pred_meds])
    b = _norm([np.asarray(m, float) for m in gt_meds])
    cost = np.array([[min(median_distance(x, y), median_distance(x[::-1], y)) for y in b] for x in a])
    r, c = linear_sum_assignment(cost)
    ok = bool(cost[r, c].max() < tol)
    full = ok and bool((c == np.arange(len(c))).all()) and all(
        median_distance(a[i], b[j]) <= median_distance(a[i][::-1], b[j]) for i, j in zip(r, c))
    return ok, full


def cross_font(gen: StrokeGenerator, recs: list[dict], font: str, workers: int | None) -> dict:
    items = []
    for r in recs:
        p = os.path.join(GLYPHS, font, f"{r['char']}.svg")
        if r["font"] == font or not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            c = load_svg_glyph(f.read())
        if c:
            items.append((r, c))
    preds = gen.predict_contours_batch([c for _, c in items], workers=workers)
    count = struct = full = 0
    for (r, _), res in zip(items, preds):
        count += len(res["medians"]) == len(r["medians"])
        s, f = structure(res["medians"], r["medians"])
        struct += s
        full += f
    n = max(1, len(items))
    return dict(glyphs=len(items), stroke_count_match=count / n, structure_match=struct / n,
                structure_order_dir=full / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="CJK characters for the cross-font check")
    ap.add_argument("--out", default="")
    ap.add_argument("--fonts", default=",".join(CROSS_FONTS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    gen = StrokeGenerator(device=args.device)
    test = load_split("test")
    report: dict = {"checkpoints": gen.checkpoint_info()}
    summary, _ = evaluate(gen, synth_records(test, seed=0), workers=args.workers)
    report["synthetic"] = summary
    print("synthetic:", json.dumps(summary, indent=1), flush=True)
    summary, _ = evaluate(gen, synth_records(test, seed=0, snap=True), workers=args.workers)
    report["synthetic_flush"] = summary
    print("synthetic, flush junctions:", json.dumps(summary, indent=1), flush=True)
    summary, _ = evaluate(gen, synth_records(test, seed=0, snap=True, clean_sans=True), workers=args.workers)
    report["synthetic_clean_sans"] = summary
    print("synthetic, clean sans:", json.dumps(summary, indent=1), flush=True)
    cjk = [r for r in test + load_split("val") if _is_cjk(r["char"])][: args.n]
    for font in [f for f in args.fonts.split(",") if f]:
        report[font] = cross_font(gen, cjk, font, args.workers)
        print(font, report[font], flush=True)
    os.makedirs(OUTPUTS, exist_ok=True)
    name = f"eval_ood_{args.out}.json" if args.out else "eval_ood.json"
    with open(os.path.join(OUTPUTS, name), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    print("wrote", os.path.join(OUTPUTS, name))


if __name__ == "__main__":
    main()
