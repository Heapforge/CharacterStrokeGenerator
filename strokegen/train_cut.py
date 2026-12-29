"""Train the Stage A cutting model.

usage: python -m strokegen.train_cut [--epochs 60] [--bs 24] [--synth-frac 0.4]
"""
from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.utils.data import DataLoader

from ._batch import decode_partition
from .data import BucketBatchSampler, CachedDataset, CutDataset, collate, load_split, to_device
from .decode import match_strokes
from .features import FEATURE_VERSION, N_PROBE
from .model import CutModel, cut_losses
from .paths import CKPT
from .predict import worker_env
from .svg_io import cubics_lengths, segs_to_cubics
from .synth import synth_records


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    """Update EMA weights in-place with warmup decay min(decay, (1 + step) / (10 + step))."""
    d = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.data, 1.0 - d)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def lr_schedule(total: int, warm_max: int):
    """Linear warm-up then cosine decay, as a LambdaLR factor; safe for very short runs."""
    total = max(1, total)
    warm = max(1, min(warm_max, total // 10))
    return lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))


def default_workers(cap: int) -> int:
    return max(1, min(cap, (os.cpu_count() or 2) - 2))


@torch.inference_mode()
def evaluate(model, loader, dev, limit=None, pool: ProcessPoolExecutor | None = None):
    """Validation metrics; the partition decoding of all glyphs runs on `pool` when given."""
    model.eval()
    ds = loader.dataset
    agg = dict(n_gt=0, exact=0, glyphs=0, glyph_exact=0, miou=0.0, cut_tp=0, cut_fp=0, cut_fn=0)
    jobs, recs = [], []
    seg_w = getattr(ds, "_seg_w", None)
    if seg_w is None:
        seg_w = [cubics_lengths(segs_to_cubics(segs), segs)
                 for segs in ([s for c in r["contours"] for s in c] for r in ds.recs)]
        ds._seg_w = seg_w
    ws = []
    for batch in loader:
        batch = to_device(batch, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(batch)
        cut_p = torch.sigmoid(out["cut"].float()).cpu().numpy()
        aff_p = torch.sigmoid(out["aff"].float()).cpu().numpy()
        cut_mask, cut_t = batch["cut_mask"].cpu().numpy() > 0, batch["cut"].cpu().numpy() > 0.5
        cut_src = batch["cut_src"].cpu().numpy()
        for b, i in enumerate(batch["index"].tolist()):
            r = ds.recs[i]
            n = len(seg_w[i])
            # the decoder takes cuts in the outline's own order (features.cut_to_original)
            jobs.append((r["contours"], cut_p[b, :n][cut_src[b, :n]], aff_p[b, :n, :n].copy()))
            recs.append(r)
            ws.append(seg_w[i])
            cm, ct, cp = cut_mask[b, :n], cut_t[b, :n], cut_p[b, :n] > 0.5
            agg["cut_tp"] += int((cp & ct & cm).sum())
            agg["cut_fp"] += int((cp & ~ct & cm).sum())
            agg["cut_fn"] += int((~cp & ct & cm).sum())
        if limit and len(jobs) >= limit:
            break
    preds = pool.map(decode_partition, jobs, chunksize=4) if pool else map(decode_partition, jobs)
    for r, w, pred in zip(recs, ws, preds):
        m = match_strokes(pred, r["seg_stroke"], w)
        agg["n_gt"] += m["n_gt"]
        agg["exact"] += m["exact"]
        agg["glyphs"] += 1
        agg["glyph_exact"] += m["glyph_exact"]
        agg["miou"] += m["miou"]
    p = agg["cut_tp"] / max(1, agg["cut_tp"] + agg["cut_fp"])
    r = agg["cut_tp"] / max(1, agg["cut_tp"] + agg["cut_fn"])
    return dict(
        stroke_exact=agg["exact"] / max(1, agg["n_gt"]),
        glyph_exact=agg["glyph_exact"] / max(1, agg["glyphs"]),
        miou=agg["miou"] / max(1, agg["glyphs"]),
        cut_f1=2 * p * r / max(1e-9, p + r),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=default_workers(18), help="DataLoader workers")
    ap.add_argument("--decode-workers", type=int, default=default_workers(16),
                    help="processes that decode validation partitions")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--out", default="cut.pt")
    ap.add_argument("--limit", type=int, default=0, help="train on a subset (debug)")
    ap.add_argument("--synth-frac", type=float, default=0.45,
                    help="share of training items drawn as synthetic font styles (strokegen.synth)")
    ap.add_argument("--no-clean-sans", action="store_true",
                    help="disable clean geometric sans synthetic styles")
    ap.add_argument("--real-fonts", default="noto-sans,noto-serif-cjk-sc,noto-serif-cjk-hk,noto-serif-cjk-tc",
                    help="comma-separated fonts whose glyphs are never replaced by synthetic ones")
    ap.add_argument("--real-boost", type=float, default=1.0,
                    help="sampling weight multiplier for real-fonts glyphs (1.0 = uniform, no replacement)")
    ap.add_argument("--pool-mult", type=int, default=2,
                    help="length-bucket mega-pool multiplier (2 keeps script diversity while cutting padding)")
    ap.add_argument("--smooth", type=float, default=0.05, help="label smoothing of the cut and affinity targets")
    ap.add_argument("--ema", type=float, default=0.999, help="decay of the weight EMA that is evaluated and saved")
    args = ap.parse_args()

    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise SystemExit("train_cut needs a CUDA device")
    dev = torch.device("cuda")
    train = load_split("train")
    if args.limit:
        train = train[: args.limit]
    val = load_split("val")
    real_fonts = frozenset(f for f in args.real_fonts.split(",") if f)
    tds = CutDataset(train, True, synth_frac=args.synth_frac, real_fonts=real_fonts,
                     clean_sans=not args.no_clean_sans)
    lengths = [sum(len(c) for c in r["contours"]) for r in tds.recs]
    weights = (np.array([args.real_boost if r.get("font") in real_fonts else 1.0 for r in tds.recs])
               if args.real_boost != 1.0 else None)
    sampler = BucketBatchSampler(lengths, args.bs, drop_last=True, pool_mult=args.pool_mult, weights=weights)
    tl = DataLoader(tds, batch_sampler=sampler, num_workers=args.workers, collate_fn=collate,
                    persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
                    pin_memory=True)
    val_w = min(8, args.workers)
    vds = CachedDataset(CutDataset(val, False), workers=val_w)
    vl = DataLoader(vds, 32, shuffle=False, num_workers=0, collate_fn=collate, pin_memory=True)
    # the same val medians in synthetic font styles (unsnapped and flush): OOD checks with exact labels
    vsds = CachedDataset(CutDataset(synth_records(val, seed=1), False), workers=val_w)
    vs = DataLoader(vsds, 32, shuffle=False, num_workers=0, collate_fn=collate, pin_memory=True)
    vsfds = CachedDataset(CutDataset(synth_records(val, seed=1, snap=True), False), workers=val_w)
    vsf = DataLoader(vsfds, 32, shuffle=False, num_workers=0, collate_fn=collate, pin_memory=True)
    model = CutModel(d=args.d, layers=args.layers, n_probe=N_PROBE).to(dev)
    ema = copy.deepcopy(model).eval()
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, fused=True)
    if not len(tl):
        raise SystemExit(f"not enough training glyphs for one batch of {args.bs}")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_schedule(args.epochs * len(tl), 1000))
    scaler = torch.amp.GradScaler()
    os.makedirs(CKPT, exist_ok=True)
    best = -1.0
    step = 0
    # decode in fresh processes: forking a process that holds CUDA state is unsafe
    pool = None
    if args.decode_workers > 1:
        with worker_env():
            pool = ProcessPoolExecutor(args.decode_workers, mp_context=mp.get_context("spawn"))
    ckpt_args = dict(vars(args), feat_version=FEATURE_VERSION, n_probe=N_PROBE)
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        sums = np.zeros(2)
        for batch in tl:
            batch = to_device(batch, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(batch)
            l_cut, l_aff = cut_losses(out, batch, smooth=args.smooth)
            loss = l_cut + l_aff
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            update_ema(ema, model, args.ema, step)
            sched.step()
            sums += [l_cut.item(), l_aff.item()]
        sums /= len(tl)
        if ep < args.epochs - 20 and ep % 2 == 1:
            print(f"ep {ep:3d} | loss cut {sums[0]:.4f} aff {sums[1]:.4f} | (val skipped) | {time.time() - t0:.0f}s",
                  flush=True)
            continue
        m = evaluate(ema, vl, dev, pool=pool)
        ms = evaluate(ema, vs, dev, pool=pool)
        msf = evaluate(ema, vsf, dev, pool=pool)
        m["synth_glyph_exact"], m["synth_stroke_exact"] = ms["glyph_exact"], ms["stroke_exact"]
        m["synth_flush_glyph_exact"], m["synth_flush_stroke_exact"] = msf["glyph_exact"], msf["stroke_exact"]
        print(
            f"ep {ep:3d} | loss cut {sums[0]:.4f} aff {sums[1]:.4f} | val cutF1 {m['cut_f1']:.4f} "
            f"stroke {m['stroke_exact']:.4f} glyph {m['glyph_exact']:.4f} mIoU {m['miou']:.4f} "
            f"| synth {ms['glyph_exact']:.4f} flush {msf['glyph_exact']:.4f} | {time.time() - t0:.0f}s",
            flush=True,
        )
        score = m["stroke_exact"] + m["glyph_exact"] + 0.5 * ms["glyph_exact"] + 0.5 * msf["glyph_exact"]
        if score > best:
            best = score
            torch.save(dict(model=ema.state_dict(), args=ckpt_args, epoch=ep, val=m),
                       os.path.join(CKPT, args.out))
    if pool:
        pool.shutdown()
    print("best val score", best)


if __name__ == "__main__":
    main()
