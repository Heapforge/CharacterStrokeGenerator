"""Train the Stage C stroke order + direction model.

usage: python -m strokegen.train_order [--epochs 80] [--synth-frac 0.3]
Stroke medians come from Stage B run on the GT stroke outlines, so training sees the same
kind of input as inference. That Stage B output is cached in data/processed/order_{split}.pkl
and rebuilt automatically when the split or the order features change. With --synth-frac, that share
of training glyphs is replaced by the same characters drawn in a synthetic font style (strokegen.synth,
cached as order_train_synth.pkl).
"""
from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import CachedDataset, load_split, to_device, worker_rng
from .medians import median_distance
from .model import OrderNet, _smoothed
from .order import (
    FEATURE_VERSION,
    N_OPROBE,
    N_PFEAT,
    N_SFEAT,
    augment_strokes,
    decode_order,
    kendall_tau,
    order_inputs,
    random_affine,
    stroke_record,
)
from .paths import CKPT, PROCESSED
from .svg_io import parse_hw_path
from .synth import synth_record
from .train_cut import default_workers, lr_schedule, update_ema

__all__ = ["OrderNet", "order_split"]  # OrderNet lives in model.py; re-exported for older imports


SYNTH_SEED = 2
CACHE_REV = 2  # bumped when Stage B medians or synthetic generation changes


def _prep(r):
    if r is None:
        return None
    strokes, dirs = [], []
    loops = r.get("stroke_loops") or [parse_hw_path(sd) for sd in r["strokes_gt"]]
    for lp, gm in zip(loops, r["medians"]):
        st = stroke_record(lp)
        m = st["median"]
        flip = median_distance(m[::-1], gm) < median_distance(m, gm)
        strokes.append(st)
        dirs.append(float(flip))
    return dict(char=r["char"], strokes=strokes, dir=np.array(dirs, np.float32), contours=r["contours"])


def _prep_synth(args):
    r, seed, snap, clean_sans = args
    return _prep(synth_record(r, seed, snap=snap, clean_sans=clean_sans))


def order_split(name: str, workers: int = 8, seed: int = SYNTH_SEED, snap: bool = False,
                clean_sans: bool = False) -> list[dict | None]:
    """Stage B output for a split, cached; the cache is rebuilt when the split file or the order
    features changed since it was written. Synthetic splits (`*_synth*`) are aligned with their base
    split by index (None where a glyph could not be drawn)."""
    path = os.path.join(PROCESSED, f"order_{name}.pkl")
    is_synth = "_synth" in name
    base = name.split("_synth", 1)[0]
    key = dict(feat_version=FEATURE_VERSION, cache_rev=CACHE_REV,
               source_mtime=os.path.getmtime(os.path.join(PROCESSED, f"{base}.pkl")),
               synth_seed=seed if is_synth else None, snap=snap if is_synth else None,
               clean_sans=clean_sans if is_synth else None)
    if os.path.exists(path):
        with open(path, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and cached.get("key") == key:
            return cached["recs"]
        print(f"{path} is stale, rebuilding", flush=True)
    recs = load_split(base)
    with mp.get_context().Pool(workers) as pool:
        if not is_synth:
            out = pool.map(_prep, recs, chunksize=16)
        else:
            out = pool.map(_prep_synth, [(r, seed * 1_000_003 + i, snap, clean_sans) for i, r in enumerate(recs)],
                           chunksize=16)
    with open(path, "wb") as f:
        pickle.dump(dict(key=key, recs=out), f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


class OrderDataset(Dataset):
    def __init__(self, recs, train: bool, synth: list | None = None, synth_frac: float = 0.0,
                 end_jitter: float = 0.0):
        self.recs, self.train = recs, train
        # Accept either a single synthetic list or a list of multiple synthetic banks.
        if synth is not None and synth and isinstance(synth[0], list):
            self.synth_banks = synth
        elif synth is not None:
            self.synth_banks = [synth]
        else:
            self.synth_banks = []
        self.synth_frac = synth_frac
        self.end_jitter = end_jitter
        self._rng: dict = {}

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        perm = np.arange(len(r["strokes"]))
        if self.train:
            rng = worker_rng(self._rng)
            if self.synth_banks and rng.random() < self.synth_frac:
                bank = self.synth_banks[int(rng.integers(len(self.synth_banks)))]
                if bank[i] is not None:
                    r = bank[i]
            A, b = random_affine(rng)
            strokes = augment_strokes(r["strokes"], rng, A, b, end_jitter=self.end_jitter)
            contours = [[s.transformed(A, b) for s in c] for c in r["contours"]]
            perm = rng.permutation(len(strokes))
        else:
            strokes, contours = r["strokes"], r["contours"]
        ordered = [strokes[p] for p in perm]
        return dict(order_inputs(ordered, contours), rank=perm.astype(np.int64), dir=r["dir"][perm], index=i)


def collate(items):
    B = len(items)
    S = max(len(it["x"]) for it in items)
    x = torch.zeros(B, S, N_SFEAT)
    pair = torch.zeros(B, S, S, N_PFEAT)
    pad = torch.ones(B, S, dtype=torch.bool)
    rank = torch.full((B, S), -1, dtype=torch.long)
    d = torch.zeros(B, S)
    probe = torch.zeros(B, S, N_OPROBE, 2)
    img = torch.from_numpy(np.stack([it["img"] for it in items])).float() / 255.0
    for b, it in enumerate(items):
        n = len(it["x"])
        x[b, :n] = torch.from_numpy(it["x"])
        probe[b, :n] = torch.from_numpy(it["probe"])
        pair[b, :n, :n] = torch.from_numpy(it["pair"])
        pad[b, :n] = False
        rank[b, :n] = torch.from_numpy(it["rank"])
        d[b, :n] = torch.from_numpy(it["dir"])
    return dict(x=x, pair=pair, pad=pad, rank=rank, dir=d, img=img, probe=probe,
                index=torch.tensor([it["index"] for it in items]))


def run(model, batch):
    return model(batch["x"], batch["pad"], batch["pair"], batch["img"], batch["probe"])


def order_losses(out, batch, smooth: float = 0.0):
    valid = ~batch["pad"]
    l_dir = F.binary_cross_entropy_with_logits(out["dir"].float()[valid], _smoothed(batch["dir"][valid], smooth))
    r = batch["rank"]
    pm = valid[:, :, None] & valid[:, None, :]
    pm &= ~torch.eye(r.shape[1], dtype=torch.bool, device=r.device)[None]
    tgt = (r[:, :, None] < r[:, None, :]).float()
    l_prec = F.binary_cross_entropy_with_logits(out["prec"].float()[pm], _smoothed(tgt[pm], smooth))
    return l_dir, l_prec


@torch.inference_mode()
def evaluate(model, loader, dev):
    model.eval()
    n = dir_ok = n_glyph = exact = 0
    taus = []
    for batch in loader:
        batch = to_device(batch, dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = run(model, batch)
        dl = out["dir"].float().cpu().numpy()
        pl = out["prec"].float().cpu().numpy()
        for b in range(len(dl)):
            S = int((~batch["pad"][b]).sum())
            gd = batch["dir"][b, :S].cpu().numpy()
            dir_ok += int(((dl[b, :S] > 0) == (gd > 0.5)).sum())
            n += S
            order = decode_order(pl[b, :S, :S])
            rank = batch["rank"][b, :S].cpu().numpy()
            taus.append(kendall_tau(order, rank))
            exact += int((rank[order] == np.arange(S)).all())
            n_glyph += 1
    return dict(dir_acc=dir_ok / max(1, n), order_exact=exact / max(1, n_glyph), tau=float(np.mean(taus)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=default_workers(12), help="DataLoader workers")
    ap.add_argument("--prep-workers", type=int, default=default_workers(8), help="processes for the Stage B cache")
    ap.add_argument("--out", default="order.pt")
    ap.add_argument("--synth-frac", type=float, default=0.4,
                    help="share of training glyphs replaced by a synthetic font style (strokegen.synth)")
    ap.add_argument("--synth-banks", type=int, default=3,
                    help="number of distinct snapped+clean-sans synthetic banks to sample from")
    ap.add_argument("--smooth", type=float, default=0.05, help="label smoothing of direction and precedence targets")
    ap.add_argument("--end-jitter", type=float, default=12.0, help="random median endpoint shift in hw units")
    ap.add_argument("--ema", type=float, default=0.999, help="decay of the weight EMA that is evaluated and saved")
    args = ap.parse_args()
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise SystemExit("train_order needs a CUDA device")
    dev = torch.device("cuda")
    t0 = time.time()
    train, val = order_split("train", args.prep_workers), order_split("val", args.prep_workers)
    order_split("test", args.prep_workers)
    synth_banks = None
    if args.synth_frac > 0:
        synth_banks = [
            order_split(f"train_synth_{b}", args.prep_workers, seed=SYNTH_SEED + b, snap=True, clean_sans=True)
            for b in range(max(1, args.synth_banks))
        ]
    val_sf = [r for r in order_split("val_synth_flush", args.prep_workers, seed=1, snap=True) if r is not None]
    print(f"prepared order data in {time.time() - t0:.0f}s ({len(train)} train glyphs, "
          f"{len(synth_banks or [])} synth banks)", flush=True)
    tl = DataLoader(OrderDataset(train, True, synth_banks, args.synth_frac, end_jitter=args.end_jitter),
                    args.bs, shuffle=True, num_workers=args.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None,
                    pin_memory=True)
    vds = CachedDataset(OrderDataset(val, False), workers=min(4, args.workers))
    vl = DataLoader(vds, 128, num_workers=0, collate_fn=collate, pin_memory=True)
    vsds = CachedDataset(OrderDataset(val_sf, False), workers=min(4, args.workers))
    vs = DataLoader(vsds, 128, num_workers=0, collate_fn=collate, pin_memory=True)
    model = OrderNet(layers=args.layers).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, fused=True)
    if not len(tl):
        raise SystemExit(f"not enough training glyphs for one batch of {args.bs}")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_schedule(args.epochs * len(tl), 500))
    scaler = torch.amp.GradScaler()
    os.makedirs(CKPT, exist_ok=True)
    ckpt_args = dict(vars(args), feat_version=FEATURE_VERSION)
    best = -1.0
    step = 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        sums = np.zeros(2)
        for batch in tl:
            batch = to_device(batch, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                out = run(model, batch)
            l_dir, l_prec = order_losses(out, batch, smooth=args.smooth)
            loss = l_dir + l_prec
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            update_ema(ema, model, args.ema, step)
            sched.step()
            sums += [l_dir.item(), l_prec.item()]
        sums /= len(tl)
        m = evaluate(ema, vl, dev)
        ms = evaluate(ema, vs, dev)
        m["synth_flush_dir_acc"], m["synth_flush_order_exact"] = ms["dir_acc"], ms["order_exact"]
        print(f"ep {ep:3d} | loss dir {sums[0]:.4f} prec {sums[1]:.4f} | val dir {m['dir_acc']:.4f} "
              f"order_exact {m['order_exact']:.4f} tau {m['tau']:.4f} | flush {ms['order_exact']:.4f} | "
              f"{time.time() - t0:.0f}s", flush=True)
        score = m["dir_acc"] + m["order_exact"] + 0.5 * ms["order_exact"]
        if score > best:
            best = score
            torch.save(dict(model=ema.state_dict(), args=ckpt_args, epoch=ep, val=m),
                       os.path.join(CKPT, args.out))
    print("best", best)


if __name__ == "__main__":
    main()
