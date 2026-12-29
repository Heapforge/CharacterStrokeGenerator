"""Datasets and batching for the cutting model."""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .features import augment, glyph_features, targets
from .paths import PROCESSED, ROOT  # noqa: F401  (ROOT re-exported for older imports)
from .synth import random_style, synth_glyph


def load_split(name: str) -> list[dict]:
    with open(os.path.join(PROCESSED, f"{name}.pkl"), "rb") as f:
        return pickle.load(f)


def worker_rng(state: dict) -> np.random.Generator:
    """One generator per process, seeded from torch.

    torch seeds each DataLoader worker from the main process RNG, so with torch.manual_seed set
    the augmentation stream is reproducible, and it keeps advancing across epochs even with
    persistent workers.
    """
    pid = os.getpid()
    if state.get("pid") != pid:
        state.update(pid=pid, rng=np.random.default_rng(torch.initial_seed()))
    return state["rng"]


class CutDataset(Dataset):
    """Stage A items. synth_frac: in training, the share of items replaced by the same record's medians
    drawn in a random synthetic font style (strokegen.synth); the real glyph is used when that fails.
    Records of real_fonts are never replaced: they already are the style the synthetic glyphs imitate
    (sans), so replacing them only hides the few real examples of it."""

    def __init__(self, recs: list[dict], train: bool, max_segs: int = 400, synth_frac: float = 0.0,
                 real_fonts: frozenset[str] = frozenset(), clean_sans: bool = False):
        self.recs = [r for r in recs if sum(len(c) for c in r["contours"]) <= max_segs]
        self.train = train
        self.synth_frac = synth_frac
        self.real_fonts = real_fonts
        self.clean_sans = clean_sans
        self._rng: dict = {}

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        # segments the GT does not assign stay -1: targets() masks them out of both losses
        contours, lab = r["contours"], np.asarray(r["seg_stroke"])
        if self.train:
            rng = worker_rng(self._rng)
            if self.synth_frac and r.get("font") not in self.real_fonts and rng.random() < self.synth_frac:
                g = synth_glyph(r["medians"], random_style(rng, snap=True, clean_sans=self.clean_sans), rng)
                if g is not None:
                    contours, lab = g[0], g[1]
            contours, lab = augment(contours, lab, rng)
        f = glyph_features(contours)
        f.update(targets(contours, lab, f["nxt"]))
        f["index"] = i
        return f


def collate(items: list[dict]) -> dict:
    B = len(items)
    N = max(len(it["feat"]) for it in items)
    F = items[0]["feat"].shape[1]
    P = items[0]["probe"].shape[1]
    out = dict(
        feat=torch.zeros(B, N, F),
        pad=torch.ones(B, N, dtype=torch.bool),
        bucket=torch.full((B, N, N), 10, dtype=torch.int8),
        probe=torch.zeros(B, N, P, 2),
        nxt=torch.zeros(B, N, dtype=torch.long),
        cut_src=torch.zeros(B, N, dtype=torch.long),
        img=torch.from_numpy(np.stack([it["img"] for it in items])),
        index=torch.tensor([it["index"] for it in items]),
    )
    has_t = "lab" in items[0]
    if has_t:
        out.update(
            lab=torch.full((B, N), -1, dtype=torch.long),
            cut=torch.zeros(B, N),
            cut_mask=torch.zeros(B, N),
        )
    for b, it in enumerate(items):
        n = len(it["feat"])
        out["feat"][b, :n] = torch.from_numpy(it["feat"])
        out["pad"][b, :n] = False
        out["bucket"][b, :n, :n] = torch.from_numpy(it["bucket"])
        out["probe"][b, :n] = torch.from_numpy(it["probe"])
        out["nxt"][b, :n] = torch.from_numpy(it["nxt"])
        out["nxt"][b, n:] = torch.arange(n, N)
        out["cut_src"][b, :n] = torch.from_numpy(it["cut_src"])
        if has_t:
            out["lab"][b, :n] = torch.from_numpy(it["lab"])
            out["cut"][b, :n] = torch.from_numpy(it["cut"])
            out["cut_mask"][b, :n] = torch.from_numpy(it["cut_mask"])
    return out


class BucketBatchSampler(Sampler[list[int]]):
    """Yield length-grouped batches to cut O(N^2) transformer padding while keeping epoch stochasticity.

    Each epoch shuffles indices into mega-pools of `batch_size * pool_mult`, sorts each mega-pool by
    sequence length, slices into batches, and yields the batches in random order. Optional `weights`
    enables gentle weighted sampling (with replacement when non-uniform)."""

    def __init__(self, lengths, batch_size: int, drop_last: bool = True, pool_mult: int = 16,
                 seed: int = 0, weights=None):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.pool_mult = max(1, int(pool_mult))
        self.seed = int(seed)
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.lengths)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        n = len(self.lengths)
        if self.weights is not None:
            p = self.weights / self.weights.sum()
            order = rng.choice(n, size=n, replace=True, p=p)
        else:
            order = rng.permutation(n)
        pool_sz = self.batch_size * self.pool_mult
        batches: list[list[int]] = []
        for s in range(0, n, pool_sz):
            chunk = order[s:s + pool_sz]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="mergesort")]
            for b in range(0, len(chunk), self.batch_size):
                batch = chunk[b:b + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch.tolist())
        for bi in rng.permutation(len(batches)):
            yield batches[int(bi)]


class CachedDataset(Dataset):
    """Precompute a deterministic (train=False) Dataset once in memory to skip per-epoch recomputation."""

    def __init__(self, base: Dataset, workers: int = 0):
        self.recs = getattr(base, "recs", None)
        if workers > 0 and len(base) >= 32:
            loader = DataLoader(base, batch_size=1, shuffle=False, num_workers=workers, collate_fn=lambda x: x[0])
            self.items = list(loader)
        else:
            self.items = [base[i] for i in range(len(base))]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]


def to_device(batch: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
