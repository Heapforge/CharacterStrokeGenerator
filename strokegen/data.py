"""Datasets and batching for the cutting model."""
from __future__ import annotations

import os
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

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
                 real_fonts: frozenset[str] = frozenset()):
        self.recs = [r for r in recs if sum(len(c) for c in r["contours"]) <= max_segs]
        self.train = train
        self.synth_frac = synth_frac
        self.real_fonts = real_fonts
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
                g = synth_glyph(r["medians"], random_style(rng, snap=True), rng)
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


def to_device(batch: dict, dev) -> dict:
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
