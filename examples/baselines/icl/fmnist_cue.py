"""FashionMNIST cues for the ICL search tasks.

A cue is a 28x28 FMNIST image from a confusable class subset (CLASSES). Its class maps to one of N = len(CLASSES) targets
through the fixed permutation CLASS_TO_TARGET (so there is no spatial shortcut from class order to target position).

Split (generalization to unseen cue instances is what is measured):
  train: fixed subset of FMNIST train with those labels (randperm seed 0, first N_TRAIN)
  val:   the next N_VAL images of that same permutation (FMNIST train, disjoint from 'train'); used for all in-training
         evaluation, checkpoint choice and tuning
  test:  all official FMNIST test images with those labels (1000 per class)
Noise: x~ = (1 - a) x + a eps, eps ~ U(0,1) per pixel, a drawn once per episode.

Data: data/fmnist/*.gz in the repo root (gitignored; copy by hand to clusters).
"""
import gzip
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "fmnist"
CLASSES = [0, 2, 3, 4, 6]  # T-shirt, Pullover, Dress, Coat, Shirt
N_TARGETS = len(CLASSES)
CLASS_TO_TARGET = [3, 0, 4, 1, 2]  # CLASSES[i] -> target CLASS_TO_TARGET[i]
N_TRAIN = 5000
N_VAL = 2000
SWEEP = [0.0, 0.25, 0.5, 0.75, 0.9]
EVAL_SEED = 1234


def _read(fn, off):
    with gzip.open(DATA / fn, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=off)


def load_cues(device):
    """dict split -> (x uint8 (n,1,28,28), target long (n,)); splits 'train' (subset), 'val' (disjoint subset of FMNIST
    train) and 'test' (FMNIST test: never used during training or model selection)."""
    lut = torch.full((10,), -1, dtype=torch.long)
    for c, t in zip(CLASSES, CLASS_TO_TARGET):
        lut[c] = t
    out = {}
    for split, pre in [("train", "train"), ("test", "t10k")]:
        x = torch.from_numpy(_read(f"{pre}-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28).copy())
        y = lut[torch.from_numpy(_read(f"{pre}-labels-idx1-ubyte.gz", 8).astype(np.int64))]
        keep = y >= 0
        if split == "train":
            perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
            perm = perm[keep[perm]]
            for name, sl in (("train", slice(0, N_TRAIN)), ("val", slice(N_TRAIN, N_TRAIN + N_VAL))):
                out[name] = (x[perm[sl]].to(device), y[perm[sl]].to(device))
        else:
            perm = keep.nonzero().squeeze(1)
            out["test"] = (x[perm].to(device), y[perm].to(device))
    return out


def add_noise(x, alpha, g=None):
    """x float in [0,1] (n,1,28,28), alpha (n,)."""
    eps = torch.rand(x.shape, device=x.device, generator=g)
    a = alpha.view(-1, 1, 1, 1)
    return (1 - a) * x + a * eps


def eval_conditions(full=True):
    """name -> alpha spec: None (clean), 'uniform' (a ~ U(0,1)), or a float."""
    conds = {"clean": None, "noisy": "uniform"}
    if full:
        conds.update({f"a{a}": a for a in SWEEP})
    return conds


def eval_sets(data, n, full=True, splits=("test", "train")):
    """Fixed eval cue sets: yields (key, x float (n,1,28,28), target (n,)). Identical across agents (seeded)."""
    for split in splits:
        x8, y = data[split]
        g = torch.Generator(device=x8.device).manual_seed(EVAL_SEED)
        idx = torch.randperm(len(y), generator=g, device=x8.device)[:n]
        x0, yy = x8[idx].float() / 255, y[idx]
        for name, spec in eval_conditions(full).items():
            if spec is None:
                a = torch.zeros(len(yy), device=x8.device)
            elif spec == "uniform":
                a = torch.rand(len(yy), generator=g, device=x8.device)
            else:
                a = torch.full((len(yy),), float(spec), device=x8.device)
            yield f"{split}/{name}", add_noise(x0, a, g), yy


class CueEncoder(nn.Module):
    """DrQ (Kostrikov et al.) encoder adapted to 28x28x1 -> feat."""

    def __init__(self, feat=50):
        super().__init__()
        self.out = feat
        self.conv = nn.Sequential(nn.Conv2d(1, 32, 3, 2), nn.ReLU(), nn.Conv2d(32, 32, 3, 1), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(32 * 7 * 7, feat), nn.LayerNorm(feat), nn.Tanh())

    def forward(self, x):
        return self.fc(self.conv(x - 0.5).flatten(1))


if __name__ == "__main__":
    d = load_cues("cpu")
    for s, (x, y) in d.items():
        print(s, tuple(x.shape), torch.bincount(y).tolist())
