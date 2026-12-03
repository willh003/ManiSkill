"""Object-image cues for image-conditioned PickClutterYCBSearch-v1 (ppo_icl --cue objimg).

A cue is a 64x64 RGB render of the target object alone (render_obj_cues.py): the label IS the target index (search env
MODEL_IDS order), no class permutation. Splits (disjoint renders):
  train      1000 / object (the only images used for training)
  val        200 / object, same distribution (periodic eval, model selection)
  test       500 / object, same distribution, held-out images (main test)
  test_shift 500 / object, held-out viewpoints (near top-down) and held-out surface colours (final eval only)
Noise as fmnist_cue.add_noise (per-pixel uniform blend, alpha per episode); fmnist_cue.eval_sets works on this data.
Data: data/objimg/objimg64.npz (gitignored; copy by hand to clusters).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "objimg"
SPLITS = ("train", "val", "test", "test_shift")


def load_cues(device, res=64):
    d = np.load(DATA / f"objimg{res}.npz")
    return {s: (torch.from_numpy(d[f"x_{s}"]).to(device), torch.from_numpy(d[f"y_{s}"]).long().to(device)) for s in SPLITS}


class RGBCueEncoder(nn.Module):
    """DrQ-style conv encoder for 3x64x64 -> feat (64 -> 31 -> 15 -> 13 -> 11)."""

    def __init__(self, feat=50):
        super().__init__()
        self.out = feat
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 3, 2), nn.ReLU(), nn.Conv2d(32, 32, 3, 2), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(32 * 11 * 11, feat), nn.LayerNorm(feat), nn.Tanh())

    def forward(self, x):
        return self.fc(self.conv(x - 0.5).flatten(1))


if __name__ == "__main__":
    for s, (x, y) in load_cues("cpu").items():
        print(s, tuple(x.shape), torch.bincount(y).tolist())
