"""Gallery of the cue-image test perturbations (make_cue_shifts.py) with a policy's success on each.

One row per split (sorted by success), one example image per object, and a bar of attempt-1 success (perf@1, blue) and
probe accuracy (grey) from a --final_cues eval results.json.
Usage: python plot_cue_shifts.py logs/runs/clutter-img-shift-eval-resnet18-s1/results.json [--out png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from obj_cue import DATA  # noqa: E402

DESC = {"test": "held-out test renders (reference)", "view_low": "grazing view, elevation 0-8 deg",
        "view_top": "straight down, elevation 86-90 deg", "far": "far: object small", "near": "near: object fills frame",
        "dark": "very dark lighting", "bright": "overexposed", "tint": "strong coloured light",
        "bg_noise": "background -> RGB noise", "bg_stripes": "background -> stripes", "distractor": "second object in view",
        "combo": "top + far + new surface + dark", "roll90": "image rotated 90 deg", "roll180": "image rotated 180 deg",
        "gray": "grayscale", "hue": "hue rotated 60-300 deg", "blur": "gaussian blur, sigma 2",
        "occlude": "32x32 grey square over object", "lowres": "downsampled to 16x16"}
NAMES = ["rubiks cube", "foam brick", "banana", "tennis ball", "lemon"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--out", default=None)
    p.add_argument("--chance", type=float, default=None, help="chance line (default: test perf@1 / 5)")
    a = p.parse_args()
    res = json.load(open(a.results))["results"]
    d = np.load(DATA / "objimg64_shift.npz")
    splits = sorted((k.split("/")[0] for k in res), key=lambda s: -res[f"{s}/clean"]["perf_at_k"][0])
    perf = [res[f"{s}/clean"]["perf_at_k"][0] for s in splits]
    probe = [res[f"{s}/clean"]["probe_acc_by_attempt"][0] for s in splits]
    chance = a.chance if a.chance is not None else res["test/clean"]["perf_at_k"][0] / 5
    rng = np.random.default_rng(0)
    nr, nc = len(splits), 5
    fig = plt.figure(figsize=(11, 0.95 * nr + 0.8))
    gs = fig.add_gridspec(nr, nc + 2, width_ratios=[1] * nc + [0.15, 3.2], hspace=0.12, wspace=0.05, top=0.965, bottom=0.04)
    for r, s in enumerate(splits):
        x, y = d[f"x_{s}"], d[f"y_{s}"]
        for t in range(nc):
            ax = fig.add_subplot(gs[r, t])
            ax.imshow(x[rng.choice(np.nonzero(y == t)[0])].transpose(1, 2, 0))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(NAMES[t], fontsize=8)
            if t == 0:
                ax.set_ylabel(f"{s}\n{DESC.get(s, '')}", fontsize=7.5, rotation=0, ha="right", va="center")
        ax = fig.add_subplot(gs[r, nc + 1])
        ax.barh([1], [perf[r]], color="#124690", height=0.8)
        ax.barh([0], [probe[r]], color="#9a9a9a", height=0.8)
        ax.axvline(chance, color="#E97BA4", lw=1, ls="--")
        ax.set_xlim(0, 1), ax.set_ylim(-0.6, 1.6), ax.set_yticks([])
        ax.text(1.02, 1, f"{perf[r]:.2f}", va="center", fontsize=8, color="#124690", transform=ax.get_yaxis_transform())
        ax.text(1.02, 0, f"{probe[r]:.2f}", va="center", fontsize=8, color="#555555", transform=ax.get_yaxis_transform())
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if r < nr - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("blue: attempt-1 success (perf@1)   grey: probe acc   pink: chance", fontsize=8)
    fig.suptitle(f"Cue perturbations: {Path(a.results).parent.name} (deterministic, 2000 episodes / split)", fontsize=10, y=0.985)
    out = a.out or str(Path(a.results).parent / "cue_shifts.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
