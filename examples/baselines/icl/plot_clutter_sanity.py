"""Training curves of the clutter-img sanity ladder (Markov PPO, which goal input does it learn from?), seed means.

Left: training success of attempt 1 (stochastic training rollouts, train_perf1).
Right: deterministic eval, attempt-1 success on val (clean cues).
Reads logs/runs/clutter-img-sanity-<arm>-s{0,1}/metrics.jsonl (pull from tillicum first).
Usage: python plot_clutter_sanity.py [--out logs/plots/clutter_img/sanity_curves.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
# arm, label, colour (blue = method, pink = oracle-like sanity check, grey = baseline, others in palette order)
ARMS = [("resnet18", "image, ResNet-18 (ImageNet, fine-tuned)", "#124690"),
        ("index", "true target index (sanity check)", "#E97BA4"),
        ("indeximage", "index + image (small CNN)", "#B84A0A"),
        ("vae", "frozen VAE code of image", "#0E7A51"),
        ("image", "image, small CNN from scratch", "#8C8C8C")]


def load(arm, key, seeds=(0, 1)):
    runs = []
    for s in seeds:
        f = ROOT / "logs/runs" / f"clutter-img-sanity-{arm}-s{s}" / "metrics.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(line) for line in open(f)]
        runs.append({r["step"]: r[key] for r in rows if key in r})
    if not runs:
        return None, None
    steps = sorted(set.intersection(*(set(r) for r in runs)))
    return np.array(steps) / 1e6, np.array([[r[t] for t in steps] for r in runs]).mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "logs/plots/clutter_img/sanity_curves.png"))
    a = p.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    panels = [("train_perf1", "training rollouts (stochastic), attempt-1 success"),
              ("eval/val/clean/perf1", "deterministic eval on val images, attempt-1 success")]
    for ax, (key, title) in zip(axes, panels):
        for arm, label, c in ARMS:
            x, y = load(arm, key)
            if x is None:
                continue
            ax.plot(x, y, color=c, lw=2, label=label, marker="o" if key.startswith("eval") else None, ms=4)
            ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=8, color="#333333")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("env steps (M)")
        ax.set_ylim(0, 1), ax.set_xlim(0, 105)
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("success (mean of 2 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle("Clutter pick, Markov PPO, clean cues: which goal input does it learn from? "
                 "(ResNet-18 continued 30M -> 100M; others stopped at 30M)", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
