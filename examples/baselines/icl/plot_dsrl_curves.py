"""Success over training for the DSRL clutter variants (dsrl_clutter.py), seed mean.

perf@1 (dotted) and perf@4 (solid) of the no-LoLip-flow variants on val and test_bg with noisy cues
(deterministic in-training evals). Blue = pi(w|corrupt(s),h), orange = pi(w|s,h), grey = Markov pi(w|s),
brown = Markov pi(w|corrupt(s)).
Usage: python plot_dsrl_curves.py [--root logs/runs] [--out logs/plots/dsrl_clutter_curves.png]
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

ARMS = [  # (label, run prefix, color, linestyle)
    ("π(w|corrupt(s),h)", "dsrl-nolip-hist-corrupt", "#124690", "-"),
    ("π(w|s,h)", "dsrl-nolip-hist", "#B84A0A", "-"),
    ("Markov π(w|s)", "dsrl-nolip-markov", "#888888", "-"),
    ("Markov π(w|corrupt(s))", "dsrl-nolip-markov-corrupt", "#894C12", "-"),
]
PANELS = [("eval/val/noisy", "val, noisy cue"), ("eval/test_bg/noisy", "test_bg, noisy cue")]
KS = [(1, ":", 1.4), (4, "-", 2.2)]  # (attempt k, linestyle, width)


def series(path, key):
    xs, ys = [], []
    for line in open(path):
        d = json.loads(line)
        if key in d:
            xs.append(d["step"] / 1e6)
            ys.append(d[key])
    return np.array(xs), np.array(ys)


def smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    return np.concatenate([y[: w - 1].cumsum() / np.arange(1, w), out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="logs/runs")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--smooth", type=int, default=10, help="moving-average window for train rollouts")
    ap.add_argument("--out", default="logs/plots/dsrl_clutter_curves.png")
    a = ap.parse_args()
    fig, axs = plt.subplots(1, len(PANELS), figsize=(5.6 * len(PANELS), 4.6), sharey=True, squeeze=False)
    for ax, (pre, title) in zip(axs[0], PANELS):
        for label, prefix, color, _ in ARMS:
            for k, ls, lw in KS:
                key = f"train_perf{k}" if pre == "train" else f"{pre}/perf{k}"
                paths = [os.path.join(a.root, f"{prefix}-s{s}", "metrics.jsonl") for s in a.seeds]
                runs = [series(p, key) for p in paths if os.path.exists(p)]
                runs = [(x, y) for x, y in runs if len(x)]
                if not runs:
                    continue
                grid = np.linspace(max(x[0] for x, _ in runs), min(x[-1] for x, _ in runs), 200)
                ys = [np.interp(grid, x, smooth(y, a.smooth) if pre == "train" else y) for x, y in runs]
                ax.plot(grid, np.mean(ys, 0), ls, color=color, lw=lw + (0.4 if color == "#124690" else 0),
                        label=f"{label}, perf@{k} (n={len(runs)})")
        ax.axhline(0.98, color="#E97BA4", ls=":", lw=1.3, label="index oracle")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("env steps (M)")
    axs[0][0].set_ylabel("success of attempt k (deterministic)")
    axs[0][0].legend(fontsize=7.5, loc="lower right", frameon=False, ncol=2)
    fig.suptitle("PickClutterYCBSearch DSRL (no-LoLip flow): perf@1 (dotted) vs perf@4 (solid), seed mean")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
