"""Success over training for the DSRL clutter variants (dsrl_clutter.py), seed mean.

Rows: perf@1 and perf@4 (success of attempt 1 / attempt 4, forced K=4). Columns: training rollouts
(stochastic, each variant's own training cue distribution) and the deterministic in-training evals.
Solid = no-LoLip flow, dashed = LoLip-50 flow; blue = pi(w|corrupt(s),h), orange = pi(w|s,h), grey = Markov.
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
    ("π(w|corrupt(s),h), LoLip-50", "dsrl-hist-corrupt", "#124690", "--"),
    ("π(w|s,h), LoLip-50", "dsrl-hist", "#B84A0A", "--"),
    ("Markov π(w|s), LoLip-50", "dsrl-markov", "#888888", "--"),
]
PANELS = [("train", "train rollouts (stochastic)"), ("eval/val/clean", "val, clean cue"),
          ("eval/val/noisy", "val, noisy cue"), ("eval/test_bg/clean", "test_bg, clean cue")]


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
    fig, axs = plt.subplots(2, len(PANELS), figsize=(4.4 * len(PANELS), 7.4), sharex=True, sharey=True)
    for r, k in enumerate((1, 4)):
        for c, (pre, title) in enumerate(PANELS):
            ax = axs[r][c]
            key = f"train_perf{k}" if pre == "train" else f"{pre}/perf{k}"
            for label, prefix, color, ls in ARMS:
                runs = [series(os.path.join(a.root, f"{prefix}-s{s}", "metrics.jsonl"), key) for s in a.seeds
                        if os.path.exists(os.path.join(a.root, f"{prefix}-s{s}", "metrics.jsonl"))]
                runs = [(x, y) for x, y in runs if len(x)]
                if not runs:
                    continue
                xmax = min(x[-1] for x, _ in runs)
                grid = np.linspace(min(x[0] for x, _ in runs), xmax, 200)
                ys = [np.interp(grid, x, smooth(y, a.smooth) if pre == "train" else y) for x, y in runs]
                ax.plot(grid, np.mean(ys, 0), ls, color=color, lw=2.4 if color == "#124690" and ls == "-" else 1.5,
                        label=f"{label} (n={len(runs)})")
            ax.axhline(0.98, color="#E97BA4", ls=":", lw=1.3, label="index oracle")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(title)
            if r == 1:
                ax.set_xlabel("env steps (M)")
            if c == 0:
                ax.set_ylabel(f"perf@{k} (success of attempt {k})")
    axs[0][0].legend(fontsize=7, loc="upper left", frameon=False)
    fig.suptitle("PickClutterYCBSearch DSRL: success over training (seed mean; solid = no-LoLip flow, dashed = LoLip-50)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
