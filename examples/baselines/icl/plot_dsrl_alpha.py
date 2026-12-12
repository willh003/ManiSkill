"""Final DSRL clutter perf@1 (dotted) and perf@4 (solid) vs test-time cue noise alpha, seed mean (results.json).

No-LoLip flow. Blue = pi(w|corrupt(s),h), plum = Markov pi(w|corrupt(s)), orange = pi(w|s,h), grey = Markov pi(w|s).
Usage: python plot_dsrl_alpha.py [--splits test_bg test] [--out logs/plots/dsrl_clutter_alpha.png]
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

ARMS = [("π(w|corrupt(s),h)", "dsrl-nolip-hist-corrupt", "#124690"),
        ("Markov π(w|corrupt(s))", "dsrl-nolip-markov-corrupt", "#892B5D"),
        ("π(w|s,h)", "dsrl-nolip-hist", "#B84A0A"),
        ("Markov π(w|s)", "dsrl-nolip-markov", "#888888")]
ALPHAS = ["0.0", "0.25", "0.5", "0.75", "0.9"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="logs/runs")
    ap.add_argument("--splits", nargs="+", default=["test_bg", "test"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default="logs/plots/dsrl_clutter_alpha.png")
    a = ap.parse_args()
    fig, axs = plt.subplots(1, len(a.splits), figsize=(5.6 * len(a.splits), 4.6), sharey=True, squeeze=False)
    for ax, split in zip(axs[0], a.splits):
        for label, prefix, color in ARMS:
            paths = [os.path.join(a.root, f"{prefix}-s{s}", "results.json") for s in a.seeds]
            R = [json.load(open(p))["results"] for p in paths if os.path.exists(p)]
            if not R:
                continue
            p = np.array([[r[f"{split}/a{al}"]["perf_at_k"] for al in ALPHAS] for r in R]).mean(0)  # (alpha, K)
            x = [float(al) for al in ALPHAS]
            lw = 2.6 if color == "#124690" else 1.8
            ax.plot(x, p[:, 0], ":", color=color, lw=lw - 0.6, marker="o", ms=3, label=f"{label}, perf@1 (n={len(R)})")
            ax.plot(x, p[:, -1], "-", color=color, lw=lw, marker="o", ms=4, label=f"{label}, perf@4 (n={len(R)})")
        ax.axhline(0.98, color="#E97BA4", ls=":", lw=1.3, label="index oracle")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("test-time cue noise α")
        ax.set_title(f"{split} (final, deterministic)")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0][0].set_ylabel("success of attempt k")
    axs[0][0].legend(fontsize=7, loc="lower left", frameon=False, ncol=2)
    fig.suptitle("PickClutterYCBSearch DSRL (no-LoLip flow, 100M): perf@1 (dotted) vs perf@4 (solid), seed mean")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=140)
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
