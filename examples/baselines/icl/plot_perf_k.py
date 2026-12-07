"""Plot seed-mean perf@k (success of attempt k, forced K attempts) for several methods on one eval split.

  python plot_perf_k.py --split test_bg/clean --out fig.png \
      --method "Selector + old motor" ../../../logs/runs/clutter-select-oldmotor-s{0,1}/results.json \
      --method "Markov RL" ../../../logs/runs/clutter-markov-r18-eval-k4-s{0,1}/results.json \
      --oracle "Oracle: true index" test/clean ../../../logs/runs/clutter-img-sanity-index-s{0,1}/results.json

Colours: first method blue, later methods grey (or --colors); the oracle is a pink dashed line (seed mean, averaged over its attempts).
Shaded band = min..max over seeds.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, PINK, GREYS = "#124690", "#E97BA4", ["#7a7a7a", "#b0b0b0"]


def load(paths, split, K=None):
    P = np.array([json.load(open(p))["results"][split]["perf_at_k"][:K] for p in paths])
    return P.mean(0), P.min(0), P.max(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--method", nargs="+", action="append", required=True, metavar=("LABEL", "RESULTS"))
    ap.add_argument("--oracle", nargs="+", default=None, metavar=("LABEL", "SPLIT"))
    ap.add_argument("--colors", nargs="+", default=None, help="one hex per --method (default: blue, then greys)")
    ap.add_argument("--legend_below", action="store_true", help="legend under the axes (for many methods)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(4.6, 4.4 if a.legend_below else 3.4), dpi=200)
    K = None
    for i, (label, *paths) in enumerate(a.method):
        m, lo, hi = load(paths, a.split, K)
        K = len(m)
        x = np.arange(1, K + 1)
        c = a.colors[i] if a.colors else BLUE if i == 0 else GREYS[(i - 1) % len(GREYS)]
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(x, m, color=c, lw=2, marker="o", ms=6, label=label)
        ax.annotate(f"{m[-1]:.2f}", (x[-1], m[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color="#333")
    if a.oracle:
        label, split, *paths = a.oracle
        m, _, _ = load(paths, split, K)
        ax.axhline(m.mean(), color=PINK, lw=2, ls="--", label=label)
    ax.set_xticks(np.arange(1, K + 1))
    ax.set_xlim(0.8, K + 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("attempt k")
    ax.set_ylabel("success rate of attempt k")
    ax.set_title(a.title or a.split, fontsize=10)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if a.legend_below:
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    else:
        ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.42))
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
