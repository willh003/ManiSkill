"""perf@k vs k for the cue-corruption kernels (noise / swap / swap+noise / embedding noise) under clean, noisy, goal-swapped
and embedding-noised test cues.

Rows: val, test_bg. Columns: clean | noisy (alpha ~ U(0,1)) | alpha = 0.9 (test_bg only) | swap0.5 | swap1 | emb0.5 | emb0.9.
Clean, swap and emb columns: logs/runs/dsrl-swap-eval/<run>.json (eval_dsrl_swap.py). Noisy columns: each run's results.json.
Line = seed mean, band = seed min-max. Arms with no files are skipped.
Output: logs/plots/dsrl_swap.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ppo_clutter import LOG_ROOT  # noqa: E402

ARMS = [  # (run prefix, label, color, linestyle)
    ("dsrl-nolip-hist-embnoise", "hist, embedding noise", "#0E7A51", "-"),
    ("dsrl-nolip-hist-swapnoise0.5", "hist, swap 0.5 + noise", "#B84A0A", "-"),
    ("dsrl-nolip-hist-swap0.5", "hist, swap 0.5", "#124690", "-"),
    ("dsrl-nolip-hist-swap0.25", "hist, swap 0.25", "#7FA3D6", "-"),
    ("dsrl-nolip-hist-corrupt", "hist, noise (current)", "#666666", "-"),
    ("dsrl-nolip-markov-corrupt", "Markov, noise", "#BBBBBB", "--"),
]
COLS = [("clean", "clean cue"), ("noisy", "noisy cue (alpha ~ U(0,1))"), ("a0.9", "noisy cue (alpha = 0.9)"),
        ("swap0.5", "goal swapped w.p. 0.5"), ("swap1", "goal always swapped"),
        ("emb0.5", "embedding noise (alpha = 0.5)"), ("emb0.9", "embedding noise (alpha = 0.9)")]
ROWS = ["val", "test_bg"]
SEEDS = [0, 1]


def perf(prefix, s, split, col):
    if col in ("clean", "swap0.5", "swap1", "emb0.5", "emb0.9"):
        f = LOG_ROOT / "runs" / "dsrl-swap-eval" / f"{prefix}-s{s}.json"
        key = f"{split}/{col}"
        r = json.load(open(f)) if f.exists() else {}
    else:
        f = LOG_ROOT / "runs" / f"{prefix}-s{s}" / "results.json"
        key = f"{split}/{col}"
        r = json.load(open(f))["results"] if f.exists() else {}
    return r[key]["perf_at_k"] if key in r else None


def main():
    fig, axs = plt.subplots(len(ROWS), len(COLS), figsize=(3.4 * len(COLS), 3.2 * len(ROWS)), sharex=True, sharey=True)
    for (prefix, label, col_, ls) in ARMS:
        for i, split in enumerate(ROWS):
            for j, (c, _) in enumerate(COLS):
                P = [p for s in SEEDS if (p := perf(prefix, s, split, c)) is not None]
                if not P:
                    continue
                P = np.array(P)
                k = np.arange(1, P.shape[1] + 1)
                ax = axs[i, j]
                ax.plot(k, P.mean(0), ls, color=col_, marker="o", ms=3, lw=1.8,
                        label=f"{label} (n={len(P)})" if (i, j) == (1, 0) else None)
                if len(P) > 1:
                    ax.fill_between(k, P.min(0), P.max(0), color=col_, alpha=0.15, lw=0)
    for i, split in enumerate(ROWS):
        for j, (c, t) in enumerate(COLS):
            ax = axs[i, j]
            ax.set_title(f"{split}: {t}", fontsize=9)
            ax.set_ylim(0, 1)
            ax.set_xticks([1, 2, 3, 4])
            ax.grid(alpha=0.3)
            if c == "swap1":
                ax.plot([1, 2, 3, 4], [0, .25, .5, .75], ":", color="#E97BA4", lw=1.2,
                        label="ideal search after wrong cue" if i == 1 else None)
            if not ax.lines:
                ax.axis("off")
        axs[i, 0].set_ylabel("perf@k")
    for ax in axs[-1]:
        ax.set_xlabel("attempt k")
    h, lab = [], []
    for ax in axs.ravel():
        for a, b in zip(*ax.get_legend_handles_labels()):
            if b not in lab:
                h.append(a)
                lab.append(b)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("DSRL clutter: cue-corruption kernel during training vs. test cue condition (perf@k)\n"
                 "line = seed mean, band = seed min-max", fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    os.makedirs(LOG_ROOT / "plots", exist_ok=True)
    out = LOG_ROOT / "plots" / "dsrl_swap.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
