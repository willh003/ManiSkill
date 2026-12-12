"""perf@k (deterministic, seed mean) of the DSRL clutter variants (dsrl_clutter.py) (no-LoLip flow).

Blue = pi(w | corrupt(s), h), plum = Markov pi(w | corrupt(s)), orange = pi(w | s, h), grey = Markov pi(w | s);
pink = index oracle (true target, ~.98).
Usage: python plot_dsrl_clutter.py [--splits test_bg/clean val/noisy ...] [--out logs/plots/dsrl_clutter.png]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_clutter_latent import ROOT, load

ARMS = [  # (label, run prefix, color, linestyle); no-LoLip flow (LoLip-50 runs cancelled)
    ("π(w|corrupt(s),h)", "dsrl-nolip-hist-corrupt", "#124690", "-"),
    ("Markov π(w|corrupt(s))", "dsrl-nolip-markov-corrupt", "#892B5D", "-"),
    ("π(w|s,h)", "dsrl-nolip-hist", "#B84A0A", "-"),
    ("Markov π(w|s)", "dsrl-nolip-markov", "#888888", "-"),
]
ORACLE = 0.98  # index motor given the true target (clutter-idx-k1-g97-nobonus, test_bg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val/clean", "test_bg/clean"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default=os.path.join(ROOT, "../plots", "dsrl_clutter.png"))
    a = ap.parse_args()
    fig, axs = plt.subplots(1, len(a.splits), figsize=(4.6 * len(a.splits), 4.0), squeeze=False)
    for ax, split in zip(axs[0], a.splits):
        print(f"== {split}")
        for label, prefix, color, ls in ARMS:
            ys = [y for y in (load(prefix, s, split) for s in a.seeds) if y is not None]
            if not ys:
                print("missing", prefix)
                continue
            m = np.mean(ys, 0)
            ax.plot(np.arange(1, len(m) + 1), m, ls, color=color, lw=2.4 if color == "#124690" and ls == "-" else 1.6,
                    marker="o", ms=4, label=f"{label} (n={len(ys)})")
            if len(ys) > 1:  # shaded = seed range (min..max); per-eval binomial SE is ~.01 at 2048 episodes
                ax.fill_between(np.arange(1, len(m) + 1), np.min(ys, 0), np.max(ys, 0), color=color, alpha=0.15, lw=0)
            print(f"{label:45s} " + " ".join(f"{v:.3f}" for v in m))
        ax.axhline(ORACLE, color="#E97BA4", ls=":", lw=1.5, label="Index oracle (true target)")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("attempt k")
        ax.set_ylabel("perf@k (success of attempt k)")
        ax.set_title(split)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0][0].legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.suptitle("PickClutterYCBSearch DSRL (no-LoLip flow, 100M): perf@k, deterministic; line = mean of 2 seeds, band = seed range")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
