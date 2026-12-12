"""perf@k (deterministic, seed mean) of the DSRL clutter variants (dsrl_clutter.py) vs the latent-intention PPO.

Solid = no-LoLip flow, dashed = LoLip-50 flow (user spec). Blue = pi(w | corrupt(s), h), orange = pi(w | s, h),
grey = Markov pi(w | s); green = latent-intention PPO reference; pink = index oracle (true target, ~.98).
Usage: python plot_dsrl_clutter.py [--splits test_bg/clean val/noisy ...] [--out logs/plots/dsrl_clutter.png]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from plot_clutter_latent import ROOT, load

ARMS = [  # (label, run prefix, color, linestyle)
    ("DSRL π(w|corrupt(s),h)", "dsrl-nolip-hist-corrupt", "#124690", "-"),
    ("DSRL π(w|s,h)", "dsrl-nolip-hist", "#B84A0A", "-"),
    ("DSRL Markov π(w|s)", "dsrl-nolip-markov", "#888888", "-"),
    ("DSRL Markov π(w|corrupt(s))", "dsrl-nolip-markov-corrupt", "#892B5D", "-"),
    ("DSRL π(w|corrupt(s),h), LoLip-50 flow", "dsrl-hist-corrupt", "#124690", "--"),
    ("DSRL π(w|s,h), LoLip-50 flow", "dsrl-hist", "#B84A0A", "--"),
    ("DSRL Markov π(w|s), LoLip-50 flow", "dsrl-markov", "#888888", "--"),
    ("Latent-intention PPO", "clutter-img-latent-ppo-r18", "#0E7A51", "-"),
]
ORACLE = 0.98  # index motor given the true target (clutter-idx-k1-g97-nobonus, test_bg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test_bg/clean", "val/noisy", "val/clean"])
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
    axs[0][0].legend(fontsize=7, loc="center left", frameon=False)
    fig.suptitle("PickClutterYCBSearch: DSRL variants (deterministic, seed mean)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
