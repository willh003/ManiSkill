"""perf@k (deterministic, seed mean) on clutter-img: latent-intention PPO vs baselines.

Usage: python plot_clutter_latent.py [--split test_bg/clean] [--out logs/plots/...png]
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "../../../logs/runs")

# (label, run prefix, seeds, color, linestyle)
ARMS = [
    ("Latent intention PPO (ours, no index labels)", "clutter-img-latent-ppo-r18", (0, 1), "#124690", "-"),
    ("End-to-end PPO", "clutter-img-distill-mix-ppo-r18", (0, 1), "#888888", "-"),
    ("Markov (no memory)", "clutter-markov-r18-noisyft", (0,), "#BBBBBB", "--"),
    ("ε intent noise PPO", "clutter-img-distill-mix-ppo-eps8-r18", (0, 1), "#B84A0A", "-"),
    ("Index selector (index-supervised)", "clutter-select-newmotor", (0, 1), "#0E7A51", "-"),
    ("Belief bottleneck (index-supervised)", "clutter-img-pick-distill-mix-r18", (0, 1), "#894C12", "-"),
    ("Bayes elimination oracle", "clutter-elim-oracle", (0, 1), "#E97BA4", ":"),
]


def load(prefix, seed, split):
    p = os.path.join(ROOT, f"{prefix}-s{seed}", "results.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    r = d.get("results", d)
    if isinstance(r, str):
        import ast
        r = ast.literal_eval(r)
    if split not in r:
        return None
    return np.array(r[split]["perf_at_k"], dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_bg/clean")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of run prefixes to plot (default: all arms)")
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "../plots", f"clutter_latent_{a.split.replace('/', '_')}.png")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, prefix, seeds, color, ls in ARMS:
        if a.only and prefix not in a.only:
            continue
        ys = [y for y in (load(prefix, s, a.split) for s in seeds) if y is not None]
        if not ys:
            print("missing", prefix)
            continue
        m = np.mean(ys, 0)
        k = np.arange(1, len(m) + 1)
        lw = 2.6 if color == "#124690" else 1.8
        ax.plot(k, m, ls, color=color, lw=lw, marker="o", ms=5, label=f"{label} (n={len(ys)})")
        print(f"{label:45s} " + " ".join(f"{v:.3f}" for v in m))
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("attempt k")
    ax.set_ylabel("perf@k (success of attempt k)")
    ax.set_title(f"PickClutterYCBSearch, {a.split} (deterministic, seed mean)")
    ax.set_ylim(0.4, 1.0)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", os.path.abspath(out))


if __name__ == "__main__":
    main()
