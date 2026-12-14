"""perf@k vs k per randomised-dynamics set for the DSRL dyn variants (+ nominal-flow reference runs).

Reads logs/runs/dsrl-dyn-eval/<run>-s{seed}.json (written by eval_dsrl_dyn.py). One panel per dyn_rand set;
line = seed mean, band = seed min-max. Arms with no files yet are skipped.
Usage: python plot_dsrl_dyn.py [--split test_bg] [--seeds 0 1]
Output: logs/plots/dsrl_dyn_<split>.png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import dyn_rand  # noqa: E402
from ppo_clutter import LOG_ROOT  # noqa: E402

ARMS = [  # (run prefix, label, color, linestyle)
    ("dsrl-dyn-full", "dyn flow: tokens + transitions", "#124690", "-"),
    ("dsrl-dyn-tok", "dyn flow: tokens", "#B84A0A", "-"),
    ("dsrl-dyn-trans", "dyn flow: transitions", "#0E7A51", "-"),
    ("dsrl-dyn-markov", "dyn flow: Markov", "#888888", "-"),
    ("dsrl-nolip-hist-corrupt", "nominal flow: hist (ref)", "#892B5D", "--"),
    ("dsrl-nolip-markov-corrupt", "nominal flow: Markov (ref)", "#BBBBBB", "--"),
]
TITLES = {"nominal": "nominal", "train": "train dist", "interp": "held-out box (interp)",
          "extrap_d_lo": "damping x0.2", "extrap_d_hi": "damping x5", "extrap_g_lo": "gain 0.35",
          "extrap_g_hi": "gain 1.8", "extrap_L3": "latency 3", "extrap_obj": "obj noise 4cm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_bg")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    d = LOG_ROOT / "runs" / "dsrl-dyn-eval"
    sets = dyn_rand.DYN_SETS
    nc = 3
    nr = int(np.ceil(len(sets) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.3 * nr), sharex=True, sharey=True)
    axs = axs.ravel()
    ns = {}
    for prefix, label, col, ls in ARMS:
        res = [json.load(open(f)) for s in a.seeds if os.path.exists(f := d / f"{prefix}-s{s}.json")]
        if not res:
            continue
        ns[prefix] = len(res)
        for ax, ds in zip(axs, sets):
            key = f"{a.split}/clean@{ds}"
            P = np.array([r[key]["perf_at_k"] for r in res if key in r])
            if not len(P):
                continue
            k = np.arange(1, P.shape[1] + 1)
            ax.plot(k, P.mean(0), ls, color=col, marker="o", ms=3, lw=1.8,
                    label=f"{label} (n={len(P)})" if ds == sets[0] else None)
            if len(P) > 1:
                ax.fill_between(k, P.min(0), P.max(0), color=col, alpha=0.15, lw=0)
    for ax, ds in zip(axs, sets):
        ax.set_title(TITLES.get(ds, ds), fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_xticks([1, 2, 3, 4])
        ax.grid(alpha=0.3)
    for ax in axs[len(sets):]:
        ax.axis("off")
    for ax in axs[(nr - 1) * nc:]:
        ax.set_xlabel("attempt k")
    for ax in axs[::nc]:
        ax.set_ylabel("perf@k")
    fig.legend(loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f"DSRL clutter, randomised dynamics: perf@k on {a.split}/clean\n"
                 "line = seed mean, band = seed min-max", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    os.makedirs(LOG_ROOT / "plots", exist_ok=True)
    out = LOG_ROOT / "plots" / f"dsrl_dyn_{a.split}.png"
    fig.savefig(out, dpi=130)
    print("saved", out, ns)


if __name__ == "__main__":
    main()
