"""End-to-end ICL vs Markov, train-on-noisy vs train-on-clean (sparse feedback), success within k attempts.

Reads logs/runs/icl-<task>-e2e-{markov,icl}-{noisy,clean}-s*/results.json (ppo_icl.py --arch flat) and, as a reference,
the classifier + elimination oracle logs/runs/icl-<task>-oracle-sparse/results.json.
Columns: test/clean, test/noisy, val/clean, val/noisy, train/clean, train/noisy. Seed means, min-max band.
Colors: ICL blue (noisy-trained dark, clean-trained light), Markov grey (noisy-trained light, clean-trained dark), oracle pink.
Usage: python plot_e2e.py [--task rollball] [--out logs/plots/icl_e2e_rollball.png]
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ppo_icl import LOG_ROOT  # noqa: E402

COND = ["test/clean", "test/noisy", "val/clean", "val/noisy", "train/clean", "train/noisy"]
STYLE = {
    "icl-noisy": ("#124690", "-", "ICL, trained on noisy cues"),
    "icl-clean": ("#7fa3d9", "-", "ICL, trained on clean cues"),
    "markov-noisy": ("#a6a6a6", "-", "Markov, trained on noisy cues"),
    "markov-clean": ("#4d4d4d", "-", "Markov, trained on clean cues"),
    "oracle": ("#E97BA4", "--", "oracle (classifier + elimination, privileged motor)"),
}


def load(task):
    runs = {}
    for k in STYLE:
        if k == "oracle":
            continue
        rs = [json.load(open(f))["results"] for f in sorted(glob.glob(str(LOG_ROOT / "runs" / f"icl-{task}-e2e-{k}-s*" / "results.json")))]
        if rs:
            runs[k] = rs
    f = LOG_ROOT / "runs" / f"icl-{task}-oracle-sparse" / "results.json"
    if f.exists():
        res = json.load(open(f))["results"]
        keys = set.intersection(*(set(v) for v in res.values()))
        runs["oracle"] = [{c: max((v[c] for v in res.values()), key=lambda x: x["success_within"][-1]) for c in keys}]
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="rollball")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or str(LOG_ROOT / "plots" / f"icl_e2e_{a.task}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    runs = load(a.task)
    fig, axs = plt.subplots(1, len(COND), figsize=(3.2 * len(COND), 3.3), squeeze=False)
    summary = {}
    for j, c in enumerate(COND):
        ax = axs[0, j]
        for k, (col, ls, lab) in STYLE.items():
            w = np.array([r[c]["success_within"] for r in runs.get(k, []) if c in r])
            if len(w) == 0:
                continue
            x = np.arange(1, w.shape[1] + 1)
            m = w.mean(0)
            ax.plot(x, m, marker="o", ms=3, color=col, ls=ls, label=f"{lab} (n={len(w)})" if j == 0 else None)
            if len(w) > 1:
                ax.fill_between(x, w.min(0), w.max(0), color=col, alpha=0.12, lw=0)
            summary[f"{c}/{k}"] = dict(n=len(w), first=float(m[0]), within_K=float(m[-1]))
        ax.set_title(c)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("attempts k")
        ax.grid(alpha=0.3)
    axs[0, 0].set_ylabel(f"{a.task}: success within k")
    fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(out, dpi=150)
    json.dump(summary, open(out.replace(".png", ".json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
