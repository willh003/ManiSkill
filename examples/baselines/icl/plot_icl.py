"""Success within k attempts (seed means) for the ICL search runs.

Reads logs/runs/icl-<task>-*/results.json (ppo_icl.py, td3_icl.py, oracle.py). Rows = tasks, columns = cue conditions.
Colors: ICL (PPO) blue (sparse light, unitvec dark), Markov expert grey, oracle pink (best classifier per condition),
TD3 ICL orange shades, TD3 Markov brown.
Usage: python plot_icl.py [--out logs/plots/icl_search.png] [--tasks rollball clutter pusht]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ppo_icl import LOG_ROOT  # noqa: E402

COND = ["test/clean", "test/noisy", "train/clean", "train/noisy"]
STYLE = {
    "icl-unitvec": ("#124690", "ICL unit vector (PPO)"),
    "icl-sparse": ("#6f96d1", "ICL sparse (PPO)"),
    "markovclean": ("#4d4d4d", "Markov expert, clean-trained (PPO)"),
    "markov": ("#a6a6a6", "Markov expert, noise-trained (PPO)"),
    "td3-icl-unitvec": ("#B84A0A", "ICL unit vector (TD3)"),
    "td3-icl-sparse": ("#e39a6c", "ICL sparse (TD3)"),
    "td3-markov": ("#894C12", "Markov (TD3)"),
    "oracle-unitvec": ("#E97BA4", "oracle unit vector"),
    "oracle-sparse": ("#f2b5cc", "oracle sparse"),
}


def key_of(r):
    a = r["agent"]
    if "markovclean" in r.get("name", ""):
        return "markovclean"
    if a.startswith("td3-") and "succonly" in r.get("name", ""):
        return None
    if a == "oracle":
        return f"oracle-{r['feedback']}"
    if a.startswith("td3-"):
        return a if a == "td3-markov" else f"{a}-{r['feedback']}"
    return a if a != "icl" else f"icl-{r['feedback']}"


def load(task):
    runs = defaultdict(list)
    for f in glob.glob(str(LOG_ROOT / "runs" / f"icl-{task}-*" / "results.json")):
        r = json.load(open(f))
        if "agent" not in r or "results" not in r or r.get("agent") == "privileged" or r.get("arch") == "flat":
            # skip older icl-* experiments and the end-to-end runs (plot_e2e.py)
            continue
        res = r["results"]
        if r["agent"] == "oracle":  # best of the clean- / noisy-trained classifiers, per condition
            res = {c: max((v[c] for v in res.values()), key=lambda x: x["success_within"][-1]) for c in COND}
        k = key_of(r)
        if k is not None:
            runs[k].append(res)
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["rollball", "clutter", "pusht"])
    p.add_argument("--out", default=str(LOG_ROOT / "plots" / "icl_search.png"))
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig, axs = plt.subplots(len(a.tasks), len(COND), figsize=(3.6 * len(COND), 3.0 * len(a.tasks)), squeeze=False)
    summary = {}
    for i, task in enumerate(a.tasks):
        runs = load(task)
        for j, c in enumerate(COND):
            ax = axs[i, j]
            for k, (col, lab) in STYLE.items():
                if k not in runs:
                    continue
                w = np.array([r[c]["success_within"] for r in runs[k] if c in r])
                if len(w) == 0:
                    continue
                x = np.arange(1, w.shape[1] + 1)
                m = w.mean(0)
                ax.plot(x, m, marker="o", color=col, ms=3, label=f"{lab} (n={len(w)})" if (i, j) == (0, 0) else None,
                        ls="--" if k.startswith("oracle") else "-")
                if len(w) > 1:
                    ax.fill_between(x, w.min(0), w.max(0), color=col, alpha=0.12, lw=0)
                summary[f"{task}/{c}/{k}"] = dict(n=len(w), first=float(m[0]), within_K=float(m[-1]))
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(c)
            if j == 0:
                ax.set_ylabel(f"{task}\nsuccess within k")
            if i == len(a.tasks) - 1:
                ax.set_xlabel("attempts k")
    fig.legend(loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1 / len(a.tasks) + 0.03, 1, 1))
    fig.savefig(a.out, dpi=150)
    json.dump(summary, open(a.out.replace(".png", ".json"), "w"), indent=1)
    print(a.out)


if __name__ == "__main__":
    main()
