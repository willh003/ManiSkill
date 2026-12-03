"""RollBallDyn (hidden rolling deceleration): ICL vs Markov, trained on a wide vs narrow range of u.

--metric perf (default): reads <run>/perf.json (eval_perf_dyn.py; every episode runs all K attempts).
  Row 1: perf@k = success rate of attempt k itself. Row 2: final ball-goal distance of attempt k (all episodes).
--metric pass: reads <run>/results.json (training-time final eval; episode stops at the first success).
  Row 1: pass@k = success within k attempts. Row 2: distance of attempt k over attempts that happened.
u-aware reference dyn-rollball-privileged-{wide,narrow}-s0 (K=1, true u given) is a dashed horizontal line.
Regions: narrow |u|<=.25, wide |u|<=.7, val .7-.8, test .8-1.
Seed means, min-max band. Colors: ICL blue (wide dark, narrow light), Markov grey (wide light, narrow dark), u-aware pink.
Usage: python plot_dyn.py [--metric perf|pass] [--out PATH]
"""
import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ppo_dyn import LOG_ROOT  # noqa: E402

REG = ["narrow", "wide", "val", "test"]
TITLE = {"narrow": "|u| ≤ 0.25", "wide": "|u| ≤ 0.7 (train)", "val": "val: 0.7 < |u| ≤ 0.8", "test": "test: 0.8 < |u| ≤ 1",
         "win_train": "train windows: |u| in [0,.25]∪[.4,.6]∪[.75,1]", "win_val": "val gap: .25 < |u| < .4",
         "win_test": "test gap: .6 < |u| < .75"}
WIN_REG = ["win_train", "win_val", "win_test"]
TITLE.update({"winA_train": "train: |u| in [0,.2]∪[.8,1]", "winA_val": "val: |u| in (.2,.35)∪(.65,.8)",
              "winA_test": "test gap: .35 < |u| < .65", "winB_train": "train: |u| in [.5,1]",
              "winB_val": "val: .3 < |u| < .5", "winB_test": "test: |u| < .3 (between the signs)",
              "comp_train": "train: |u1 - u2| ≤ .5", "comp_val": "val: .5 < |u1 - u2| ≤ 1",
              "comp_test": "test: |u1 - u2| > 1 (mismatched corners)",
              "comp2_train": "train: |u1 - u2| ≤ .3", "comp2_val": "val: .3 < |u1 - u2| ≤ 1"})
# default view: the wide-trained, no-u-input arms (+ u-aware oracle); --all shows every arm (ALL_STYLE)
MAIN_STYLE = {
    "icl-nou-wide": ("#124690", "-", "ICL (no u input), trained on |u| ≤ 0.7"),
    "icl-uobs-wide": ("#B84A0A", "-", "ICL + u input (noisy in training, clean at eval), trained on |u| ≤ 0.7"),
    "icl-cont-wide": ("#0E7A51", "-", "ICL (no u input), trained with all 5 attempts per episode (continue on success)"),
    "markov-nou-wide": ("#a6a6a6", "-", "Markov (no u input), trained on |u| ≤ 0.7"),
    "privileged-wide": ("#E97BA4", "--", "u-aware oracle (true u given, 1 attempt), trained on |u| ≤ 0.7"),
}
# --view far: farther training goals (0.8-1.65 m; evals on the default 0.8-1.3 m goals) vs the default-goal arms
FAR_STYLE = {
    "icl-cont-farlong": ("#0b2a57", "-", "ICL (no u input, continue on success), far training goals, 100M steps"),
    "icl-cont-far": ("#124690", "-", "ICL (no u input, continue on success), far training goals, 30M steps"),
    "icl-cont-wide": ("#7fa3d9", "-", "ICL (no u input, continue on success), default training goals"),
    "markov-far": ("#a6a6a6", "-", "Markov (no u input), far training goals"),
    "privileged-far": ("#E97BA4", "--", "u-aware oracle (true u, 1 attempt), far training goals"),
    "privileged-wide": ("#f2b5cc", ":", "u-aware oracle (true u, 1 attempt), default training goals"),
}
WINA_STYLE = {"icl-cont-winA": ("#124690", "-", "ICL (no u input, continue on success)"),
              "markov-winA": ("#a6a6a6", "-", "Markov (no u input)"),
              "privileged-winA": ("#E97BA4", "--", "u-aware oracle (true u, 1 attempt)")}
WINB_STYLE = {k.replace("winA", "winB"): v for k, v in WINA_STYLE.items()}
# --view comp: two hidden factors (decel u1, curve u2); train |u1-u2| <= .5, test the mismatched corners |u1-u2| > 1
COMP_STYLE = {"icl-cont-comp": ("#124690", "-", "ICL (no u input, continue on success)"),
              "markov-comp": ("#a6a6a6", "-", "Markov (no u input)"),
              "privileged-comp": ("#E97BA4", "--", "u-aware oracle (true u1, u2; 1 attempt), trained on |u1-u2| <= .5"),
              "privileged-compall": ("#f2b5cc", ":", "u-aware oracle trained on every (u1, u2) (reference, sees test combos)")}
# --view hide: ball hidden after the release + binary feedback (long/left/success), extrapolation split, vs full-obs arms
HIDE_STYLE = {
    "icl-hide": ("#124690", "-", "ICL, ball hidden after release + binary feedback"),
    "icl-res": ("#B84A0A", "-", "ICL residual on the oracle at nominal u = 0 (ball hidden + binary)"),
    "markov-hide": ("#a6a6a6", "-", "Markov, ball hidden after release + binary feedback"),
    "privileged-hide": ("#E97BA4", "--", "u-aware oracle (true u, 1 attempt), ball hidden after release"),
    "icl-cont-wide": ("#7fa3d9", ":", "ICL, full ball state + metric feedback (earlier run)"),
    "markov-nou-wide": ("#d9d9d9", ":", "Markov, full ball state + metric feedback (earlier run)"),
}
# --view uobs: hidden ball + binary feedback ICL that also gets the damping u as input, by training noise on that input
# (no u input = infinite noise, then sigma .3, .1, 0; blue shades light -> dark); all evaluated with the true u.
# --view uobs_eval: the sigma = .1 runs evaluated with the true u (solid) vs a noisy u = u + .1 N(0,1) (dashed).
# A key "<arm>|<tag>" reads perf_det_<tag>.json instead of perf_det.json.
UOBS_STYLE = {
    "icl-hide": ("#c3d3ee", "-", "ICL, no u input"),
    "icl-hide-un03": ("#7fa3d9", "-", "ICL + u input, training noise sigma = .3"),
    "icl-hide-un01": ("#3f6cb8", "-", "ICL + u input, training noise sigma = .1"),
    "icl-hide-utrue": ("#124690", "-", "ICL + u input, clean u in training"),
}
UOBS_EVAL_STYLE = {
    "icl-hide-un01": ("#124690", "-", "ICL + u input (training noise .1), eval with true u"),
    "icl-hide-un01|un0.1": ("#124690", "--", "ICL + u input (training noise .1), eval with noisy u (u + .1 N(0,1))"),
}
# --view comp2_uobs / comp2_uobs_eval: the same u-input sweep on the two-factor comp2 split (independent noise per factor)
COMP2_UOBS_STYLE = {k.replace("icl-hide", "icl-hide-comp2"): v for k, v in UOBS_STYLE.items()}
COMP2_UOBS_EVAL_STYLE = {k.replace("icl-hide", "icl-hide-comp2"): v for k, v in UOBS_EVAL_STYLE.items()}
# --view feedback: what the attempt token reveals (extrapolation split, ball hidden after release, same init / budget)
FEEDBACK_STYLE = {
    "icl-hide": ("#124690", "-", "direction: long/left + success + strike"),
    "icl-hide-fbsucc": ("#B84A0A", "-", "success flag + strike"),
    "icl-hide-fbphys": ("#0E7A51", "-", "physics: ball speed at .25 s / .5 s + strike (no success)"),
    "icl-hide-fbbinphys": ("#894C12", "-", "direction + physics"),
}
# --view win: interpolation split (train on |u| windows, val / test in the gaps)
WIN_STYLE = {
    "icl-cont-win": ("#124690", "-", "ICL (no u input, continue on success)"),
    "markov-win": ("#a6a6a6", "-", "Markov (no u input)"),
    "privileged-win": ("#E97BA4", "--", "u-aware oracle (true u, 1 attempt)"),
}
ALL_STYLE = {
    "icl-cont-wide": ("#894C12", "-", "ICL (no u input), continue-on-success training"),
    "icl-uobs-wide": ("#892B5D", "-", "ICL + u input (noisy in training, clean at eval)"),
    "icl-wide": ("#124690", "-", "ICL, trained on wide u"),
    "icl-narrow": ("#7fa3d9", "-", "ICL, trained on narrow u"),
    "icl-noaux-wide": ("#B84A0A", "-", "ICL, wide u, no supervised u loss (aux_theta 0)"),
    "icl-nou-wide": ("#0E7A51", "-", "ICL, wide u, no u input anywhere in the policy (from scratch Markov)"),
    "markov-nou-wide": ("#cccccc", ":", "Markov, wide u, no u input (from scratch)"),
    "markov-wide": ("#a6a6a6", "-", "Markov, trained on wide u"),
    "markov-narrow": ("#4d4d4d", "-", "Markov, trained on narrow u"),
    "privileged-wide": ("#E97BA4", "--", "u-aware (true u given), trained on wide u"),
    "privileged-narrow": ("#f2b5cc", "--", "u-aware (true u given), trained on narrow u"),
}


def load(fname, STYLE):
    runs = {}
    for k in STYLE:
        arm, _, tag = k.partition("|")
        fn = fname.replace(".json", f"_{tag}.json") if tag else fname
        # exact seed dirs only (skips superseded *-v0 runs from before the release-detection fix)
        fs = sorted(f for f in glob.glob(str(LOG_ROOT / "runs" / f"dyn-rollball-{arm}-s*" / fn))
                    if Path(f).parent.name.rsplit("-s", 1)[1].isdigit())
        if not fs and k.startswith("privileged") and fname == "perf.json":  # K = 1 (old results.json evals sampled actions): results.json success == perf@1
            fs = sorted(f for f in glob.glob(str(LOG_ROOT / "runs" / f"dyn-rollball-{k}-s*" / "results.json"))
                        if Path(f).parent.name.rsplit("-s", 1)[1].isdigit())
            if fs:
                runs[k] = [{g: dict(v, perf_at_k=v["success_within"]) for g, v in json.load(open(f))["results"].items()}
                           for f in fs]
                continue
        if fs:
            runs[k] = [json.load(open(f))["results"] for f in fs]
    return runs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric", choices=["perf", "pass"], default="perf")
    p.add_argument("--out", default=None)
    p.add_argument("--all", action="store_true", help="every arm (ablations, narrow-trained, u-slot variants)")
    p.add_argument("--view", choices=["main", "far", "win", "winA", "winB", "comp", "comp2", "hide", "uobs", "uobs_eval", "comp2_uobs", "comp2_uobs_eval", "feedback"], default="main")
    p.add_argument("--dist", action="store_true", help="add a second row: final ball-goal distance of attempt k")
    p.add_argument("--exclude", nargs="+", default=[], help="drop these arm keys from the view")
    p.add_argument("--stochastic", action="store_true", help="sampled-action eval (perf.json); default: mean action (perf_det.json)")
    p.add_argument("--arms", nargs="+", default=None, help="only these arm keys, e.g. icl-cont-wide markov-nou-wide")
    a = p.parse_args()
    STYLE = ALL_STYLE if a.all else MAIN_STYLE
    REG_ = REG
    if a.view == "hide":
        STYLE = HIDE_STYLE
    if a.view == "uobs":
        STYLE = UOBS_STYLE
    if a.view == "uobs_eval":
        STYLE = UOBS_EVAL_STYLE
    if a.view == "feedback":
        STYLE = FEEDBACK_STYLE
    if a.view in ("comp2_uobs", "comp2_uobs_eval"):
        STYLE = COMP2_UOBS_STYLE if a.view == "comp2_uobs" else COMP2_UOBS_EVAL_STYLE
        REG_ = ["comp2_train", "comp2_val", "comp_test"]
    if a.view == "far":
        STYLE = FAR_STYLE
    elif a.view == "win":
        STYLE, REG_ = WIN_STYLE, WIN_REG
    elif a.view == "comp":
        STYLE, REG_ = COMP_STYLE, ["comp_train", "comp_val", "comp_test"]
    elif a.view == "comp2":  # curve 0.6, train band |d| <= .3
        STYLE = {k.replace("comp", "comp2").replace("comp2all", "comp2all"): v for k, v in COMP_STYLE.items()}
        REG_ = ["comp2_train", "comp2_val", "comp_test"]
    elif a.view in ("winA", "winB"):
        STYLE = WINA_STYLE if a.view == "winA" else WINB_STYLE
        REG_ = [f"{a.view}_{r}" for r in ("train", "val", "test")]
    STYLE = {k: v for k, v in STYLE.items() if k not in a.exclude}
    if a.arms:
        STYLE = {k: v for k, v in {**ALL_STYLE, **MAIN_STYLE}.items() if k in a.arms}
    a.out = a.out or str(LOG_ROOT / "plots" / (f"dyn_rollball_{a.metric}{'_all' if a.all else ''}{'' if a.view == 'main' else '_' + a.view}{'_stoch' if a.stochastic else ''}.png"))
    key = "perf_at_k" if a.metric == "perf" else "success_within"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    runs = load(("perf.json" if a.stochastic else "perf_det.json") if a.metric == "perf" else "results.json", STYLE)
    nr = 2 if a.dist else 1
    fig, axs = plt.subplots(nr, len(REG_), figsize=(3.4 * max(len(REG_), 4), 6.2 if a.dist else 3.9), squeeze=False)
    summary = {}
    for j, reg in enumerate(REG_):
        for k, (col, ls, lab) in STYLE.items():
            rs = [r[reg] for r in runs.get(k, []) if reg in r]
            if not rs:
                continue
            w = np.array([r[key] for r in rs])
            dk = np.array([r["dist_by_attempt"] for r in rs], dtype=float)
            lab_ = f"{lab} (n={len(rs)})" if j == 0 else None
            if k.startswith("privileged"):  # K = 1 reference
                axs[0, j].axhline(w[:, 0].mean(), color=col, ls=ls, label=lab_)
                summary[f"{reg}/{k}"] = dict(n=len(rs), first=float(w[:, 0].mean()))
                continue
            x = np.arange(1, w.shape[1] + 1)
            m = w.mean(0)
            axs[0, j].plot(x, m, marker="o", ms=3, color=col, ls=ls, label=lab_)
            if len(w) > 1:
                axs[0, j].fill_between(x, w.min(0), w.max(0), color=col, alpha=0.12, lw=0)
            if a.dist:
                axs[1, j].plot(x, np.nanmean(dk, 0), marker="o", ms=3, color=col, ls=ls)
            summary[f"{reg}/{k}"] = dict(n=len(rs), **{key: [float(v) for v in m]},
                                         dist_by_attempt=[float(v) for v in np.nanmean(dk, 0)])
        axs[0, j].set_title(TITLE[reg])
        axs[0, j].set_ylim(0, 1.02)
        axs[nr - 1, j].set_xlabel("attempt k")
        if a.dist:
            axs[1, j].set_ylim(bottom=0)
        for i in range(nr):
            axs[i, j].grid(alpha=0.3)
            axs[i, j].set_xticks(range(1, 6))
    axs[0, 0].set_ylabel(("perf@k: success rate of attempt k" + ("\n(sampled actions)" if a.stochastic else "")) if a.metric == "perf"
                         else "pass@k: success within k attempts")
    if a.dist:
        axs[1, 0].set_ylabel("final ball-goal distance (m)\nof attempt k")
    fig.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12 if a.dist else 0.2, 1, 1))
    fig.savefig(a.out, dpi=150)
    json.dump(summary, open(a.out.replace(".png", ".json"), "w"), indent=1)
    print(a.out)


if __name__ == "__main__":
    main()
