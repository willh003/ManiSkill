"""One-figure overview of every RollBallDyn train/test split tried: u-aware oracle train -> test drop vs a reference.

Row 1: schematic of each split (|u| axis for one-factor splits; (u1 decel, u2 curve) square for two-factor splits).
Row 2: success of the u-aware oracle (K = 1) on the split's train region and test region, for
  - the oracle trained on the split's train region (pink), and
  - a reference oracle trained on everything, test region included (grey): privileged-all (|u| in [0, 1]) for one-factor
    splits, privileged-compall / comp2all for two-factor splits. The reference's own drop = how much harder the test
    region is; the gap between the two test points = what the held-out region costs.
Seed means (small dots = seeds). Reads perf.json (eval_perf_dyn) or results.json. Writes logs/plots/dyn_rollball_splits.png
"""
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from ppo_dyn import LOG_ROOT  # noqa: E402

PINK, GREY, TRAIN_C, VAL_C, TEST_C = "#E97BA4", "#8c8c8c", "#7fa3d9", "#e0e0e0", "#B84A0A"
# name, kind, (train windows | band), val, test, oracle arm, reference arm, train region, test region
SPLITS = [
    ("extrapolation", "1d", [(0, .7)], [(.7, .8)], [(.8, 1)], "privileged-wide", "privileged-all", "wide", "test"),
    ("windows", "1d", [(0, .25), (.4, .6), (.75, 1)], [(.25, .4)], [(.6, .75)], "privileged-win", "privileged-all",
     "win_train", "win_test"),
    ("winA: wide middle gap", "1d", [(0, .2), (.8, 1)], [(.2, .35), (.65, .8)], [(.35, .65)], "privileged-winA",
     "privileged-all", "winA_train", "winA_test"),
    ("winB: gap between signs", "1d", [(.5, 1)], [(.3, .5)], [(0, .3)], "privileged-winB", "privileged-all",
     "winB_train", "winB_test"),
    ("decel × curve 0.4, band .5", "2d", .5, 1.0, 1.0, "privileged-comp", "privileged-compall", "comp_train", "comp_test"),
    ("decel × curve 0.6, band .3", "2d", .3, 1.0, 1.0, "privileged-comp2", "privileged-comp2all", "comp2_train",
     "comp_test"),
]


def load(arm, reg):
    vals = []
    for f in sorted(glob.glob(str(LOG_ROOT / "runs" / f"dyn-rollball-{arm}-s[0-9]"))):
        for fn, key in (("perf.json", "perf_at_k"), ("results.json", "success_within")):
            try:
                r = json.load(open(f"{f}/{fn}"))["results"]
            except (FileNotFoundError, KeyError):
                continue
            if reg in r:
                vals.append(r[reg][key][0])
                break
    return np.array(vals)


def schematic(ax, s):
    _, kind, tr, va, te = s[:5]
    if kind == "1d":
        for wins, c in ((tr, TRAIN_C), (va, VAL_C), (te, TEST_C)):
            for a, b in wins:
                ax.add_patch(Rectangle((a, 0), b - a, 1, color=c, lw=0))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([0, .5, 1])
        ax.set_xlabel("|u| (decel)", fontsize=8, labelpad=1)
        ax.set_aspect(0.25)
    else:  # square in (u1, u2); bands |u1 - u2| <= w
        def band(lo, hi, c):
            for sgn in (1, -1):  # region lo < sgn*(u1-u2) <= hi, clipped to the square
                xs = np.linspace(-1, 1, 400)
                ys_hi = np.clip(xs - sgn * lo, -1, 1) if sgn == 1 else np.clip(xs + lo, -1, 1)
                ys_lo = np.clip(xs - sgn * hi, -1, 1) if sgn == 1 else np.clip(xs + hi, -1, 1)
                lo_, hi_ = np.minimum(ys_lo, ys_hi), np.maximum(ys_lo, ys_hi)
                ax.add_patch(Polygon(np.r_[np.c_[xs, lo_], np.c_[xs[::-1], hi_[::-1]]], color=c, lw=0))
        band(1.0, 2.0, TEST_C)
        band(tr, 1.0, VAL_C)
        band(0, tr, TRAIN_C)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect(1)
        ax.set_xticks([-1, 1])
        ax.set_yticks([-1, 1])
        ax.set_xlabel("u1 (decel)", fontsize=8, labelpad=1)
        ax.set_ylabel("u2 (curve)", fontsize=8, labelpad=0)
    ax.tick_params(labelsize=7)
    ax.set_title(s[0], fontsize=8)


def main():
    n = len(SPLITS)
    fig = plt.figure(figsize=(2.2 * n, 6.0))
    gs = fig.add_gridspec(2, n, height_ratios=[1, 2.4], hspace=0.35, wspace=0.35)
    ax = fig.add_subplot(gs[1, :])
    summary = {}
    for i, s in enumerate(SPLITS):
        schematic(fig.add_subplot(gs[0, i]), s)
        _, _, _, _, _, arm, ref, rtr, rte = s
        for dx, a, col, lab in ((-0.12, arm, PINK, "oracle trained on the split's train region"),
                                (0.12, ref, GREY, "reference oracle trained on everything (test included)")):
            tr, te = load(a, rtr), load(a, rte)
            if len(tr) == 0 or len(te) == 0:
                ax.text(i + dx, 0.08, "pending", rotation=90, ha="center", va="bottom", fontsize=7, color=col)
                continue
            x0, x1 = i + dx - 0.07, i + dx + 0.07
            ax.annotate("", xy=(x1, te.mean()), xytext=(x0, tr.mean()),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=12))
            ax.plot([x0], [tr.mean()], "o", color=col, ms=7, label=lab if i == 0 or (i == 4 and a == ref) else None)
            ax.plot([x0] * len(tr), tr, ".", color=col, ms=3, alpha=0.6)
            ax.plot([x1] * len(te), te, ".", color=col, ms=3, alpha=0.6)
            ax.text(i + dx, min(tr.mean(), te.mean()) - 0.045, f"{te.mean() - tr.mean():+.2f}", ha="center",
                    va="top", fontsize=8, color=col, fontweight="bold")
            summary[f"{s[0]}/{a}"] = dict(train=tr.tolist(), test=te.tolist())
    ax.set_xticks(range(n))
    ax.set_xticklabels([s[0] for s in SPLITS], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("success (1 attempt)\ntrain region → test region")
    ax.grid(axis="y", alpha=0.3)
    h, l_ = ax.get_legend_handles_labels()
    seen = dict(zip(l_, h))
    from matplotlib.patches import Patch
    extra = [Patch(color=TRAIN_C, label="train region"), Patch(color=VAL_C, label="val"),
             Patch(color=TEST_C, label="test region")]
    fig.legend(list(seen.values()) + extra, list(seen.keys()) + [p.get_label() for p in extra], loc="lower center",
               ncol=3, fontsize=8, frameon=False)
    fig.subplots_adjust(bottom=0.14, top=0.93, left=0.07, right=0.99)
    out = LOG_ROOT / "plots" / "dyn_rollball_splits.png"
    fig.savefig(out, dpi=150)
    json.dump(summary, open(str(out).replace(".png", ".json"), "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
