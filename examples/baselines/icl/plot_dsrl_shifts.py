"""Plot the DSRL clutter test-time shift battery (eval_dsrl_shifts.py), seed mean.

Per shift and variant: solid bar = perf@1 (success of attempt 1), light bar on top = perf@4 - perf@1 (gain from
searching over attempts 2-4); whisker = seed min-max of perf@4. Rows: dynamics, actuation / sensing, cue image.
Dynamics and actuation rows use --split (val = in-distribution cue, isolates the shift; test_bg = shifted cue);
the cue row is always clean cue-image splits.
Usage: python plot_dsrl_shifts.py [--split val|test_bg] [--out logs/plots/dsrl_shifts_<split>.png]
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../logs/runs/dsrl-shift-eval")
ARMS = [("π(w|corrupt(s),h)", "dsrl-nolip-hist-corrupt", "#124690"),
        ("Markov π(w|corrupt(s))", "dsrl-nolip-markov-corrupt", "#892B5D"),
        ("π(w|s,h)", "dsrl-nolip-hist", "#B84A0A"),
        ("Markov π(w|s)", "dsrl-nolip-markov", "#888888")]
ROWS = [
    ("dynamics", ["none", "mass0.5", "mass2", "mass4", "mass8", "fric0.05", "fric0.1", "fric1.0", "gain0.25", "gain0.5",
                  "gain2", "damp0.3", "damp3"]),
    ("actuation / sensing", ["none", "act_gain0.5", "act_gain0.75", "act_gain1.5", "act_noise0.2", "act_noise0.5",
                             "act_noise1.0", "delay1", "delay2", "delay4", "obs_noise0.1", "obs_noise0.3",
                             "obs_noise1.0"]),
    ("cue image (clean)", ["test", "view_low", "view_top", "near", "far", "roll90", "roll180", "blur", "lowres", "bright",
                           "dark", "tint", "distractor", "occlude", "hue", "gray", "combo", "bg"]),
]
LABEL = {"none": "train dyn.", "mass0.5": "mass ×.5", "mass2": "mass ×2", "mass4": "mass ×4", "mass8": "mass ×8",
         "fric0.05": "friction .05", "fric0.1": "friction .1", "fric1.0": "friction 1", "gain0.25": "PD gain ×.25",
         "gain0.5": "PD gain ×.5", "gain2": "PD gain ×2", "damp0.3": "damping ×.3", "damp3": "damping ×3",
         "act_gain0.5": "act. gain .5", "act_gain0.75": "act. gain .75", "act_gain1.5": "act. gain 1.5",
         "act_noise0.2": "act. noise .2", "act_noise0.5": "act. noise .5", "act_noise1.0": "act. noise 1",
         "delay1": "delay 1", "delay2": "delay 2", "delay4": "delay 4", "obs_noise0.1": "obs noise .1σ",
         "obs_noise0.3": "obs noise .3σ", "obs_noise1.0": "obs noise 1σ", "test": "test (ID)", "bg": "background"}


def load_all():
    res = {}
    for f in glob.glob(os.path.join(ROOT, "*.json")):
        for shift, runs in json.load(open(f)).items():
            for run, r in runs.items():
                res.setdefault(shift, {}).setdefault(run, {}).update(r)
    return res


def get(res, row, shift, run, split):
    """perf_at_k for one (shift, run) cell, or None."""
    if row.startswith("cue"):
        if shift == "bg":
            return res.get("none", {}).get(run, {}).get("test_bg", {}).get("perf_at_k")
        return res.get("cue", {}).get(run, {}).get(f"cue_{shift}", {}).get("perf_at_k")
    return res.get(shift, {}).get(run, {}).get(split, {}).get("perf_at_k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test_bg"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "../../plots", f"dsrl_shifts_{a.split}.png")
    res = load_all()
    fig, axs = plt.subplots(len(ROWS), 1, figsize=(17, 4.2 * len(ROWS)))
    w = 0.8 / len(ARMS)
    for ax, (row, shifts) in zip(axs, ROWS):
        for i, (label, prefix, color) in enumerate(ARMS):
            for j, sh in enumerate(shifts):
                ps = [p for p in (get(res, row, sh, f"{prefix}-s{s}", a.split) for s in a.seeds) if p is not None]
                if not ps:
                    continue
                p = np.array(ps)
                p1, p4 = p[:, 0].mean(), p[:, -1].mean()
                x = j + (i - (len(ARMS) - 1) / 2) * w
                ax.bar(x, p1, w * 0.92, color=color, label=f"{label}: attempt 1" if j == 0 else None)
                ax.bar(x, max(p4 - p1, 0), w * 0.92, bottom=p1, color=color, alpha=0.35,
                       label=f"{label}: gain by attempt 4" if j == 0 else None)
                if len(ps) > 1:
                    ax.plot([x, x], [p[:, -1].min(), p[:, -1].max()], color="k", lw=0.8)
        ax.axhline(0.98, color="#E97BA4", ls=":", lw=1.3)
        ax.set_xticks(range(len(shifts)))
        ax.set_xticklabels([LABEL.get(s, s) for s in shifts], rotation=30, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-0.6, len(shifts) - 0.4)
        ax.set_ylabel("success")
        sp = "clean cue images" if row.startswith("cue") else f"{a.split}/clean cues"
        ax.set_title(f"{row}  ({sp})", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(fontsize=7.5, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False)
    fig.suptitle("DSRL clutter under test-time shifts (no-LoLip flow, 100M; mean of 2 seeds; solid = attempt 1, "
                 "light = extra by attempt 4, whisker = seed range of attempt 4; pink = index oracle)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    print("saved", os.path.abspath(out))


if __name__ == "__main__":
    main()
