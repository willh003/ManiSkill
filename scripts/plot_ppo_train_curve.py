"""PPO-on-train-holes train-hole success curve (pptr-*), linear x. Colour = number of holes; bold = seed mean (failed 4-hole seed 1 excluded), thin = per-seed
(seed 1 of 4 holes dashed). Usage: plot_ppo_train_curve.py <out png>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "logs/runs"; BLUE, ORANGE = "#124690", "#B84A0A"; seeds = {4: [1, 2, 3, 4], 8: [1, 2, 3]}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7, 4.4))
for M, c in [(4, BLUE), (8, ORANGE)]:
    cs = {}
    for s in seeds[M]:
        L = [json.loads(l) for l in open(f"{R}/pptr-M{M}-s{s}/metrics.jsonl")]
        cs[s] = (np.array([l["step"] for l in L]) / 1e6, np.array([l["train"] for l in L]))
        ax.plot(*cs[s], "--" if (M, s) == (4, 1) else "-", color=c, lw=0.9, alpha=0.4)
    ok = [v for s, v in cs.items() if (M, s) != (4, 1)]; n = min(len(v[0]) for v in ok)
    ax.plot(ok[0][0][:n], np.mean([v[1][:n] for v in ok], 0), color=c, lw=2.5, label=f"{M} holes (mean of {len(ok)} seeds)")
ax.set(xlabel="env steps (M)", ylabel="success on train holes", ylim=(-0.02, 1.03), title="PPO on train holes: train success"); ax.grid(alpha=0.2); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True); fig.savefig(sys.argv[1], dpi=150)
