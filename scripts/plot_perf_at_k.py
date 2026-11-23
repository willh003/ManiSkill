"""perf@k: success in episode k (k=1..8) of the 8-episode meta-episode for recurrent PPO warm-started from PPO-on-train (rl2tr-*), vs the PPO-on-train
baseline (evalpptr-*, single-episode policy -> flat line). Rows: 4 / 8 holes; cols: train / held-out holes. Seed mean (line) + per-seed dots; the failed
4-hole seed 1 (PPO never trained) is excluded. Usage: plot_perf_at_k.py <out png> [ppo eval prefix: evalpptr (40M-step PPO, default) | evalpptrx (PPO extended to ~304M steps)]"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "logs/runs"; BLUE, ORANGE, GREY = "#124690", "#B84A0A", "#6b6b6b"
PP = sys.argv[3] if len(sys.argv) > 3 else "evalpptr"; seeds = {4: [2, 3, 4], 8: [1, 2, 3]}; K = np.arange(1, 9)
J = lambda n: json.load(open(f"{R}/{n}/results.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 2, figsize=(10.5, 7), sharey=True, sharex=True); tab = []
for i, M in enumerate([4, 8]):
    for j, (pre, pk, ttl) in enumerate([("", "train", "train holes"), ("held_", "heldout", "held-out holes (512)")]):
        ax = axs[i, j]
        ppo = [J(f"{PP}-M{M}-s{s}")["expert"][pk] for s in seeds[M]]
        ax.axhline(np.mean(ppo), color=GREY, ls="--", lw=2, label="PPO on train holes (baseline, " + ("~304M" if PP == "evalpptrx" else "40M") + " steps)")
        ax.plot([1] * len(ppo), ppo, "o", color=GREY, ms=4, alpha=0.7)
        for fb, c, lab in [("clean", BLUE, "recurrent PPO, clean feedback"), ("n4cm", ORANGE, "recurrent PPO, 4 cm noisy feedback")]:
            Y = np.array([[J(f"rl2tr-M{M}-{fb}-s{s}")["final"][f"{pre}succ_ep{k}"] for k in K] for s in seeds[M]])
            ax.plot(K, Y.mean(0), "-o", color=c, lw=2, ms=4, label=lab)
            for y in Y: ax.plot(K, y, ".", color=c, alpha=0.35, ms=6)
            tab.append((M, pk, fb, Y.mean(0)[[0, 1, 7]].round(3).tolist()))
        tab.append((M, pk, "ppo", round(float(np.mean(ppo)), 3)))
        ax.set(title=f"{M} holes, {ttl}", ylim=(-0.02, 1.03)); ax.grid(alpha=0.2)
        if i == 1: ax.set_xlabel("episode k within the meta-episode")
        if j == 0: ax.set_ylabel("success in episode k")
axs[0, 0].legend(frameon=False, fontsize=8.5, loc="center right")
fig.tight_layout(); os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True); fig.savefig(sys.argv[1], dpi=150)
for t in tab: print(t)
