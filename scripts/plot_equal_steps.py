"""PPO (extended to ~304M env steps, segments pptr-M*-s*[-g2..g9]) vs recurrent PPO (rl2tr-*, warm-started from the 40M PPO ckpt, episode 8) at equal env steps.
x = cumulative env steps from scratch (recurrent: 40M PPO expert + 0.82M per BC/PPO iter). Rows: 4 / 8 holes; cols: train / held-out (same shared-peg protocol).
Bold = seed mean over seeds {4 holes: 2,3,4; 8 holes: 1,2,3} (4-hole seed 1 excluded: its recurrent runs warm-started from a failed PPO), thin = per-seed.
Usage: plot_equal_steps.py <out png>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "logs/runs"; BLUE, ORANGE, GREY = "#124690", "#B84A0A", "#6b6b6b"; S0 = 39.98e6; SEG = 1007 * 32768; PER = 1024 * 800
seeds = {4: [2, 3, 4], 8: [1, 2, 3]}
Lj = lambda n: [json.loads(l) for l in open(f"{R}/{n}/metrics.jsonl")]
def ppo(M, s, k):
    xs, ys = [], []
    for g in range(1, 10):
        for l in Lj(f"pptr-M{M}-s{s}" + ("" if g == 1 else f"-g{g}")):
            if g > 1 and l["step"] == 0: continue
            xs.append((0 if g == 1 else S0 + (g - 2) * SEG) + l["step"]); ys.append(l[k])
    return np.array(xs) / 1e6, np.array(ys)
def rec(M, s, fb, k):
    m = [l for l in Lj(f"rl2tr-M{M}-{fb}-s{s}") if k in l]
    return (S0 + (np.array([l["step"] for l in m]) + 1) * PER) / 1e6, np.array([l[k] for l in m])
def mean(cs):
    n = min(len(c[0]) for c in cs); return cs[0][0][:n], np.mean([c[1][:n] for c in cs], 0)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True, sharey=True); tab = []
for i, M in enumerate([4, 8]):
    for j, (kp, kr, ttl) in enumerate([("train", "eval_succ_ep8", "train holes"), ("heldout", "eval_held_succ_ep8", "held-out holes (512)")]):
        ax = axs[i, j]
        for lab, c, get in [("PPO on train holes", GREY, lambda s: ppo(M, s, kp)), ("recurrent PPO, clean feedback (ep 8)", BLUE, lambda s: rec(M, s, "clean", kr)),
                            ("recurrent PPO, 4 cm noisy feedback (ep 8)", ORANGE, lambda s: rec(M, s, "n4cm", kr))]:
            cs = [get(s) for s in seeds[M]]
            for x, y in cs: ax.plot(x, y, color=c, lw=0.8, alpha=0.3)
            x, y = mean(cs); ax.plot(x, y, color=c, lw=2.3, label=lab)
            tab.append((M, kp, lab, round(float(np.mean([c_[1][-5:].mean() for c_ in cs])), 3)))
        ax.set(title=f"{M} holes, {ttl}", ylim=(-0.02, 1.03)); ax.grid(alpha=0.2); ax.axvline(S0 / 1e6, color="k", lw=0.8, alpha=0.3)
        if i == 1: ax.set_xlabel("cumulative env steps (M)")
        if j == 0: ax.set_ylabel("success")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.05, 1, 1)); os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True); fig.savefig(sys.argv[1], dpi=150)
print("mean of last 5 evals per seed, then seed mean:")
for t in tab: print(t)
