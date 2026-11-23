"""Per-seed version of plot_equal_steps.py: one figure per seed (out dir/equal_steps_seed{s}.png), same 4 subplots (4 / 8 holes x train / held-out), PPO vs recurrent PPO
(clean / 4 cm noisy, episode 8) at equal cumulative env steps. Seed s = hole set pool_seed s; seed 4 only has 4 holes. 4-hole seed 1: the recurrent runs were warm-started
from the 40M PPO ckpt, which had failed (train 0). Usage: plot_equal_steps_by_seed.py <out dir>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "logs/runs"; BLUE, ORANGE, GREY = "#124690", "#B84A0A", "#6b6b6b"; S0 = 39.98e6; SEG = 1007 * 32768; PER = 1024 * 800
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
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs(sys.argv[1], exist_ok=True)
for s in [1, 2, 3, 4]:
    Ms = [M for M in (4, 8) if os.path.exists(f"{R}/pptr-M{M}-s{s}/metrics.jsonl")]
    fig, axs = plt.subplots(len(Ms), 2, figsize=(11.5, 3.6 * len(Ms) + 0.8), sharex=True, sharey=True, squeeze=False)
    for i, M in enumerate(Ms):
        for j, (kp, kr, ttl) in enumerate([("train", "eval_succ_ep8", "train holes"), ("heldout", "eval_held_succ_ep8", "held-out holes (512)")]):
            ax = axs[i, j]
            for lab, c, get in [("PPO on train holes", GREY, lambda: ppo(M, s, kp)), ("recurrent PPO, clean feedback (ep 8)", BLUE, lambda: rec(M, s, "clean", kr)),
                                ("recurrent PPO, 4 cm noisy feedback (ep 8)", ORANGE, lambda: rec(M, s, "n4cm", kr))]:
                x, y = get(); ax.plot(x, y, color=c, lw=1.8 if c == GREY else 2.2, alpha=0.8 if c == GREY else 1, label=lab)
            ax.set(title=f"seed {s}: {M} holes, {ttl}", ylim=(-0.02, 1.03)); ax.grid(alpha=0.2); ax.axvline(S0 / 1e6, color="k", lw=0.8, alpha=0.3)
            if i == len(Ms) - 1: ax.set_xlabel("cumulative env steps (M)")
            if j == 0: ax.set_ylabel("success")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.06 if len(Ms) == 1 else 0.04, 1, 1)); fig.savefig(f"{sys.argv[1]}/equal_steps_seed{s}.png", dpi=150); plt.close(fig)
