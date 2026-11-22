"""Train-hole success curves: PPO on train holes (pptr-*) and recurrent PPO warm-started from it (rl2tr-*). Same deterministic eval on the train holes
(shared-peg protocol, every few iters). x = cumulative env steps from scratch: PPO 0..40M; recurrent starts at 40M (cost of its PPO expert), then BC
(12 iters x 0.82M) and recurrent PPO (300 iters x 0.82M); log x. Recurrent shown for episode 8 (solid) and episode 1 (dashed). Seed mean; failed 4-hole seed 1 excluded.
Usage: plot_train_curves_ppo_rec.py <out png>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "logs/runs"; BLUE, ORANGE, GREY = "#124690", "#B84A0A", "#6b6b6b"; PPO_STEPS = 40e6; PER_IT = 1024 * 800
seeds = {4: [2, 3, 4], 8: [1, 2, 3]}
L = lambda n: [json.loads(l) for l in open(f"{R}/{n}/metrics.jsonl")]
def mean_curve(cs):
    xs = cs[0][0]; n = min(len(c[0]) for c in cs); return xs[:n], np.mean([c[1][:n] for c in cs], 0)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
for ax, M in zip(axs, [4, 8]):
    cs = [(np.array([l["step"] for l in m]), np.array([l["train"] for l in m])) for m in (L(f"pptr-M{M}-s{s}") for s in seeds[M])]
    x, y = mean_curve(cs); ax.plot(np.maximum(x, 1e5), y, color=GREY, lw=2, label="PPO on train holes")
    for fb, c, lab in [("clean", BLUE, "clean feedback"), ("n4cm", ORANGE, "4 cm noisy feedback")]:
        for ep, ls in [(8, "-"), (1, "--")]:
            cs = []
            for s in seeds[M]:
                m = [l for l in L(f"rl2tr-M{M}-{fb}-s{s}") if f"eval_succ_ep{ep}" in l]
                cs.append((PPO_STEPS + np.array([(l["step"] + 1) * PER_IT for l in m]), np.array([l[f"eval_succ_ep{ep}"] for l in m])))
            x, y = mean_curve(cs); ax.plot(x, y, ls, color=c, lw=2, label=f"recurrent PPO, {lab}, episode {ep}")
    ax.axvline(PPO_STEPS, color="k", lw=0.8, alpha=0.4); ax.set_xscale("log"); ax.set(title=f"{M} train holes", xlabel="cumulative env steps (incl. PPO expert's 40M)", ylim=(-0.02, 1.03)); ax.grid(alpha=0.2)
axs[0].set_ylabel("success on train holes"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.12, 1, 1)); os.makedirs(os.path.dirname(sys.argv[1]), exist_ok=True); fig.savefig(sys.argv[1], dpi=150)
