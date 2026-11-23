"""Where does the recurrent policy put the peg after each episode? For a few hole poses, roll out a trained recurrent PPO checkpoint (rl2tr-*) deterministically
for the 8-episode meta-episode and plot the final peg pose f_k (head x, y, yaw arrow; frozen at first success) after episodes k=1..8 (light -> dark), with the true hole
(pink star + arrow) and the prior-mean hole (grey cross). Same env/eval path as rl2_peg.py (eval protocol). Hole sets: first 4 of the 512 held-out holes + 2 train holes.
Usage: plot_recurrent_predictions.py <run name> <out png> [--n-held 4 --n-train 2]"""
import json, os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "baselines", "ppo"))
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rl2_peg import Args, Trainer
from meta_peg import HOLE
BLUE, PINK, GREY = "#124690", "#E97BA4", "#6b6b6b"
run, out = sys.argv[1], sys.argv[2]; R = "logs/runs"
cfg = json.load(open(f"{R}/{run}/config.json"))["args"]
M = cfg["fixed_tasks"]; s = int(run.rsplit("-s", 1)[1])
cfg.update(num_envs=16, out_dir="/tmp/_unused", expert_checkpoint=f"{R}/pptr-M{M}-s{s}/final_ckpt.pt" if os.path.exists(f"{R}/pptr-M{M}-s{s}/final_ckpt.pt") else cfg["expert_checkpoint"])
tr = Trainer(Args(**cfg))
ck = torch.load(f"{R}/{run}/checkpoints/latest.pt", map_location=tr.dev); tr.actor.load_state_dict(ck["actor"])
nh, nt = 4, 2
goals = torch.cat([tr.held_goals[:nh], tr.env.fixed_pool.to(tr.dev)[:nt]]); n = len(goals)
goals = torch.cat([goals, goals[:1].repeat(16 - n, 1)])
r = tr.run_episode("student", goals=goals, seed=cfg["eval_seed"], held=True)
F = torch.stack(tr.env.f_hist, 1)[:n].cpu().numpy()  # (n, n_ep, 7) final peg pose after each episode
H = tr.env.raw[:n, HOLE].cpu().numpy(); HALF = tr.env.raw[:n, 32].cpu().numpy(); succ = r["succ"][:n].cpu().numpy()
yaw = lambda q: 2 * np.arctan2(q[..., 3], q[..., 0])  # quaternion (w,0,0,z) -> yaw
FY = yaw(F[..., 3:]); F[..., 0] += HALF[:, None] * np.cos(FY); F[..., 1] += HALF[:, None] * np.sin(FY)  # peg centre -> peg head (the end that is inserted)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 3, figsize=(12, 7.6)); L = 0.035
cm = matplotlib.colormaps["Blues"]
for i, ax in enumerate(axs.flat):
    hx, hy, hy_ = H[i, 0], H[i, 1], yaw(H[i, 3:])
    ax.plot(0, 0.3, "x", color=GREY, ms=9, mew=2, label="prior-mean hole")
    ax.annotate("", xy=(0 + L * np.cos(math.pi / 2), 0.3 + L * np.sin(math.pi / 2)), xytext=(0, 0.3), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))
    ax.plot(hx, hy, "*", color=PINK, ms=16, mec="k", mew=0.5, label="true hole", zorder=5)
    ax.annotate("", xy=(hx + L * np.cos(hy_), hy + L * np.sin(hy_)), xytext=(hx, hy), arrowprops=dict(arrowstyle="->", color=PINK, lw=2.2), zorder=5)
    P = F[i, :, :2]; ax.plot(P[:, 0], P[:, 1], "-", color=BLUE, lw=0.8, alpha=0.5)
    for k in range(F.shape[1]):
        c = cm(0.25 + 0.75 * k / (F.shape[1] - 1)); px, py, pyaw = F[i, k, 0], F[i, k, 1], yaw(F[i, k, 3:])
        ax.plot(px, py, "o", color=c, ms=7, mec="k", mew=0.4, label="peg head after episode 1 -> 8 (light -> dark)" if k == 0 else None)
        ax.annotate("", xy=(px + L * np.cos(pyaw), py + L * np.sin(pyaw)), xytext=(px, py), arrowprops=dict(arrowstyle="->", color=c, lw=1.2))
        ax.text(px, py, str(k + 1), fontsize=6.5, ha="center", va="center", color="white" if k > 3 else "k")
    kind = "held-out" if i < nh else "train"; err = np.linalg.norm(F[i, :, :2] - H[i, :2], axis=1) * 100
    ax.set_title(f"{kind} hole {i if i < nh else i - nh}: success by episode " + "".join("1" if x else "0" for x in succ[i]) + f"\nxy error (cm): ep1 {err[0]:.1f}, ep2 {err[1]:.1f}, ep8 {err[-1]:.1f}", fontsize=8.5)
    pts = np.vstack([P, [[hx, hy]], [[0, 0.3]]]); ctr = (pts.max(0) + pts.min(0)) / 2; half = max((pts.max(0) - pts.min(0)).max() / 2 + 0.05, 0.1)
    ax.set_xlim(ctr[0] - half, ctr[0] + half); ax.set_ylim(ctr[1] - half, ctr[1] + half); ax.set_aspect("equal"); ax.grid(alpha=0.2)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="lower center", fontsize=9)
fig.suptitle(f"{run}: final peg head pose after each episode (frozen at first success)", fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 0.97)); os.makedirs(os.path.dirname(out), exist_ok=True); fig.savefig(out, dpi=150)
