"""Render K-attempt RollBallDyn episodes of a trained ppo_dyn agent (local only: needs a renderer).

python video_dyn.py logs/runs/<run> [--region test --n 32 --seed 0 --per_case 2]
Runs n episodes from the region (natural episodes: a success ends the episode), then writes one mp4 per selected
episode into logs/videos/<run>/:
  fail_then_success_*.mp4  attempt 1 fails, a later attempt succeeds
  fail_all_*.mp4           all K attempts fail
plus a grid of all selected episodes. Overlay: u, decel, attempt k, previous attempts' outcome (miss, release speed).
The last frame of each attempt is held ~0.6 s with its outcome before the sim is restored.
"""
import argparse
from pathlib import Path

import imageio
import numpy as np
import torch

from dyn_env import EVAL_SEED, MultiAttemptDynEnv, sample_u
from ppo_dyn import DynAgent

LOG_ROOT = Path(__file__).resolve().parents[3] / "logs"
HOLD = 12


def put_text(img, lines, color=(0, 0, 0)):
    """Copy of img with a white text strip (8 lines) on top; the last line in `color`."""
    import cv2
    strip = np.full((8 * 22 + 10, img.shape[1], 3), 255, dtype=np.uint8)
    for i, s in enumerate(lines):
        c = color if i == len(lines) - 1 and i >= 2 else (0, 0, 0)
        cv2.putText(strip, s, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    return np.concatenate([strip, img], 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--region", default="test")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per_case", type=int, default=2)
    p.add_argument("--size", type=int, default=384)
    a = p.parse_args()
    run = Path(a.run)
    sd = torch.load(run / "checkpoints/final.pt", map_location="cuda")
    ra = sd["args"]
    K = ra["K"]
    E = MultiAttemptDynEnv(a.n, K, ra.get("T_att", 100), ra.get("gamma", 0.98), seed=a.seed,
                           sim_kwargs=dict(render_mode="rgb_array",
                                           human_render_camera_configs=dict(width=a.size, height=a.size)))
    E.set_precision(1.0)
    ag = DynAgent(ra["agent"], E.obs_dim, E.act_dim, E.TD, K, u_slot=not ra.get("no_u_slot", False),
                  u_input=ra.get("u_obs_noise") is not None).to(E.dev)
    ag.load_state_dict(sd["agent"])
    ag.eval()
    torch.manual_seed(a.seed)
    g = torch.Generator(device=E.dev).manual_seed(EVAL_SEED[a.region] + 1000 * (a.seed + 1))
    u = sample_u(a.region, a.n, E.dev, g)
    st = E.env.sample_start(a.n, g)
    E.begin(torch.arange(a.n, device=E.dev), u, st)
    decel = 0.5 * 2 ** u
    frames = [[] for _ in range(a.n)]
    hist = [[] for _ in range(a.n)]  # per-attempt outcome strings
    outcome = [None] * a.n  # list of bools per attempt
    succ_hist = [[] for _ in range(a.n)]
    prev = E.env.render().cpu().numpy()

    def header(i):
        return [f"{a.region} u={u[i]:+.2f}  decel={decel[i]:.2f} m/s^2 (hidden)",
                f"attempt {min(int(E.k[i]), K - 1) + 1}/{K}"] + hist[i]

    with torch.no_grad():
        for _ in range(K * E.T_att + 1):
            live = E.active.clone()
            mean, _ = ag.mean(E.obs, E.t_frac(), E.u_obs, E.tok, E.k)
            o = E.step(ag.dist(mean).sample())
            img = E.env.render().cpu().numpy()
            for i in live.nonzero().squeeze(1).tolist():
                if o["ended"][i]:
                    kk = int(o["k_before"][i]) + 1
                    if o["success"][i]:
                        s = f"  #{kk}: SUCCESS"
                    else:
                        miss = float(o["dist"][i])
                        why = "off table" if o["off"][i] else ("timeout" if o["timeout"][i] else f"missed by {miss * 100:.0f} cm")
                        s = f"  #{kk}: {why}, release {float(o['release'][i]):.2f} m/s"
                    succ_hist[i].append(bool(o["success"][i]))
                    end = prev[i]
                    col = (0, 140, 0) if o["success"][i] else (200, 0, 0)
                    lines = header(i)[:2] + hist[i] + [s]
                    for _ in range(HOLD):
                        frames[i].append(put_text(end, lines, col))
                    hist[i].append(s)
                    if not o["done"][i]:
                        frames[i].append(put_text(img[i], header(i)))
                else:
                    frames[i].append(put_text(img[i], header(i)))
            prev = img
            if not E.active.any():
                break
    out = LOG_ROOT / "videos" / run.name
    out.mkdir(parents=True, exist_ok=True)
    cases = {"fail_then_success": [i for i in range(a.n) if succ_hist[i][:1] == [False] and any(succ_hist[i])],
             "fail_all": [i for i in range(a.n) if not any(succ_hist[i])]}
    sel = []
    for name, ids in cases.items():
        print(f"{name}: {len(ids)}/{a.n} episodes", [(i, f"u={u[i]:+.2f}", len(succ_hist[i])) for i in ids])
        for j, i in enumerate(ids[:a.per_case]):
            f = out / f"{a.region}_{name}_{j}.mp4"
            imageio.mimsave(f, frames[i], fps=20)
            sel.append((name, i))
            print(f)
    if sel:  # grid: one row per case, padded with the last frame
        T = max(len(frames[i]) for _, i in sel)
        pad = lambda fr: fr + [fr[-1]] * (T - len(fr))
        rows = {}
        for name, i in sel:
            rows.setdefault(name, []).append(pad(frames[i]))
        w = max(len(r) for r in rows.values())
        blank = np.full_like(frames[sel[0][1]][0], 255)
        grid = []
        for t in range(T):
            grid.append(np.concatenate([np.concatenate([r[c][t] if c < len(r) else blank for c in range(w)], 1)
                                        for r in rows.values()], 0))
        f = out / f"{a.region}_grid.mp4"
        imageio.mimsave(f, grid, fps=20)
        print(f)


if __name__ == "__main__":
    main()
