"""Render K-attempt search episodes of a trained PPO agent (local only: needs a renderer).

python video_icl.py --ckpt logs/runs/<run>/checkpoints/final.pt [--split test --alpha 0.5 --n 4 --out logs/videos/x.mp4]
Each panel: one sub-env; text overlay = attempt k, chosen goal g, true target, cue image in the corner.
"""
import argparse
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F

from attempt_env import MultiAttemptEnv
from fmnist_cue import add_noise, load_cues
from models import PPOAgent
from ppo_icl import LOG_ROOT, act


def put_text(img, lines):
    try:
        import cv2
        for i, s in enumerate(lines):
            cv2.putText(img, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    except ImportError:
        pass
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    sd = torch.load(a.ckpt, map_location="cuda")
    args = sd["args"]
    E = MultiAttemptEnv(args["task"], a.n, args["K"], args["feedback"], args["T_att"], args["gamma"],
                        sim_kwargs=dict(render_mode="rgb_array", human_render_camera_configs=dict(width=384, height=384)))
    agent = PPOAgent(args["agent"], args["arch"], E.obs_dim, E.priv_dim, E.act_dim, E.N, E.TD, args["K"]).to(E.dev)
    agent.load_state_dict(sd["agent"])
    agent.eval()
    data = load_cues(E.dev)
    g = torch.Generator(device=E.dev).manual_seed(a.seed)
    x8, y = data[a.split]
    idx = torch.randint(0, len(y), (a.n,), device=E.dev, generator=g)
    cue = add_noise(x8[idx].float() / 255, torch.full((a.n,), a.alpha, device=E.dev), g)
    E.begin(torch.arange(a.n, device=E.dev), cue, y[idx])
    cur_g = torch.zeros(a.n, dtype=torch.long, device=E.dev)
    frames, status = [], ["" for _ in range(a.n)]
    for _ in range(E.K * E.T_att):
        live = E.active.clone()
        act_, _, _, _ = act(agent, E, cur_g, deterministic=True, motor_sample=True)
        o = E.step(act_)
        for i in range(a.n):
            if live[i] and o["success"][i]:
                status[i] = f"SOLVED at attempt {int(o['k_before'][i]) + 1}"
            elif live[i] and o["done"][i]:
                status[i] = "unsolved"
        img = E.env.render().cpu().numpy()  # (n, H, W, 3)
        cues = (E.cue[:, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        panels = []
        for i in range(a.n):
            im = np.ascontiguousarray(img[i])
            c = np.kron(cues[i], np.ones((3, 3), dtype=np.uint8))
            im[-c.shape[0]:, -c.shape[1]:] = c[..., None]
            lines = [f"attempt {min(int(E.k[i]), E.K - 1) + 1}/{E.K}  goal {int(cur_g[i])}  target {int(E.target[i])}", status[i]]
            panels.append(put_text(im, lines))
        frames.append(np.concatenate(panels, 1))
        if not E.active.any():
            break
    out = a.out or str(LOG_ROOT / "videos" / f"{Path(a.ckpt).parents[1].name}-{a.split}-a{a.alpha}.mp4")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=20)
    print(out, status)


if __name__ == "__main__":
    main()
