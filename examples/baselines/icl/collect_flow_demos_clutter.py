"""Collect oracle demos for DSRL flow pretraining on PickClutterYCBSearch (dsrl_clutter.py pipeline, step 1).

Oracle: the index-conditioned Markov motor (ppo_clutter --cue_input index, K=1; clutter-idx-k1-g97-nobonus-s{s}, ~.98),
which sees the true target as a one-hot. Each single-attempt episode gets a uniformly random target, independent of the
start state, so over the dataset every state is paired with grasps of every object -> the flow trained on (obs, t) only
(train_flow_clutter.py) is multimodal over the 5 objects and has to be steered.
DART-style coverage: execute mean + --exec_noise * sigma_policy * N(0, I); label every step with the oracle's MEAN action.
Only successful episodes are kept. Per step: obs, t/T_att, action chunk (mean actions at t..t+H-1 of the same episode,
padded with the episode's last action), target, episode id. 90/10 train/val split by episode.
Output: logs/data/flow_demos_clutter_s{seed}.npz
--dyn <dyn_rand set> (randomised dynamics + object-pose noise): oracle = dynamics-aware index motor (--cue_input
index+dyn, clutter-idx-dyn-s{seed}) acting on the TRUE state; the recorded obs is the deployed policy's (noisy object
poses), so the flow learns p(chunk | noisy obs) over all xi. Per step also xi = (d, g, L, sigma).
Output: logs/data/flow_demos_clutter_dyn_s{seed}.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from attempt_env import MultiAttemptEnv, T_ATT
from ppo_clutter import ClutterAgent, LOG_ROOT, load_init


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", default=None, help="default logs/runs/clutter-idx-k1-g97-nobonus-s{seed}/checkpoints/final.pt")
    p.add_argument("--episodes", type=int, default=20000, help="successful episodes to keep")
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--exec_noise", type=float, default=0.5, help="executed action = mean + this * sigma * eps")
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--dyn", default=None, help="dyn_rand set (e.g. train): randomised dynamics + object-pose noise")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    orc = f"clutter-idx-dyn-s{a.seed}" if a.dyn else f"clutter-idx-k1-g97-nobonus-s{a.seed}"
    oracle = a.oracle or str(LOG_ROOT / "runs" / orc / "checkpoints" / "final.pt")
    out = Path(a.out or LOG_ROOT / "data" / f"flow_demos_clutter{'_dyn' if a.dyn else ''}_s{a.seed}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)

    E = MultiAttemptEnv("clutter", a.num_envs, 1, "sparse", T_ATT["clutter"], 0.97, seed=a.seed + 1000, cue_shape=(1, 1, 1),
                        success_bit=True, dyn=a.dyn)
    E.continue_on_success = True
    dev, n, N = E.dev, a.num_envs, E.N
    ck = torch.load(oracle, map_location=dev, weights_only=False)
    ag = ClutterAgent("markov", E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, 1,
                      cue_input="index+dyn" if a.dyn else "index").to(dev)
    ag.E = E
    load_init(ag, oracle, dev)  # exact copy for a matching oracle; zero-padded xi columns for a nominal one (smoke tests)
    ag.eval()
    sigma = ag.logstd.exp()
    dummy = (torch.zeros(N, 1, 1, 1, dtype=torch.uint8, device=dev), torch.arange(N, device=dev))  # uniform targets
    x, y = E.sample_cues(dummy, n, 0.0)
    E.begin(torch.arange(n, device=dev), x, y)

    ep_id = torch.arange(n, device=dev)
    next_id = n
    rec = {k: [] for k in ("obs", "t", "act", "tgt", "ep", "xi")}
    ep_ok = {}
    n_ok = n_done = 0
    hit_hist = torch.zeros(N + 1, device=dev)
    ends = []  # (xi, success) of finished episodes
    t0 = time.time()
    with torch.no_grad():
        while n_ok < a.episodes:
            tf = E.t_frac()
            mean, _ = ag.mean(E.obs_true, tf, E.cue, E.tok, E.k, E.target)  # oracle: true state (+ xi via E.dyn_obs)
            mean = mean.clamp(-1, 1)
            rec["obs"].append(E.obs.cpu())  # what the deployed policy sees (noisy object poses under --dyn)
            rec["xi"].append(torch.stack([E.dyn_d, E.dyn_g, E.dyn_L.float(), E.dyn_sig], 1).cpu())
            rec["t"].append(tf.cpu())
            rec["act"].append(mean.cpu())
            rec["tgt"].append(E.target.cpu())
            rec["ep"].append(ep_id.cpu())
            act = mean + a.exec_noise * sigma * torch.randn_like(mean)
            xi_now = torch.stack([E.dyn_d, E.dyn_g, E.dyn_L.float(), E.dyn_sig], 1)  # before step (auto-reset resamples)
            o = E.step(act, auto_reset_data=dummy)
            dn = o["done"]
            if dn.any():
                di = dn.nonzero().squeeze(1)
                for e_, s_ in zip(ep_id[di].tolist(), o["success"][di].tolist()):
                    ep_ok[e_] = s_
                n_ok += int(o["success"][di].sum())
                n_done += len(di)
                hit_hist += torch.bincount(o["hit"][di] + 1, minlength=N + 1).float()
                ends.append((xi_now[di].cpu(), o["success"][di].float().cpu()))
                ep_id[di] = torch.arange(next_id, next_id + len(di), device=dev)
                next_id += len(di)
            if len(rec["obs"]) % 200 == 0:
                print(f"steps {len(rec['obs'])} episodes {n_done} success {n_ok / max(1, n_done):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {n_done} episodes, success rate {n_ok / n_done:.3f}; hit histogram (none, objects) "
          f"{(hit_hist / n_done).tolist()}")

    obs, t, act, tgt, ep, xi = (torch.stack(rec[k], 1).flatten(0, 1).numpy() for k in ("obs", "t", "act", "tgt", "ep", "xi"))
    # rows are env-major: (env, step), so each episode is a contiguous run
    keep = np.array([ep_ok.get(int(e), False) for e in ep])
    obs, t, act, tgt, ep, xi = obs[keep], t[keep], act[keep], tgt[keep], ep[keep], xi[keep]
    # contiguous runs of equal ep id -> chunk labels
    start = np.r_[0, np.nonzero(np.diff(ep))[0] + 1]
    end = np.r_[start[1:], len(ep)]
    H = a.chunk
    chunk = np.zeros((len(ep), H, act.shape[1]), np.float32)
    for s0, s1 in zip(start, end):
        for h in range(H):
            idx = np.minimum(np.arange(s0, s1) + h, s1 - 1)
            chunk[s0:s1, h] = act[idx]
    # keep exactly a.episodes episodes, split by episode
    rng = np.random.default_rng(a.seed)
    eps = np.unique(ep)
    eps = rng.permutation(eps)[: a.episodes]
    n_val = int(len(eps) * a.val_frac)
    val_eps = set(eps[:n_val].tolist())
    inset = np.isin(ep, eps)
    is_val = np.array([e in val_eps for e in ep])
    np.savez_compressed(out, obs=obs[inset].astype(np.float32), t=t[inset].astype(np.float32), chunk=chunk[inset],
                        tgt=tgt[inset].astype(np.int64), ep=ep[inset].astype(np.int64), val=is_val[inset],
                        xi=xi[inset].astype(np.float32), dyn=str(a.dyn),
                        oracle=oracle, exec_noise=a.exec_noise, success_rate=n_ok / n_done)
    if a.dyn and ends:  # oracle success by factor bin over all finished episodes
        xe, se = torch.cat([x_ for x_, _ in ends]).numpy(), torch.cat([s_ for _, s_ in ends]).numpy()
        for nm, col, edges in (("d", 0, [0, .5, 1, 2, 9]), ("g", 1, [0, .75, 1, 1.25, 9]), ("L", 2, [-.5, .5, 1.5, 2.5, 9]),
                               ("sigma", 3, [0, .005, .01, .015, 1])):
            b = np.digitize(xe[:, col], edges) - 1
            print(f"oracle success by {nm} bins {edges}: " + " ".join(f"{se[b == i].mean():.3f}" if (b == i).any() else "-"
                                                                     for i in range(len(edges) - 1)))
    tg = tgt[inset]
    print(f"saved {out}: {inset.sum()} steps, {len(eps)} episodes ({n_val} val); steps per target "
          f"{np.bincount(tg, minlength=N) / len(tg)}; mean ep len {inset.sum() / len(eps):.1f}")


if __name__ == "__main__":
    main()
