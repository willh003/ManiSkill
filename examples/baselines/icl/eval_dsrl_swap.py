"""Evaluate DSRL clutter checkpoints on clean vs. goal-swapped cues (deterministic perf@k, K forced).

Test sets per split (val, test_bg): clean; swap1 = every cue replaced by a clean image of another target (cue always
wrong, search must recover); swap0.5 = half of the cues swapped; emb0.5 / emb0.9 = clean cues, but the cue embedding is
noised as in the --corrupt emb kernel with alpha fixed at 0.5 / 0.9 (eps ~ U[-1,1]^d per meta-episode). Swaps use a fixed generator, so all runs see the same
cues. Works for the noise-kernel runs (dsrl-nolip-hist-corrupt-*) and the swap-kernel runs (--corrupt swap).
Usage: python eval_dsrl_swap.py --runs dsrl-nolip-hist-corrupt-s0 ... [--n 2048]
Output: logs/runs/dsrl-swap-eval/<run>.json  {"<split>/<set>": {perf_at_k, timeout_rate, repeat_rate}}
"""
import argparse
import json
import os

import numpy as np
import torch

import obj_cue
from attempt_env import MultiAttemptEnv, swap_index
from dsrl_clutter import DSRLAgent
from flow_policy import load_flow
from ppo_clutter import CUE_SHAPE, LOG_ROOT, rollout_eval, summarize


def cue_sets(data, split, n, dev):
    x8, y = data[split]
    g = torch.Generator(device=dev).manual_seed(0)
    i = torch.randperm(len(y), device=dev, generator=g)[:n]
    sw = swap_index(y, y[i], g)
    half = torch.rand(len(i), device=dev, generator=g) < 0.5
    return {"clean": (x8[i], y[i]), "swap1": (x8[sw], y[i]), "swap0.5": (x8[torch.where(half, sw, i)], y[i])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--emb_alphas", type=float, nargs="*", default=[0.5, 0.9])
    a = ap.parse_args()
    out_dir = LOG_ROOT / "runs" / "dsrl-swap-eval"
    os.makedirs(out_dir, exist_ok=True)
    for run in a.runs:
        cfg = json.load(open(LOG_ROOT / "runs" / run / "config.json"))["args"]
        E = MultiAttemptEnv("clutter", a.num_envs, cfg["K"], cfg.get("feedback", "sparse"), cfg["T_att"], cfg["gamma"],
                            seed=0, cue_shape=CUE_SHAPE, success_bit=True)
        E.continue_on_success = True
        dev = E.dev
        data = obj_cue.load_cues(dev)
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        t = lambda k: torch.from_numpy(d[k]).to(dev)  # noqa: E731
        data["test_bg"] = (torch.cat([t("x_bg_noise"), t("x_bg_stripes")]),
                           torch.cat([t("y_bg_noise"), t("y_bg_stripes")]).long())
        flow = load_flow(str(LOG_ROOT / "runs" / cfg["flow"].split("logs/runs/")[-1]), dev)
        agent = DSRLAgent(flow, E.priv_dim, E.N, E.TD, cfg["K"], cfg["hist"], cfg["noise_max"]).to(dev)
        agent.E = E
        ck = torch.load(LOG_ROOT / "runs" / run / "checkpoints" / "final.pt", map_location=dev, weights_only=False)
        agent.load_state_dict(ck["agent"])
        agent.eval()
        agent.stochastic_pick = False
        E.set_emb_noise(agent.enc.out, 0.0)
        res = {}
        for split in ("val", "test_bg"):
            cs = cue_sets(data, split, a.n, dev)
            conds = [(nm, xy, None) for nm, xy in cs.items()] + [(f"emb{al:g}", cs["clean"], al) for al in a.emb_alphas]
            for name, (x8, y), al in conds:
                torch.manual_seed(0)
                agent.emb_test = al
                x = x8.float() / 255
                parts = [rollout_eval(agent, E, x[i:i + E.n], y[i:i + E.n]) for i in range(0, len(y), E.n)]
                r = summarize({k: torch.cat([p[k] for p in parts]) for k in parts[0]}, E.K)
                res[f"{split}/{name}"] = dict(perf_at_k=r["perf_at_k"], timeout_rate=r["timeout_rate"],
                                              repeat_rate=r["repeat_rate"])
                print(f"{run} {split}/{name}: {[round(v, 3) for v in r['perf_at_k']]}", flush=True)
                json.dump(res, open(out_dir / f"{run}.json", "w"), indent=1)
        del agent, E
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
