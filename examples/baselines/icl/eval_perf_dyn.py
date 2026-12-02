"""perf@k on RollBallDyn: success rate of attempt k itself, with every episode forced to run all K attempts.

A success also ends only the attempt (dyn_env continue_on_success): the start state is restored, a token is written
(final ball-goal offset ~ inside the disc), and the next attempt follows. pass@k (success within k, the training
metric) is recomputed from the same rollouts.
Same eval draws (u, start) as ppo_dyn's final eval (EVAL_SEED per region).
Deterministic (mean action) by default -> <run>/perf_det.json; --stochastic samples actions -> <run>/perf.json.
Usage: python eval_perf_dyn.py RUN_DIR [RUN_DIR ...] [--n 2048] [--num_envs 1024] [--stochastic]
"""
import argparse
import json
from pathlib import Path

import torch

from dyn_env import EVAL_SEED, MultiAttemptDynEnv, hidden_dim, sample_u
from ppo_dyn import DynAgent


@torch.no_grad()
def rollout(agent, E, u, start, deterministic=False):
    m, K = len(u), E.K
    idx = torch.arange(m, device=E.dev)
    E.active[:] = False
    E.begin(idx, u, start)
    E.active[m:] = False
    succ_k = torch.zeros(E.n, K, device=E.dev)
    dist_k = torch.full((E.n, K), float("nan"), device=E.dev)
    for _ in range(K * E.T_att + 1):
        live = E.active.clone()
        mean, _ = agent.mean(E.obs, E.t_frac(), E.u_obs, E.tok, E.k)  # u_obs = u (+ --u_noise)
        a = mean if deterministic else agent.dist(mean).sample()
        k0 = E.k.clone()
        o = E.step(a)
        ei = (live & o["ended"]).nonzero().squeeze(1)
        dist_k[ei, k0[ei]] = o["dist"][ei]
        si = (live & o["success"]).nonzero().squeeze(1)
        succ_k[si, k0[si]] = 1.0
        if not E.active.any():
            break
    return succ_k[:m], dist_k[:m]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--regions", nargs="+", default=["narrow", "wide", "val", "test"])
    p.add_argument("--u_noise", type=float, default=0.0,
                   help="u-input runs: observed u = u + u_noise * N(0,1), drawn once per episode (default 0 = true u); "
                        "writes perf_det_un<u_noise>.json")
    p.add_argument("--u_bias", type=float, default=0.0,
                   help="u-input runs: constant offset added to the observed u (with --u_noise); writes perf_det_ub<u_bias>.json")
    p.add_argument("--stochastic", action="store_true", help="sample actions (default: mean action); writes perf.json "
                   "instead of perf_det.json")
    p.add_argument("--deterministic", action="store_true", help=argparse.SUPPRESS)  # old flag; now the default
    a = p.parse_args()
    a.deterministic = not a.stochastic
    E = None
    for run in a.runs:
        run = Path(run)
        sd = torch.load(run / "checkpoints" / "final.pt", map_location="cuda")
        ra = sd["args"]
        K = ra["K"]
        P = hidden_dim(ra["train_region"])
        hb, fbk = ra.get("hide_ball", False), ra.get("feedback", "full")
        if E is None or E.K != K or E.priv_dim != P or E.hide_ball != hb or E.feedback != fbk:
            if E is not None:
                E.env.close()
            E = MultiAttemptDynEnv(a.num_envs, K, ra["T_att"], ra["gamma"], seed=0, hidden_dim=P, hide_ball=hb, feedback=fbk)
            E.continue_on_success = True
            E.set_precision(1.0)
        E.u_obs_noise, E.u_obs_noise_fixed, E.u_obs_bias = a.u_noise, True, a.u_bias
        if ra.get("curve") is not None:
            E.env.curve = ra["curve"]
        else:
            from mani_skill.envs.tasks.tabletop.roll_ball_dyn import CURVE
            E.env.curve = CURVE
        agent = DynAgent(ra["agent"], E.obs_dim, E.act_dim, E.TD, K, u_slot=not ra.get("no_u_slot", False),
                         u_input=ra.get("u_obs_noise") is not None, P=P, cs_dim=E.cs_dim,
                         residual=ra.get("residual_base") is not None, base_u=ra.get("base_u", 0.0)).to(E.dev)
        agent.load_state_dict(sd["agent"])
        agent.eval()
        torch.manual_seed(0)
        out = {}
        for reg in a.regions:
            g = torch.Generator(device=E.dev).manual_seed(EVAL_SEED[reg])
            u_all = sample_u(reg, a.n, E.dev, g)
            st_all = E.env.sample_start(a.n, g)
            parts = [rollout(agent, E, u_all[i:i + E.n], st_all[i:i + E.n], a.deterministic) for i in range(0, a.n, E.n)]
            s = torch.cat([q[0] for q in parts])
            d = torch.cat([q[1] for q in parts])
            first = torch.where(s.any(1), s.argmax(1).float() + 1, torch.full_like(s[:, 0], K + 1.0))
            out[reg] = dict(perf_at_k=s.mean(0).tolist(), pass_at_k=[(first <= k).float().mean().item() for k in range(1, K + 1)],
                            dist_by_attempt=torch.nanmean(d, 0).tolist())
            # retention / search: P(success at k+1 | success at k), P(success at k+1 | fail at k), and
            # P(success at k+1 | some success at <= k); per-episode success matrix kept for later analysis
            prev_any = s.cumsum(1).clamp(max=1)
            cond = lambda m, nxt: (nxt[m].mean().item() if m.any() else float("nan"))  # noqa: E731
            out[reg].update(
                retain=[cond(s[:, k] > 0, s[:, k + 1]) for k in range(K - 1)],
                recover=[cond(s[:, k] == 0, s[:, k + 1]) for k in range(K - 1)],
                retain_any=[cond(prev_any[:, k] > 0, s[:, k + 1]) for k in range(K - 1)],
                succ=s.to(torch.uint8).tolist())
            print(f"{run.name} {reg}: perf@k {[round(x, 3) for x in out[reg]['perf_at_k']]} "
                  f"pass@k {[round(x, 3) for x in out[reg]['pass_at_k']]} "
                  f"retain {[round(x, 3) for x in out[reg]['retain']]} recover {[round(x, 3) for x in out[reg]['recover']]}",
                  flush=True)
        json.dump(dict(n=a.n, deterministic=a.deterministic, results=out),
                  open(run / (("perf_det" if a.deterministic else "perf") + (f"_un{a.u_noise:g}" if a.u_noise else "")
                             + (f"_ub{a.u_bias:g}" if a.u_bias else "") + ".json"), "w"))


if __name__ == "__main__":
    main()
