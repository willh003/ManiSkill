"""PPO on RollBallDyn (hidden rolling deceleration u), K-attempt episodes (dyn_env.MultiAttemptDynEnv). End to end.

Agents (one network each, all weights trained by PPO; --init_from warm starts, train-region data only):
  privileged  theta slot = true u (the reference 'theta-aware' policy; also the motor warm start)
  markov      theta slot = 0 (no memory: one strike for every u)
  icl         theta slot = u_hat = theta_head([TFEnc(tokens), k/K]); feat also fed to the policy; aux MSE(u_hat, u)
  --residual_base CKPT (markov/icl, --no_u_slot): a = a_base + motor([obs, t, feat, a_base]), where a_base is the FROZEN
              motor of a privileged (u-aware) run evaluated at a fixed nominal u (--base_u, default 0, the middle of the
              train range), never the true u. The learned part is an explicit per-step correction ("harder / softer than
              the nominal strike") conditioned on the attempt history.
Policy: Gaussian MLP on [obs (incl. goal), theta slot (1), t/T_att, feat (icl)]. The leading columns match across
agents, so privileged -> markov -> icl warm starts copy the first layer and zero-pad new columns (same behaviour at init).
Critic (asymmetric): [obs, u, t/T_att, k/K, tokens].

Regions of u (dyn_env.REGIONS): train on --train_region (wide |u|<=0.7 or narrow |u|<=0.25); periodic eval on val
(0.7<|u|<=0.8); the final eval adds test (0.8<|u|<=1), never used before.
Outputs: logs/runs/<name>/ (config.json, metrics.jsonl, tb/, checkpoints/{last,final}.pt, results.json).
"""
import argparse
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ppo"))
from run_logging import LOG_ROOT, RunDir  # noqa: E402

from dyn_env import EVAL_SEED, MultiAttemptDynEnv, hidden_dim, sample_u  # noqa: E402
from mani_skill.envs.tasks.tabletop.roll_ball_dyn import GOAL_Y_LO  # noqa: E402
from models import TFEnc, mlp  # noqa: E402


def ramp(step, r):
    s0, s1 = r
    return float(min(1.0, max(0.0, (step - s0) / max(1, s1 - s0))))


class DynAgent(nn.Module):
    def __init__(self, agent, obs_dim, act_dim, td, K, logstd_init=-0.5, u_slot=True, u_input=False, P=1, cs_dim=0,
                 residual=False, base_u=0.0):
        super().__init__()
        # residual: frozen u-aware base motor at a fixed nominal u; the motor below outputs a correction to its action
        self.residual = residual
        assert not residual or (agent in ("markov", "icl") and not u_slot and not u_input)
        if residual:
            self.base = mlp(obs_dim + P + 1, act_dim, out_std=0.01 * np.sqrt(2))  # same shape as a privileged motor
            self.base.requires_grad_(False)
            self.register_buffer("base_u", torch.full((P,), float(base_u)))
        # P hidden factors: u is (n,) for P = 1 (all original runs, unchanged shapes), (n, P) otherwise
        self.agent, self.K, self.u_slot, self.u_input, self.P = agent, K, u_slot, u_input, P
        assert not u_input or (agent == "icl" and not u_slot)
        if agent == "icl":
            self.hist = TFEnc(td, K)
            self.feat_dim = self.hist.out + 1
            self.theta_head = mlp(self.feat_dim, P, n=2, out_std=0.01)
        else:
            self.feat_dim = 0
        # u_slot=False: no theta input at all (motor sees [obs, t, feat]); theta_head becomes a detached probe
        # u_input (icl, no u slot): an observed (noisy in training) u appended as the LAST motor input
        self.motor = mlp(obs_dim + (P + 1 if u_slot else 1) + self.feat_dim + P * int(u_input) + act_dim * int(residual),
                         act_dim, out_std=0.01 * np.sqrt(2))
        self.logstd = nn.Parameter(torch.ones(1, act_dim) * logstd_init)
        # cs_dim: live ball state appended LAST to the critic input (--hide_ball; the critic is training-only)
        self.cs_dim = cs_dim
        self.critic = mlp(obs_dim + P + 2 + K * td + cs_dim, 1, out_std=1.0)

    def col(self, u):  # u as (n, P) columns
        return u[:, None] if u.dim() == 1 else u

    def sq(self, x):  # theta_head output back to u's shape
        return x.squeeze(-1) if self.P == 1 else x

    def feat(self, tok, k):
        return torch.cat([self.hist(tok, k), (k.float() / self.K)[:, None]], -1)

    def theta_hat(self, tok, k):
        return self.sq(self.theta_head(self.feat(tok, k)))

    def mean(self, obs, tfrac, u=None, tok=None, k=None):
        """Returns (action mean, u_hat or None)."""
        if self.residual:
            with torch.no_grad():
                ab = self.base(torch.cat([obs, self.base_u.expand(len(obs), -1), tfrac[:, None]], -1))
            if self.agent == "markov":
                return ab + self.motor(torch.cat([obs, tfrac[:, None], ab], -1)), None
            f = self.feat(tok, k)
            uh = self.sq(self.theta_head(f.detach()))  # probe only
            return ab + self.motor(torch.cat([obs, tfrac[:, None], f, ab], -1)), uh
        if self.agent == "privileged":
            return self.motor(torch.cat([obs, self.col(u), tfrac[:, None]], -1)), None
        if not self.u_slot:
            assert self.agent != "privileged"
            if self.agent == "markov":
                return self.motor(torch.cat([obs, tfrac[:, None]], -1)), None
            f = self.feat(tok, k)
            uh = self.sq(self.theta_head(f.detach()))  # probe only: never reaches the policy
            x = [obs, tfrac[:, None], f] + ([self.col(u)] if self.u_input else [])
            return self.motor(torch.cat(x, -1)), uh
        if self.agent == "markov":
            return self.motor(torch.cat([obs, obs.new_zeros(len(obs), self.P), tfrac[:, None]], -1)), None
        f = self.feat(tok, k)
        uh = self.sq(self.theta_head(f))
        return self.motor(torch.cat([obs, self.col(uh), tfrac[:, None], f], -1)), uh

    def value(self, obs, u, tfrac, kfrac, tok, cs=None):
        x = [obs, self.col(u), tfrac[:, None], kfrac[:, None], tok.flatten(1)] + ([cs] if self.cs_dim else [])
        return self.critic(torch.cat(x, -1)).squeeze(-1)

    def dist(self, mean):
        return Normal(mean, self.logstd.expand_as(mean).exp())


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["privileged", "markov", "icl"], default="icl")
    p.add_argument("--train_region", choices=["all", "wide", "narrow", "win_train", "winA_train", "winB_train", "comp_train", "comp_all", "comp2_train"], default="wide")
    p.add_argument("--K", type=int, default=None, help="attempts (default 1 privileged, 5 otherwise)")
    p.add_argument("--T_att", type=int, default=100)
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument("--total_timesteps", type=int, default=30_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--update_epochs", type=int, default=4)
    p.add_argument("--num_minibatches", type=int, default=32)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--target_kl", type=float, default=0.1)
    p.add_argument("--shaping", type=float, default=1.0)
    p.add_argument("--precision_ramp", type=float, nargs=2, default=[0.0, 0.3], help="goal radius 0.25 -> 0.1 (fractions)")
    p.add_argument("--critic_warmup_iters", type=int, default=0)
    p.add_argument("--init_from", default=None, help="checkpoint of an earlier run (train region only)")
    p.add_argument("--aux_theta", type=float, default=1.0, help="icl: weight of MSE(u_hat, u)")
    p.add_argument("--no_u_slot", action="store_true",
                   help="markov/icl: the policy has no theta input (no privileged structure); icl's theta_head is a "
                        "detached probe trained by --aux_theta, in its own optimizer group")
    p.add_argument("--u_obs_noise", type=float, default=None,
                   help="icl --no_u_slot only: also give the policy an observed u = u + sigma*N(0,1), sigma ~ U(0, this) "
                        "per episode in training; evaluation always uses the clean u")
    p.add_argument("--u_obs_noise_fixed", action="store_true",
                   help="with --u_obs_noise s: training noise sigma is exactly s (default: sigma ~ U(0, s) per episode)")
    p.add_argument("--stop_on_success", action="store_true",
                   help="old training mode: a success ends the episode. Default: training episodes always run all K "
                        "attempts (a success pays its bonus, then the start state is restored and a token written like a "
                        "failure; done only after attempt K), so the policy must learn to retain a success. Evals always "
                        "force all K attempts and report perf@k")
    p.add_argument("--continue_on_success", action="store_true", help=argparse.SUPPRESS)  # old flag; now the default
    p.add_argument("--hide_ball", action="store_true",
                   help="the policy sees the ball live until the release and frozen at its release-time state after "
                        "it (never sees it roll); the critic still gets the live ball state")
    p.add_argument("--feedback", choices=["full", "binary", "success", "physics", "binary_physics"], default="full",
                   help="attempt token: full = final ball-goal xy + release speed; binary = long/left/success bits + "
                        "release speed and angle (no metric miss distance); success = success bit + strike; physics = "
                        "ball speed .25 s / .5 s after release + strike (no success or direction); binary_physics = both")
    p.add_argument("--curve", type=float, default=None,
                   help="two-factor regions: heading turn rate (rad/s) at |u2| = 1 (env default CURVE = 0.4); used in "
                        "training and every eval")
    p.add_argument("--train_goal_y_lo", type=float, default=None,
                   help="training only: sample goal y in [this, -0.3] instead of [-0.6, -0.3] (farther goals need harder "
                        "strikes, so the train u range covers the release speeds the test u range needs); evals keep "
                        "the default goals")
    p.add_argument("--residual_base", default=None,
                   help="checkpoint of a privileged (u-aware) run, train region only: frozen base action at --base_u; "
                        "the policy learns a residual on top (needs --no_u_slot). logstd starts at the base's")
    p.add_argument("--base_u", type=float, default=0.0, help="nominal u fed to the frozen base (never the true u)")
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_n", type=int, default=512)
    p.add_argument("--eval_regions", nargs="+", default=None, help="default: val, or <split>_val for <split>_train")
    p.add_argument("--final_eval_n", type=int, default=2048)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--final_only", action="store_true")
    a = p.parse_args()
    a.K = a.K or (1 if a.agent == "privileged" else 5)
    a.name = a.name or f"dyn-rollball-{a.agent}-{a.train_region}-s{a.seed}"
    if a.eval_regions is None:
        a.eval_regions = ([a.train_region.split("_")[0] + "_val" if a.train_region != "comp_all" else "comp_val"]
                          if a.train_region.startswith("comp") else
                          [a.train_region[:-len("_train")] + "_val" if a.train_region.endswith("_train") else "val"])
    return a


@torch.no_grad()
def act(agent, E, deterministic=False):
    mean, _ = agent.mean(E.obs, E.t_frac(), E.u_obs, E.tok, E.k)
    if deterministic:
        return mean, None
    d = agent.dist(mean)
    a = d.sample()
    return a, d.log_prob(a).sum(1)


@torch.no_grad()
def rollout_eval(agent, E, u, start):
    """One K-attempt episode per sub-env; deterministic (mean) actions. Attempts still differ: the policy conditions on
    the attempt tokens, and the GPU contact noise varies between attempts."""
    m = len(u)
    idx = torch.arange(m, device=E.dev)
    E.active[:] = False
    E.begin(idx, u, start)
    E.active[m:] = False
    K = E.K
    attempt_of = torch.full((E.n,), K + 1.0, device=E.dev)  # first successful attempt
    succ_k = torch.zeros(E.n, K, device=E.dev)  # success of attempt k itself (all K attempts are forced)
    dist_k = torch.full((E.n, K), float("nan"), device=E.dev)  # final ball-goal distance of attempt k
    rel_k = torch.full((E.n, K), float("nan"), device=E.dev)
    uerr_k = torch.full((E.n, K), float("nan"), device=E.dev)  # |u_hat - u| at the start of attempt k (icl)
    n_to = torch.zeros(E.n, device=E.dev)
    n_off = torch.zeros(E.n, device=E.dev)
    for _ in range(K * E.T_att + 1):
        live = E.active.clone()
        mean, uh = agent.mean(E.obs, E.t_frac(), E.u_obs, E.tok, E.k)
        if uh is not None:
            st = live & (E.t == 0)
            kk = E.k.clamp(max=K - 1)
            e = (uh - E.u).abs() if E.u.dim() == 1 else (uh - E.u).norm(dim=-1)
            uerr_k[st, kk[st]] = e[st]
        a = mean
        k0 = E.k.clone()
        o = E.step(a)
        end = live & o["ended"]
        ei = end.nonzero().squeeze(1)
        dist_k[ei, k0[ei]] = o["dist"][ei]
        rel_k[ei, k0[ei]] = o["release"][ei]
        sc = live & o["success"]
        attempt_of = torch.where(sc & (attempt_of > K), k0 + 1.0, attempt_of)
        si = sc.nonzero().squeeze(1)
        succ_k[si, k0[si]] = 1.0
        n_to += (live & o["timeout"]).float()
        n_off += (live & o["off"]).float()
        if not E.active.any():
            break
    sl = slice(0, m)
    return dict(attempt_of=attempt_of[sl], succ_k=succ_k[sl], dist_k=dist_k[sl], rel_k=rel_k[sl], uerr_k=uerr_k[sl], n_to=n_to[sl],
                n_off=n_off[sl], u=u)


def summarize(r, K):
    a = r["attempt_of"]
    nanmean = lambda x: [float(v) for v in torch.nanmean(x, 0).tolist()]
    att = a.clamp(max=K).sum().clamp(min=1)
    s = r["succ_k"]
    prev_any = s.cumsum(1).clamp(max=1)
    cond = lambda m, nxt: (nxt[m].mean().item() if m.any() else float("nan"))  # noqa: E731
    out = dict(perf_at_k=s.mean(0).tolist(),  # success rate of attempt k itself (the headline metric)
               success_within=[(a <= k).float().mean().item() for k in range(1, K + 1)],  # pass@k
               retain=[cond(s[:, k] > 0, s[:, k + 1]) for k in range(K - 1)],  # P(succ k+1 | succ k)
               recover=[cond(s[:, k] == 0, s[:, k + 1]) for k in range(K - 1)],  # P(succ k+1 | fail k)
               retain_any=[cond(prev_any[:, k] > 0, s[:, k + 1]) for k in range(K - 1)],
               mean_attempts=a.mean().item(), dist_by_attempt=nanmean(r["dist_k"]), release_by_attempt=nanmean(r["rel_k"]),
               uerr_by_attempt=nanmean(r["uerr_k"]), timeout_rate=(r["n_to"].sum() / att).item(),
               off_rate=(r["n_off"].sum() / att).item())
    # success within K by |u| bin (where in the region it fails); two factors: by |u1 - u2|
    u = r["u"]
    if u.dim() == 2:
        au = (u[:, 0] - u[:, 1]).abs()
        out["by_absd"] = {f"{lo:.2f}-{lo + 0.25:.2f}": (a[(au >= lo) & (au < lo + 0.25)] <= K).float().mean().item()
                          for lo in np.arange(0, 2.0, 0.25) if ((au >= lo) & (au < lo + 0.25)).any()}
        return out
    au = u.abs()
    out["by_absu"] = {f"{lo:.1f}-{lo + 0.1:.1f}": (a[(au >= lo) & (au < lo + 0.1)] <= K).float().mean().item()
                      for lo in np.arange(0, 1.0, 0.1) if ((au >= lo) & (au < lo + 0.1)).any()}
    out["by_sign"] = {s: (a[(r["u"] > 0) == (s == "+")] <= K).float().mean().item() for s in "+-"}
    return out


@torch.no_grad()
def evaluate(agent, E, n, regions):
    agent.eval()
    E.set_precision(1.0)
    noise, E.u_obs_noise = E.u_obs_noise, 0.0  # evaluation always sees the clean u
    cont, E.continue_on_success = E.continue_on_success, True  # perf@k: every episode runs all K attempts
    gylo, E.env.goal_y_lo = E.env.goal_y_lo, GOAL_Y_LO  # evaluation always uses the default goal range
    res = {}
    for reg in regions:
        g = torch.Generator(device=E.dev).manual_seed(EVAL_SEED[reg])
        u_all = sample_u(reg, n, E.dev, g)
        st_all = E.env.sample_start(n, g)
        parts = [rollout_eval(agent, E, u_all[i:i + E.n], st_all[i:i + E.n]) for i in range(0, n, E.n)]
        res[reg] = summarize({k: torch.cat([p[k] for p in parts]) for k in parts[0]}, E.K)
    E.u_obs_noise = noise
    E.continue_on_success = cont
    E.env.goal_y_lo = gylo
    agent.train()
    return res


def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = str(LOG_ROOT / "runs" / args.name)
    run = RunDir(out, args)
    P = hidden_dim(args.train_region)
    E = MultiAttemptDynEnv(args.num_envs, args.K, args.T_att, args.gamma, shaping=args.shaping, seed=args.seed, hidden_dim=P,
                           hide_ball=args.hide_ball, feedback=args.feedback)
    E.u_obs_noise = args.u_obs_noise or 0.0
    E.u_obs_noise_fixed = args.u_obs_noise_fixed
    E.continue_on_success = not args.stop_on_success
    if args.train_goal_y_lo is not None:
        E.env.goal_y_lo = args.train_goal_y_lo
    if args.curve is not None:
        E.env.curve = args.curve
    dev = E.dev
    agent = DynAgent(args.agent, E.obs_dim, E.act_dim, E.TD, args.K, u_slot=not args.no_u_slot,
                     u_input=args.u_obs_noise is not None, P=P, cs_dim=E.cs_dim,
                     residual=args.residual_base is not None, base_u=args.base_u).to(dev)
    if args.residual_base:
        sd = torch.load(args.residual_base, map_location=dev)
        sa = sd.get("args", {})
        assert sa.get("agent") == "privileged" and hidden_dim(sa.get("train_region")) == P, sa
        print(f"residual base {args.residual_base}: train_region={sa.get('train_region')} base_u={args.base_u}")
        agent.base.load_state_dict({k[len("motor."):]: v for k, v in sd["agent"].items() if k.startswith("motor.")})
        with torch.no_grad():
            agent.logstd.copy_(sd["agent"]["logstd"])
    if args.init_from:
        sd = torch.load(args.init_from, map_location=dev)
        sa = sd.get("args", {})
        print(f"init_from {args.init_from}: source agent={sa.get('agent')} train_region={sa.get('train_region')}")
        own = agent.state_dict()
        cp, part = [], []
        for k, v in sd["agent"].items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k] = v.clone()
                cp.append(k)
            elif k == "motor.0.weight" and v.shape[0] == own[k].shape[0] and v.shape[1] < own[k].shape[1]:
                w = torch.zeros_like(own[k])
                w[:, : v.shape[1]] = v
                own[k] = w
                part.append(k)
            elif k == "critic.0.weight":  # token width differs: copy the obs/u/t/k head and the live-ball tail, zero tokens
                cs, src_cs = agent.cs_dim, (6 if sa.get("hide_ball") else 0)
                head = own[k].shape[1] - args.K * E.TD - cs
                w = torch.zeros_like(own[k])
                w[:, :head] = v[:, :head]
                if cs and src_cs == cs:
                    w[:, -cs:] = v[:, -cs:]
                own[k] = w
                part.append(k)
        agent.load_state_dict(own)
        print(f"init_from: copied {len(cp)}, partial {part}, skipped {[k for k in sd['agent'] if k not in cp + part]}")
    critic_p = list(agent.critic.parameters())
    probe = args.no_u_slot and args.agent == "icl"
    actor_p = [p_ for n_, p_ in agent.named_parameters() if p_.requires_grad
               and not n_.startswith("critic.") and not (probe and n_.startswith("theta_head."))]
    groups = [dict(params=critic_p), dict(params=actor_p)]
    if probe:
        groups.append(dict(params=list(agent.theta_head.parameters())))
    # separate groups so the gradient norm is clipped per group: critic gradients must not shrink the actor's
    opt = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)

    T, n = args.num_steps, args.num_envs
    n_iters = args.total_timesteps // (T * n)
    it0, gstep = 0, 0
    ck_last = run.ckpt("last.pt")
    if args.resume and os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        it0, gstep = ck["iter"], ck["gstep"]
        print(f"resumed from {ck_last} at iter {it0}")
    if args.final_only:
        ck = torch.load(run.ckpt("final.pt") if os.path.exists(run.ckpt("final.pt")) else ck_last, map_location=dev)
        agent.load_state_dict(ck["agent"])
        it0 = n_iters

    def save(name, it):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    z = lambda *s, dt=torch.float: torch.zeros(T, n, *s, dtype=dt, device=dev)
    b_obs, b_u, b_tok, b_k, b_t = z(E.obs_dim), z(), z(args.K, E.TD), z(dt=torch.long), z()
    b_u = z() if P == 1 else z(P)
    b_uo = z() if P == 1 else z(P)
    b_cs = z(max(E.cs_dim, 1))
    b_a, b_logp, b_r, b_done, b_v = z(E.act_dim), z(), z(), z(), z()

    def prec(step):
        return ramp(step, [f * args.total_timesteps for f in args.precision_ramp])

    def restart_training():
        E.set_precision(prec(gstep))
        E.begin(torch.arange(n, device=dev), sample_u(args.train_region, n, dev))

    t_start, t_ck = time.time(), time.time()
    zero_stats = lambda: dict(ep=0, succ=0.0, att=0.0, ends=0, asucc=0.0, dist=0.0, to=0.0, off=0.0,
                              ends_k=torch.zeros(args.K, device=dev), succ_k=torch.zeros(args.K, device=dev),
                              pass_k=torch.zeros(args.K, device=dev))
    first_succ = torch.full((args.num_envs,), args.K + 1, device=dev, dtype=torch.long)  # first successful attempt
    stats = zero_stats()
    if it0 < n_iters:
        restart_training()
    for it in range(it0, n_iters):
        E.set_precision(prec(gstep))
        agent.eval()
        for s in range(T):
            b_obs[s], b_u[s], b_tok[s], b_k[s], b_t[s] = E.obs, E.u, E.tok, E.k, E.t_frac()
            b_uo[s] = E.u_obs
            cs = E.critic_state()
            if cs is not None:
                b_cs[s] = cs
            a, logp = act(agent, E)
            with torch.no_grad():
                b_v[s] = agent.value(E.obs, E.u, E.t_frac(), E.k_frac(), E.tok, cs)
            b_a[s], b_logp[s] = a, logp
            k_before = E.k.clone()
            o = E.step(a, train_region=args.train_region)
            # dense reward: raw potential each step; an episode that ends is absorbing: success pays the value of Phi = 1
            # forever, an unsuccessful end pays Phi_end forever (so ending - e.g. striking and missing - is never worse
            # than hovering, and a stop closer to the goal is better). Failed non-final attempts get no bonus.
            fail_end = o["done"] & ~o["success"]
            r = (o["success"].float() + args.shaping * o["phi_end"] * fail_end.float()) / (1 - args.gamma) \
                + args.shaping * E.phi * (~o["done"]).float()
            b_r[s], b_done[s] = r, o["done"].float()
            gstep += n
            d = o["done"]
            first_succ = torch.where(o["success"] & (first_succ > args.K), k_before + 1, first_succ)
            if d.any():
                fs = first_succ[d]
                stats["pass_k"] += (fs[:, None] <= torch.arange(1, args.K + 1, device=dev)).float().sum(0)
                first_succ[d] = args.K + 1
                stats["ep"] += d.sum().item()
                stats["succ"] += (d & o["success"]).sum().item()
                stats["att"] += torch.where(o["success"], k_before + 1, torch.full_like(k_before, args.K + 1))[d].float().sum().item()
            en = o["ended"]
            stats["ends"] += en.sum().item()
            stats["asucc"] += o["success"].sum().item()
            kb = k_before.clamp(max=args.K - 1)
            stats["ends_k"].index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
            stats["succ_k"].index_add_(0, kb[en], o["success"][en].float())
            stats["dist"] += o["dist"][en].sum().item()
            stats["to"] += o["timeout"].sum().item()
            stats["off"] += o["off"].sum().item()
        with torch.no_grad():
            next_v = agent.value(E.obs, E.u, E.t_frac(), E.k_frac(), E.tok, E.critic_state())
            adv = torch.zeros_like(b_r)
            last = torch.zeros(n, device=dev)
            for s in reversed(range(T)):
                nv = next_v if s == T - 1 else b_v[s + 1]
                nonterm = 1.0 - b_done[s]
                delta = b_r[s] + args.gamma * nv * nonterm - b_v[s]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                adv[s] = last
            ret = adv + b_v
        agent.train()
        B = T * n
        mb = B // args.num_minibatches
        fl = lambda x: x.reshape(B, *x.shape[2:])
        f_obs, f_u, f_tok, f_k, f_t = fl(b_obs), fl(b_u), fl(b_tok), fl(b_k), fl(b_t)
        f_uo = fl(b_uo)
        f_cs = fl(b_cs)
        f_a, f_lp, f_adv, f_ret = fl(b_a), fl(b_logp), fl(adv), fl(ret)
        adv_n = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        warm = it < args.critic_warmup_iters
        clipfracs, kl_stop = [], False
        approx_kl = pg = aux = torch.zeros((), device=dev)
        for ep in range(args.update_epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                j = perm[i0:i0 + mb]
                loss = torch.zeros((), device=dev)
                if not warm:
                    mean, uh = agent.mean(f_obs[j], f_t[j], f_uo[j], f_tok[j], f_k[j])
                    logratio = agent.dist(mean).log_prob(f_a[j]).sum(1) - f_lp[j]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                    a_ = adv_n[j]
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    loss = loss + pg
                    if uh is not None:
                        aux = ((uh - f_u[j]) ** 2).mean()
                        loss = loss + args.aux_theta * aux
                v = agent.value(f_obs[j], f_u[j], f_t[j], f_k[j].float() / args.K, f_tok[j], f_cs[j])
                v_loss = 0.5 * ((v - f_ret[j]) ** 2).mean()
                loss = loss + args.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for grp in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(grp["params"], args.max_grad_norm)
                opt.step()
                if args.target_kl and not warm and approx_kl > args.target_kl:
                    kl_stop = True
                    break
            if kl_stop:
                break
        it1 = it + 1
        if it1 % 10 == 0 or it1 == n_iters:
            el = time.time() - t_start
            m = dict(sps=(it1 - it0) * B / el, precision=prec(gstep), v_loss=v_loss.item(), pg_loss=pg.item(),
                     approx_kl=approx_kl.item(), clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0,
                     aux_mse=aux.item(), logstd=agent.logstd.mean().item(),
                     gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                     rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, reward_mean=b_r.mean().item())
            if stats["ep"]:
                m.update(train_success=stats["succ"] / stats["ep"], train_mean_attempts=stats["att"] / stats["ep"])
                m.update({f"train_pass{k + 1}": v for k, v in enumerate((stats["pass_k"] / stats["ep"]).tolist())})
            if stats["ends"]:
                pk = (stats["succ_k"] / stats["ends_k"].clamp(min=1)).tolist()  # training perf@k (per attempt index)
                m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk) if stats["ends_k"][k] > 0})
                m.update(train_attempt_success=stats["asucc"] / stats["ends"],
                         train_final_dist=stats["dist"] / stats["ends"], train_timeout_frac=stats["to"] / stats["ends"],
                         train_off_frac=stats["off"] / stats["ends"])
            stats = zero_stats()
            if it1 % args.eval_every == 0 or it1 == n_iters:
                ev = evaluate(agent, E, args.eval_n, args.eval_regions)
                for reg, r in ev.items():
                    m[f"eval/{reg}/first"] = r["perf_at_k"][0]
                    m[f"eval/{reg}/last"] = r["perf_at_k"][-1]  # perf@K
                    m[f"eval/{reg}/success"] = r["success_within"][-1]  # pass@K
                    for k in range(args.K):
                        m[f"eval/{reg}/perf{k + 1}"] = r["perf_at_k"][k]
                        m[f"eval/{reg}/pass{k + 1}"] = r["success_within"][k]
                    m[f"eval/{reg}/dist1"] = r["dist_by_attempt"][0]
                restart_training()
                first_succ[:] = args.K + 1
            run.log(gstep, m)
            msg = (f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} perf1 {m.get('train_perf1', float('nan')):.3f} perfK {m.get(f'train_perf{args.K}', float('nan')):.3f} "
                   f"att {m.get('train_mean_attempts', float('nan')):.2f} dist {m.get('train_final_dist', float('nan')):.3f} "
                   f"to {m.get('train_timeout_frac', float('nan')):.2f} off {m.get('train_off_frac', float('nan')):.2f} "
                   f"aux {m['aux_mse']:.3f} prec {m['precision']:.2f} kl {m['approx_kl']:.3f} gpu {m['gpu_peak_gb']:.1f}G "
                   f"rss {m['rss_gb']:.1f}G")
            evs = " ".join(f"{k[5:]}:{v:.3f}" for k, v in m.items() if k.startswith("eval/"))
            print(msg + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    if it0 < n_iters:
        save("last.pt", n_iters)
        save("final.pt", n_iters)
    if args.train_region == "all":  # reference: train and test regions of every one-factor split
        regions = ["wide", "val", "test", "win_train", "win_test", "winA_train", "winA_test", "winB_train", "winB_test"]
    elif args.train_region == "comp_all":  # reference: every band of both comp splits
        regions = ["comp2_train", "comp_train", "comp2_val", "comp_val", "comp_test"]
    elif args.train_region.startswith("comp"):  # comp2 shares comp_test (|d| > 1)
        regions = [args.train_region, args.train_region.split("_")[0] + "_val", "comp_test"]
    elif args.train_region.endswith("_train"):  # windowed splits: <split>_{train,val,test}
        sp = args.train_region[:-len("_train")]
        regions = [f"{sp}_train", f"{sp}_val", f"{sp}_test"]
    else:
        regions = ["narrow", "wide", "val", "test"]
    res = evaluate(agent, E, args.final_eval_n, regions)
    run.save_json("results.json", dict(name=args.name, task="rollball_dyn", agent=args.agent, train_region=args.train_region,
                                        K=args.K, T_att=args.T_att, seed=args.seed, steps=gstep, results=res))
    for reg in regions:
        r = res[reg]
        print(f"[final] {reg}: perf@k {[round(x, 3) for x in r['perf_at_k']]} "
              f"within {[round(x, 3) for x in r['success_within']]} retain {[round(x, 3) for x in r['retain']]} "
              f"dist {[round(x, 3) for x in r['dist_by_attempt']]} uerr {[round(x, 2) for x in r['uerr_by_attempt']]} "
              f"to {r['timeout_rate']:.2f} off {r['off_rate']:.2f}", flush=True)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
