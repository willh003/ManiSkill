"""PPO for K-attempt search episodes with a noisy image cue (attempt_env.MultiAttemptEnv).

Cues (--cue): fmnist (FMNIST class -> target, fmnist_cue.py) or objimg (a rendered RGB image of the target object itself,
obj_cue.py; clutter only; train on train images, select on val, final eval on held-out test and test_shift images).
With --cue objimg every episode runs all K attempts (a success also restores the start state and writes a token with a
success bit), and evals report perf@k (success of attempt k itself) next to pass@k; --stop_on_success restores the old
mode (the default for fmnist, so old runs stay reproducible).

Agents:
  privileged  motor policy given the true target (the 'expert' motor; trained with K=1 by default)
  markov      cue only, no memory of earlier attempts (the naive expert: retries the same target)
  icl         cue + transformer over attempt tokens + k/K (in-context search)
See models.py for the architectures (hierarchical 'goal' arch by default) and attempt_env.py for the episode semantics.

Outputs: logs/runs/<name>/ (config.json, train.log, metrics.jsonl, tb/, checkpoints/{last,final}.pt, results.json).
Resumes from checkpoints/last.pt if it exists (--resume, default on), so a killed / preempted job can just be resubmitted.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ppo"))
from run_logging import LOG_ROOT, RunDir  # noqa: E402

from attempt_env import MultiAttemptEnv, T_ATT  # noqa: E402
import fmnist_cue  # noqa: E402
import obj_cue  # noqa: E402
from fmnist_cue import eval_sets  # noqa: E402
from models import PPOAgent  # noqa: E402

GAMMA = {"rollball": 0.97, "clutter": 0.97, "pusht": 0.99}


def ramp(step, r):
    s0, s1 = r
    return float(min(1.0, max(0.0, (step - s0) / max(1, s1 - s0))))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["rollball", "clutter", "pusht"], default="rollball")
    p.add_argument("--agent", choices=["privileged", "markov", "icl"], default="icl")
    p.add_argument("--arch", choices=["goal", "flat"], default="goal")
    p.add_argument("--feedback", choices=["sparse", "unitvec"], default="sparse")
    p.add_argument("--cue", choices=["fmnist", "objimg"], default="fmnist",
                   help="fmnist: FMNIST class cue; objimg: rendered image of the target object (clutter)")
    p.add_argument("--hist", choices=["tf", "gru"], default="tf", help="icl memory over attempt tokens: transformer or GRU")
    p.add_argument("--stop_on_success", action=argparse.BooleanOptionalAction, default=None,
                   help="a success ends the episode (default for fmnist). Otherwise (default for objimg) every episode runs "
                        "all K attempts and tokens carry a success bit; evals then report perf@k")
    p.add_argument("--K", type=int, default=None, help="attempts per episode (default 1 privileged, 5 otherwise)")
    p.add_argument("--T_att", type=int, default=None)
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=50, help="rollout length per iteration")
    p.add_argument("--total_timesteps", type=int, default=30_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--update_epochs", type=int, default=4)
    p.add_argument("--num_minibatches", type=int, default=32)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_goal", type=float, default=0.01, help="entropy bonus of the goal head (choice steps)")
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--target_kl", type=float, default=0.1)
    p.add_argument("--reward", choices=["potential", "dense"], default="potential",
                   help="potential: 1[success] + shaping*(gamma Phi' - Phi); dense: 1[success]/(1-gamma) + shaping*Phi'")
    p.add_argument("--shaping", type=float, default=1.0)
    p.add_argument("--train_noise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--noise_ramp", type=float, nargs=2, default=[0.05, 0.3], help="alpha_max 0->1 between these fractions of training")
    p.add_argument("--precision_ramp", type=float, nargs=2, default=[0.0, 0.3], help="precision curriculum 0->1 (fractions)")
    p.add_argument("--init_motor", default=None, help="checkpoint of a privileged run: copy its motor + logstd")
    p.add_argument("--critic_warmup_iters", type=int, default=0, help="value-only updates first")
    p.add_argument("--freeze_motor", action="store_true", help="never update the motor (goal arch: RL only for the goal head)")
    p.add_argument("--init_from", default=None,
                   help="warm start from any earlier run's checkpoint (must itself be trained on train cues only): copies "
                        "tensors with matching names/shapes; for the first layer of motor / belief_head, the leading input "
                        "columns are copied and new columns start at zero (same behaviour at init)")
    p.add_argument("--aux_belief", type=float, default=0.0,
                   help="flat arch: weight of the auxiliary cross-entropy belief_head(feat) -> true target (train cues)")
    p.add_argument("--eval_every", type=int, default=50, help="iterations")
    p.add_argument("--eval_n", type=int, default=1024)
    p.add_argument("--eval_splits", nargs="+", default=["val"], help="periodic eval splits (test is only used at the end)")
    p.add_argument("--final_eval_n", type=int, default=2048)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--final_only", action="store_true", help="load checkpoints/final.pt (or last.pt) and only run the final eval")
    a = p.parse_args()
    a.K = a.K or (1 if a.agent == "privileged" else 5)
    a.T_att = a.T_att or T_ATT[a.task]
    a.gamma = a.gamma or GAMMA[a.task]
    if a.agent != "icl":
        a.feedback = "sparse"
    if a.stop_on_success is None:
        a.stop_on_success = a.cue == "fmnist"
    if a.cue == "objimg":
        assert a.task == "clutter", "object-image cues exist for the clutter objects only"
    a.name = a.name or f"icl-{a.task}" + ("-img" if a.cue == "objimg" else "") + f"-{a.agent}" + (f"-{a.feedback}" if a.agent == "icl" else "") + f"-s{a.seed}"
    return a


# ---------------------------------------------------------------------- acting
@torch.no_grad()
def act(agent, E, cur_g, deterministic=False, motor_sample=False):
    """Returns action, motor logp, goal logp (0 off choice steps), is_choice. Updates cur_g in place."""
    n = E.n
    is_choice = E.t == 0
    logp_g = torch.zeros(n, device=E.dev)
    if agent.arch == "goal":
        if agent.agent == "privileged":
            cur_g.copy_(E.target)
        elif is_choice.any():
            ci = is_choice.nonzero().squeeze(1)
            d = agent.goal_dist(E.cue[ci], E.tok[ci], E.k[ci])
            g = d.probs.argmax(-1) if deterministic else d.sample()
            cur_g[ci] = g
            logp_g[ci] = d.log_prob(g)
        mean = agent.motor_mean(E.obs, E.t_frac(), F.one_hot(cur_g, E.N).float())
    else:
        mean = agent.motor_mean(E.obs, E.t_frac(), cue=E.cue, tok=E.tok, k=E.k, target_onehot=F.one_hot(E.target, E.N).float())
    if deterministic and not motor_sample:
        return mean, None, logp_g, is_choice
    d = agent.motor_dist(mean)
    a = d.sample()
    return a, d.log_prob(a).sum(1), logp_g, is_choice


def g_input(g, is_choice, N):
    """Critic goal input: the goal held during the attempt; none at choice steps, so the choice-step baseline V(s) does not
    already contain the decision being evaluated."""
    return F.one_hot(g, N).float() * (~is_choice).float()[:, None]


# ---------------------------------------------------------------------- evaluation
@torch.no_grad()
def rollout_eval(agent, E, cue, target, gamma, motor_sample=False):
    """One K-attempt episode per sub-env (len(cue) <= E.n): goal choice argmax; motor mean, or sampled if motor_sample
    (with an exact start-state restore a deterministic motor repeats its own misses identically)."""
    m = len(target)
    idx = torch.arange(m, device=E.dev)
    E.active[:] = False
    E.begin(idx, cue, target)
    E.active[m:] = False
    cur_g = torch.zeros(E.n, dtype=torch.long, device=E.dev)
    attempt_of = torch.full((E.n,), E.K + 1, device=E.dev)
    steps = torch.zeros(E.n, device=E.dev)
    ret = torch.zeros(E.n, device=E.dev)
    n_fail, n_rep, n_to = (torch.zeros(E.n, device=E.dev) for _ in range(3))
    first_g = torch.full((E.n,), -1, dtype=torch.long, device=E.dev)
    succ_k = torch.zeros(E.n, E.K, device=E.dev)
    flat_belief = agent.arch == "flat" and hasattr(agent, "belief_head")
    if flat_belief:  # belief argmax before the first attempt
        first_g = agent.belief_logits(E.cue, E.tok, E.k).argmax(-1)
    for _ in range(E.K * E.T_att + 1):
        live = E.active.clone()
        a, _, _, _ = act(agent, E, cur_g, deterministic=True, motor_sample=motor_sample)
        first_g = torch.where((first_g < 0) & live & (E.k == 0), cur_g, first_g)
        k0 = E.k.clone()
        o = E.step(a)
        steps += live.float()
        win = live & o["success"]
        wi = win.nonzero().squeeze(1)
        succ_k[wi, k0[wi].clamp(max=E.K - 1)] = 1.0
        win = win & (attempt_of > E.K)  # first success
        attempt_of = torch.where(win, k0 + 1.0, attempt_of)
        ret = torch.where(win, gamma ** (steps - 1), ret)
        n_fail += (live & o["attempt_fail"]).float()
        n_to += (live & o["timeout"]).float()
        n_rep += (live & o["repeat"]).float()
        if not E.active.any():
            break
    sl = slice(0, m)
    return dict(attempt_of=attempt_of[sl], succ_k=succ_k[sl], ret=ret[sl], n_fail=n_fail[sl], n_rep=n_rep[sl], n_to=n_to[sl],
                goal_acc=(first_g[sl] == target).float() if (agent.arch == "goal" or flat_belief) else torch.zeros(m, device=E.dev))


def summarize(r, K):
    a = r["attempt_of"]
    within = [(a <= k).float().mean().item() for k in range(1, K + 1)]
    solved = a <= K
    nf = r["n_fail"].sum().clamp(min=1)
    s = r["succ_k"]
    cond = lambda m, nxt: (nxt[m].mean().item() if m.any() else float("nan"))  # noqa: E731
    return dict(perf_at_k=s.mean(0).tolist(), retain=[cond(s[:, k] > 0, s[:, k + 1]) for k in range(K - 1)],
                recover=[cond(s[:, k] == 0, s[:, k + 1]) for k in range(K - 1)],
                success_within=within, first_attempt_acc=within[0], success=within[-1], mean_attempts=a.mean().item(),
                repeat_rate=(r["n_rep"].sum() / nf).item(),
                timeout_rate=(r["n_to"].sum() / (r["n_fail"].sum() + solved.sum()).clamp(min=1)).item(),
                mean_return=r["ret"].mean().item(), first_goal_acc=r["goal_acc"].mean().item())


@torch.no_grad()
def evaluate(agent, E, data, n, full, gamma, motor_sample=None, splits=("test", "train"), full_splits=None):
    """full_splits: splits evaluated on every noise level (others: clean + noisy only); default all if full."""
    if motor_sample is None:  # always evaluate the deterministic (mean) policy
        motor_sample = False
    agent.eval()
    E.set_precision(1.0)
    cont, E.continue_on_success = E.continue_on_success, bool(E.sb)  # perf@k whenever tokens carry a success bit
    res = {}
    full_splits = splits if (full and full_splits is None) else (full_splits or ())
    sets = [x for sp in splits for x in eval_sets(data, n, full=sp in full_splits, splits=(sp,))]
    for key, x, y in sets:
        parts = []
        for i in range(0, len(y), E.n):
            parts.append(rollout_eval(agent, E, x[i:i + E.n], y[i:i + E.n], gamma, motor_sample))
        r = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        res[key] = summarize(r, E.K)
    E.continue_on_success = cont
    agent.train()
    return res


# ---------------------------------------------------------------------- main
def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = str(LOG_ROOT / "runs" / args.name)
    run = RunDir(out, args)
    cue_mod = obj_cue if args.cue == "objimg" else fmnist_cue
    cue_shape = (3, 64, 64) if args.cue == "objimg" else (1, 28, 28)
    E = MultiAttemptEnv(args.task, args.num_envs, args.K, args.feedback, args.T_att, args.gamma,
                        shaping=args.shaping, seed=args.seed, cue_shape=cue_shape, success_bit=not args.stop_on_success)
    E.continue_on_success = not args.stop_on_success
    dev = E.dev
    data = cue_mod.load_cues(dev)
    agent = PPOAgent(args.agent, args.arch, E.obs_dim, E.priv_dim, E.act_dim, E.N, E.TD, args.K, cue_shape=cue_shape,
                     hist=args.hist).to(dev)
    if args.init_motor:
        sd = torch.load(args.init_motor, map_location=dev)["agent"]
        own = agent.state_dict()
        n_cp = 0
        for k, v in sd.items():
            if (k.startswith("motor.") or k == "logstd") and k in own and own[k].shape == v.shape:
                own[k] = v
                n_cp += 1
        agent.load_state_dict(own)
        print(f"init_motor: copied {n_cp} tensors from {args.init_motor}")
    if args.init_from:
        sd = torch.load(args.init_from, map_location=dev)
        src_args = sd.get("args", {})
        print(f"init_from {args.init_from}: source agent={src_args.get('agent')} arch={src_args.get('arch')} "
              f"train_noise={src_args.get('train_noise')}")
        own = agent.state_dict()
        cp, part = [], []
        for k, v in sd["agent"].items():
            if k not in own:
                continue
            if own[k].shape == v.shape:
                own[k] = v.clone()
                cp.append(k)
            elif k in ("motor.0.weight", "belief_head.0.weight") and v.dim() == 2 and v.shape[0] == own[k].shape[0] \
                    and v.shape[1] < own[k].shape[1]:
                w = torch.zeros_like(own[k])
                w[:, : v.shape[1]] = v
                own[k] = w
                part.append(k)
        agent.load_state_dict(own)
        skipped = [k for k in sd["agent"] if k not in cp and k not in part]
        print(f"init_from: copied {len(cp)} tensors, {len(part)} with zero-padded new input columns {part}; "
              f"skipped {skipped}")
    motor_params = list(agent.motor.parameters()) + [agent.logstd]
    critic_params = list(agent.critic.parameters())
    other = [p for n_, p in agent.named_parameters() if not (n_.startswith("motor.") or n_ == "logstd" or n_.startswith("critic."))]
    groups = [dict(params=critic_params)] + ([dict(params=other)] if other else [])
    if not args.freeze_motor:
        groups.append(dict(params=motor_params))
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
        print(f"resumed from {ck_last} at iter {it0} (step {gstep})")
    if args.final_only:
        ck = torch.load(run.ckpt("final.pt") if os.path.exists(run.ckpt("final.pt")) else ck_last, map_location=dev)
        agent.load_state_dict(ck["agent"])
        it0 = n_iters

    def save(name, it):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    # rollout buffers
    z = lambda *s, dt=torch.float: torch.zeros(T, n, *s, dtype=dt, device=dev)
    b_obs, b_priv = z(E.obs_dim), z(E.priv_dim)
    b_cue = z(*cue_shape, dt=torch.float16)
    b_tok, b_k = z(args.K, E.TD), z(dt=torch.long)
    b_t, b_tgt = z(), z(dt=torch.long)
    b_g, b_choice = z(dt=torch.long), z(dt=torch.bool)
    b_a, b_logp, b_lpg, b_r, b_done, b_v = z(E.act_dim), z(), z(), z(), z(), z()

    def amax(step):
        return ramp(step, [f * args.total_timesteps for f in args.noise_ramp]) if args.train_noise else 0.0

    def prec(step):
        return ramp(step, [f * args.total_timesteps for f in args.precision_ramp])

    # start training episodes
    def restart_training():
        E.set_precision(prec(gstep))
        x, y = E.sample_cues(data["train"], n, amax(gstep))
        E.begin(torch.arange(n, device=dev), x, y)

    cur_g = torch.zeros(n, dtype=torch.long, device=dev)
    t_start, t_ck = time.time(), time.time()
    new_stats = lambda: dict(ep=0, succ=0.0, att=0.0, rep=0.0, fails=0.0, to=0.0, phi=0.0, phimax=0.0, nphi=0,  # noqa: E731
                             ends_k=torch.zeros(args.K, device=dev), succ_k=torch.zeros(args.K, device=dev))
    stats = new_stats()
    first_succ = torch.full((n,), args.K + 1, device=dev, dtype=torch.long)
    if it0 < n_iters:
        restart_training()
    for it in range(it0, n_iters):
        E.set_precision(prec(gstep))
        am = amax(gstep)
        agent.eval()
        for s in range(T):
            b_obs[s], b_priv[s], b_cue[s] = E.obs, E.priv(), E.cue.half()
            b_tok[s], b_k[s], b_t[s], b_tgt[s] = E.tok, E.k, E.t_frac(), E.target
            a, logp, logp_g, is_choice = act(agent, E, cur_g)
            with torch.no_grad():
                b_v[s] = agent.value(E.obs, b_priv[s], E.t_frac(), E.k_frac(), E.tok, g_input(cur_g, is_choice, E.N))
            b_g[s], b_choice[s], b_a[s], b_logp[s], b_lpg[s] = cur_g, is_choice, a, logp, logp_g
            k_before = E.k.clone()
            o = E.step(a, auto_reset_data=data["train"], alpha_max=am)
            r = o["reward"]
            if args.reward == "dense":  # potential shaping replaced by the raw potential (classic ManiSkill dense reward)
                # success pays the value of staying at Phi = 1 forever, so ending the episode early is never worse
                r = o["success"].float() / (1 - args.gamma) + args.shaping * E.phi * (~o["done"]).float()
            b_r[s], b_done[s] = r, o["done"].float()
            gstep += n
            d = o["done"]
            first_succ = torch.where(o["success"] & (first_succ > args.K), k_before + 1, first_succ)
            en = o["ended"]
            kb = k_before.clamp(max=args.K - 1)
            stats["ends_k"].index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
            stats["succ_k"].index_add_(0, kb[en], o["success"][en].float())
            if d.any():
                stats["ep"] += d.sum().item()
                stats["succ"] += (first_succ[d] <= args.K).sum().item()  # pass@K
                stats["att"] += first_succ[d].float().sum().item()
                first_succ[d] = args.K + 1
            stats["fails"] += o["attempt_fail"].sum().item()
            stats["rep"] += o["repeat"].sum().item()
            stats["to"] += o["timeout"].sum().item()
            stats["phi"] += E.phi.mean().item()
            stats["phimax"] = max(stats["phimax"], E.phi.max().item())
            stats["nphi"] += 1
        with torch.no_grad():
            next_v = agent.value(E.obs, E.priv(), E.t_frac(), E.k_frac(), E.tok, g_input(cur_g, E.t == 0, E.N))
            adv = torch.zeros_like(b_r)
            last = torch.zeros(n, device=dev)
            for s in reversed(range(T)):
                nv = next_v if s == T - 1 else b_v[s + 1]
                nonterm = 1.0 - b_done[s]
                delta = b_r[s] + args.gamma * nv * nonterm - b_v[s]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                adv[s] = last
            ret = adv + b_v
        # ---- update
        agent.train()
        B = T * n
        mb = B // args.num_minibatches
        fl = lambda x: x.reshape(B, *x.shape[2:])
        f_obs, f_priv, f_cue, f_tok, f_k, f_t = fl(b_obs), fl(b_priv), fl(b_cue), fl(b_tok), fl(b_k), fl(b_t)
        f_tgt, f_g, f_ch, f_a, f_lp, f_adv, f_ret, f_v = fl(b_tgt), fl(b_g), fl(b_choice), fl(b_a), fl(b_logp), fl(adv), fl(ret), fl(b_v)
        f_lpg = fl(b_lpg)
        has_goal = agent.arch == "goal" and agent.agent != "privileged"
        train_motor = not args.freeze_motor
        # advantage normalization: motor over all rows, goal head over the (rare) choice rows only
        adv_m = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        if has_goal and f_ch.any():
            ac = f_adv[f_ch]
            adv_g = (f_adv - ac.mean()) / (ac.std() + 1e-8)
        warm = it < args.critic_warmup_iters
        use_belief = agent.arch == "flat" and hasattr(agent, "belief_head")
        aux_ce = bel_acc = torch.zeros((), device=dev)
        clipfracs, kl_stop = [], False
        approx_kl = kl_g = pg = pg_g = torch.zeros((), device=dev)
        ent_g = torch.zeros((), device=dev)
        for ep in range(args.update_epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                j = perm[i0:i0 + mb]
                ch = f_ch[j]
                loss = torch.zeros((), device=dev)
                if train_motor and not warm:
                    if agent.arch == "goal":
                        mean = agent.motor_mean(f_obs[j], f_t[j], F.one_hot(f_g[j], E.N).float())
                    else:
                        mean = agent.motor_mean(f_obs[j], f_t[j], cue=f_cue[j].float(), tok=f_tok[j], k=f_k[j],
                                                target_onehot=F.one_hot(f_tgt[j], E.N).float(), return_belief=use_belief)
                        if use_belief:
                            mean, bl = mean
                            aux_ce = F.cross_entropy(bl, f_tgt[j])
                            with torch.no_grad():
                                bel_acc = (bl.argmax(-1) == f_tgt[j]).float().mean()
                            loss = loss + args.aux_belief * aux_ce
                    logratio = agent.motor_dist(mean).log_prob(f_a[j]).sum(1) - f_lp[j]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                    a_ = adv_m[j]
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    loss = loss + pg
                if has_goal and not warm and ch.any():
                    jc = j[ch]
                    dg = agent.goal_dist(f_cue[jc].float(), f_tok[jc], f_k[jc])
                    lr_g = dg.log_prob(f_g[jc]) - f_lpg[jc]
                    rg = lr_g.exp()
                    with torch.no_grad():
                        kl_g = ((rg - 1) - lr_g).mean()
                    a_ = adv_g[jc]
                    pg_g = torch.max(-a_ * rg, -a_ * rg.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    ent_g = dg.entropy().mean()
                    loss = loss + pg_g - args.ent_goal * ent_g
                v = agent.value(f_obs[j], f_priv[j], f_t[j], f_k[j].float() / args.K, f_tok[j], g_input(f_g[j], ch, E.N))
                v_loss = 0.5 * ((v - f_ret[j]) ** 2).mean()
                loss = loss + args.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for grp in opt.param_groups:  # clip per group: critic gradients must not drown the goal head's
                    torch.nn.utils.clip_grad_norm_(grp["params"], args.max_grad_norm)
                opt.step()
                if args.target_kl and not warm and (approx_kl > args.target_kl or kl_g > 2 * args.target_kl):
                    kl_stop = True
                    break
            if kl_stop:
                break
        # ---- logging
        it1 = it + 1
        if it1 % 10 == 0 or it1 == n_iters:
            el = time.time() - t_start
            m = dict(sps=(it1 - it0) * B / el, alpha_max=am, precision=prec(gstep), v_loss=v_loss.item(), pg_loss=pg.item(),
                     approx_kl=approx_kl.item(), clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0, ent_goal=float(ent_g),
                     kl_goal=float(kl_g), pg_goal=float(pg_g), aux_ce=float(aux_ce), belief_acc=float(bel_acc),
                     logstd=agent.logstd.mean().item(), gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                     rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
            if stats["ep"]:
                m.update(train_success=stats["succ"] / stats["ep"], train_mean_attempts=stats["att"] / stats["ep"])
            if stats["fails"]:
                m.update(train_repeat_rate=stats["rep"] / stats["fails"], train_timeout_frac=stats["to"] / stats["fails"])
            pk = (stats["succ_k"] / stats["ends_k"].clamp(min=1)).tolist()  # training perf@k (per attempt index)
            m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk) if stats["ends_k"][k] > 0})
            m.update(phi_mean=stats["phi"] / max(1, stats["nphi"]), phi_max=stats["phimax"],
                     reward_mean=b_r.mean().item())
            stats = new_stats()
            if it1 % args.eval_every == 0 or it1 == n_iters:
                ev = evaluate(agent, E, data, args.eval_n, False, args.gamma, splits=args.eval_splits)
                for key, r in ev.items():
                    for mk in ("first_attempt_acc", "success", "mean_attempts", "repeat_rate", "timeout_rate", "first_goal_acc"):
                        m[f"eval/{key}/{mk}"] = r[mk]
                    for k in range(args.K):
                        m[f"eval/{key}/perf{k + 1}"] = r["perf_at_k"][k]
                        m[f"eval/{key}/pass{k + 1}"] = r["success_within"][k]
                restart_training()
                first_succ.fill_(args.K + 1)
            run.log(gstep, m)
            msg = f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} perf1 {m.get('train_perf1', float('nan')):.3f} perfK {m.get(f'train_perf{args.K}', float('nan')):.3f} succ {m.get('train_success', float('nan')):.3f} " \
                  f"att {m.get('train_mean_attempts', float('nan')):.2f} rep {m.get('train_repeat_rate', float('nan')):.2f} " \
                  f"bel {m['belief_acc']:.2f} phi {m['phi_mean']:.3f}/{m['phi_max']:.2f} a_max {am:.2f} prec {m['precision']:.2f} kl {m['approx_kl']:.3f} gpu {m['gpu_peak_gb']:.1f}G rss {m['rss_gb']:.1f}G"
            evs = " ".join(f"{'/'.join(k.split('/')[1:])}:{v:.3f}" for k, v in m.items()
                           if k.startswith("eval/") and (k.endswith("/success") or k.endswith("first_attempt_acc")
                                                         or k.endswith(f"/perf{args.K}")))
            print(msg + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    if it0 < n_iters:
        save("last.pt", n_iters)
        save("final.pt", n_iters)
    final_splits = ("train", "val", "test") + (("test_shift",) if "test_shift" in data else ())
    res = evaluate(agent, E, data, args.final_eval_n, True, args.gamma, splits=final_splits,
                   full_splits=("test", "test_shift", "train"))
    run.save_json("results.json", dict(name=args.name, task=args.task, agent=args.agent, arch=args.arch, feedback=args.feedback,
                                        cue=args.cue, hist=args.hist, stop_on_success=args.stop_on_success,
                                        K=args.K, T_att=args.T_att, seed=args.seed, steps=gstep, results=res))
    for key in [f"{sp}/{c}" for sp in final_splits[::-1] for c in ("clean", "noisy")]:
        r = res[key]
        print(f"[final] {key}: perf@k {[round(x, 3) for x in r['perf_at_k']]} pass@k {[round(x, 3) for x in r['success_within']]} att {r['mean_attempts']:.2f} "
              f"rep {r['repeat_rate']:.2f} to {r['timeout_rate']:.2f} goal_acc {r['first_goal_acc']:.3f}", flush=True)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
