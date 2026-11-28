"""TD3 for K-attempt search episodes (port of fashion train_car.py onto attempt_env.MultiAttemptEnv).

Recipe (handoff docs/claude/handoffs/fashion-doors-icl-td3-2026-11-28.md, section 5):
  N parallel envs, utd critic updates per env step, batch 512, Adam 3e-4, twin Q, target actor/critics by Polyak (tau),
  target policy smoothing, delayed actor; DrQ-v2 style: cue encoder + transformer trained by the critic loss only, the actor
  reads detached features; per-episode exploration sigma ~ U[sigma_min, sigma_max] with OU / AR(1) noise (rho 0.85);
  success-only reward (optional potential shaping); noise curriculum on the cue; precision curriculum on the task.
Replay: per-episode slot table (cue uint8, K x TD tokens filled in as attempts fail) + per-transition rows that point at
a slot; histories rebuilt at sample time as tokens[:k] / tokens[:k'].
Termination: icl terminal at success or after the K-th failure; markov terminal only at success (K is a time limit to it).
Inputs: z = [cue_feat (50), state obs (normalized), t/T_att (, TFEnc(tokens[:k]) (64), k/K)].
Outputs: logs/runs/<name>/ as ppo_icl.py (results.json has the same eval format).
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ppo"))
from run_logging import LOG_ROOT, RunDir  # noqa: E402

from attempt_env import MultiAttemptEnv, T_ATT  # noqa: E402
from fmnist_cue import CueEncoder, load_cues  # noqa: E402
from models import TFEnc  # noqa: E402
from ppo_icl import evaluate, ramp  # noqa: E402


def relu_mlp(i, o, h=512):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Critic(nn.Module):
    def __init__(self, agent, obs_dim, td, K, adim):
        super().__init__()
        self.agent, self.K = agent, K
        self.enc = CueEncoder()
        self.hist = TFEnc(td, K) if agent == "icl" else None
        self.register_buffer("mu", torch.zeros(obs_dim))
        self.register_buffer("sd", torch.ones(obs_dim))
        self.zdim = self.enc.out + obs_dim + 1 + (self.hist.out + 1 if self.hist is not None else 0)
        self.q1, self.q2 = relu_mlp(self.zdim + adim, 1), relu_mlp(self.zdim + adim, 1)

    def z(self, f, obs, tfrac, tok, k):
        zs = [f, ((obs - self.mu) / self.sd).clamp(-10, 10), tfrac[:, None]]
        if self.hist is not None:
            zs += [self.hist(tok, k), (k.float() / self.K)[:, None]]
        return torch.cat(zs, -1)

    def q(self, z, a):
        za = torch.cat([z, a], -1)
        return self.q1(za).squeeze(-1), self.q2(za).squeeze(-1)


class Actor(nn.Module):
    def __init__(self, zdim, adim):
        super().__init__()
        self.net = relu_mlp(zdim, adim)

    def forward(self, z):
        return torch.tanh(self.net(z))


class EvalAgent(nn.Module):
    """Duck-types PPOAgent (arch 'flat') for ppo_icl.rollout_eval."""
    arch = "flat"

    def __init__(self, critic, actor):
        super().__init__()
        self.critic, self.actor, self.agent = critic, actor, critic.agent

    def motor_mean(self, obs, tfrac, cue=None, tok=None, k=None, **kw):
        return self.actor(self.critic.z(self.critic.enc(cue), obs, tfrac, tok, k))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["rollball", "clutter", "pusht"], default="rollball")
    p.add_argument("--agent", choices=["markov", "icl"], default="icl")
    p.add_argument("--feedback", choices=["sparse", "unitvec"], default="sparse")
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--T_att", type=int, default=None)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--steps", type=int, default=100_000, help="vectorized env steps")
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--utd", type=int, default=2)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--buffer", type=int, default=1_000_000)
    p.add_argument("--warmup", type=int, default=200, help="vectorized steps of uniform random actions")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--policy_delay", type=int, default=2)
    p.add_argument("--target_noise", type=float, default=0.2)
    p.add_argument("--target_clip", type=float, default=0.5)
    p.add_argument("--sigma_min", type=float, default=0.05)
    p.add_argument("--sigma_max", type=float, default=0.6)
    p.add_argument("--ou_rho", type=float, default=0.85)
    p.add_argument("--shaping", type=float, default=0.0, help="potential shaping coefficient (0 = success-only reward)")
    p.add_argument("--train_noise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--noise_ramp", type=int, nargs=2, default=[5000, 30000])
    p.add_argument("--precision_ramp", type=int, nargs=2, default=[10000, 50000])
    p.add_argument("--eval_every", type=int, default=5000)
    p.add_argument("--eval_n", type=int, default=512)
    p.add_argument("--final_eval_n", type=int, default=2048)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    a.T_att = a.T_att or T_ATT[a.task]
    if a.agent != "icl":
        a.feedback = "sparse"
    a.name = a.name or f"icl-{a.task}-td3-{a.agent}" + (f"-{a.feedback}" if a.agent == "icl" else "") + f"-s{a.seed}"
    return a


def main():
    args = parse()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = RunDir(str(LOG_ROOT / "runs" / args.name), args)
    E = MultiAttemptEnv(args.task, args.num_envs, args.K, args.feedback, args.T_att, args.gamma, shaping=args.shaping,
                        seed=args.seed)
    dev, N, K, AD, TD = E.dev, E.n, args.K, E.act_dim, E.TD
    data = load_cues(dev)
    critic = Critic(args.agent, E.obs_dim, TD, K, AD).to(dev)
    critic_t = Critic(args.agent, E.obs_dim, TD, K, AD).to(dev)
    actor, actor_t = Actor(critic.zdim, AD).to(dev), Actor(critic.zdim, AD).to(dev)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr)
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr)
    heads = lambda c: list(c.q1.parameters()) + list(c.q2.parameters())

    M = args.buffer
    S = M // 10 + N  # episode slots (episodes last >= 10 steps in practice; a slot is reused only after M // 10 episodes)
    ep_cue = torch.zeros(S, 1, 28, 28, dtype=torch.uint8, device=dev)
    ep_tok = torch.zeros(S, K, TD, dtype=torch.float16, device=dev)
    L = lambda *sh, dt=torch.float: torch.zeros(M, *sh, dtype=dt, device=dev)
    rb = dict(slot=L(dt=torch.long), o=L(E.obs_dim), t=L(), k=L(dt=torch.long), a=L(AD), r=L(),
              o2=L(E.obs_dim), t2=L(), k2=L(dt=torch.long), term=L())
    ptr, size, next_slot, step0 = 0, 0, 0, 0

    def save(name, step):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(critic=critic.state_dict(), actor=actor.state_dict(), critic_t=critic_t.state_dict(),
                        actor_t=actor_t.state_dict(), opt_c=opt_c.state_dict(), opt_a=opt_a.state_dict(), step=step,
                        args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    ck = run.ckpt("last.pt")
    if args.resume and os.path.exists(ck):  # replay is not saved: resume refills it (warmup with the current actor)
        sd = torch.load(ck, map_location=dev)
        for mod, key in ((critic, "critic"), (actor, "actor"), (critic_t, "critic_t"), (actor_t, "actor_t"),
                         (opt_c, "opt_c"), (opt_a, "opt_a")):
            mod.load_state_dict(sd[key])
        step0 = sd["step"]
        print(f"resumed at step {step0}")
    else:
        critic_t.load_state_dict(critic.state_dict())
        actor_t.load_state_dict(actor.state_dict())
    critic_t.requires_grad_(False)
    actor_t.requires_grad_(False)

    slot = torch.zeros(N, dtype=torch.long, device=dev)
    sigma = torch.zeros(N, device=dev)
    eps_n = torch.zeros(N, AD, device=dev)
    cur = dict(step=step0)

    def amax():
        return ramp(cur["step"], args.noise_ramp) if args.train_noise else 0.0

    def assign_slots(idx):
        nonlocal next_slot
        s_ = (next_slot + torch.arange(len(idx), device=dev)) % S
        next_slot = (next_slot + len(idx)) % S
        slot[idx] = s_
        ep_cue[s_] = (E.cue[idx] * 255).round().byte()
        ep_tok[s_] = 0
        sigma[idx] = args.sigma_min + (args.sigma_max - args.sigma_min) * torch.rand(len(idx), device=dev)
        eps_n[idx] = torch.randn(len(idx), AD, device=dev)

    def restart_training():
        E.set_precision(ramp(cur["step"], args.precision_ramp))
        x, y = E.sample_cues(data["train"], N, amax())
        idx = torch.arange(N, device=dev)
        E.begin(idx, x, y)
        assign_slots(idx)

    restart_training()
    if step0 == 0:  # observation normalizer from random-action rollouts
        obs = []
        for _ in range(100):
            E.step(torch.rand(N, AD, device=dev) * 2 - 1, auto_reset_data=data["train"])
            obs.append(E.obs.clone())
        obs = torch.cat(obs)
        for c in (critic, critic_t):
            c.mu.copy_(obs.mean(0))
            c.sd.copy_(obs.std(0).clamp(min=1e-2))
        restart_training()

    t0, t_ck = time.time(), time.time()
    ep_succ, ep_att, ep_n, fails, reps, tos, n_upd = 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0
    loss_c = q1 = None
    for step in range(step0 + 1, args.steps + 1):
        cur["step"] = step
        E.set_precision(ramp(step, args.precision_ramp))
        with torch.no_grad():
            eps_n = args.ou_rho * eps_n + (1 - args.ou_rho ** 2) ** 0.5 * torch.randn_like(eps_n)
            if step <= step0 + args.warmup and step0 == 0:
                a = torch.rand(N, AD, device=dev) * 2 - 1
            else:
                z = critic.z(critic.enc(E.cue), E.obs, E.t_frac(), E.tok, E.k)
                a = (actor(z) + sigma[:, None] * eps_n).clamp(-1, 1)
            o_, t_, k_ = E.obs.clone(), E.t_frac(), E.k.clone()
            sl_ = slot.clone()
            o = E.step(a, auto_reset_data=data["train"], alpha_max=amax())
            fi = o["attempt_fail"].nonzero().squeeze(1)
            ep_tok[sl_[fi], o["tok_slot"][fi]] = o["tok_new"][fi].half()
            done = o["done"]
            term = o["success"] | (done if args.agent == "icl" else torch.zeros_like(done))
            # next-state of finished episodes: the env already restarted them; their s' only matters via term (icl)
            # or as a bootstrap target (markov at the K limit) -> use the restarted obs (time-limit approximation)
            k2 = torch.where(done, k_ + 1, E.k).clamp(max=K)
            t2 = torch.where(done, torch.zeros_like(t_), E.t_frac())
            j = (ptr + torch.arange(N, device=dev)) % M
            rb["slot"][j], rb["o"][j], rb["t"][j], rb["k"][j], rb["a"][j] = sl_, o_, t_, k_, a
            rb["r"][j] = o["success"].float() if args.shaping == 0 else o["reward"]
            rb["o2"][j], rb["t2"][j], rb["k2"][j], rb["term"][j] = E.obs, t2, k2, term.float()
            ptr = (ptr + N) % M
            size = min(size + N, M)
            di = done.nonzero().squeeze(1)
            if len(di):
                ep_n += len(di)
                ep_succ += o["success"][di].float().sum().item()
                ep_att += torch.where(o["success"], k_ + 1, torch.full_like(k_, K + 1))[di].float().sum().item()
                assign_slots(di)
            fails += o["attempt_fail"].sum().item()
            reps += o["repeat"].sum().item()
            tos += o["timeout"].sum().item()

        if size > args.batch * 4 and step > args.warmup:
            for _ in range(args.utd):
                n_upd += 1
                idx = torch.randint(0, size, (args.batch,), device=dev)
                sl = rb["slot"][idx]
                x = ep_cue[sl].float() / 255
                tok = ep_tok[sl].float()
                kk, kk2 = rb["k"][idx], rb["k2"][idx]
                ar = torch.arange(K, device=dev)[None, :, None]
                tok1, tok2 = tok * (ar < kk[:, None, None]), tok * (ar < kk2[:, None, None])
                f = critic.enc(x)
                z = critic.z(f, rb["o"][idx], rb["t"][idx], tok1, kk)
                with torch.no_grad():
                    z2 = critic.z(f, rb["o2"][idx], rb["t2"][idx], tok2, kk2)
                    a2 = actor_t(z2)
                    a2 = (a2 + (args.target_noise * torch.randn_like(a2)).clamp(-args.target_clip, args.target_clip)).clamp(-1, 1)
                    q1t, q2t = critic_t.q(z2, a2)
                    tgt = rb["r"][idx] + args.gamma * (1 - rb["term"][idx]) * torch.min(q1t, q2t)
                q1, q2 = critic.q(z, rb["a"][idx])
                loss_c = F.mse_loss(q1, tgt) + F.mse_loss(q2, tgt)
                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                opt_c.step()
                if n_upd % args.policy_delay == 0:
                    zd = z.detach()
                    loss_a = -critic.q(zd, actor(zd))[0].mean()
                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    opt_a.step()
                    with torch.no_grad():
                        for pt, pm in zip(heads(critic_t), heads(critic)):
                            pt.lerp_(pm, args.tau)
                        for pt, pm in zip(actor_t.parameters(), actor.parameters()):
                            pt.lerp_(pm, args.tau)

        if step % 1000 == 0 or step == args.steps:
            m = dict(transitions=step * N, sps=(step - step0) * N / (time.time() - t0), alpha_max=amax(),
                     precision=ramp(step, args.precision_ramp), gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                     rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
            if ep_n:
                m.update(train_success=ep_succ / ep_n, train_mean_attempts=ep_att / ep_n)
            if fails:
                m.update(train_repeat_rate=reps / fails, train_timeout_frac=tos / fails)
            if loss_c is not None:
                m.update(loss_c=loss_c.item(), q_mean=q1.mean().item())
            ep_succ, ep_att, ep_n, fails, reps, tos = 0.0, 0.0, 0, 0.0, 0.0, 0.0
            if step % args.eval_every == 0 or step == args.steps:
                ev = evaluate(EvalAgent(critic, actor), E, data, args.eval_n, False, args.gamma)
                for key, r in ev.items():
                    for mk in ("first_attempt_acc", "success", "mean_attempts", "repeat_rate", "timeout_rate"):
                        m[f"eval/{key}/{mk}"] = r[mk]
                restart_training()
            run.log(step * N, m)
            evs = " ".join(f"{k.split('/')[1]}/{k.split('/')[2]}:{v:.3f}" for k, v in m.items()
                           if k.startswith("eval/") and (k.endswith("/success") or k.endswith("first_attempt_acc")))
            print(f"step {step} sps {m['sps']:.0f} succ {m.get('train_success', float('nan')):.3f} "
                  f"att {m.get('train_mean_attempts', float('nan')):.2f} to {m.get('train_timeout_frac', float('nan')):.2f} "
                  f"q {m.get('q_mean', 0):.3f} a_max {m['alpha_max']:.2f} prec {m['precision']:.2f} "
                  f"gpu {m['gpu_peak_gb']:.1f}G rss {m['rss_gb']:.1f}G" + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", step)
            t_ck = time.time()
    save("last.pt", args.steps)
    save("final.pt", args.steps)
    res = evaluate(EvalAgent(critic, actor), E, data, args.final_eval_n, True, args.gamma)
    run.save_json("results.json", dict(name=args.name, task=args.task, agent=f"td3-{args.agent}", arch="td3",
                                        feedback=args.feedback, K=K, T_att=args.T_att, seed=args.seed, steps=args.steps * N,
                                        results=res))
    for key in ("test/clean", "test/noisy", "train/clean", "train/noisy"):
        r = res[key]
        print(f"[final] {key}: within {[round(x, 3) for x in r['success_within']]} att {r['mean_attempts']:.2f} "
              f"rep {r['repeat_rate']:.2f} to {r['timeout_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
