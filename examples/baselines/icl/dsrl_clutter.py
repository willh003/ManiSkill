"""DSRL (diffusion steering via RL in the latent-noise space) on image-cue PickClutterYCBSearch, K forced attempts.

Frozen base policy: the flow action-chunk policy pi(a_{t:t+H} | obs, t/T_att) from train_flow_clutter.py (index-oracle
demos of grasps of EVERY object, no target / cue input -> multimodal, LoLip-regularised so the noise steers it).
Learned: only the noise policy pi(w | ...), w in R^{H x A}; the executed chunk is flow.sample(obs, t, clip(w)).
  --no-hist  pi(w | s)        s = [obs, t/T_att, resnet18(cue)]                   (Markov baseline)
  --hist     pi(w | s, h)     + [TFEnc(attempt tokens), k/K]; h = feedback of earlier attempts
             (token = [lifted-object one-hot | timeout | success], as ppo_clutter)
  --train_noise   corrupt(s): cue noise alpha ~ U(0, 1) per meta-episode, shared by all attempts (else clean cues).
  --corrupt swap --swap_eps e   alternative kernel: with prob e the meta-episode's cue is a clean image of another target.
  --corrupt emb   embedding-noise kernel: the cue embedding z (ResNet -> LN -> tanh, in [-1,1]^50) becomes (1-a) z + a eps,
                  a ~ U(0,1), eps ~ U[-1,1]^50, both per meta-episode (stored in the rollout buffer, replayed in the update).
Variants (user spec): dsrl-hist-corrupt = --hist --train_noise; dsrl-hist = --hist --no-train_noise;
dsrl-markov = --no-hist --no-train_noise; ablation dsrl-markov-corrupt = --no-hist --train_noise.
pi(w) is Gaussian; its mean layer starts ~0 and logstd at 0, so at init it reproduces the base flow (w ~ N(0, I)).
Chunks: a decision is taken when the previous chunk (H steps) is used up, when an attempt (re)starts (t = 0), and at
the start of every rollout (so the bootstrap state is a decision state). PPO is over decisions (SMDP): the reward
between decisions is summed with per-step discounting, the bootstrap is discounted by gamma^tau, GAE runs over decision
points; policy / value losses on decision steps only.
Critic (asymmetric): [normalised obs, privileged obs (true target), t/T_att, k/K, tokens]. Probe: detached diagnostic.
Randomised dynamics (--dyn train; attempt_env / dyn_rand): damping, action gain, latency and object-pose noise per
meta-episode; the flow and noise policy see the noisy obs, the critic additionally gets xi (privileged).
  --trans     + transition-window encoder (last trans_M steps of [10 dq_arm | commanded action | valid] in this attempt)
  --feedback motor   attempt tokens + [grasped multi-hot | max lift | min TCP-object distance]
Reward, episodes, evaluation and results.json: as ppo_clutter.py (forced K, deterministic = mean w, perf@k etc.).
Outputs: logs/runs/<name>/ (config.json, metrics.jsonl, checkpoints/{last,final}.pt, results.json); resumes from last.pt.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

import dyn_rand
import obj_cue
from attempt_env import MultiAttemptEnv, T_ATT
from flow_policy import load_flow
from models import TFEnc, mlp
from ppo_clutter import CUE_SHAPE, LOG_ROOT, RunDir, evaluate
from train_flow_clutter import ChunkRunner


class DSRLAgent(nn.Module):
    def __init__(self, flow, priv_dim, N, td, K, hist, noise_max=2.0, logstd_init=0.0, trans_shape=None):
        super().__init__()
        self._flow = [flow]  # frozen, kept out of state_dict
        self.N, self.K, self.H, self.A = N, K, flow.H, flow.act_dim
        self.noise_max = noise_max
        self.enc = obj_cue.ResNetCueEncoder(res=64, arch="resnet18")
        self.hist = TFEnc(td, K) if hist else None
        cd = flow.cond_dim
        self.trans_enc = mlp(int(np.prod(trans_shape)), 64, h=256, n=2, out_std=1.0) if trans_shape else None
        self.feat_dim = self.enc.out + (self.hist.out + 1 if hist else 0) + (64 if trans_shape else 0)
        self.actor = mlp(cd + self.feat_dim, self.H * self.A, out_std=0.01)
        self.logstd = nn.Parameter(torch.ones(1, self.H * self.A) * logstd_init)
        self.critic = mlp(cd + priv_dim + 1 + K * td, 1, out_std=1.0)
        self.probe = mlp(self.feat_dim, N, n=2, out_std=0.01)
        self.E, self.R, self.stochastic_pick = None, None, False  # stochastic_pick: toggled by ppo_clutter.evaluate (unused)
        self.emb_test = None  # eval: embedding-noise alpha applied in mean() (eps from E.emb_eps); None = clean

    @property
    def flow(self):
        return self._flow[0]

    def feat(self, cue, tok, k, trans=None, ea=None, ee=None):
        """ea (B,), ee (B, enc.out): embedding-noise kernel, cue embedding -> (1 - ea) z + ea ee (None = clean)."""
        e = self.enc(cue)
        if ea is not None:
            e = (1 - ea[:, None]) * e + ea[:, None] * ee
        z = [e]
        if self.hist is not None:
            z += [self.hist(tok, k), (k.float() / self.K)[:, None]]
        if self.trans_enc is not None:
            z.append(self.trans_enc(trans.float().flatten(1)))
        return torch.cat(z, -1)

    def w_mean(self, obs, tfrac, cue, tok, k, trans=None, ea=None, ee=None):
        """-> (mean of w (B, H*A), probe logits on detached features)."""
        f = self.feat(cue, tok, k, trans, ea, ee)
        return self.actor(torch.cat([self.flow.cond(obs, tfrac), f], -1)), self.probe(f.detach())

    def dist(self, mean):
        return Normal(mean, self.logstd.expand_as(mean).exp())

    def value(self, obs, priv, tfrac, kfrac, tok):
        return self.critic(torch.cat([self.flow.cond(obs, tfrac), priv, kfrac[:, None], tok.flatten(1)], -1)).squeeze(-1)

    def decode(self, obs, tfrac, w):
        return self.flow.sample(obs, tfrac, w.clamp(-self.noise_max, self.noise_max).view(-1, self.H, self.A))

    def runner(self, n, dev):
        if self.R is None or len(self.R.cnt) != n:
            self.R = ChunkRunner(n, self.H, self.A, dev)
        return self.R

    @torch.no_grad()
    def mean(self, obs, tfrac, cue, tok, k, tgt=None):
        """Deterministic env action for this step (ppo_clutter.rollout_eval interface): w = policy mean at decisions."""
        n = len(obs)
        R = self.runner(n, obs.device)
        pl = torch.zeros(n, self.N, device=obs.device)
        ni = R.need(self.E.t).nonzero().squeeze(1)
        ch = None
        if len(ni):
            ea = ee = None
            if self.emb_test is not None:
                ea, ee = torch.full((len(ni),), float(self.emb_test), device=obs.device), self.E.emb_eps[ni]
            wm, pl[ni] = self.w_mean(obs[ni], tfrac[ni], cue[ni], tok[ni], k[ni], self.E.trans[ni], ea, ee)
            ch = self.decode(obs[ni], tfrac[ni], wm)
        return R.act(ni, ch), pl


def smdp_gae(r, done, dec, v, v_boot, gamma, lam):
    """r, done, dec (T, n); v (T, n) valid at decision steps; v_boot (n,) value at step T (a decision state for all).
    Returns adv, ret (T, n), valid at decision steps."""
    T, n = r.shape
    adv = torch.zeros_like(r)
    acc_r = torch.zeros(n, device=r.device)
    acc_g = torch.ones(n, device=r.device)
    bv, ba = v_boot.clone(), torch.zeros(n, device=r.device)
    for s in reversed(range(T)):
        nt = 1.0 - done[s]
        acc_r = r[s] + gamma * nt * acc_r
        acc_g = gamma * nt * acc_g
        d = dec[s] > 0
        a_s = acc_r + acc_g * bv - v[s] + lam * acc_g * ba
        adv[s] = torch.where(d, a_s, torch.zeros_like(a_s))
        bv = torch.where(d, v[s], bv)
        ba = torch.where(d, a_s, ba)
        acc_r = torch.where(d, torch.zeros_like(acc_r), acc_r)
        acc_g = torch.where(d, torch.ones_like(acc_g), acc_g)
    return adv, adv + v


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--flow", default=None, help="default logs/runs/dsrl-flow-clutter-s{seed}/checkpoints/final.pt")
    p.add_argument("--hist", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dyn", default=None, help="randomised dynamics + object-pose noise set for training (dyn_rand), e.g. train")
    p.add_argument("--trans", action="store_true", help="noise policy also sees the within-attempt transition window")
    p.add_argument("--trans_M", type=int, default=8)
    p.add_argument("--feedback", default="sparse", choices=["sparse", "motor"])
    p.add_argument("--train_noise", action=argparse.BooleanOptionalAction, default=True,
                   help="corrupt(s): training cue noise alpha ~ U(0, 1) per meta-episode")
    p.add_argument("--enc_init", default=None, help="resnet18 cue encoder init (default clutter-img-sanity-resnet18-s{seed})")
    p.add_argument("--corrupt", choices=["noise", "swap", "both", "emb"], default="noise",
                   help="corruption kernel when --train_noise: noise = blend alpha ~ U(0,1) with noise; swap = with prob "
                        "--swap_eps the cue is another target's (clean) image; both = swap w.p. --swap_eps, then noise on every cue; emb = noise the cue embedding instead: "
                        "z' = (1 - alpha) z + alpha eps, alpha ~ U(0,1), eps ~ U[-1,1]^d, per meta-episode")
    p.add_argument("--swap_eps", type=float, default=0.5)
    p.add_argument("--noise_max", type=float, default=2.0, help="w clipped to +-this before the flow")
    p.add_argument("--flow_steps", type=int, default=None, help="override the flow's Euler steps")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--T_att", type=int, default=T_ATT["clutter"])
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=50, help="env steps per rollout")
    p.add_argument("--total_timesteps", type=int, default=100_000_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone_lr_scale", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae_lambda", type=float, default=0.95, help="per decision")
    p.add_argument("--update_epochs", type=int, default=4)
    p.add_argument("--num_minibatches", type=int, default=8)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--target_kl", type=float, default=0.1)
    p.add_argument("--ent_coef", type=float, default=0.0)
    p.add_argument("--shaping", type=float, default=1.0)
    p.add_argument("--fail_end_bonus", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--critic_warmup_iters", type=int, default=5)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_n", type=int, default=512)
    p.add_argument("--eval_splits", nargs="+", default=["val", "test_bg"])
    p.add_argument("--final_eval_n", type=int, default=2048)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--final_only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    a.flow = a.flow or str(LOG_ROOT / "runs" / f"dsrl-flow-clutter-s{a.seed}" / "checkpoints" / "final.pt")
    a.enc_init = a.enc_init or str(LOG_ROOT / "runs" / f"clutter-img-sanity-resnet18-s{a.seed}" / "checkpoints" / "final.pt")
    variant = ("hist" if a.hist else "markov") + ("-trans" if a.trans else "") + ({"noise": "-corrupt", "swap": f"-swap{a.swap_eps:g}", "both": f"-swapnoise{a.swap_eps:g}", "emb": "-embnoise"}[a.corrupt] if a.train_noise else "")
    a.name = a.name or f"dsrl-{variant}-s{a.seed}"
    return a


def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = RunDir(str(LOG_ROOT / "runs" / args.name), args)
    E = MultiAttemptEnv("clutter", args.num_envs, args.K, args.feedback, args.T_att, args.gamma, shaping=args.shaping,
                        dyn=args.dyn, trans_M=args.trans_M if args.trans else 0,
                        seed=args.seed, cue_shape=CUE_SHAPE, success_bit=True)
    E.continue_on_success = True
    dev = E.dev
    data = obj_cue.load_cues(dev)
    if (obj_cue.DATA / "objimg64_shift.npz").exists():
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        data["test_bg"] = (torch.from_numpy(np.concatenate([d["x_bg_noise"], d["x_bg_stripes"]])).to(dev),
                           torch.from_numpy(np.concatenate([d["y_bg_noise"], d["y_bg_stripes"]])).long().to(dev))
    flow = load_flow(args.flow, dev)
    if args.flow_steps:
        flow.steps = args.flow_steps
    pdim = E.priv_dim + (dyn_rand.FEAT_DIM + 1 if args.dyn else 0)
    priv = (lambda: torch.cat([E.priv(), E.dyn_feat(), E.dyn_sig[:, None]], 1)) if args.dyn else E.priv  # noqa: E731
    agent = DSRLAgent(flow, pdim, E.N, E.TD, args.K, args.hist, args.noise_max,
                      trans_shape=tuple(E.trans.shape[1:]) if args.trans else None).to(dev)
    agent.E = E
    ek = torch.load(args.enc_init, map_location=dev, weights_only=False)["agent"]
    agent.enc.load_state_dict({k[4:]: v for k, v in ek.items() if k.startswith("enc.")})
    print(f"flow {args.flow} (H {flow.H}, steps {flow.steps}); enc from {args.enc_init}; "
          f"trainable params {sum(p.numel() for p in agent.parameters()) / 1e6:.2f}M")
    bb = list(agent.enc.backbone.parameters())
    bb_ids = {id(q) for q in bb}
    critic_p, probe_p = list(agent.critic.parameters()), list(agent.probe.parameters())
    skip = {id(q) for q in critic_p + probe_p} | bb_ids
    actor_p = [q for q in agent.parameters() if id(q) not in skip]
    opt = torch.optim.Adam([dict(params=critic_p), dict(params=actor_p), dict(params=probe_p),
                            dict(params=bb, lr=args.lr * args.backbone_lr_scale)], lr=args.lr, eps=1e-5)

    T, n, K = args.num_steps, args.num_envs, args.K
    n_iters = args.total_timesteps // (T * n)
    it0, gstep = 0, 0
    ck_last = run.ckpt("last.pt")
    if args.resume and os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev, weights_only=False)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        it0, gstep = ck["iter"], ck["gstep"]
        print(f"resumed from {ck_last} at iter {it0}")
        if it0 >= n_iters and os.path.exists(os.path.join(run.path, "results.json")) and not args.final_only:
            print("already finished (final.pt + results.json); nothing to do")
            return
    if args.final_only:
        ck = torch.load(run.ckpt("final.pt") if os.path.exists(run.ckpt("final.pt")) else ck_last, map_location=dev,
                        weights_only=False)
        agent.load_state_dict(ck["agent"])
        it0 = n_iters

    def save(name, it):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    am = 1.0 if args.train_noise and args.corrupt in ("noise", "both") else 0.0
    E.cue_swap = args.swap_eps if args.train_noise and args.corrupt in ("swap", "both") else 0.0
    emb = args.train_noise and args.corrupt == "emb"
    E.set_emb_noise(agent.enc.out, 1.0 if emb else 0.0)
    z = lambda *s, dt=torch.float: torch.zeros(T, n, *s, dtype=dt, device=dev)  # noqa: E731
    b_obs, b_priv, b_cue = z(E.obs_dim), z(pdim), z(*CUE_SHAPE, dt=torch.float16)
    b_trans = z(*E.trans.shape[1:], dt=torch.float16)
    b_tok, b_k, b_t, b_tgt = z(K, E.TD), z(dt=torch.long), z(), z(dt=torch.long)
    b_ea, b_ee = z(), z(agent.enc.out)
    b_w, b_logp, b_r, b_done, b_v, b_dec = z(agent.H * agent.A), z(), z(), z(), z(), z()

    def restart_training():
        x, y = E.sample_cues(data["train"], n, am)
        E.begin(torch.arange(n, device=dev), x, y)

    t_start, t_ck = time.time(), time.time()
    zero_stats = lambda: dict(ep=0, phi=0.0, nphi=0, dec=0, fails=0.0, rep=0.0, to=0.0,  # noqa: E731
                              ends_k=torch.zeros(K, device=dev), succ_k=torch.zeros(K, device=dev))
    stats = zero_stats()
    m = {}
    if it0 < n_iters:
        restart_training()
    R = agent.runner(n, dev)
    for it in range(it0, n_iters):
        agent.eval()
        R.cnt.fill_(R.H)  # every env decides at the first step of a rollout
        with torch.no_grad():
            for s in range(T):
                need = R.need(E.t)
                ni = need.nonzero().squeeze(1)
                b_obs[s], b_priv[s], b_cue[s], b_trans[s] = E.obs, priv(), E.cue.half(), E.trans.half()
                b_tok[s], b_k[s], b_t[s], b_tgt[s] = E.tok, E.k, E.t_frac(), E.target
                b_dec[s] = need.float()
                b_ea[s], b_ee[s] = E.emb_alpha, E.emb_eps
                ch = None
                if len(ni):
                    wm, _ = agent.w_mean(E.obs[ni], E.t_frac()[ni], E.cue[ni], E.tok[ni], E.k[ni], E.trans[ni],
                                         *((E.emb_alpha[ni], E.emb_eps[ni]) if emb else (None, None)))
                    dist = agent.dist(wm)
                    w = dist.sample()
                    b_w[s, ni], b_logp[s, ni] = w, dist.log_prob(w).sum(1)
                    b_v[s, ni] = agent.value(E.obs[ni], b_priv[s, ni], E.t_frac()[ni], E.k_frac()[ni], E.tok[ni])
                    ch = agent.decode(E.obs[ni], E.t_frac()[ni], w)
                a = R.act(ni, ch)
                k_before = E.k.clone()
                o = E.step(a, auto_reset_data=data["train"], alpha_max=am)
                fail_end = o["done"] & ~o["success"] & args.fail_end_bonus
                b_r[s] = (o["success"].float() + args.shaping * o["phi_end"] * fail_end.float()) / (1 - args.gamma) \
                    + args.shaping * E.phi * (~o["done"]).float()
                b_done[s] = o["done"].float()
                gstep += n
                en = o["ended"]
                kb = k_before.clamp(max=K - 1)
                stats["ends_k"].index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
                stats["succ_k"].index_add_(0, kb[en], o["success"][en].float())
                stats["ep"] += int(o["done"].sum())
                stats["fails"] += o["attempt_fail"].sum().item()
                stats["rep"] += o["repeat"].sum().item()
                stats["to"] += o["timeout"].sum().item()
                stats["phi"] += E.phi.mean().item()
                stats["nphi"] += 1
                stats["dec"] += len(ni)
            v_boot = agent.value(E.obs, priv(), E.t_frac(), E.k_frac(), E.tok)
            adv, ret = smdp_gae(b_r, b_done, b_dec, b_v, v_boot, args.gamma, args.gae_lambda)
        agent.train()
        sel = b_dec.flatten() > 0
        fl = lambda x: x.reshape(T * n, *x.shape[2:])[sel]  # noqa: E731
        f_obs, f_priv, f_cue, f_tok, f_k, f_t, f_tgt = (fl(x) for x in (b_obs, b_priv, b_cue, b_tok, b_k, b_t, b_tgt))
        f_trans = fl(b_trans)
        f_ea, f_ee = fl(b_ea), fl(b_ee)
        f_w, f_lp, f_adv, f_ret = fl(b_w), fl(b_logp), fl(adv), fl(ret)
        B = len(f_w)
        mb = max(1, B // args.num_minibatches)
        adv_n = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        warm = it < args.critic_warmup_iters
        clipfracs, kl_stop = [], False
        approx_kl = pg = probe_ce = probe_acc = ent = torch.zeros((), device=dev)
        for ep in range(args.update_epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                j = perm[i0:i0 + mb]
                loss = torch.zeros((), device=dev)
                if not warm:
                    wm, pl = agent.w_mean(f_obs[j], f_t[j], f_cue[j].float(), f_tok[j], f_k[j], f_trans[j],
                                          *((f_ea[j], f_ee[j]) if emb else (None, None)))
                    d_ = agent.dist(wm)
                    logratio = d_.log_prob(f_w[j]).sum(1) - f_lp[j]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                    a_ = adv_n[j]
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    ent = d_.entropy().sum(1).mean()
                    probe_ce = F.cross_entropy(pl, f_tgt[j])
                    with torch.no_grad():
                        probe_acc = (pl.argmax(-1) == f_tgt[j]).float().mean()
                    loss = loss + pg - args.ent_coef * ent + probe_ce
                v = agent.value(f_obs[j], f_priv[j], f_t[j], f_k[j].float() / K, f_tok[j])
                v_loss = 0.5 * ((v - f_ret[j]) ** 2).mean()
                loss = loss + args.vf_coef * v_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss: pg {float(pg)} v {float(v_loss)} it {it}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = [float(torch.nn.utils.clip_grad_norm_(g["params"], args.max_grad_norm)) for g in opt.param_groups]
                opt.step()
                if args.target_kl and not warm and approx_kl > args.target_kl:
                    kl_stop = True
                    break
            if kl_stop:
                break
        it1 = it + 1
        if it1 % 10 == 0 or it1 == n_iters:
            el = time.time() - t_start
            m = dict(sps=(it1 - it0) * T * n / el, v_loss=v_loss.item(), pg_loss=float(pg), approx_kl=float(approx_kl),
                     clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0, probe_ce=float(probe_ce),
                     probe_acc=float(probe_acc), logstd=agent.logstd.mean().item(), entropy=float(ent),
                     decisions_per_step=stats["dec"] / max(1, stats["nphi"] * n), alpha_max=am,
                     **{f"grad_norm_g{i}": g for i, g in enumerate(gnorm)},
                     gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30, phi_mean=stats["phi"] / max(1, stats["nphi"]),
                     reward_mean=b_r.mean().item())
            if stats["fails"]:
                m.update(train_repeat_rate=stats["rep"] / stats["fails"], train_timeout_frac=stats["to"] / stats["fails"])
            pk = (stats["succ_k"] / stats["ends_k"].clamp(min=1)).tolist()
            m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk) if stats["ends_k"][k] > 0})
            stats = zero_stats()
            if it1 % args.eval_every == 0 or it1 == n_iters:
                ev = evaluate(agent, E, data, args.eval_n, False, args.eval_splits)
                for key, r in ev.items():
                    for k in range(K):
                        m[f"eval/{key}/perf{k + 1}"] = r["perf_at_k"][k]
                        m[f"eval/{key}/probe{k + 1}"] = r["probe_acc_by_attempt"][k]
                    m[f"eval/{key}/timeout_rate"] = r["timeout_rate"]
                restart_training()
            run.log(gstep, m)
            msg = (f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} perf1 {m.get('train_perf1', float('nan')):.3f} "
                   f"perfK {m.get(f'train_perf{K}', float('nan')):.3f} rep {m.get('train_repeat_rate', float('nan')):.2f} "
                   f"to {m.get('train_timeout_frac', float('nan')):.2f} probe {m['probe_acc']:.2f} phi {m['phi_mean']:.3f} "
                   f"kl {m['approx_kl']:.3f} dec/step {m['decisions_per_step']:.2f} logstd {m['logstd']:.2f} "
                   f"gpu {m['gpu_peak_gb']:.1f}G")
            evs = " ".join(f"{'/'.join(k.split('/')[1:])}:{v:.3f}" for k, v in m.items()
                           if k.startswith("eval/") and (k.endswith("/perf1") or k.endswith(f"/perf{K}")))
            print(msg + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    if it0 < n_iters:
        save("last.pt", n_iters)
        save("final.pt", n_iters)
    splits = ("train", "val", "test", "test_shift") + (("test_bg",) if "test_bg" in data else ())
    res = evaluate(agent, E, data, args.final_eval_n, True, splits, full_splits=("test", "test_bg"))
    if args.dyn:  # every dynamics set (held-out interp / extrap included), clean val and test_bg cues: keys <split>/clean@<set>
        for ds in dyn_rand.DYN_SETS:
            E.set_dyn_set(ds, seed=0)
            r = evaluate(agent, E, data, args.final_eval_n, False, ("val", "test_bg"), clean_only=True)
            res.update({f"{k}@{ds}": v for k, v in r.items()})
            print(f"[final dyn] {ds}: " + "  ".join(f"{k}: {[round(x, 3) for x in v['perf_at_k']]}" for k, v in r.items()), flush=True)
        E.set_dyn_set(args.dyn, seed=0)
    run.save_json("results.json", dict(name=args.name, task="clutter", cue="objimg", agent="dsrl", hist=args.hist,
                                        train_noise=args.train_noise, K=K, T_att=args.T_att, seed=args.seed, steps=gstep,
                                        deterministic=True, flow=args.flow, results=res))
    for key in [f"{sp}/{c}" for sp in splits[::-1] for c in ("clean", "noisy")]:
        r = res[key]
        print(f"[final] {key}: perf@k {[round(x, 3) for x in r['perf_at_k']]} pass@k "
              f"{[round(x, 3) for x in r['success_within']]} rep {r['repeat_rate']:.2f} to {r['timeout_rate']:.2f} "
              f"probe {[round(x, 2) for x in r['probe_acc_by_attempt']]}", flush=True)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
