"""End-to-end PPO on image-conditioned PickClutterYCBSearch (K-attempt episodes, attempt_env.MultiAttemptEnv, --cue objimg).

Faithful port of the RollBallDyn hide-ball feedback pipeline (ppo_dyn.py --no_u_slot): the hidden quantity is the
target object instead of the damping u, and the policy additionally sees an image of the target (possibly noisy /
viewpoint-shifted, obj_cue.py).

ONE feed-forward network per agent, every weight trained by PPO (no frozen parts, no discrete goal variable, no belief
bottleneck, no supervised loss reaching the policy):
  markov  a ~ N(motor([obs, t/T_att, CNN(cue)]), std)                         no memory of earlier attempts
  icl     a ~ N(motor([obs, t/T_att, CNN(cue), TFEnc(tokens), k/K]), std)     in-context search over attempt tokens
  pick    belief bottleneck: logits = pick_head([CNN(cue), TFEnc(tokens), k/K]); at each attempt start c ~ softmax(logits)
          (eval: argmax), held for the attempt; a ~ N(motor([obs, t/T_att, onehot(c) + p - sg(p)]), std) (straight-through:
          PPO gradients reach the head / encoders through p = softmax(logits)); the head is also trained by CE on the
          true target (--probe_aux, non-detached). Motor = index-motor architecture, init from --motor_init.
  latent  learned discrete intention (no index supervision): z ~ pi_hi(z | CNN(cue), TFEnc(tokens), k/K) over --n_codes
          codes, drawn at each attempt start (eval: argmax) and held for the attempt; a ~ N(motor([obs, t/T_att,
          onehot(z)]), std): the motor sees neither cue nor history, so all goal information passes through z.
          PPO: motor actions as usual; z's log-prob at attempt-start steps with an attempt-level advantage
          G(lambda=1) - sum_z' pi(z') V(s0, z') (critic sees onehot(z)). Codes get meaning from distill_clutter.py
          --agent latent (multiple-choice distillation) or from reward alone.
  icl --intent_dim D   per-attempt random intention eps ~ N(0, I_D) appended to the motor input, redrawn at every
          attempt start (also at eval) and held for the attempt: lets the policy commit to one hypothesis per draw.
  probe   belief_probe(features.detach()) -> target logits, cross-entropy in its own optimizer group (diagnostic only:
          never reaches the policy; reported as probe_acc per attempt)
Critic (asymmetric, training only): [obs, privileged target obs, t/T_att, k/K, all tokens].
Token of an ended attempt: [lifted-object one-hot (N) | timeout | success]. Training and evals force all K attempts
(a success pays its bonus, restores the start state and writes a token; done only after attempt K); --stop_on_success
for the old mode.
Reward (as ppo_dyn): Phi every step (potential towards the true target), success pays 1/(1-gamma), an episode that
ends without success on its last attempt pays Phi_end/(1-gamma).
Recipe: markov from scratch (60M, lr 3e-4) -> icl --init_from markov/final.pt (same seed; matching tensors copied, the
motor's new [TFEnc, k/K] input columns start at zero -> same behaviour at init; 100M, lr 1e-4, --critic_warmup_iters 5).
--attempt_noise (AttemptNoise): per-attempt cue noise with a curriculum (default --reveal_order clean_first: clean attempts,
then noisy ones, so later attempts must use the remembered outcome), annealed to one noise level per meta-episode
(--reveal_anneal).
Eval: deterministic mean action, forced K, perf@k / pass@k / retain / recover on train / val / test / test_shift / test_bg x noise.
Outputs: logs/runs/<name>/ (config.json, metrics.jsonl, tb/, checkpoints/{last,final}.pt, results.json); resumes from last.pt.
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
from torch.distributions import Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ppo"))
from run_logging import LOG_ROOT, RunDir  # noqa: E402

import obj_cue  # noqa: E402
from dyn_rand import FEAT_DIM as DYN_FEAT_DIM, L_MAX as DYN_L_MAX  # noqa: E402
from attempt_env import MultiAttemptEnv, T_ATT  # noqa: E402
from fmnist_cue import eval_sets  # noqa: E402
from models import TFEnc, mlp  # noqa: E402
from obj_cue import RGBCueEncoder  # noqa: E402
from ppo_icl import summarize  # noqa: E402

CUE_SHAPE = (3, 64, 64)
DYN_OBS_DIM = DYN_FEAT_DIM + DYN_L_MAX * 8  # attempt_env.dyn_obs: xi features + pending commands (act_dim 8)
CUE_INPUTS = ("image", "index", "index+image", "vae", "resnet50", "resnet18", "index+dyn")


def ramp(step, r):
    s0, s1 = r
    return float(min(1.0, max(0.0, (step - s0) / max(1, s1 - s0))))


class AttemptNoise:
    """--attempt_noise: the cue noise level can differ between the attempts of one meta-episode.
    Per meta-episode: clean cue x0, one noise image eps ~ U(0,1), and alpha_k for k = 0..K-1;
    cue at attempt k = (1 - alpha_k) x0 + alpha_k eps.
    alpha_k = (1 - lam) * base + lam * s_k, with base ~ U(0, alpha_max) shared by all attempts, and a "reveal" schedule
    a switch attempt r ~ U{1..K-1} and one draw h ~ U(hi, 1):
      order "clean_first" (default): s_k = 0 for k < r, h for k >= r (clean, then noisy: the later attempts can only succeed
        by using the remembered outcome of the earlier ones -> forces use of the recurrent/history state);
      order "noisy_first": s_k = h for k < r, 0 for k >= r (noisy then clean: fail, then succeed).
    lam = 1 early in training and anneals to 0 (same noise on every attempt: the policy has to search)."""

    def __init__(self, n, K, shape, dev, hi=0.85, order="clean_first"):
        assert order in ("clean_first", "noisy_first")
        self.K, self.hi, self.dev, self.order = K, hi, dev, order
        self.x0 = torch.zeros(n, *shape, device=dev)
        self.eps = torch.zeros(n, *shape, device=dev)
        self.alpha = torch.zeros(n, K, device=dev)

    def new(self, idx, x0, alpha_max, lam):
        m = len(idx)
        self.x0[idx] = x0
        self.eps[idx] = torch.rand_like(x0)
        base = alpha_max * torch.rand(m, 1, device=self.dev)
        r = torch.randint(1, self.K, (m, 1), device=self.dev)
        hi = self.hi + (1 - self.hi) * torch.rand(m, 1, device=self.dev)
        before = torch.arange(self.K, device=self.dev)[None] < r
        if self.order == "clean_first":
            before = ~before
        s = torch.where(before, hi, torch.zeros_like(hi))
        self.alpha[idx] = (1 - lam) * base + lam * s

    def cue(self, k):
        a = self.alpha.gather(1, k.clamp(max=self.K - 1)[:, None]).view(-1, 1, 1, 1)
        return (1 - a) * self.x0 + a * self.eps


class ClutterAgent(nn.Module):
    def __init__(self, agent, obs_dim, priv_dim, act_dim, N, td, K, logstd_init=-0.5, cue_input="image", resnet_res=64,
                 n_codes=8, intent_dim=0):
        super().__init__()
        assert agent in ("markov", "icl", "pick", "latent") and cue_input in CUE_INPUTS
        self.agent, self.N, self.K, self.cue_input = agent, N, K, cue_input
        self.probe_aux = False  # True: the probe's CE also trains the shared features (aux loss)
        self.enc = obj_cue.ResNetCueEncoder(res=resnet_res, arch=cue_input) if cue_input.startswith("resnet") else RGBCueEncoder()
        self.vae = None
        cue_dim = {"image": self.enc.out, "resnet50": self.enc.out, "resnet18": self.enc.out, "index": N, "index+image": N + self.enc.out,
                   "index+dyn": N + DYN_OBS_DIM}.get(cue_input)
        if cue_input == "vae":  # frozen pretrained encoder (train_cue_vae.py); z = normalised posterior mean
            ck = torch.load(obj_cue.DATA / "cue_vae.pt", map_location="cpu")
            self.vae = obj_cue.CueVAE(ck["z_dim"])
            self.vae.load_state_dict(ck["state_dict"])
            self.vae.requires_grad_(False)
            self.register_buffer("z_mean", ck["z_mean"])
            self.register_buffer("z_std", ck["z_std"])
            cue_dim = ck["z_dim"]
        self.hist = TFEnc(td, K) if agent in ("icl", "pick", "latent") else None
        self.feat_dim = cue_dim + (self.hist.out + 1 if self.hist is not None else 0)
        self.M = n_codes if agent == "latent" else 0
        self.intent_dim = intent_dim
        m_in = {"pick": N, "latent": self.M}.get(agent, self.feat_dim + intent_dim)
        self.motor = mlp(obs_dim + 1 + m_in, act_dim, out_std=0.01 * np.sqrt(2))
        self.hi = mlp(self.feat_dim, self.M, n=2, out_std=0.01) if agent == "latent" else None
        # pick / latent: chosen object / code per sub-env (set at attempt starts from self.E.t == 0), sampled while
        # stochastic_pick; z_lp = its log-prob under pi_hi when drawn; eps = per-attempt intention noise (intent_dim)
        self.E, self.c, self.stochastic_pick, self.straight_through = None, None, False, True
        self.z_lp, self.eps, self.hi_lg = None, None, None
        if agent == "pick":
            self.probe_aux = True
        self.logstd = nn.Parameter(torch.ones(1, act_dim) * logstd_init)
        self.probe = mlp(self.feat_dim, N, n=2, out_std=0.01)
        self.critic = mlp(obs_dim + priv_dim + 2 + K * td + self.M, 1, out_std=1.0)

    def feat(self, cue, tok, k, tgt=None, dyn=None):
        ci = self.cue_input
        if ci == "index+dyn":  # dynamics-aware oracle: true target + xi features + pending commands (attempt_env.dyn_obs)
            z = [F.one_hot(tgt, self.N).float(), self.E.dyn_obs() if dyn is None else dyn]
        elif ci in ("image", "resnet50", "resnet18"):
            z = [self.enc(cue)]
        elif ci == "index":  # true target index (sanity check)
            z = [F.one_hot(tgt, self.N).float()]
        elif ci == "index+image":
            z = [F.one_hot(tgt, self.N).float(), self.enc(cue)]
        else:  # vae
            with torch.no_grad():
                self.vae.eval()
                z = [(self.vae.encode(cue)[0] - self.z_mean) / self.z_std]
        if self.hist is not None:
            z += [self.hist(tok, k), (k.float() / self.K)[:, None]]
        return torch.cat(z, -1)

    def mean(self, obs, tfrac, cue, tok, k, tgt=None, c=None, eps=None, dyn=None):
        """Returns (action mean, probe logits on detached features); pick: (action mean, pick logits).
        pick: c given (PPO update) or chosen here for sub-envs at an attempt start (self.E.t == 0; rollouts / evals)."""
        f = self.feat(cue, tok, k, tgt, dyn)
        if self.agent in ("pick", "latent"):
            lg = self.probe(f) if self.agent == "pick" else self.hi(f)
            self.hi_lg = lg
            if c is None:
                if self.c is None or len(self.c) != len(obs):
                    self.c = torch.zeros(len(obs), dtype=torch.long, device=obs.device)
                    self.z_lp = torch.zeros(len(obs), device=obs.device)
                st = (self.E.t == 0).nonzero().squeeze(1)
                if len(st):
                    with torch.no_grad():
                        self.c[st] = (torch.distributions.Categorical(logits=lg[st]).sample() if self.stochastic_pick
                                      else lg[st].argmax(-1))
                        self.z_lp[st] = lg[st].log_softmax(-1).gather(1, self.c[st][:, None]).squeeze(1)
                c = self.c
            x = F.one_hot(c, self.N if self.agent == "pick" else self.M).float()
            if self.agent == "pick" and self.straight_through:
                p = lg.softmax(-1)
                x = x + p - p.detach()
            out = self.motor(torch.cat([obs, tfrac[:, None], x], -1))
            return out, (lg if self.agent == "pick" else self.probe(f.detach()))
        if self.intent_dim:
            if eps is None:
                if self.eps is None or len(self.eps) != len(obs):
                    self.eps = torch.randn(len(obs), self.intent_dim, device=obs.device)
                st = (self.E.t == 0).nonzero().squeeze(1)
                if len(st):
                    self.eps[st] = torch.randn(len(st), self.intent_dim, device=obs.device)
                eps = self.eps
            return self.motor(torch.cat([obs, tfrac[:, None], f, eps], -1)), self.probe(f if self.probe_aux else f.detach())
        return self.motor(torch.cat([obs, tfrac[:, None], f], -1)), self.probe(f if self.probe_aux else f.detach())

    def value(self, obs, priv, tfrac, kfrac, tok, z=None):
        x = [obs, priv, tfrac[:, None], kfrac[:, None], tok.flatten(1)]
        if self.M:
            x.append(F.one_hot(self.c if z is None else z, self.M).float())
        return self.critic(torch.cat(x, -1)).squeeze(-1)

    def value_all(self, obs, priv, tfrac, kfrac, tok):
        """latent: V(s, z') for every code z' -> (B, M)."""
        B, M = len(obs), self.M
        rep_ = lambda x: x.repeat_interleave(M, 0)  # noqa: E731
        z = torch.arange(M, device=obs.device).repeat(B)
        return self.value(rep_(obs), rep_(priv), rep_(tfrac), rep_(kfrac), rep_(tok), z=z).view(B, M)

    def motor_all(self, obs, tfrac):
        """latent: motor mean for every code -> (B, M, act_dim)."""
        B, M = len(obs), self.M
        x = torch.eye(M, device=obs.device).repeat(B, 1)
        return self.motor(torch.cat([obs.repeat_interleave(M, 0), tfrac.repeat_interleave(M, 0)[:, None], x], -1)).view(B, M, -1)

    def dist(self, mean):
        return Normal(mean, self.logstd.expand_as(mean).exp())


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["markov", "icl", "pick", "latent"], default="icl")
    p.add_argument("--n_codes", type=int, default=8, help="latent: number of discrete intentions")
    p.add_argument("--hi_coef", type=float, default=1.0, help="latent: weight of the intention policy-gradient loss")
    p.add_argument("--z_ent", type=float, default=0.01, help="latent: entropy bonus on pi_hi at attempt starts")
    p.add_argument("--intent_dim", type=int, default=0, help="icl: per-attempt N(0, I) intention noise input of this size")
    p.add_argument("--motor_init", default=None, help="pick: index-motor checkpoint (--cue_input index) for motor.* / logstd")
    p.add_argument("--no_straight_through", action="store_true", help="pick: motor input is the hard one-hot only")
    p.add_argument("--feedback", choices=["sparse", "unitvec"], default="sparse")
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--T_att", type=int, default=T_ATT["clutter"])
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument("--total_timesteps", type=int, default=None, help="default 60M markov, 100M icl")
    p.add_argument("--lr", type=float, default=None, help="default 3e-4 markov, 1e-4 icl")
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--update_epochs", type=int, default=4)
    p.add_argument("--num_minibatches", type=int, default=32)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--target_kl", type=float, default=0.1)
    p.add_argument("--shaping", type=float, default=1.0)
    p.add_argument("--fail_end_bonus", action=argparse.BooleanOptionalAction, default=True,
                   help="an episode ending without success pays Phi_end/(1-gamma) (off: pays 0, like ppo_icl --reward dense)")
    p.add_argument("--critic_warmup_iters", type=int, default=None, help="default 0 markov, 5 icl")
    p.add_argument("--init_from", default=None, help="checkpoint of an earlier run (train images only)")
    p.add_argument("--dyn", default=None, help="randomised dynamics set for training (dyn_rand.DYN_SETS), e.g. train")
    p.add_argument("--eval_dyn_sets", nargs="+", default=None,
                   help="final eval: repeat the eval under each of these dynamics sets (keys <split>/<cond>@<set>)")
    p.add_argument("--train_noise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--noise_ramp", type=float, nargs=2, default=None,
                   help="cue alpha_max 0->1 between these fractions of training (default markov .05 .3; icl 0 0 = full "
                        "noise from the start, as its markov init ended)")
    p.add_argument("--stop_on_success", action="store_true", help="old mode: a success ends the episode")
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--eval_n", type=int, default=512)
    p.add_argument("--eval_splits", nargs="+", default=["val"])
    p.add_argument("--final_eval_n", type=int, default=2048)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--attempt_noise", action="store_true",
                   help="per-attempt cue noise within a meta-episode with a reveal curriculum (AttemptNoise)")
    p.add_argument("--reveal_anneal", type=float, nargs=2, default=[0.0, 0.5],
                   help="--attempt_noise: lam = 1 until this fraction of training, then linearly to 0 at the second")
    p.add_argument("--reveal_hi", type=float, default=0.85, help="--attempt_noise: noisy-attempt alpha ~ U(hi, 1)")
    p.add_argument("--reveal_order", choices=("clean_first", "noisy_first"), default="clean_first",
                   help="--attempt_noise curriculum: clean attempts then noisy (default), or noisy then clean")
    p.add_argument("--final_only", action="store_true",
                   help="skip training; evaluate final.pt (or last.pt) of this run, or the --init_from checkpoint if given")
    p.add_argument("--final_cues", default=None,
                   help="final eval on every split of this npz in data/objimg (e.g. objimg64_shift.npz, make_cue_shifts.py) "
                        "instead of train/val/test/test_shift; clean cues only")
    p.add_argument("--cue_zero_init", action=argparse.BooleanOptionalAction, default=False,
                   help="from-scratch runs: motor's CNN(cue) input columns start at zero (no per-image input noise at init)")
    p.add_argument("--enc_mode", choices=["joint", "group", "frozen"], default="joint",
                   help="CNN: joint = in the actor optimizer group; group = own group (own grad clip); frozen = diagnostic")
    p.add_argument("--resnet_res", type=int, default=64, help="--cue_input resnet*: input resolution (cue resized from 64)")
    p.add_argument("--backbone_lr_scale", type=float, default=0.1, help="--cue_input resnet*: backbone lr = lr * this (own optimizer group)")
    p.add_argument("--probe_aux", type=float, default=0.0, help=">0: target CE on NON-detached features with this weight (aux loss)")
    p.add_argument("--blind_cue", action="store_true", help="diagnostic: cue image zeroed (policy cue-blind)")
    p.add_argument("--cue_input", choices=CUE_INPUTS, default="image",
                   help="motor's goal input: image = CNN(cue) trained by PPO; index = one-hot true target (sanity check); "
                        "index+image = both; vae = frozen pretrained VAE posterior mean of the cue (train_cue_vae.py); resnet50 / resnet18 = "
                        "ImageNet-pretrained backbone fine-tuned by PPO (lr * --backbone_lr_scale)")
    a = p.parse_args()
    icl = a.agent in ("icl", "pick", "latent")
    if a.agent == "pick" and a.probe_aux <= 0:
        a.probe_aux = 1.0
    a.total_timesteps = a.total_timesteps or (100_000_000 if icl else 60_000_000)
    a.lr = a.lr or (1e-4 if icl else 3e-4)
    a.critic_warmup_iters = 5 if (a.critic_warmup_iters is None and icl) else (a.critic_warmup_iters or 0)
    a.noise_ramp = a.noise_ramp or ([0.0, 0.0] if icl else [0.05, 0.3])
    a.name = a.name or f"clutter-img-{a.agent}-s{a.seed}"
    return a


def load_init(agent, path, dev):
    """Copy matching tensors from a checkpoint; the motor's / probe's new last input columns (TFEnc, k/K) start at zero,
    a larger-K critic is truncated."""
    sd = torch.load(path, map_location=dev)
    sa = sd.get("args", {})
    print(f"init_from {path}: source agent={sa.get('agent')}")
    own = agent.state_dict()
    cp, part = [], []
    for k, v in sd["agent"].items():
        if k not in own or (agent.agent == "latent" and sa.get("agent") != "latent" and k.startswith(("motor.", "critic."))):
            continue
        if own[k].shape == v.shape:
            own[k] = v.clone()
            cp.append(k)
        elif k in ("motor.0.weight", "probe.0.weight") and v.shape[0] == own[k].shape[0] and v.shape[1] < own[k].shape[1] \
                and not (k == "motor.0.weight" and agent.agent == "pick"):
            w = torch.zeros_like(own[k])  # new input columns (TFEnc, k/K) are the LAST columns
            w[:, : v.shape[1]] = v
            own[k] = w
            part.append(k)
        elif k == "critic.0.weight" and v.shape[0] == own[k].shape[0] and v.shape[1] > own[k].shape[1]:
            own[k] = v[:, : own[k].shape[1]].clone()  # smaller K: drop the last attempts' token columns
            part.append(k)
    agent.load_state_dict(own)
    print(f"init_from: copied {len(cp)}, partial {part}, skipped {[k for k in sd['agent'] if k not in cp + part]}")
    return sd


# ---------------------------------------------------------------------- evaluation
@torch.no_grad()
def rollout_eval(agent, E, cue, target):
    """One K-attempt episode per sub-env, deterministic (mean) actions, all K attempts forced."""
    m, K = len(target), E.K
    idx = torch.arange(m, device=E.dev)
    E.active[:] = False
    E.begin(idx, cue, target)
    E.active[m:] = False
    attempt_of = torch.full((E.n,), K + 1.0, device=E.dev)
    succ_k = torch.zeros(E.n, K, device=E.dev)
    probe_k = torch.full((E.n, K), float("nan"), device=E.dev)  # probe argmax == target at the start of attempt k
    first_hit = torch.full((E.n,), -1, dtype=torch.long, device=E.dev)
    n_fail, n_rep, n_to = (torch.zeros(E.n, device=E.dev) for _ in range(3))
    for _ in range(K * E.T_att + 1):
        live = E.active.clone()
        mean, pl = agent.mean(E.obs, E.t_frac(), E.cue, E.tok, E.k, E.target)
        st = (live & (E.t == 0)).nonzero().squeeze(1)
        probe_k[st, E.k[st].clamp(max=K - 1)] = (pl[st].argmax(-1) == E.target[st]).float()
        k0 = E.k.clone()
        o = E.step(mean)
        en = live & o["ended"]
        first_hit = torch.where(en & (k0 == 0) & (first_hit < 0), o["hit"], first_hit)
        sc = live & o["success"]
        si = sc.nonzero().squeeze(1)
        succ_k[si, k0[si].clamp(max=K - 1)] = 1.0
        attempt_of = torch.where(sc & (attempt_of > K), k0 + 1.0, attempt_of)
        n_fail += (live & o["attempt_fail"]).float()
        n_to += (live & o["timeout"]).float()
        n_rep += (live & o["repeat"]).float()
        if not E.active.any():
            break
    sl = slice(0, m)
    return dict(attempt_of=attempt_of[sl], succ_k=succ_k[sl], probe_k=probe_k[sl], ret=torch.zeros(m, device=E.dev),
                n_fail=n_fail[sl], n_rep=n_rep[sl], n_to=n_to[sl], goal_acc=(first_hit[sl] == target).float())


@torch.no_grad()
def evaluate(agent, E, data, n, full, splits, full_splits=(), clean_only=False):
    agent.eval()
    sp, agent.stochastic_pick = agent.stochastic_pick, False
    cont, E.continue_on_success = E.continue_on_success, bool(E.sb)
    res = {}
    sets = [x for sp in splits for x in eval_sets(data, n, full=full and sp in full_splits, splits=(sp,))
            if not (clean_only and not x[0].endswith("/clean"))]
    for key, x, y in sets:
        parts = [rollout_eval(agent, E, x[i:i + E.n], y[i:i + E.n]) for i in range(0, len(y), E.n)]
        r = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        res[key] = summarize(r, E.K)
        res[key]["probe_acc_by_attempt"] = [float(v) for v in torch.nanmean(r["probe_k"], 0).tolist()]
        del res[key]["mean_return"]
    E.continue_on_success = cont
    agent.stochastic_pick = sp
    agent.train()
    return res


# ---------------------------------------------------------------------- main
def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = RunDir(str(LOG_ROOT / "runs" / args.name), args)
    E = MultiAttemptEnv("clutter", args.num_envs, args.K, args.feedback, args.T_att, args.gamma, shaping=args.shaping,
                        seed=args.seed, cue_shape=CUE_SHAPE, success_bit=not args.stop_on_success, dyn=args.dyn,
                        obj_noise=False)  # this script trains on the true state (oracles); object-pose noise is for DSRL
    E.continue_on_success = not args.stop_on_success
    dev = E.dev
    data = obj_cue.load_cues(dev)
    if (obj_cue.DATA / "objimg64_shift.npz").exists():  # test_bg: test-like renders with the background swapped (make_cue_shifts.py)
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        data["test_bg"] = (torch.from_numpy(np.concatenate([d["x_bg_noise"], d["x_bg_stripes"]])).to(dev),
                           torch.from_numpy(np.concatenate([d["y_bg_noise"], d["y_bg_stripes"]])).long().to(dev))
    agent = ClutterAgent(args.agent, E.obs_dim, E.priv_dim, E.act_dim, E.N, E.TD, args.K, cue_input=args.cue_input,
                         resnet_res=args.resnet_res, n_codes=args.n_codes, intent_dim=args.intent_dim).to(dev)
    agent.E = E
    agent.probe_aux = args.probe_aux > 0
    print(f"params {sum(p.numel() for p in agent.parameters()) / 1e6:.2f}M; obs {E.obs_dim} act {E.act_dim} TD {E.TD}")
    if args.cue_zero_init and not args.init_from and args.cue_input == "image":
        with torch.no_grad():
            agent.motor[0].weight[:, E.obs_dim + 1: E.obs_dim + 1 + agent.enc.out] = 0.0
    if args.init_from:
        load_init(agent, args.init_from, dev)
    agent.stochastic_pick = args.agent in ("pick", "latent")
    if args.agent == "pick":
        agent.straight_through = not args.no_straight_through
        if args.motor_init:
            mk = torch.load(args.motor_init, map_location=dev)["agent"]
            agent.motor.load_state_dict({k[6:]: v for k, v in mk.items() if k.startswith("motor.")})
            agent.logstd.data.copy_(mk["logstd"])
            print(f"motor_init: motor + logstd from {args.motor_init}")
    critic_p = list(agent.critic.parameters())
    probe_p = list(agent.probe.parameters())
    enc_p = list(agent.enc.parameters())
    if args.enc_mode == "frozen":
        for q in enc_p:
            q.requires_grad_(False)
    skip = ("critic.", "probe.", "enc.backbone.") + (("enc.",) if args.enc_mode != "joint" else ())
    actor_p = [p_ for n_, p_ in agent.named_parameters() if not n_.startswith(skip)]
    groups = [dict(params=critic_p), dict(params=actor_p), dict(params=probe_p)]
    if args.cue_input.startswith("resnet"):  # pretrained backbone: fine-tuned with its own (smaller) lr and grad clip
        groups.append(dict(params=list(agent.enc.backbone.parameters()), lr=args.lr * args.backbone_lr_scale))
    if args.enc_mode == "group":
        groups.append(dict(params=enc_p))
    # separate groups so the gradient norm is clipped per group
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
        if not args.init_from:
            ck = torch.load(run.ckpt("final.pt") if os.path.exists(run.ckpt("final.pt")) else ck_last, map_location=dev)
            agent.load_state_dict(ck["agent"])
        it0 = n_iters

    def save(name, it):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    z = lambda *s, dt=torch.float: torch.zeros(T, n, *s, dtype=dt, device=dev)  # noqa: E731
    b_obs, b_priv, b_cue = z(E.obs_dim), z(E.priv_dim), z(*CUE_SHAPE, dt=torch.float16)
    b_tok, b_k, b_t, b_tgt = z(args.K, E.TD), z(dt=torch.long), z(), z(dt=torch.long)
    b_a, b_logp, b_r, b_done, b_v, b_c = z(E.act_dim), z(), z(), z(), z(), z(dt=torch.long)
    b_first, b_zlp, b_vexp, b_eps = z(), z(), z(), z(max(1, args.intent_dim))  # latent / intent_dim
    use_dyn = args.cue_input == "index+dyn"
    b_dyn = z(DYN_OBS_DIM if use_dyn else 1)

    def amax(step):
        return ramp(step, [f * args.total_timesteps for f in args.noise_ramp]) if args.train_noise else 0.0

    AN = AttemptNoise(n, args.K, CUE_SHAPE, dev, args.reveal_hi, args.reveal_order) if args.attempt_noise else None

    def lam(step):
        return 1.0 - ramp(step, [f * args.total_timesteps for f in args.reveal_anneal])

    def restart_training():
        x, y = E.sample_cues(data["train"], n, 0.0 if AN else amax(gstep))
        E.begin(torch.arange(n, device=dev), x, y)
        if AN:
            AN.new(torch.arange(n, device=dev), x, amax(gstep), lam(gstep))

    t_start, t_ck = time.time(), time.time()
    zero_stats = lambda: dict(ep=0, succ=0.0, att=0.0, rep=0.0, fails=0.0, to=0.0, phi=0.0, nphi=0,  # noqa: E731
                              ends_k=torch.zeros(args.K, device=dev), succ_k=torch.zeros(args.K, device=dev),
                              pass_k=torch.zeros(args.K, device=dev))
    stats = zero_stats()
    first_succ = torch.full((n,), args.K + 1, device=dev, dtype=torch.long)
    if it0 < n_iters:
        restart_training()
    for it in range(it0, n_iters):
        am = amax(gstep)
        agent.eval()
        with torch.no_grad():
            for s in range(T):
                if AN:
                    E.cue = AN.cue(E.k)
                b_obs[s], b_priv[s], b_cue[s] = E.obs, E.priv(), (E.cue * (0.0 if args.blind_cue else 1.0)).half()
                b_tok[s], b_k[s], b_t[s], b_tgt[s] = E.tok, E.k, E.t_frac(), E.target
                if use_dyn:
                    b_dyn[s] = E.dyn_obs()
                mean, _ = agent.mean(E.obs, E.t_frac(), b_cue[s].float(), E.tok, E.k, E.target,
                                     dyn=b_dyn[s] if use_dyn else None)
                if agent.c is not None:
                    b_c[s] = agent.c
                if args.intent_dim:
                    b_eps[s] = agent.eps
                d = agent.dist(mean)
                a = d.sample()
                b_a[s], b_logp[s] = a, d.log_prob(a).sum(1)
                b_v[s] = agent.value(E.obs, b_priv[s], E.t_frac(), E.k_frac(), E.tok)
                if args.agent == "latent":
                    b_first[s], b_zlp[s] = (E.t == 0).float(), agent.z_lp
                    b_vexp[s] = (agent.hi_lg.softmax(-1) * agent.value_all(E.obs, b_priv[s], E.t_frac(), E.k_frac(), E.tok)).sum(-1)
                k_before = E.k.clone()
                o = E.step(a, auto_reset_data=data["train"], alpha_max=0.0 if AN else am)
                if AN and o["done"].any():  # new meta-episodes got clean cues: draw their noise image + attempt schedule
                    di = o["done"].nonzero().squeeze(1)
                    AN.new(di, E.cue[di], am, lam(gstep))
                fail_end = o["done"] & ~o["success"] & args.fail_end_bonus
                b_r[s] = (o["success"].float() + args.shaping * o["phi_end"] * fail_end.float()) / (1 - args.gamma) \
                    + args.shaping * E.phi * (~o["done"]).float()
                b_done[s] = o["done"].float()
                gstep += n
                dn = o["done"]
                first_succ = torch.where(o["success"] & (first_succ > args.K), k_before + 1, first_succ)
                en = o["ended"]
                kb = k_before.clamp(max=args.K - 1)
                stats["ends_k"].index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
                stats["succ_k"].index_add_(0, kb[en], o["success"][en].float())
                if dn.any():
                    fs = first_succ[dn]
                    stats["pass_k"] += (fs[:, None] <= torch.arange(1, args.K + 1, device=dev)).float().sum(0)
                    stats["ep"] += dn.sum().item()
                    stats["att"] += fs.float().sum().item()
                    first_succ[dn] = args.K + 1
                stats["fails"] += o["attempt_fail"].sum().item()
                stats["rep"] += o["repeat"].sum().item()
                stats["to"] += o["timeout"].sum().item()
                stats["phi"] += E.phi.mean().item()
                stats["nphi"] += 1
            next_v = agent.value(E.obs, E.priv(), E.t_frac(), E.k_frac(), E.tok)
            adv, adv1 = torch.zeros_like(b_r), torch.zeros_like(b_r)
            last, last1 = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
            for s in reversed(range(T)):
                nv = next_v if s == T - 1 else b_v[s + 1]
                nonterm = 1.0 - b_done[s]
                delta = b_r[s] + args.gamma * nv * nonterm - b_v[s]
                last = delta + args.gamma * args.gae_lambda * nonterm * last
                last1 = delta + args.gamma * nonterm * last1  # lambda = 1: G - V (bootstrapped at the rollout end)
                adv[s], adv1[s] = last, last1
            ret = adv + b_v
            adv_hi = adv1 + b_v - b_vexp  # latent: G - sum_z' pi(z') V(s0, z') at attempt starts
        agent.train()
        B = T * n
        mb = B // args.num_minibatches
        fl = lambda x: x.reshape(B, *x.shape[2:])  # noqa: E731
        f_obs, f_priv, f_cue, f_tok, f_k, f_t, f_tgt = (fl(x) for x in (b_obs, b_priv, b_cue, b_tok, b_k, b_t, b_tgt))
        f_a, f_lp, f_adv, f_ret, f_c = fl(b_a), fl(b_logp), fl(adv), fl(ret), fl(b_c)
        f_first, f_zlp, f_eps, f_dyn = fl(b_first), fl(b_zlp), fl(b_eps), fl(b_dyn)
        adv_n = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        fa_hi = fl(adv_hi)
        fm_all = f_first > 0
        hi_on = int(fm_all.sum()) >= 8  # too few attempt starts in this rollout (envs in sync): skip the pi_hi update
        if hi_on:
            fa_hi = (fa_hi - fa_hi[fm_all].mean()) / (fa_hi[fm_all].std() + 1e-8)
        pg_hi = z_entropy = torch.zeros((), device=dev)
        warm = it < args.critic_warmup_iters
        clipfracs, kl_stop = [], False
        approx_kl = pg = probe_ce = probe_acc = torch.zeros((), device=dev)
        for ep in range(args.update_epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                j = perm[i0:i0 + mb]
                loss = torch.zeros((), device=dev)
                if not warm:
                    mean, pl = agent.mean(f_obs[j], f_t[j], f_cue[j].float(), f_tok[j], f_k[j], f_tgt[j],
                                          c=f_c[j] if args.agent in ("pick", "latent") else None,
                                          eps=f_eps[j] if args.intent_dim else None, dyn=f_dyn[j] if use_dyn else None)
                    logratio = agent.dist(mean).log_prob(f_a[j]).sum(1) - f_lp[j]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                    a_ = adv_n[j]
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                    probe_ce = F.cross_entropy(pl, f_tgt[j])  # detached features: trains the probe only
                    with torch.no_grad():
                        probe_acc = (pl.argmax(-1) == f_tgt[j]).float().mean()
                    loss = loss + pg + (args.probe_aux if args.probe_aux > 0 else 1.0) * probe_ce
                    fm = f_first[j] > 0
                    if args.agent == "latent" and hi_on and fm.any():
                        lp = agent.hi_lg[fm].log_softmax(-1)
                        r_h = (lp.gather(1, f_c[j][fm][:, None]).squeeze(1) - f_zlp[j][fm]).exp()
                        a_h = fa_hi[j][fm]
                        pg_hi = torch.max(-a_h * r_h, -a_h * r_h.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()
                        z_entropy = -(lp.exp() * lp).sum(-1).mean()
                        loss = loss + args.hi_coef * pg_hi - args.z_ent * z_entropy
                v = agent.value(f_obs[j], f_priv[j], f_t[j], f_k[j].float() / args.K, f_tok[j],
                                z=f_c[j] if args.agent == "latent" else None)
                v_loss = 0.5 * ((v - f_ret[j]) ** 2).mean()
                loss = loss + args.vf_coef * v_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss: pg {float(pg)} pg_hi {float(pg_hi)} zH {float(z_entropy)} "
                                             f"v {float(v_loss)} probe {float(probe_ce)} it {it} ep {ep}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = [float(torch.nn.utils.clip_grad_norm_(grp["params"], args.max_grad_norm)) for grp in opt.param_groups]
                motor_gn = float(torch.nn.utils.get_total_norm([q.grad for q in agent.motor.parameters() if q.grad is not None]))
                opt.step()
                if args.target_kl and not warm and approx_kl > args.target_kl:
                    kl_stop = True
                    break
            if kl_stop:
                break
        it1 = it + 1
        if it1 % 10 == 0 or it1 == n_iters:
            el = time.time() - t_start
            m = dict(sps=(it1 - it0) * B / el, alpha_max=am, reveal_lam=lam(gstep) if AN else 0.0, **{f"grad_norm_g{i}": g for i, g in enumerate(gnorm)}, motor_grad_norm=motor_gn, v_loss=v_loss.item(), pg_loss=pg.item(),
                     approx_kl=approx_kl.item(), clipfrac=float(np.mean(clipfracs)) if clipfracs else 0.0,
                     probe_ce=float(probe_ce), probe_acc=float(probe_acc), logstd=agent.logstd.mean().item(),
                     gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                     rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                     phi_mean=stats["phi"] / max(1, stats["nphi"]), reward_mean=b_r.mean().item(),
                     pg_hi=float(pg_hi), z_entropy=float(z_entropy))
            if stats["ep"]:
                m.update(train_mean_attempts=stats["att"] / stats["ep"])
                m.update({f"train_pass{k + 1}": v for k, v in enumerate((stats["pass_k"] / stats["ep"]).tolist())})
            if stats["fails"]:
                m.update(train_repeat_rate=stats["rep"] / stats["fails"], train_timeout_frac=stats["to"] / stats["fails"])
            pk = (stats["succ_k"] / stats["ends_k"].clamp(min=1)).tolist()
            m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk) if stats["ends_k"][k] > 0})
            stats = zero_stats()
            if it1 % args.eval_every == 0 or it1 == n_iters:
                ev = evaluate(agent, E, data, args.eval_n, False, args.eval_splits)
                for key, r in ev.items():
                    for mk in ("mean_attempts", "repeat_rate", "timeout_rate", "first_goal_acc"):
                        m[f"eval/{key}/{mk}"] = r[mk]
                    for k in range(args.K):
                        m[f"eval/{key}/perf{k + 1}"] = r["perf_at_k"][k]
                        m[f"eval/{key}/pass{k + 1}"] = r["success_within"][k]
                        m[f"eval/{key}/probe{k + 1}"] = r["probe_acc_by_attempt"][k]
                restart_training()
                first_succ.fill_(args.K + 1)
            run.log(gstep, m)
            msg = (f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} perf1 {m.get('train_perf1', float('nan')):.3f} "
                   f"perfK {m.get(f'train_perf{args.K}', float('nan')):.3f} passK {m.get(f'train_pass{args.K}', float('nan')):.3f} "
                   f"rep {m.get('train_repeat_rate', float('nan')):.2f} to {m.get('train_timeout_frac', float('nan')):.2f} "
                   f"probe {m['probe_acc']:.2f} zH {m['z_entropy']:.2f} phi {m['phi_mean']:.3f} a_max {am:.2f} lam {m['reveal_lam']:.2f} kl {m['approx_kl']:.3f} "
                   f"gn {'/'.join(f'{g:.2f}' for g in gnorm)} mgn {motor_gn:.2f} "
                   f"logstd {m['logstd']:.2f} gpu {m['gpu_peak_gb']:.1f}G")
            evs = " ".join(f"{'/'.join(k.split('/')[1:])}:{v:.3f}" for k, v in m.items()
                           if k.startswith("eval/") and (k.endswith("/perf1") or k.endswith(f"/perf{args.K}")
                                                         or k.endswith(f"/pass{args.K}")))
            print(msg + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    if it0 < n_iters:
        save("last.pt", n_iters)
        save("final.pt", n_iters)
    if args.final_cues:
        d = np.load(obj_cue.DATA / args.final_cues)
        splits = tuple(k[2:] for k in d.files if k.startswith("x_"))
        data = {s: (torch.from_numpy(d[f"x_{s}"]).to(dev), torch.from_numpy(d[f"y_{s}"]).long().to(dev)) for s in splits}
        res = evaluate(agent, E, data, args.final_eval_n, False, splits, clean_only=True)
        conds = ("clean",)
    else:
        splits = ("train", "val", "test", "test_shift") + (("test_bg",) if "test_bg" in data else ())
        full = ("test", "test_bg") if args.agent in ("icl", "pick", "latent") else ("train", "test", "test_shift")
        if args.eval_dyn_sets:
            res = {}
            for ds in args.eval_dyn_sets:
                E.set_dyn_set(ds, seed=0)
                r = evaluate(agent, E, data, args.final_eval_n, False, ("val",), clean_only=True)
                res.update({f"{k}@{ds}": v for k, v in r.items()})
            splits, conds = ("val",), tuple(f"clean@{ds}" for ds in args.eval_dyn_sets)
        else:
            res = evaluate(agent, E, data, args.final_eval_n, True, splits, full_splits=full)
            conds = ("clean", "noisy")
    run.save_json("results.json", dict(name=args.name, task="clutter", cue="objimg", agent=args.agent, K=args.K,
                                        T_att=args.T_att, seed=args.seed, steps=gstep, deterministic=True,
                                        init_from=args.init_from, final_cues=args.final_cues, results=res))
    for key in [f"{sp}/{c}" for sp in splits[::-1] for c in conds]:
        r = res[key]
        print(f"[final] {key}: perf@k {[round(x, 3) for x in r['perf_at_k']]} pass@k "
              f"{[round(x, 3) for x in r['success_within']]} rep {r['repeat_rate']:.2f} to {r['timeout_rate']:.2f} "
              f"att1_target {r['first_goal_acc']:.3f} probe {[round(x, 2) for x in r['probe_acc_by_attempt']]}", flush=True)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
