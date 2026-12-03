"""Networks for the ICL search agents (PPO and TD3).

GRUEnc (--hist gru): recurrent alternative: Linear(TD -> 64) + ReLU, 1-layer GRU over the k written tokens, output =
hidden state after token k (zero for k = 0).
TFEnc: transformer over the attempt tokens (as fashion doors.TFEnc): Linear(TD -> 64), learned CLS token, learned
positional embeddings for K + 1 slots, 2-layer pre-norm encoder (4 heads, ff 256, no dropout), padding mask for slots
>= k, output = CLS vector. Raw tokens only (no hand-built ruled-out mask).

PPO actor (arch 'goal', default): a hierarchical policy.
  goal head  pi_g(g | cue_feat [, TFEnc(tokens), k/K])  categorical over the N candidates, sampled at the start of each
             attempt and held for the attempt (markov: cue only; icl: cue + history; privileged: g = true target)
  motor      pi_m(a | state, onehot(g), t/T_att)        Gaussian, the ManiSkill PPO 3x256 tanh MLP
  log pi(step) = log pi_m(a | ...) + 1[t == 0] * log pi_g(g | ...)
  The motor of a privileged expert (g = true target) is copied into the markov / icl agents (warm start).
PPO actor (arch 'flat', end-to-end): ONE network, all parameters trained by PPO, no discrete goal variable.
  feat   = [CueEncoder(cue) (, TFEnc(tokens), k/K)]                       (markov: cue only; icl: cue + history)
  belief = softmax(belief_head(feat))  in the N-simplex; trained by RL through the policy, plus optionally an auxiliary
           cross-entropy to the true target on TRAINING episodes (ppo_icl --aux_belief)
  policy = Gaussian MLP on [state, belief, t/T_att, feat]
  privileged (flat): belief slot = onehot(true target), no feat. The leading [state, N, t] input columns match the goal
  arch motor, so a privileged motor (no cue ever seen) or a Markov flat policy can warm start the first layer
  (ppo_icl --init_from copies matching tensors; new input columns start at zero, so behaviour is unchanged at init).
Critic (asymmetric, all agents): MLP on [state, privileged obs (true target), t/T_att, k/K, tokens (flattened), onehot(g)].
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from fmnist_cue import CueEncoder
from obj_cue import RGBCueEncoder


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def mlp(i, o, h=256, n=3, act=nn.Tanh, out_std=np.sqrt(2)):
    layers, d = [], i
    for _ in range(n):
        layers += [layer_init(nn.Linear(d, h)), act()]
        d = h
    layers.append(layer_init(nn.Linear(d, o), std=out_std))
    return nn.Sequential(*layers)


class TFEnc(nn.Module):
    out = 64

    def __init__(self, td, K, d=64):
        super().__init__()
        self.proj, self.cls = nn.Linear(td, d), nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, K + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def forward(self, tok, k):
        n, K, _ = tok.shape
        x = torch.cat([self.cls.expand(n, 1, -1), self.proj(tok)], 1) + self.pos[:, : K + 1]
        pad = torch.arange(K + 1, device=tok.device)[None] > k[:, None]
        return self.tf(x, src_key_padding_mask=pad)[:, 0]


class GRUEnc(nn.Module):
    out = 64

    def __init__(self, td, K, d=64):
        super().__init__()
        self.proj = nn.Linear(td, d)
        self.gru = nn.GRU(d, d, batch_first=True)

    def forward(self, tok, k):
        h, _ = self.gru(torch.relu(self.proj(tok)))  # (n, K, d); slots >= k are zero tokens and are not read
        out = h[torch.arange(len(k), device=tok.device), (k - 1).clamp(min=0, max=tok.shape[1] - 1)]
        return out * (k > 0).float()[:, None]


class HistFeat(nn.Module):
    """Features the goal head (or flat actor) sees: cue (markov) or cue + history (icl)."""

    def __init__(self, agent, td, K, cue_shape=(1, 28, 28), hist="tf"):
        super().__init__()
        self.agent, self.K = agent, K
        self.enc = CueEncoder() if tuple(cue_shape) == (1, 28, 28) else RGBCueEncoder()
        self.hist = (TFEnc if hist == "tf" else GRUEnc)(td, K) if agent == "icl" else None
        self.out = self.enc.out + (self.hist.out + 1 if self.hist is not None else 0)

    def forward(self, cue, tok, k):
        z = [self.enc(cue)]
        if self.hist is not None:
            z += [self.hist(tok, k), (k.float() / self.K)[:, None]]
        return torch.cat(z, -1)


class PPOAgent(nn.Module):
    def __init__(self, agent, arch, obs_dim, priv_dim, act_dim, N, td, K, logstd_init=-0.5, cue_shape=(1, 28, 28), hist="tf"):
        super().__init__()
        self.agent, self.arch, self.N, self.K = agent, arch, N, K
        if arch == "goal":
            self.motor = mlp(obs_dim + N + 1, act_dim, out_std=0.01 * np.sqrt(2))
            if agent != "privileged":
                self.feat = HistFeat(agent, td, K, cue_shape, hist)
                self.goal_head = mlp(self.feat.out, N, n=2, out_std=0.01)
        else:
            self.feat = HistFeat(agent, td, K, cue_shape, hist) if agent != "privileged" else None
            if self.feat is not None:
                self.belief_head = mlp(self.feat.out, N, n=2, out_std=0.01)
            fin = obs_dim + N + 1 + (self.feat.out if self.feat is not None else 0)
            self.motor = mlp(fin, act_dim, out_std=0.01 * np.sqrt(2))
        self.logstd = nn.Parameter(torch.ones(1, act_dim) * logstd_init)
        self.critic = mlp(obs_dim + priv_dim + 2 + K * td + N, 1, out_std=1.0)

    # ---- goal head
    def goal_dist(self, cue, tok, k):
        return Categorical(logits=self.goal_head(self.feat(cue, tok, k)))

    # ---- motor
    def motor_mean(self, obs, tfrac, g_onehot=None, cue=None, tok=None, k=None, target_onehot=None, return_belief=False):
        if self.arch == "goal":
            return self.motor(torch.cat([obs, g_onehot, tfrac[:, None]], -1))
        if self.feat is None:  # privileged flat
            return self.motor(torch.cat([obs, target_onehot, tfrac[:, None]], -1))
        f = self.feat(cue, tok, k)
        bl = self.belief_head(f)
        mean = self.motor(torch.cat([obs, bl.softmax(-1), tfrac[:, None], f], -1))
        return (mean, bl) if return_belief else mean

    def belief_logits(self, cue, tok, k):
        return self.belief_head(self.feat(cue, tok, k))

    def value(self, obs, priv, tfrac, kfrac, tok, g_onehot):
        return self.critic(torch.cat([obs, priv, tfrac[:, None], kfrac[:, None], tok.flatten(1), g_onehot], -1)).squeeze(-1)

    def motor_dist(self, mean):
        return Normal(mean, self.logstd.expand_as(mean).exp())
