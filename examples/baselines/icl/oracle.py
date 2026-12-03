"""Oracle for the ICL search tasks: supervised cue classifier p(target | noisy cue) + elimination with the same feedback,
driven by a privileged PPO motor (true-goal expert) as the controller.

  sparse:  pick the most probable target not reached before
  unitvec: additionally drop candidates c whose direction from a reached candidate h disagrees with the feedback vector

With success-bit tokens (forced-K episodes, --cue objimg): after a success it re-picks the object that succeeded.
Classifiers: trained on the train cue subset, once on clean cues and once with alpha ~ U(0,1) noise; both are evaluated.
Usage: python oracle.py --task rollball --motor logs/runs/<privileged run>/checkpoints/final.pt --feedback unitvec
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from attempt_env import MultiAttemptEnv, T_ATT
import fmnist_cue
import obj_cue
from fmnist_cue import CueEncoder, N_TARGETS, add_noise
from obj_cue import RGBCueEncoder
from models import PPOAgent, mlp
from ppo_icl import GAMMA, LOG_ROOT, evaluate


class Classifier(nn.Module):
    def __init__(self, rgb=False):
        super().__init__()
        self.enc = RGBCueEncoder() if rgb else CueEncoder()
        self.head = mlp(self.enc.out, N_TARGETS, h=512, n=2, act=nn.ReLU, out_std=0.01)

    def forward(self, x):
        return self.head(self.enc(x))


def train_classifier(data, noise, steps=4000, bs=256, seed=0):
    torch.manual_seed(seed)
    x8, y = data["train"]
    clf = Classifier(rgb=x8.shape[1] == 3).to(x8.device)
    opt = torch.optim.Adam(clf.parameters(), lr=3e-4)
    for _ in range(steps):
        i = torch.randint(0, len(y), (bs,), device=x8.device)
        x = x8[i].float() / 255
        if noise:
            x = add_noise(x, torch.rand(bs, device=x.device))
        loss = F.cross_entropy(clf(x), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    clf.eval()
    return clf


class OracleAgent(nn.Module):
    """Duck-types PPOAgent (arch 'goal') for ppo_icl.rollout_eval."""
    arch, agent = "goal", "oracle"

    def __init__(self, clf, motor_agent, E, feedback):
        super().__init__()
        self.clf, self.m, self.E, self.fb = clf, motor_agent, E, feedback

    def goal_dist(self, cue, tok, k):
        E, N = self.E, self.E.N
        logits = F.log_softmax(self.clf(cue), -1)
        ok = torch.ones_like(logits, dtype=torch.bool)
        reached = tok[:, :, :N]  # (b, K, N) one-hot of reached candidates (zero for timeouts / unused slots)
        ok &= reached.sum(1) == 0
        if self.fb == "unitvec":
            # candidate positions: identical across sub-envs except clutter (layout per episode) -> look them up by row
            xy = self._xy
            v = tok[:, :, N + 1 + E.sb: N + 3 + E.sb]  # (b, K, 2)
            has = reached.sum(-1) > 0  # (b, K)
            h = reached.argmax(-1)  # (b, K)
            hxy = xy.gather(1, h[..., None].expand(-1, -1, 2))  # (b, K, 2)
            d = xy[:, None] - hxy[:, :, None]  # (b, K, N, 2)
            d = d / torch.linalg.norm(d, dim=-1, keepdim=True).clamp(min=1e-6)
            cons = ((d * v[:, :, None]).sum(-1) > 0.98) | ~has[..., None]  # (b, K, N)
            ok &= cons.all(1)
        ok |= ~ok.any(-1, keepdim=True)  # nothing consistent left: fall back to the classifier
        if E.sb:  # a success was observed: retain it
            won = (tok[:, :, :N] * tok[:, :, N + 1:N + 2]).sum(1) > 0  # (b, N)
            ok = torch.where(won.any(-1, keepdim=True), won, ok)
        return Categorical(logits=logits.masked_fill(~ok, -1e9))

    def motor_mean(self, obs, tfrac, g_onehot, **kw):
        return self.m.motor_mean(obs, tfrac, g_onehot)

    def motor_dist(self, mean):
        return self.m.motor_dist(mean)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["rollball", "clutter", "pusht"], required=True)
    p.add_argument("--motor", required=True, help="privileged run checkpoint")
    p.add_argument("--feedback", choices=["sparse", "unitvec"], default="sparse")
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--name", default=None)
    p.add_argument("--cue", choices=["fmnist", "objimg"], default="fmnist")
    a = p.parse_args()
    img = a.cue == "objimg"
    E = MultiAttemptEnv(a.task, a.num_envs, a.K, a.feedback, T_ATT[a.task], GAMMA[a.task],
                        cue_shape=(3, 64, 64) if img else (1, 28, 28), success_bit=img)
    data = (obj_cue if img else fmnist_cue).load_cues(E.dev)
    sd = torch.load(a.motor, map_location=E.dev)
    margs = sd["args"]
    motor = PPOAgent("privileged", margs["arch"], E.obs_dim, E.priv_dim, E.act_dim, E.N, E.TD, margs["K"]).to(E.dev)
    own = motor.state_dict()
    for k, v in sd["agent"].items():
        if k.startswith("motor.") or k == "logstd":
            own[k] = v
    motor.load_state_dict(own)
    motor.eval()
    out = LOG_ROOT / "runs" / (a.name or f"icl-{a.task}{'-img' if img else ''}-oracle-{a.feedback}")
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for noise in (False, True):
        clf = train_classifier(data, noise)
        agent = OracleAgent(clf, motor, E, a.feedback)
        # candidate xy per sub-env: rollout_eval calls goal_dist on the rows E.t == 0; patch goal_dist to index E.cand_xy
        base = agent.goal_dist

        def gd(cue, tok, k, _base=base):
            agent._xy = E.cand_xy[(E.t == 0).nonzero().squeeze(1)]
            return _base(cue, tok, k)
        agent.goal_dist = gd
        splits = ("test_shift", "test", "val", "train") if img else ("test", "train")
        res = evaluate(agent, E, data, a.n, True, GAMMA[a.task], splits=splits)
        tag = "noisyclf" if noise else "cleanclf"
        allres[tag] = res
        for key in [f"{sp}/{c}" for sp in splits for c in ("clean", "noisy")]:
            r = res[key]
            print(f"[oracle {a.feedback} {tag}] {key}: perf@k {[round(x, 3) for x in r['perf_at_k']]} within {[round(x, 3) for x in r['success_within']]} "
                  f"att {r['mean_attempts']:.2f} goal_acc {r['first_goal_acc']:.3f}", flush=True)
    json.dump(dict(task=a.task, agent="oracle", cue=a.cue, feedback=a.feedback, K=a.K, motor=a.motor, results=allres),
              open(out / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
