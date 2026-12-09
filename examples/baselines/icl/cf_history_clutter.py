"""Counterfactual-history test: does the policy act on what its feedback history implies?

  python cf_history_clutter.py --policy logs/runs/<ppo_clutter run>/checkpoints/final.pt --name <out tag>
  python cf_history_clutter.py --sel <select ckpt> --motor <index motor ckpt> --name selector   # positive control

The cue carries no information (alpha=1: pure U(0,1) noise, or --alpha <1 with a train image of a random consistent
object), and the history is fabricated at the start of one attempt:
  empty        k=0, no history                          -> any object
  succ1        k=1, attempt 1 lifted X and succeeded    -> should lift X
  fail1        k=1, attempt 1 lifted X and failed       -> should lift anything but X
  fail3        k=3, attempts 1-3 lifted X,Y,Z, failed   -> should lift one of the two remaining objects
The env target is drawn from the consistent set. For each condition we run that single attempt (deterministic) and
report P(lift in consistent set), P(lift a ruled-out object), P(no lift), and for ppo_clutter policies whether the
detached probe's argmax at t=0 is consistent and whether the lifted object equals the probe argmax.
Writes logs/runs/cf-history/<name>.json.
"""
import argparse
import json

import torch

import obj_cue
from attempt_env import MultiAttemptEnv
from fmnist_cue import add_noise
from ppo_clutter import CUE_SHAPE, ClutterAgent, LOG_ROOT
from select_clutter import SelectAgent, Selector

CONDS = ("empty", "succ1", "fail1", "fail3")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=None)
    p.add_argument("--sel", default=None)
    p.add_argument("--motor", default=None)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    K = 4
    E = MultiAttemptEnv("clutter", a.n, K, "sparse", None, 0.98, seed=a.seed, cue_shape=CUE_SHAPE, success_bit=True)
    E.continue_on_success = True
    dev, N, n = E.dev, E.N, a.n
    if a.policy:
        sk = torch.load(a.policy, map_location=dev)
        sa = sk["args"]
        agent = ClutterAgent(sa["agent"], E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, sa["K"], cue_input=sa["cue_input"],
                             resnet_res=sa.get("resnet_res", 64), n_codes=sa.get("n_codes", 8),
                             intent_dim=sa.get("intent_dim", 0)).to(dev)
        agent.load_state_dict(sk["agent"])
        agent.E = E  # pick agents choose c at attempt starts from E.t
    else:
        sk = torch.load(a.sel, map_location=dev)
        mk = torch.load(a.motor, map_location=dev)
        motor = ClutterAgent("markov", E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, mk["args"]["K"], cue_input="index").to(dev)
        motor.load_state_dict(mk["agent"])
        sel = Selector(N, E.TD, K, sk["args"]["cue_input"], sk["args"].get("history", True)).to(dev)
        sel.load_state_dict(sk["sel"])
        agent = SelectAgent(sel, motor, E)
    agent.eval()
    x8, y = obj_cue.load_cues(dev)["train"]
    ar = torch.arange(n, device=dev)
    out = {}
    for cond in CONDS:
        nk = {"empty": 0, "succ1": 1, "fail1": 1, "fail3": 3}[cond]
        perm = torch.argsort(torch.rand(n, N, device=dev), 1)  # random object order per env
        tried = perm[:, :nk]
        cons = torch.zeros(n, N, dtype=torch.bool, device=dev)
        if cond == "succ1":
            cons[ar, perm[:, 0]] = True
        else:
            cons[ar[:, None], perm[:, nk:]] = True
        ruled = ~cons
        # target: random consistent object
        tgt = torch.multinomial(cons.float(), 1).squeeze(1)
        # cue: noise, or a noisy train image of the target
        idx = torch.stack([torch.nonzero(y == int(t)).squeeze(1)[torch.randint(0, int((y == t).sum()), (1,))] for t in
                           tgt.cpu()]).squeeze(1).to(dev) if a.alpha < 1 else None
        x = x8[idx].float() / 255 if idx is not None else torch.zeros(n, *CUE_SHAPE, device=dev)
        cue = add_noise(x, torch.full((n,), a.alpha, device=dev))
        E.begin(ar, cue, tgt)
        E.k[:] = nk
        for j in range(nk):
            E.tok[ar, j, tried[:, j]] = 1.0
            if cond == "succ1":
                E.tok[:, j, N + 1] = 1.0
            else:
                E.tried[ar, tried[:, j]] = True
        lift = torch.full((n,), -2, dtype=torch.long, device=dev)  # -2: not ended yet, -1: no lift
        probe_arg = None
        with torch.no_grad():
            for t in range(E.T_att + 1):
                res = agent.mean(E.obs, E.t_frac(), E.cue, E.tok, E.k, E.target)
                mean = res[0]
                if t == 0:  # policy: detached probe argmax; selector: its pick
                    probe_arg = res[1].argmax(-1)
                k0 = E.k.clone()
                o = E.step(mean)
                first = o["ended"] & (k0 == nk) & (lift == -2)
                lift = torch.where(first, torch.where(o["hit"] >= 0, o["hit"], torch.full_like(o["hit"], -1)), lift)
                if (lift > -2).all():
                    break
        lifted = lift >= 0
        lc = lift.clamp(min=0)
        r = dict(lift_consistent=float((lifted & cons[ar, lc]).float().mean()),
                 lift_ruled_out=float((lifted & ruled[ar, lc]).float().mean()),
                 no_lift=float((~lifted).float().mean()),
                 success=float((lift == tgt).float().mean()))
        if True:
            r["probe_consistent"] = float(cons[ar, probe_arg].float().mean())
            r["lift_eq_probe"] = float((lift == probe_arg).float().mean())
            r["lift_eq_probe_given_lift"] = float((lift == probe_arg)[lifted].float().mean()) if lifted.any() else 0.0
        out[cond] = r
        print(f"[{a.name}] {cond:6s} " + " ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
    d = LOG_ROOT / "runs" / "cf-history"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(dict(name=a.name, policy=a.policy, sel=a.sel, alpha=a.alpha, n=n, results=out), open(d / f"{a.name}.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
