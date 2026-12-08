"""Bayes-elimination oracle for the clutter index task: classifier posterior + feedback elimination, frozen index motor.

python eval_elim_clutter.py --clf logs/runs/clutter-select-newmotor-nohist-s0/checkpoints/final.pt \
    --motor logs/runs/clutter-idx-k1-g97-nobonus-s0/checkpoints/final.pt --name clutter-elim-oracle-s0
Classifier: a trained no-history select_clutter Selector (--no-history), i.e. a resnet18 trained by cross-entropy on the
true index from the noisy cue alone -> p(target | cue). At every attempt start the oracle picks
argmax p(target | cue) over objects not yet ruled out: an object is ruled out once it was lifted on a failed attempt
(feedback token: lifted one-hot, success bit = 0); once an attempt succeeds, the object it lifted is picked forever.
No-lift / timeout attempts rule nothing out (the motor failed), so the same object is retried. With a perfect motor this
is the Bayes-optimal search order (try objects in order of posterior probability).
Eval = ppo_clutter.evaluate (deterministic, forced K, perf@k); writes logs/runs/<name>/results.json.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn

import obj_cue
from attempt_env import MultiAttemptEnv
from ppo_clutter import CUE_SHAPE, ClutterAgent, evaluate, LOG_ROOT, RunDir
from select_clutter import SelectAgent, Selector


class ElimSelector(nn.Module):
    def __init__(self, clf, N):
        super().__init__()
        self.clf, self.N = clf, N

    def forward(self, cue, tok, k):
        lg = self.clf(cue, tok, k)  # no-history classifier: ignores tok and k
        lifted, succ = tok[..., : self.N], tok[..., self.N + 1: self.N + 2]  # (B, K, N), (B, K, 1)
        ruled = (lifted * (1 - succ)).sum(1) > 0
        won = (lifted * succ).sum(1) > 0
        lg = lg.masked_fill(ruled, -1e9)
        return torch.where(won.any(1, keepdim=True), won.float() * 1e9, lg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clf", required=True, help="select_clutter checkpoint trained with --no-history")
    p.add_argument("--motor", required=True)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--splits", nargs="+", default=["val", "test", "test_bg"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    run = RunDir(str(LOG_ROOT / "runs" / a.name), a)
    E = MultiAttemptEnv("clutter", a.n, a.K, "sparse", None, 0.98, seed=a.seed, cue_shape=CUE_SHAPE, success_bit=True)
    E.continue_on_success = True
    dev, N = E.dev, E.N
    data = obj_cue.load_cues(dev)
    d = np.load(obj_cue.DATA / "objimg64_shift.npz")
    data["test_bg"] = (torch.from_numpy(np.concatenate([d["x_bg_noise"], d["x_bg_stripes"]])).to(dev),
                       torch.from_numpy(np.concatenate([d["y_bg_noise"], d["y_bg_stripes"]])).long().to(dev))
    ck = torch.load(a.clf, map_location=dev)
    assert not ck["args"].get("history", True), "classifier must be a --no-history selector"
    clf = Selector(N, E.TD, a.K, ck["args"]["cue_input"], False).to(dev)
    clf.load_state_dict(ck["sel"])
    mk = torch.load(a.motor, map_location=dev)
    motor = ClutterAgent("markov", E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, mk["args"]["K"], cue_input="index").to(dev)
    motor.load_state_dict(mk["agent"])
    agent = SelectAgent(ElimSelector(clf, N), motor, E).eval()
    with torch.no_grad():
        res = evaluate(agent, E, data, a.n, False, a.splits)
    run.save_json("results.json", dict(name=a.name, task="clutter", agent="elim_oracle", K=a.K, seed=a.seed,
                                        deterministic=True, clf=a.clf, motor=a.motor, results=res))
    for key, r in res.items():
        print(f"[final] {key}: perf@k {[round(x, 3) for x in r['perf_at_k']]} sel_acc@k "
              f"{[round(x, 2) for x in r['probe_acc_by_attempt']]}", flush=True)


if __name__ == "__main__":
    main()
