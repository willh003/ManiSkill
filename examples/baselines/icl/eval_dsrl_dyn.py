"""Evaluate DSRL clutter checkpoints under every randomised-dynamics set (dyn_rand.DYN_SETS), deterministic perf@k.

Works for the nominal-flow runs (dsrl-nolip-*, trained without --dyn: reference rows) and the --dyn runs (their
dsrl_clutter.py final eval already does this; this script re-runs it, e.g. with another --n). The env is built with the
checkpoint's feedback / transition-window settings; cue splits val and test_bg, clean.
Usage: python eval_dsrl_dyn.py --runs dsrl-nolip-hist-corrupt-s0 ... [--n 2048]
Output: logs/runs/dsrl-dyn-eval/<run>.json  {"<split>/clean@<set>": {perf_at_k, timeout_rate, repeat_rate}}
"""
import argparse
import json
import os

import numpy as np
import torch

import dyn_rand
import obj_cue
from attempt_env import MultiAttemptEnv
from dsrl_clutter import DSRLAgent
from flow_policy import load_flow
from ppo_clutter import CUE_SHAPE, LOG_ROOT, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=dyn_rand.DYN_SETS)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--num_envs", type=int, default=2048)
    a = ap.parse_args()
    out_dir = LOG_ROOT / "runs" / "dsrl-dyn-eval"
    os.makedirs(out_dir, exist_ok=True)
    for run in a.runs:
        cfg = json.load(open(LOG_ROOT / "runs" / run / "config.json"))["args"]
        trans = cfg.get("trans", False)
        E = MultiAttemptEnv("clutter", a.num_envs, cfg["K"], cfg.get("feedback", "sparse"), cfg["T_att"], cfg["gamma"],
                            seed=0, cue_shape=CUE_SHAPE, success_bit=True, dyn="nominal",
                            trans_M=cfg.get("trans_M", 8) if trans else 0)
        E.continue_on_success = True
        dev = E.dev
        data = obj_cue.load_cues(dev)
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        t = lambda k: torch.from_numpy(d[k]).to(dev)  # noqa: E731
        data["test_bg"] = (torch.cat([t("x_bg_noise"), t("x_bg_stripes")]),
                           torch.cat([t("y_bg_noise"), t("y_bg_stripes")]).long())
        flow = load_flow(str(LOG_ROOT / "runs" / cfg["flow"].split("logs/runs/")[-1]), dev)
        pdim = E.priv_dim + (dyn_rand.FEAT_DIM + 1 if cfg.get("dyn") else 0)
        agent = DSRLAgent(flow, pdim, E.N, E.TD, cfg["K"], cfg["hist"], cfg["noise_max"],
                          trans_shape=tuple(E.trans.shape[1:]) if trans else None).to(dev)
        agent.E = E
        ck = torch.load(LOG_ROOT / "runs" / run / "checkpoints" / "final.pt", map_location=dev, weights_only=False)
        agent.load_state_dict(ck["agent"])
        agent.eval()
        res = {}
        for ds in a.sets:
            E.set_dyn_set(ds, seed=0)
            torch.manual_seed(0)
            r = evaluate(agent, E, data, a.n, False, ("val", "test_bg"), clean_only=True)
            for k, v in r.items():
                res[f"{k}@{ds}"] = dict(perf_at_k=v["perf_at_k"], timeout_rate=v["timeout_rate"], repeat_rate=v["repeat_rate"])
            print(f"{run} {ds}: " + "  ".join(f"{k}: {v['perf_at_k'][0]:.2f}->{v['perf_at_k'][-1]:.2f}" for k, v in r.items()),
                  flush=True)
            json.dump(res, open(out_dir / f"{run}.json", "w"), indent=1)
        del agent, E
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
