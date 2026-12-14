"""Test-time shift battery for the DSRL clutter checkpoints (dsrl_clutter.py final.pt), deterministic perf@k, forced K.

Three families of shifts:
  dynamics (env rebuilt, one process per --env_shift): object mass, object friction, arm PD gains
      (PickClutterYCBSearch-v1 kwargs obj_mass_scale / obj_friction / arm_{stiffness,damping}_scale).
  actuation / sensing (wrappers, only with --env_shift none): arm action gain, arm action noise, action latency,
      state-observation noise (Gaussian, in units of the flow's obs std, on what the flow and noise policy see).
  cue image (only with --env_shift none): the 16 single-factor splits of objimg64_shift.npz (make_cue_shifts.py;
      bg_noise / bg_stripes = test_bg) plus its in-distribution `test` split.
Dynamics and actuation shifts are scored on val/clean and test_bg/clean cues; cue shifts on clean cues.
Note the policy's state input is privileged state (proprio + object poses), so "visual" shifts only touch the cue.

Usage: python eval_dsrl_shifts.py --env_shift none|mass0.5|mass2|... [--runs ...] [--n 2048]
Output: logs/runs/dsrl-shift-eval/<env_shift>[__<run> if one run].json  {shift: {run: {split: {perf_at_k, timeout_rate, repeat_rate}}}}
"""
import argparse
import json
import os
import time
from collections import deque

import numpy as np
import torch

import obj_cue
from attempt_env import MultiAttemptEnv
from dsrl_clutter import DSRLAgent
from flow_policy import load_flow
from ppo_clutter import CUE_SHAPE, LOG_ROOT, evaluate

RUNS = [f"dsrl-nolip-{v}-s{s}" for v in ("hist-corrupt", "markov-corrupt", "hist", "markov") for s in (0, 1)]
ENV_SHIFTS = {
    "none": {},
    "mass0.5": dict(obj_mass_scale=0.5), "mass2": dict(obj_mass_scale=2.0), "mass4": dict(obj_mass_scale=4.0),
    "mass8": dict(obj_mass_scale=8.0),
    "fric0.05": dict(obj_friction=0.05), "fric0.1": dict(obj_friction=0.1), "fric1.0": dict(obj_friction=1.0),
    "gain0.25": dict(arm_stiffness_scale=0.25, arm_damping_scale=0.25),
    "gain0.5": dict(arm_stiffness_scale=0.5, arm_damping_scale=0.5),
    "gain2": dict(arm_stiffness_scale=2.0, arm_damping_scale=2.0),
    "damp0.3": dict(arm_damping_scale=0.3), "damp3": dict(arm_damping_scale=3.0),
}
WRAP_SHIFTS = {  # name: (act_gain, act_noise, delay, obs_noise)
    "act_gain0.5": (0.5, 0, 0, 0), "act_gain0.75": (0.75, 0, 0, 0), "act_gain1.5": (1.5, 0, 0, 0),
    "act_noise0.2": (1, 0.2, 0, 0), "act_noise0.5": (1, 0.5, 0, 0), "act_noise1.0": (1, 1.0, 0, 0),
    "delay1": (1, 0, 1, 0), "delay2": (1, 0, 2, 0), "delay4": (1, 0, 4, 0),
    "obs_noise0.1": (1, 0, 0, 0.1), "obs_noise0.3": (1, 0, 0, 0.3), "obs_noise1.0": (1, 0, 0, 1.0),
}
CUE_SPLITS = ["test", "view_low", "view_top", "far", "near", "dark", "bright", "tint", "distractor", "combo", "roll90",
              "roll180", "gray", "hue", "blur", "occlude", "lowres"]
ARM = 7  # pd_joint_delta_pos: 7 arm dims + gripper


def load_agent(run, E, dev):
    cfg = json.load(open(LOG_ROOT / "runs" / run / "config.json"))["args"]
    flow_path = LOG_ROOT / "runs" / cfg["flow"].split("logs/runs/")[-1]
    flow = load_flow(str(flow_path), dev)
    agent = DSRLAgent(flow, E.priv_dim, E.N, E.TD, cfg["K"], cfg["hist"], cfg["noise_max"]).to(dev)
    agent.E = E
    ck = torch.load(LOG_ROOT / "runs" / run / "checkpoints" / "final.pt", map_location=dev, weights_only=False)
    agent.load_state_dict(ck["agent"])
    return agent.eval()


class Shifted:
    """Installs actuation / sensing shifts on E.step, E.begin and agent.mean; undone by .remove()."""

    def __init__(self, E, agent, gain=1.0, noise=0.0, delay=0, obs_noise=0.0, seed=0):
        self.E, self.agent = E, agent
        self.g = torch.Generator(device=E.dev).manual_seed(seed)
        self.step0, self.begin0, self.mean0 = E.step, E.begin, agent.mean
        buf = deque()
        lo, hi = E.act_low, E.act_high

        def step(a, *x, **kw):
            a = a.clone()
            a[:, :ARM] *= gain
            if noise:
                a[:, :ARM] += noise * torch.randn(a[:, :ARM].shape, generator=self.g, device=a.device)
            a = torch.max(torch.min(a, hi), lo)
            if delay:
                buf.append(a)
                a = buf.popleft() if len(buf) > delay else torch.cat([torch.zeros_like(a[:, :ARM]), a[:, ARM:]], 1)
            return self.step0(a, *x, **kw)

        def begin(*x, **kw):
            buf.clear()
            return self.begin0(*x, **kw)

        std = agent._flow[0].obs_std

        def mean(obs, *x, **kw):
            if obs_noise:
                obs = obs + obs_noise * std * torch.randn(obs.shape, generator=self.g, device=obs.device)
            return self.mean0(obs, *x, **kw)

        E.step, E.begin, agent.mean = step, begin, mean

    def remove(self):
        self.E.step, self.E.begin, self.agent.mean = self.step0, self.begin0, self.mean0


def score(agent, E, data, n, splits):
    torch.manual_seed(0)
    res = evaluate(agent, E, data, n, False, splits, clean_only=True)
    return {k.split("/")[0]: dict(perf_at_k=v["perf_at_k"], timeout_rate=v["timeout_rate"], repeat_rate=v["repeat_rate"])
            for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_shift", default="none", choices=list(ENV_SHIFTS))
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--no_wrap", action="store_true", help="skip actuation/sensing shifts (env_shift none)")
    ap.add_argument("--no_cue", action="store_true", help="skip cue-image shifts (env_shift none)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = a.env_shift + (f"__{a.runs[0]}" if len(a.runs) == 1 else "")
    out = a.out or str(LOG_ROOT / "runs" / "dsrl-shift-eval" / f"{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    E = MultiAttemptEnv("clutter", a.num_envs, 4, "sparse", None, 0.98, seed=0, cue_shape=CUE_SHAPE, success_bit=True,
                        sim_kwargs=ENV_SHIFTS[a.env_shift])
    E.continue_on_success = True
    dev = E.dev
    data = obj_cue.load_cues(dev)
    d = np.load(obj_cue.DATA / "objimg64_shift.npz")
    t = lambda k: torch.from_numpy(d[k]).to(dev)  # noqa: E731
    data["test_bg"] = (torch.cat([t("x_bg_noise"), t("x_bg_stripes")]), torch.cat([t("y_bg_noise"), t("y_bg_stripes")]).long())
    for s in CUE_SPLITS:
        data[f"cue_{s}"] = (t(f"x_{s}"), t(f"y_{s}").long())
    res = json.load(open(out)) if os.path.exists(out) else {}

    def put(shift, run, r):
        res.setdefault(shift, {})[run] = r
        json.dump(res, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
        print(f"{shift:14s} {run:30s} " + "  ".join(f"{k}: {v['perf_at_k'][0]:.2f}->{v['perf_at_k'][-1]:.2f}"
                                                     for k, v in r.items()), flush=True)

    for run in a.runs:
        t0 = time.time()
        agent = load_agent(run, E, dev)
        put(a.env_shift, run, score(agent, E, data, a.n, ["val", "test_bg"]))
        if a.env_shift == "none":
            if not a.no_wrap:
                for name, (g, nz, dl, on) in WRAP_SHIFTS.items():
                    sh = Shifted(E, agent, g, nz, dl, on)
                    put(name, run, score(agent, E, data, a.n, ["val", "test_bg"]))
                    sh.remove()
            if not a.no_cue:
                put("cue", run, score(agent, E, data, a.n, [f"cue_{s}" for s in CUE_SPLITS]))
        print(f"{run} done in {time.time() - t0:.0f}s", flush=True)
        del agent
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
