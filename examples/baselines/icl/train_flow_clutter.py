"""DSRL step 2: pretrain the flow action-chunk policy pi(a_{t:t+H} | obs, t/T_att) on the index-oracle demos
(collect_flow_demos_clutter.py) with the conditional flow-matching loss + --lolip_w * LoLip penalty (flow_policy.py).
The flow never sees the target (no index, no cue), so it is multimodal over the 5 objects.

Logs train / val CFM loss, LoLip penalty and violating fraction (metrics.jsonl, loss plot). Rollout eval in the env
(K=1 single attempts, initial noise w ~ N(0, I) per chunk, chunk re-queried every H steps and at attempt start):
lift rate, distribution of lifted objects (entropy), success w.r.t. a random target (~ lift rate / 5), and
steerability: from 128 fixed start states x 16 noise draws, the mean number of distinct objects lifted per state.
Outputs: logs/runs/<name>/ (config.json, metrics.jsonl, loss.png, checkpoints/final.pt with model + EMA + kwargs).
"""
import argparse
import copy
import time

import numpy as np
import torch

from attempt_env import MultiAttemptEnv, T_ATT
from flow_policy import FlowPolicy, lolip_penalty
from ppo_clutter import LOG_ROOT, RunDir


class ChunkRunner:
    """Per-env open-loop chunk execution: a new chunk when the previous one is used up or an attempt (re)starts."""

    def __init__(self, n, H, A, dev):
        self.H = H
        self.buf = torch.zeros(n, H, A, device=dev)
        self.cnt = torch.full((n,), H, dtype=torch.long, device=dev)

    def need(self, t):
        return (self.cnt >= self.H) | (t == 0)

    def act(self, new_idx, new_chunk):
        if len(new_idx):
            self.buf[new_idx] = new_chunk
            self.cnt[new_idx] = 0
        a = self.buf[torch.arange(len(self.cnt), device=self.cnt.device), self.cnt.clamp(max=self.H - 1)]
        self.cnt += 1
        return a


@torch.no_grad()
def eval_flow(flow, E, group=16):
    """K=1 episodes on all E.n envs; envs come in groups of `group` sharing one start state (steerability)."""
    n, dev, N = E.n, E.dev, E.N
    tgt = torch.randint(0, N, (n,), device=dev)
    E.begin(torch.arange(n, device=dev), torch.zeros(n, *E.cue.shape[1:], device=dev), tgt)
    sp = E.env.start_params
    lead = (torch.arange(n, device=dev) // group) * group
    sp[:] = sp[lead].clone()
    E._reset_envs(torch.arange(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev))
    R = ChunkRunner(n, flow.H, flow.act_dim, dev)
    hit = torch.full((n,), -2, dtype=torch.long, device=dev)
    succ = torch.zeros(n, device=dev)
    for _ in range(E.T_att + 1):
        live = E.active.clone()
        ni = R.need(E.t).nonzero().squeeze(1)
        ch = flow.sample(E.obs[ni], E.t_frac()[ni]) if len(ni) else None
        o = E.step(R.act(ni, ch))
        en = live & o["ended"]
        hit = torch.where(en, o["hit"], hit)
        succ = torch.where(en, o["success"].float(), succ)
        if not E.active.any():
            break
    lifted = hit >= 0
    dist = torch.bincount(hit[lifted], minlength=N).float()
    dist = dist / dist.sum().clamp(min=1)
    ent = -(dist * dist.clamp(min=1e-9).log()).sum() / np.log(N)
    distinct = [len(set(h[h >= 0].tolist())) for h in hit.view(-1, group)]
    return dict(lift_rate=lifted.float().mean().item(), success=succ.mean().item(), lift_dist=dist.tolist(),
                lift_entropy=ent.item(), distinct_per_state=float(np.mean(distinct)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="default logs/data/flow_demos_clutter_s{seed}.npz")
    p.add_argument("--iters", type=int, default=60000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--flow_steps", type=int, default=10)
    p.add_argument("--lolip_w", type=float, default=50.0)
    p.add_argument("--lolip_N", type=int, default=500)
    p.add_argument("--lolip_T", type=float, default=50.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0, help="grad-norm clip")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--rollout_every", type=int, default=20000)
    p.add_argument("--rollout_envs", type=int, default=2048)
    p.add_argument("--dyn", default=None, help="rollout evals under this dyn_rand set (flows trained on --dyn demos)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    a.name = a.name or f"dsrl-flow-clutter-s{a.seed}"
    a.data = a.data or str(LOG_ROOT / "data" / f"flow_demos_clutter_s{a.seed}.npz")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = RunDir(str(LOG_ROOT / "runs" / a.name), a)
    dev = torch.device("cuda")

    d = np.load(a.data)
    obs, tf, ch, val = (torch.from_numpy(d[k]) for k in ("obs", "t", "chunk", "val"))
    obs, tf, ch = obs.to(dev), tf.to(dev), ch.to(dev)
    tr_i, va_i = (~val).nonzero().squeeze(1).to(dev), val.nonzero().squeeze(1).to(dev)
    H, A = ch.shape[1], ch.shape[2]
    print(f"data {a.data}: {len(tr_i)} train / {len(va_i)} val steps, chunk {H}x{A}, obs {obs.shape[1]}")
    kw = dict(obs_dim=obs.shape[1], act_dim=A, H=H, hidden=a.hidden, blocks=a.blocks, steps=a.flow_steps)
    flow = FlowPolicy(**kw).to(dev)
    flow.obs_mean.copy_(obs[tr_i].mean(0))
    flow.obs_std.copy_(obs[tr_i].std(0).clamp(min=1e-3))
    ema = copy.deepcopy(flow).requires_grad_(False)
    opt = torch.optim.AdamW(flow.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    E = None

    def save(name):
        torch.save(dict(model=flow.state_dict(), ema=ema.state_dict(), kw=kw, args=vars(a)), run.ckpt(name))

    hist = {k: [] for k in ("train_cfm", "val_cfm", "train_lolip", "val_lolip")}
    acc = dict(cfm=0.0, pen=0.0, frac=0.0, n=0)
    t0 = time.time()
    for it in range(1, a.iters + 1):
        j = tr_i[torch.randint(0, len(tr_i), (a.batch,), device=dev)]
        cfm, pen, frac = flow.cfm_loss(obs[j], tf[j], ch[j], a.lolip_w, a.lolip_N, a.lolip_T)
        loss = cfm + a.lolip_w * pen
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(flow.parameters(), a.clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pf in zip(ema.parameters(), flow.parameters()):
                pe.lerp_(pf, 1 - a.ema)
        acc["cfm"] += cfm.item(); acc["pen"] += pen.item(); acc["frac"] += frac.item(); acc["n"] += 1  # noqa: E702
        if it % a.val_every == 0:
            vc = vp = vf = 0.0
            nb = 8
            for b in range(nb):
                j = va_i[torch.randint(0, len(va_i), (a.batch,), device=dev)]
                c_, p_, f_ = ema.cfm_loss(obs[j], tf[j], ch[j], 1.0, a.lolip_N, a.lolip_T)
                vc += c_.item() / nb; vp += p_.item() / nb; vf += f_.item() / nb  # noqa: E702
            m = dict(train_cfm=acc["cfm"] / acc["n"], train_lolip=acc["pen"] / acc["n"], train_lolip_frac=acc["frac"] / acc["n"],
                     val_cfm=vc, val_lolip=vp, val_lolip_frac=vf, grad_norm=float(gn), lr=sched.get_last_lr()[0])
            for k in hist:
                hist[k].append((it, m[k]))
            acc = dict(cfm=0.0, pen=0.0, frac=0.0, n=0)
            if it % a.rollout_every == 0 or it == a.iters:
                if E is None:
                    E = MultiAttemptEnv("clutter", a.rollout_envs, 1, "sparse", T_ATT["clutter"], 0.97, seed=a.seed + 7,
                                        cue_shape=(1, 1, 1), success_bit=True, dyn=a.dyn)
                    E.continue_on_success = True
                r = eval_flow(ema, E)
                m.update({f"rollout/{k}": v for k, v in r.items() if k != "lift_dist"})
                m.update({f"rollout/lift_obj{i}": v for i, v in enumerate(r["lift_dist"])})
                print(f"  rollout: {r}", flush=True)
            run.log(it, m)
            print(f"it {it} cfm {m['train_cfm']:.4f}/{vc:.4f} lolip {m['train_lolip']:.5f}/{vp:.5f} "
                  f"viol {m['train_lolip_frac']:.3f}/{vf:.3f} gn {float(gn):.2f} ({time.time() - t0:.0f}s)", flush=True)
            save("last.pt")
    save("final.pt")
    rd = {}
    if a.dyn:  # base-flow rollouts per dynamics set (random w)
        for ds in ("nominal", "train", "interp"):
            E.set_dyn_set(ds, seed=0)
            rd[ds] = eval_flow(ema, E)
            print(f"  rollout@{ds}: {rd[ds]}", flush=True)
    run.save_json("results.json", dict(name=a.name, rollout=r, rollout_dyn=rd, val_cfm=hist["val_cfm"][-1][1],
                                       val_lolip=hist["val_lolip"][-1][1]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k, c in (("train_cfm", "#124690"), ("val_cfm", "#B84A0A")):
        ax[0].plot(*zip(*hist[k]), label=k, color=c)
    for k, c in (("train_lolip", "#124690"), ("val_lolip", "#B84A0A")):
        ax[1].plot(*zip(*hist[k]), label=k, color=c)
    ax[0].set_yscale("log"); ax[1].set_yscale("symlog", linthresh=1e-5)  # noqa: E702
    for x_, t_ in zip(ax, ("CFM loss", "LoLip penalty")):
        x_.set_title(t_); x_.set_xlabel("iteration"); x_.legend()  # noqa: E702
    fig.tight_layout()
    fig.savefig(run.plot("loss.png") if hasattr(run, "plot") else str(LOG_ROOT / "runs" / a.name / "loss.png"), dpi=120)
    print("done")


if __name__ == "__main__":
    main()
