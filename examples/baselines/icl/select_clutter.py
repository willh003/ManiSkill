"""Proof of concept: a history-conditioned selector predicts the target index; a frozen index motor executes it.

Selector q(c | noisy cue, attempt history, k/K): cue encoder (resnet18 ImageNet-pretrained or small CNN) + TFEnc over
the attempt tokens [lifted-object one-hot | timeout | success] + k/K -> N logits. Trained from scratch (no warm start)
by cross-entropy on the TRUE target index, on its own rollouts (on-policy histories): the optimum is the posterior
p(target | cue, history), so its argmax picks the most likely object not yet ruled out (greedy search).
Motor: a frozen Markov ppo_clutter policy with --cue_input index (one-hot target input); here it gets one-hot(c).
At the start of every attempt the selector picks c (training: sampled from q; eval: argmax); the motor runs the
attempt with deterministic mean actions. One noisy cue (1-a) x0 + a eps, a ~ U(0, --alpha_max), per meta-episode.
Eval (ppo_clutter.evaluate): deterministic, forced K, perf@k on val / test / test_bg x clean / noisy; 'probe' =
selector accuracy at each attempt start.
Outputs: logs/runs/<name>/ (metrics.jsonl, checkpoints/{last,final}.pt, results.json); resumes from last.pt.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import obj_cue
from attempt_env import MultiAttemptEnv, T_ATT
from models import TFEnc, mlp
from obj_cue import RGBCueEncoder
from ppo_clutter import CUE_SHAPE, ClutterAgent, evaluate, LOG_ROOT, RunDir


class Selector(nn.Module):
    def __init__(self, N, td, K, cue_input="resnet18", history=True):
        super().__init__()
        self.K, self.history = K, history
        self.enc = obj_cue.ResNetCueEncoder(res=64, arch=cue_input) if cue_input.startswith("resnet") else RGBCueEncoder()
        self.hist = TFEnc(td, K)
        self.head = mlp(self.enc.out + self.hist.out + 1, N, n=2, out_std=0.01)

    def forward(self, cue, tok, k):
        if not self.history:  # Markov control: no attempt tokens, no attempt index
            tok, k = torch.zeros_like(tok), torch.zeros_like(k)
        return self.head(torch.cat([self.enc(cue), self.hist(tok, k), (k.float() / self.K)[:, None]], -1))


class SelectAgent(nn.Module):
    """ppo_clutter.evaluate-compatible wrapper: picks c = argmax q at each attempt start, motor acts on one-hot(c)."""

    def __init__(self, sel, motor, E):
        super().__init__()
        self.sel, self.motor, self.E = sel, motor, E
        self.c = torch.zeros(E.n, dtype=torch.long, device=E.dev)

    def mean(self, obs, tfrac, cue, tok, k, tgt=None):
        logits = torch.zeros(len(obs), self.E.N, device=obs.device)
        st = (self.E.t == 0).nonzero().squeeze(1)
        if len(st):
            lg = self.sel(cue[st], tok[st], k[st])
            logits[st] = lg
            self.c[st] = lg.argmax(-1)
        return self.motor.mean(obs, tfrac, cue, tok, k, self.c)[0], logits

    def train(self, mode=True):
        self.sel.train(mode)
        self.motor.eval()
        return self


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--motor", required=True, help="frozen Markov ppo_clutter checkpoint with --cue_input index")
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--T_att", type=int, default=T_ATT["clutter"])
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=75, help="env steps per iteration (decisions collected, then trained)")
    p.add_argument("--total_timesteps", type=int, default=20_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone_lr_scale", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--history", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-history: Markov selector control (history tokens and k zeroed)")
    p.add_argument("--alpha_max", type=float, default=1.0)
    p.add_argument("--greedy_rollouts", action="store_true", help="training rollouts pick argmax (default: sample from q)")
    p.add_argument("--cue_input", default="resnet18", choices=["resnet18", "image"])
    p.add_argument("--eval_every", type=int, default=25)
    p.add_argument("--eval_n", type=int, default=512)
    p.add_argument("--eval_splits", nargs="+", default=["val", "test_bg"])
    p.add_argument("--final_eval_n", type=int, default=2048)
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    a.name = a.name or f"clutter-select-s{a.seed}"
    return a


def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = RunDir(str(LOG_ROOT / "runs" / args.name), args)
    E = MultiAttemptEnv("clutter", args.num_envs, args.K, "sparse", args.T_att, 0.98, seed=args.seed, cue_shape=CUE_SHAPE,
                        success_bit=True)
    E.continue_on_success = True
    dev, n, K, N = E.dev, args.num_envs, args.K, E.N
    data = obj_cue.load_cues(dev)
    if (obj_cue.DATA / "objimg64_shift.npz").exists():
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        data["test_bg"] = (torch.from_numpy(np.concatenate([d["x_bg_noise"], d["x_bg_stripes"]])).to(dev),
                           torch.from_numpy(np.concatenate([d["y_bg_noise"], d["y_bg_stripes"]])).long().to(dev))

    mk = torch.load(args.motor, map_location=dev)
    ma = mk["args"]
    assert ma["agent"] == "markov" and ma["cue_input"] == "index", "motor must be a Markov index policy"
    motor = ClutterAgent("markov", E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, ma["K"], cue_input="index").to(dev)
    motor.load_state_dict(mk["agent"])
    motor.requires_grad_(False)
    motor.eval()
    sel = Selector(N, E.TD, K, args.cue_input, args.history).to(dev)
    agent = SelectAgent(sel, motor, E)
    print(f"motor {args.motor}; selector params {sum(q.numel() for q in sel.parameters()) / 1e6:.2f}M")
    bb = [q for nm, q in sel.named_parameters() if nm.startswith("enc.backbone.")]
    rest = [q for nm, q in sel.named_parameters() if not nm.startswith("enc.backbone.")]
    groups = [dict(params=rest)] + ([dict(params=bb, lr=args.lr * args.backbone_lr_scale)] if bb else [])
    opt = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)

    T = args.num_steps
    n_iters = args.total_timesteps // (T * n)
    it0, gstep = 0, 0
    ck_last = run.ckpt("last.pt")
    if args.resume and os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev)
        sel.load_state_dict(ck["sel"])
        opt.load_state_dict(ck["opt"])
        it0, gstep = ck["iter"], ck["gstep"]
        print(f"resumed from {ck_last} at iter {it0}")

    def save(name, it):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(sel=sel.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    def restart():
        x, y = E.sample_cues(data["train"], n, args.alpha_max)
        E.begin(torch.arange(n, device=dev), x, y)

    c = torch.zeros(n, dtype=torch.long, device=dev)
    t_start, t_ck = time.time(), time.time()
    if it0 < n_iters:
        restart()
    for it in range(it0, n_iters):
        sel.eval()
        D = dict(cue=[], tok=[], k=[], y=[])
        ends_k, succ_k = torch.zeros(K, device=dev), torch.zeros(K, device=dev)
        with torch.no_grad():
            for _ in range(T):
                st = (E.t == 0).nonzero().squeeze(1)
                if len(st):
                    lg = sel(E.cue[st], E.tok[st], E.k[st])
                    c[st] = lg.argmax(-1) if args.greedy_rollouts else torch.distributions.Categorical(logits=lg).sample()
                    for key, v in (("cue", E.cue[st].half()), ("tok", E.tok[st]), ("k", E.k[st]), ("y", E.target[st])):
                        D[key].append(v.clone())
                mean, _ = motor.mean(E.obs, E.t_frac(), E.cue, E.tok, E.k, c)
                kb = E.k.clone().clamp(max=K - 1)
                o = E.step(mean, auto_reset_data=data["train"], alpha_max=args.alpha_max)
                gstep += n
                en = o["ended"]
                ends_k.index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
                succ_k.index_add_(0, kb[en], o["success"][en].float())
        D = {key: torch.cat(v) for key, v in D.items()}
        sel.train()
        M = len(D["y"])
        ce_sum = acc_sum = 0.0
        acc_k, cnt_k = torch.zeros(K, device=dev), torch.zeros(K, device=dev)
        for ep in range(args.epochs):
            perm = torch.randperm(M, device=dev)
            for i0 in range(0, M, args.minibatch):
                j = perm[i0:i0 + args.minibatch]
                lg = sel(D["cue"][j].float(), D["tok"][j], D["k"][j])
                loss = F.cross_entropy(lg, D["y"][j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sel.parameters(), 1.0)
                opt.step()
                if ep == 0:
                    with torch.no_grad():
                        ok = (lg.argmax(-1) == D["y"][j]).float()
                        kk = D["k"][j].clamp(max=K - 1)
                        acc_k.index_add_(0, kk, ok)
                        cnt_k.index_add_(0, kk, torch.ones_like(ok))
                        ce_sum += loss.item() * len(j)
                        acc_sum += ok.sum().item()
        it1 = it + 1
        if it1 % 5 == 0 or it1 == n_iters:
            pk = (succ_k / ends_k.clamp(min=1)).tolist()
            ak = (acc_k / cnt_k.clamp(min=1)).tolist()
            m = dict(sps=(it1 - it0) * T * n / (time.time() - t_start), ce=ce_sum / M, sel_acc=acc_sum / M, decisions=M)
            m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk)})
            m.update({f"sel_acc_k{k + 1}": v for k, v in enumerate(ak)})
            if it1 % args.eval_every == 0 or it1 == n_iters:
                ev = evaluate(agent, E, data, args.eval_n, False, args.eval_splits)
                for key, r in ev.items():
                    for k in range(K):
                        m[f"eval/{key}/perf{k + 1}"] = r["perf_at_k"][k]
                        m[f"eval/{key}/pass{k + 1}"] = r["success_within"][k]
                        m[f"eval/{key}/probe{k + 1}"] = r["probe_acc_by_attempt"][k]
                    m[f"eval/{key}/repeat_rate"] = r["repeat_rate"]
                    m[f"eval/{key}/timeout_rate"] = r["timeout_rate"]
                restart()
                c.zero_()
            run.log(gstep, m)
            evs = " ".join(f"{'/'.join(k.split('/')[1:3])}:{'/'.join(f'{m[k[:-1] + str(i)]:.2f}' for i in range(1, K + 1))}"
                           for k in m if k.startswith("eval/") and k.endswith("/perf1"))
            print(f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} decisions {M} ce {m['ce']:.3f} "
                  f"acc@k {'/'.join(f'{x:.2f}' for x in ak)} perf@k {'/'.join(f'{x:.2f}' for x in pk)}"
                  + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    if it0 < n_iters:
        save("last.pt", n_iters)
        save("final.pt", n_iters)
    splits = ("train", "val", "test", "test_shift") + (("test_bg",) if "test_bg" in data else ())
    res = evaluate(agent, E, data, args.final_eval_n, False, splits)
    run.save_json("results.json", dict(name=args.name, task="clutter", agent="select", K=K, seed=args.seed, steps=gstep,
                                        deterministic=True, motor=args.motor, results=res))
    for key, r in res.items():
        print(f"[final] {key}: perf@k {[round(x, 3) for x in r['perf_at_k']]} pass@k {[round(x, 3) for x in r['success_within']]} "
              f"rep {r['repeat_rate']:.2f} to {r['timeout_rate']:.2f} sel_acc@k {[round(x, 2) for x in r['probe_acc_by_attempt']]}",
              flush=True)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
