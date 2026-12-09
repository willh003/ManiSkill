"""On-policy asymmetric distillation (ASTEROID / asymmetric DAgger) for image-conditioned clutter ICL.

Student pi(a | obs, noisy cue, attempt history): the ppo_clutter ICL agent (TFEnc over attempt tokens, k/K), warm-started
from a Markov image policy (--init_from; new history columns start at zero).
Teacher pi(a | obs, true goal): a frozen Markov RL policy that sees the true observation (--teacher; default the
one-hot true-target 'index' policy, or a clean-cue image policy).
Each meta-episode (K forced attempts, success/failure + lifted-object feedback tokens) draws one noisy cue
(1-a) x0 + a eps with a ~ U(0, --alpha_max) shared by every attempt. The STUDENT acts (its own sampled actions, so
the states and the history are on-policy); at every step the student's action mean is regressed (MSE) onto the
teacher's mean action for the same state. Under an ambiguous cue the only way to match the teacher on later attempts
is to read the history (what was lifted, did it succeed) -> warm start for history use; fine-tune with ppo_clutter.py
--agent icl --init_from <this run>/checkpoints/final.pt.
Expert mixing (--expert_p): at the start of each meta-episode every attempt k is independently handed to the TEACHER
with probability p (teacher mean action, executed on the real env). Its states are still stored with the student's
inputs (noisy cue + history) and teacher labels, so the dataset is unchanged in form, but the histories now contain
early successes. p decays linearly from --expert_p to --expert_p_end over the first --expert_decay of training, so
the last part is pure student (on-policy critic for PPO).
The critic is also regressed onto GAE returns (ppo_clutter reward), on STUDENT-acted steps only, so the PPO fine-tune starts with a
fitted critic; the detached target probe is trained for diagnostics.
--agent latent (multiple-choice distillation, no index / belief target for the student): the student is the
ppo_clutter 'latent' agent (pi_hi(z | cue, history, k) over --n_codes codes, held per attempt; motor(obs, t, onehot(z))).
Motor loss = relaxed winner-take-all: per step, the code whose motor mean is closest to the teacher action gets the MSE
(+ --wta_relax x the mean MSE of all codes, so no code dies), so codes specialise to distinct teacher behaviours (reaches to
different objects) instead of averaging them. pi_hi is trained by cross-entropy (weight --hi_ce) onto the code that best
matched the teacher over the attempt so far (running sum of per-step errors, reset at attempt start), weighted by t/T_att
(late steps of an attempt are more informative); i.e. the only signal is the privileged teacher's actions, as for --agent icl.
The critic sees onehot(z) (as in ppo_clutter latent). PPO: ppo_clutter.py --agent latent --init_from <this>/final.pt.
Outputs: logs/runs/<name>/ (metrics.jsonl, train.log via stdout, checkpoints/{last,final}.pt); resumes from last.pt.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import obj_cue
from attempt_env import MultiAttemptEnv, T_ATT
from ppo_clutter import CUE_SHAPE, AttemptNoise, ClutterAgent, evaluate, load_init, LOG_ROOT, RunDir


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--T_att", type=int, default=T_ATT["clutter"])
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument("--total_timesteps", type=int, default=30_000_000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone_lr_scale", type=float, default=0.1)
    p.add_argument("--update_epochs", type=int, default=2)
    p.add_argument("--num_minibatches", type=int, default=16)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--shaping", type=float, default=1.0)
    p.add_argument("--alpha_max", type=float, default=1.0, help="cue noise a ~ U(0, alpha_max), one per meta-episode")
    p.add_argument("--rollout_mean", action="store_true", help="student executes its mean action (default: samples)")
    p.add_argument("--expert_p", type=float, default=0.0, help="P(an attempt is executed by the teacher) at the start")
    p.add_argument("--expert_p_end", type=float, default=0.0)
    p.add_argument("--expert_decay", type=float, default=0.67, help="fraction of training over which p decays to p_end")
    p.add_argument("--cue_input", default="resnet18")
    p.add_argument("--agent", choices=["icl", "latent"], default="icl")
    p.add_argument("--n_codes", type=int, default=8)
    p.add_argument("--wta_relax", type=float, default=0.02, help="latent: weight of the all-codes MSE in the WTA loss")
    p.add_argument("--hi_ce", type=float, default=1.0, help="latent: weight of pi_hi's CE onto the best-matching code")
    p.add_argument("--init_from", required=False, default=None, help="student warm start (Markov image policy)")
    p.add_argument("--teacher", required=True, help="frozen Markov policy checkpoint that sees the true goal")
    p.add_argument("--eval_every", type=int, default=50)
    p.add_argument("--eval_n", type=int, default=512)
    p.add_argument("--eval_splits", nargs="+", default=["val", "test_bg"])
    p.add_argument("--ckpt_minutes", type=float, default=15)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    a.name = a.name or f"clutter-img-distill-s{a.seed}"
    return a


def main():
    args = parse()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = RunDir(str(LOG_ROOT / "runs" / args.name), args)
    E = MultiAttemptEnv("clutter", args.num_envs, args.K, "sparse", args.T_att, args.gamma, shaping=args.shaping,
                        seed=args.seed, cue_shape=CUE_SHAPE, success_bit=True)
    E.continue_on_success = True
    dev = E.dev
    data = obj_cue.load_cues(dev)
    if (obj_cue.DATA / "objimg64_shift.npz").exists():
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        data["test_bg"] = (torch.from_numpy(np.concatenate([d["x_bg_noise"], d["x_bg_stripes"]])).to(dev),
                           torch.from_numpy(np.concatenate([d["y_bg_noise"], d["y_bg_stripes"]])).long().to(dev))

    agent = ClutterAgent(args.agent, E.obs_dim, E.priv_dim, E.act_dim, E.N, E.TD, args.K, cue_input=args.cue_input,
                         n_codes=args.n_codes).to(dev)
    agent.E = E
    agent.stochastic_pick = True  # rollouts: z ~ pi_hi (evaluate() switches to argmax)
    lat = args.agent == "latent"
    if args.init_from:
        load_init(agent, args.init_from, dev)
    tk = torch.load(args.teacher, map_location=dev)
    ta = tk["args"]
    assert ta["agent"] == "markov", "teacher must be a Markov policy"
    teacher = ClutterAgent("markov", E.obs_dim, E.priv_dim, E.act_dim, E.N, E.TD, ta["K"],
                           cue_input=ta["cue_input"], resnet_res=ta.get("resnet_res", 64)).to(dev)
    teacher.load_state_dict(tk["agent"])
    teacher.requires_grad_(False)
    teacher.eval()
    print(f"teacher {args.teacher}: cue_input={ta['cue_input']}")

    agent.logstd.requires_grad_(False)  # exploration noise of the rollouts stays at the warm start's level
    skip = ("critic.", "probe.", "enc.backbone.", "logstd")
    groups = [dict(params=list(agent.critic.parameters())),
              dict(params=[q for nm, q in agent.named_parameters() if not nm.startswith(skip)]),
              dict(params=list(agent.probe.parameters()))]
    if args.cue_input.startswith("resnet"):
        groups.append(dict(params=list(agent.enc.backbone.parameters()), lr=args.lr * args.backbone_lr_scale))
    opt = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)

    T, n, K = args.num_steps, args.num_envs, args.K
    n_iters = args.total_timesteps // (T * n)
    it0, gstep = 0, 0
    ck_last = run.ckpt("last.pt")
    if args.resume and os.path.exists(ck_last):
        ck = torch.load(ck_last, map_location=dev)
        agent.load_state_dict(ck["agent"])
        opt.load_state_dict(ck["opt"])
        it0, gstep = ck["iter"], ck["gstep"]
        print(f"resumed from {ck_last} at iter {it0}")

    def save(name, it):
        tmp = run.ckpt(name + ".tmp")
        torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), iter=it, gstep=gstep, args=vars(args)), tmp)
        os.replace(tmp, run.ckpt(name))

    z = lambda *s, dt=torch.float: torch.zeros(T, n, *s, dtype=dt, device=dev)  # noqa: E731
    b_obs, b_priv, b_cue = z(E.obs_dim), z(E.priv_dim), z(*CUE_SHAPE, dt=torch.float16)
    b_tok, b_k, b_t, b_tgt, b_alpha = z(K, E.TD), z(dt=torch.long), z(), z(dt=torch.long), z()
    b_ta, b_r, b_done, b_v, b_st = z(E.act_dim), z(), z(), z(), z()  # b_st: 1 if the student acted
    b_c, b_zs = z(dt=torch.long), z(dt=torch.long)  # latent: drawn code; best-matching code over the attempt so far
    cum = torch.zeros(n, max(1, args.n_codes), device=dev)

    AN = AttemptNoise(n, K, CUE_SHAPE, dev)  # lam = 0: one noise level a ~ U(0, alpha_max) shared by all K attempts

    expert = torch.zeros(n, K, dtype=torch.bool, device=dev)  # which attempts of the current meta-episode the teacher runs
    p_now = lambda it: args.expert_p_end + (args.expert_p - args.expert_p_end) * max(  # noqa: E731
        0.0, 1.0 - it / max(1.0, args.expert_decay * n_iters))

    def draw_expert(idx, p):
        expert[idx] = torch.rand(len(idx), K, device=dev) < p

    def restart(p):
        x, y = E.sample_cues(data["train"], n, 0.0)
        E.begin(torch.arange(n, device=dev), x, y)
        AN.new(torch.arange(n, device=dev), x, args.alpha_max, 0.0)
        draw_expert(torch.arange(n, device=dev), p)

    def zero_stats():
        return dict(ends_k=torch.zeros(K, device=dev), succ_k=torch.zeros(K, device=dev),
                    s_ends_k=torch.zeros(K, device=dev), s_succ_k=torch.zeros(K, device=dev))

    stats = zero_stats()
    t_start, t_ck = time.time(), time.time()
    if it0 < n_iters:
        restart(p_now(it0))
    for it in range(it0, n_iters):
        p = p_now(it)
        agent.eval()
        with torch.no_grad():
            for s in range(T):
                E.cue = AN.cue(E.k)
                b_obs[s], b_priv[s], b_cue[s] = E.obs, E.priv(), E.cue.half()
                b_tok[s], b_k[s], b_t[s], b_tgt[s] = E.tok, E.k, E.t_frac(), E.target
                b_alpha[s] = AN.alpha[:, 0]
                tmean, _ = teacher.mean(E.obs, E.t_frac(), AN.x0, E.tok, E.k, E.target)  # clean cue / true target
                b_ta[s] = tmean
                mean, _ = agent.mean(E.obs, E.t_frac(), b_cue[s].float(), E.tok, E.k)
                if lat:
                    b_c[s] = agent.c
                    err = ((agent.motor_all(E.obs, E.t_frac()) - tmean[:, None]) ** 2).mean(-1)
                    cum = torch.where((E.t == 0)[:, None], torch.zeros_like(cum), cum) + err
                    b_zs[s] = cum.argmin(1)
                a = mean if args.rollout_mean else agent.dist(mean).sample()
                ex = expert.gather(1, E.k.clamp(max=K - 1)[:, None]).squeeze(1)
                a = torch.where(ex[:, None], tmean, a)
                b_st[s] = (~ex).float()
                b_v[s] = agent.value(E.obs, b_priv[s], E.t_frac(), E.k_frac(), E.tok)
                k_before = E.k.clone()
                o = E.step(a, auto_reset_data=data["train"], alpha_max=0.0)
                if o["done"].any():
                    di = o["done"].nonzero().squeeze(1)
                    AN.new(di, E.cue[di], args.alpha_max, 0.0)
                    draw_expert(di, p)
                fail_end = o["done"] & ~o["success"]
                b_r[s] = (o["success"].float() + args.shaping * o["phi_end"] * fail_end.float()) / (1 - args.gamma) \
                    + args.shaping * E.phi * (~o["done"]).float()
                b_done[s] = o["done"].float()
                gstep += n
                en = o["ended"]
                kb = k_before.clamp(max=K - 1)
                stats["ends_k"].index_add_(0, kb[en], torch.ones_like(kb[en], dtype=torch.float))
                stats["succ_k"].index_add_(0, kb[en], o["success"][en].float())
                se_ = en & ~ex  # attempts the student executed
                stats["s_ends_k"].index_add_(0, kb[se_], torch.ones_like(kb[se_], dtype=torch.float))
                stats["s_succ_k"].index_add_(0, kb[se_], o["success"][se_].float())
            next_v = agent.value(E.obs, E.priv(), E.t_frac(), E.k_frac(), E.tok)
            adv = torch.zeros_like(b_r)
            last = torch.zeros(n, device=dev)
            for s in reversed(range(T)):
                nv = next_v if s == T - 1 else b_v[s + 1]
                nonterm = 1.0 - b_done[s]
                last = b_r[s] + args.gamma * nv * nonterm - b_v[s] + args.gamma * args.gae_lambda * nonterm * last
                adv[s] = last
            ret = adv + b_v
        agent.train()
        B = T * n
        mb = B // args.num_minibatches
        fl = lambda x: x.reshape(B, *x.shape[2:])  # noqa: E731
        f_obs, f_priv, f_cue, f_tok, f_k, f_t, f_tgt, f_ta, f_ret, f_al, f_st, f_c, f_zs = (
            fl(x) for x in (b_obs, b_priv, b_cue, b_tok, b_k, b_t, b_tgt, b_ta, ret, b_alpha, b_st, b_c, b_zs))
        hi_ce = hi_acc = torch.zeros((), device=dev)
        code_use = torch.zeros(max(1, args.n_codes), device=dev)
        se_k = torch.zeros(K, device=dev)  # per-attempt imitation MSE (and for high-noise cues, a > .7)
        se_hk, cnt_k, cnt_hk = (torch.zeros(K, device=dev) for _ in range(3))
        for ep in range(args.update_epochs):
            perm = torch.randperm(B, device=dev)
            for i0 in range(0, B, mb):
                j = perm[i0:i0 + mb]
                mean, pl = agent.mean(f_obs[j], f_t[j], f_cue[j].float(), f_tok[j], f_k[j], c=f_c[j] if lat else None)
                if lat:
                    err = ((agent.motor_all(f_obs[j], f_t[j]) - f_ta[j][:, None]) ** 2).mean(-1)  # (B, M)
                    win = err.detach().argmin(1)
                    se = err.gather(1, win[:, None]).squeeze(1)
                    bc = se.mean() + args.wta_relax * err.mean()
                    w = f_t[j]
                    hi_ce = (F.cross_entropy(agent.hi_lg, f_zs[j], reduction="none") * w).sum() / w.sum().clamp(min=1e-6)
                    with torch.no_grad():
                        hi_acc = (agent.hi_lg.argmax(-1) == f_zs[j]).float().mean()
                        code_use += torch.bincount(win, minlength=args.n_codes).float()
                    bc = bc + args.hi_ce * hi_ce
                else:
                    se = ((mean - f_ta[j]) ** 2).mean(1)
                    bc = se.mean()
                probe_ce = F.cross_entropy(pl, f_tgt[j])
                v = agent.value(f_obs[j], f_priv[j], f_t[j], f_k[j].float() / K, f_tok[j], z=f_c[j] if lat else None)
                v_loss = 0.5 * (f_st[j] * (v - f_ret[j]) ** 2).sum() / f_st[j].sum().clamp(min=1)  # student steps only
                loss = bc + probe_ce + args.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = [float(torch.nn.utils.clip_grad_norm_(g["params"], args.max_grad_norm)) for g in opt.param_groups]
                opt.step()
                if ep == 0:
                    with torch.no_grad():
                        kk = f_k[j].clamp(max=K - 1)
                        hi = f_al[j] > 0.7
                        se_k.index_add_(0, kk, se.detach())
                        cnt_k.index_add_(0, kk, torch.ones_like(se))
                        se_hk.index_add_(0, kk[hi], se.detach()[hi])
                        cnt_hk.index_add_(0, kk[hi], torch.ones_like(se[hi]))
        it1 = it + 1
        if it1 % 10 == 0 or it1 == n_iters:
            el = time.time() - t_start
            mse_k = (se_k / cnt_k.clamp(min=1)).tolist()
            mse_hk = (se_hk / cnt_hk.clamp(min=1)).tolist()
            m = dict(sps=(it1 - it0) * B / el, bc_mse=float(np.mean(mse_k)), probe_ce=probe_ce.item(), v_loss=v_loss.item(),
                     **{f"grad_norm_g{i}": g for i, g in enumerate(gnorm)}, gpu_peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            m.update({f"bc_mse_k{k + 1}": v for k, v in enumerate(mse_k)})
            m.update({f"bc_mse_hinoise_k{k + 1}": v for k, v in enumerate(mse_hk)})
            pk = (stats["succ_k"] / stats["ends_k"].clamp(min=1)).tolist()
            m.update({f"train_perf{k + 1}": v for k, v in enumerate(pk)})
            spk = (stats["s_succ_k"] / stats["s_ends_k"].clamp(min=1)).tolist()
            m.update({f"train_student_perf{k + 1}": v for k, v in enumerate(spk)})
            m["expert_p"] = p
            if lat:
                cu = code_use / code_use.sum().clamp(min=1)
                m.update(hi_ce=float(hi_ce), hi_acc=float(hi_acc), code_use_entropy=float(-(cu * (cu + 1e-12).log()).sum()),
                         **{f"code_use{i}": float(v) for i, v in enumerate(cu)})
            stats = zero_stats()
            if it1 % args.eval_every == 0 or it1 == n_iters:
                ev = evaluate(agent, E, data, args.eval_n, False, args.eval_splits)
                for key, r in ev.items():
                    for k in range(K):
                        m[f"eval/{key}/perf{k + 1}"] = r["perf_at_k"][k]
                        m[f"eval/{key}/pass{k + 1}"] = r["success_within"][k]
                        m[f"eval/{key}/probe{k + 1}"] = r["probe_acc_by_attempt"][k]
                restart(p)
            run.log(gstep, m)
            evs = " ".join(f"{'/'.join(k.split('/')[1:3])}:{'/'.join(f'{m[k[:-1] + str(i)]:.2f}' for i in range(1, K + 1))}"
                           for k in m if k.startswith("eval/") and k.endswith("/perf1"))
            codes_s = "/".join("%.2f" % m.get("code_use%d" % i, 0.0) for i in range(args.n_codes))
            print(f"it {it1}/{n_iters} step {gstep} sps {m['sps']:.0f} p {p:.2f} perf@k {'/'.join(f'{x:.2f}' for x in pk)} "
                  f"student perf@k {'/'.join(f'{x:.2f}' for x in spk)} "
                  f"mse@k {'/'.join(f'{x:.4f}' for x in mse_k)} mse_hi@k {'/'.join(f'{x:.4f}' for x in mse_hk)} "
                  + (f"hi_ce {m['hi_ce']:.2f} hi_acc {m['hi_acc']:.2f} codes {codes_s} " if lat else "")
                  + f"probe_ce {m['probe_ce']:.2f} v {m['v_loss']:.2f} gn {'/'.join(f'{g:.2f}' for g in gnorm)}"
                  + (" | " + evs if evs else ""), flush=True)
        if time.time() - t_ck > args.ckpt_minutes * 60:
            save("last.pt", it1)
            t_ck = time.time()
    if it0 < n_iters:
        save("last.pt", n_iters)
        save("final.pt", n_iters)
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
