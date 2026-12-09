"""Figure of ICL index-selector rollouts: the cue image, then the end of each attempt in order (local: needs a renderer).

python viz_select_rollouts.py --sel logs/runs/clutter-select-newmotor-s0/checkpoints/final.pt \
    --motor logs/runs/clutter-idx-k1-g97-nobonus-s0/checkpoints/final.pt --split test_bg --out fig.png
Runs --n clean cues from the split (deterministic, K attempts forced), renders every step, and keeps the last frame of
each attempt. Rows: a few episodes (first-try successes, successes after search, failures); attempts after the first
success are left out, unless --all_attempts.
--first 1 1 2 2: instead pick (seeded, at random) episodes whose FIRST success is at attempt 1, 1, 2, 2 (1-based), e.g.
with --all_attempts to show whether success is kept on the later attempts (0 = never succeeds). Prints retention stats.
--policy <ppo_clutter ckpt> instead of --sel/--motor: an end-to-end image policy (e.g. Markov RL); attempts are then
labelled by the object it lifted (it has no explicit pick).
--pattern WMS: keep only episodes whose attempts match, per attempt, W = wrong object (pick != target, failed),
M = picked the target but failed, S = success, . = anything (frames are kept only for still-matching episodes, so --n
can be large). --bg stripes|noise restricts test_bg to one background family.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import obj_cue
from attempt_env import MultiAttemptEnv
from mani_skill.utils import sapien_utils
from ppo_clutter import CUE_SHAPE, ClutterAgent
from select_clutter import SelectAgent, Selector

NAMES = ["Rubik's cube", "foam brick", "banana", "tennis ball", "lemon"]
GREEN, RED = "#0E7A51", "#B0302A"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sel", default=None)
    p.add_argument("--motor", default=None)
    p.add_argument("--policy", default=None, help="end-to-end ppo_clutter checkpoint (instead of --sel/--motor)")
    p.add_argument("--label", default="ICL index selector", help="policy name for the figure title")
    p.add_argument("--split", default="test_bg", choices=["train", "val", "test", "test_bg"])
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--video", action="store_true", help="also write one mp4 per shown episode + a stacked mp4")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--pattern", default=None)
    p.add_argument("--bg", default="both", choices=["both", "noise", "stripes"])
    p.add_argument("--alpha", type=float, default=0.0, help="cue noise: (1-alpha) image + alpha U(0,1) noise, all attempts")
    p.add_argument("--all_attempts", action="store_true", help="show all K attempts, also after the first success")
    p.add_argument("--first", type=int, nargs="+", default=None, help="1-based first-success attempt of each shown row")
    a = p.parse_args()

    sk = torch.load(a.sel or a.policy, map_location="cuda")
    sa = sk["args"]
    K = 4 if a.policy else sa["K"]
    E = MultiAttemptEnv("clutter", a.n, K, "sparse", None, 0.98, seed=a.seed, cue_shape=CUE_SHAPE, success_bit=True,
                        sim_kwargs=dict(render_mode="rgb_array", human_render_camera_configs=dict(
                            width=a.res, height=a.res, pose=sapien_utils.look_at([0.25, 0.42, 0.42], [-0.05, 0.0, 0.05]))))
    E.continue_on_success = True
    dev, N = E.dev, E.N
    if a.policy:
        agent = ClutterAgent(sa["agent"], E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, sa["K"], cue_input=sa["cue_input"],
                             resnet_res=sa.get("resnet_res", 64), n_codes=sa.get("n_codes", 8),
                             intent_dim=sa.get("intent_dim", 0)).to(dev)
        agent.load_state_dict(sk["agent"])
        agent.E = E  # pick / latent / intent agents act on attempt starts (E.t == 0)
        agent.eval()
        if sa["agent"] not in ("pick", "latent"):
            agent.c = torch.full((a.n,), -1, device=dev)  # no explicit pick
    else:
        mk = torch.load(a.motor, map_location=dev)
        motor = ClutterAgent("markov", E.obs_dim, E.priv_dim, E.act_dim, N, E.TD, mk["args"]["K"], cue_input="index").to(dev)
        motor.load_state_dict(mk["agent"])
        sel = Selector(N, E.TD, K, sa["cue_input"], sa.get("history", True)).to(dev)
        sel.load_state_dict(sk["sel"])
        agent = SelectAgent(sel, motor, E).eval()

    data = obj_cue.load_cues(dev)
    if a.split == "test_bg":
        d = np.load(obj_cue.DATA / "objimg64_shift.npz")
        fam = ["noise", "stripes"] if a.bg == "both" else [a.bg]
        x8 = torch.from_numpy(np.concatenate([d[f"x_bg_{b}"] for b in fam])).to(dev)
        y = torch.from_numpy(np.concatenate([d[f"y_bg_{b}"] for b in fam])).long().to(dev)
    else:
        x8, y = data[a.split]
    g = torch.Generator(device=dev).manual_seed(a.seed)
    idx = torch.randperm(len(y), device=dev, generator=g)[: a.n]
    cue, tgt = x8[idx].float() / 255, y[idx]
    if a.alpha > 0:
        cue = (1 - a.alpha) * cue + a.alpha * torch.rand(cue.shape, device=dev, generator=g)

    m = a.n
    E.active[:] = False
    E.begin(torch.arange(m, device=dev), cue, tgt)
    pick = np.full((m, K), -1)
    hit = np.full((m, K), -1)
    succ = np.zeros((m, K), bool)
    frames = np.zeros((m, K, a.res, a.res, 3), np.uint8)
    seq = []  # per step: ({env: render (H,W,3) uint8} for still-matching envs, attempt index (m,)) for --video
    alive = np.ones(m, bool)
    tg_np = tgt.cpu().numpy()

    def matches(i, kk):
        if not a.pattern or kk >= len(a.pattern):
            return True
        ch, p_ = a.pattern[kk], pick[i, kk] if pick[i, kk] >= 0 else hit[i, kk]
        return {"S": succ[i, kk], "W": not succ[i, kk] and p_ >= 0 and p_ != tg_np[i],
                "M": not succ[i, kk] and p_ == tg_np[i], ".": True}[ch]
    with torch.no_grad():
        for _ in range(K * E.T_att + 1):
            live = E.active.clone()
            img = E.env.render()
            img = (img.cpu().numpy() if torch.is_tensor(img) else np.asarray(img))[..., :3]
            mean, _ = agent.mean(E.obs, E.t_frac(), E.cue, E.tok, E.k, E.target)
            k0 = E.k.clone().cpu().numpy()
            st = (live & (E.t == 0)).cpu().numpy()
            c = agent.c.cpu().numpy()
            for i in np.nonzero(st)[0]:
                kk = min(k0[i], K - 1)
                pick[i, kk] = c[i]
                if a.pattern and alive[i] and kk < len(a.pattern) and c[i] >= 0 and (
                        (a.pattern[kk] == "W" and c[i] == tg_np[i]) or (a.pattern[kk] in "MS" and c[i] != tg_np[i])):
                    alive[i] = False  # selector pick already rules the pattern out: stop storing frames
                    for st_ in seq:
                        st_[0].pop(i, None)
            if a.video:
                seq.append(({i: img[i].astype(np.uint8) for i in np.nonzero(alive)[0]}, k0.copy()))
            o = E.step(mean)
            en = (live & o["ended"]).cpu().numpy()
            h, s = o["hit"].cpu().numpy(), (live & o["success"]).cpu().numpy()
            for i in np.nonzero(en)[0]:
                kk = min(k0[i], K - 1)
                frames[i, kk], hit[i, kk], succ[i, kk] = img[i], h[i], s[i]
                if alive[i] and not matches(i, kk):
                    alive[i] = False
                    for st_ in seq:
                        st_[0].pop(i, None)
            if not E.active.any():
                break

    if a.pattern or a.first:  # attempt-outcome strings (W wrong object, M target missed, S success)
        from collections import Counter
        code = lambda i, kk: "S" if succ[i, kk] else ("M" if (pick[i, kk] if pick[i, kk] >= 0 else hit[i, kk]) == tg_np[i]
                                                         else "W")  # noqa: E731
        cnt = Counter("".join(code(i, kk) for kk in range(K)) for i in range(m))
        print("attempt strings:", cnt.most_common(12))
    first = np.where(succ.any(1), succ.argmax(1), K)  # attempt index of the first success (K = never)
    print("first-success attempt histogram (1..K, never):", np.bincount(first, minlength=K + 1).tolist())
    # rows: one first-try success, then successes after search (latest first), then a failure if any
    order = [i for i in np.argsort(-first) if first[i] < K and first[i] > 0]
    rows = [i for i in np.nonzero(first == 0)[0][:1]] + order[: a.rows - 2]
    rows += [i for i in np.nonzero(first == K)[0][:1]] or order[a.rows - 2: a.rows - 1]
    rows = rows[: a.rows]
    if a.pattern:
        rows = [int(i) for i in np.nonzero(alive)[0][: a.rows]]
        print(f"pattern {a.pattern}: {alive.sum()} of {m} episodes match")
        if not rows:
            return
    if a.first:
        rng = np.random.default_rng(a.seed)
        rows = []
        for f1 in a.first:
            pool = [i for i in np.nonzero(first == (f1 - 1 if f1 > 0 else K))[0] if i not in rows]
            if pool:
                rows.append(int(rng.choice(pool)))
    for kk in range(K):  # what each attempt lifted (-1 = nothing)
        h_ = hit[:, kk]
        print(f"attempt {kk + 1}: success {succ[:, kk].mean():.2f}, no lift {(h_ < 0).mean():.2f}, lifted "
              + ", ".join(f"{NAMES[o]} {(h_ == o).mean():.2f}" for o in range(N)))
    sw = [(hit[i, kk] >= 0 and not succ[i, kk], hit[i, kk + 1]) for i in range(m) for kk in range(K - 1)]
    nxt = [h for w, h in sw if w]
    if nxt:  # after a wrong lift, the next attempt
        print(f"after a wrong lift: next attempt no lift {np.mean([h < 0 for h in nxt]):.2f} (n={len(nxt)})")
    for f1 in range(K - 1):  # retention: success on every later attempt given the first success at attempt f1+1
        m_ = first == f1
        if m_.any():
            print(f"first success at attempt {f1 + 1}: n={m_.sum()}, later attempts all succeed {succ[m_, f1:].all(1).mean():.2f}, "
                  f"later per-attempt success {succ[m_, f1 + 1:].mean():.2f}")

    tg = tgt.cpu().numpy()
    cu = (cue.cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
    fig, axs = plt.subplots(len(rows), K + 1, figsize=(2.1 * (K + 1), 2.35 * len(rows)), dpi=150,
                            gridspec_kw=dict(wspace=0.06, hspace=0.32))
    axs = np.atleast_2d(axs)
    for r, i in enumerate(rows):
        ax = axs[r, 0]
        ax.imshow(cu[i], interpolation="nearest")
        ax.set_title(f"cue: {NAMES[tg[i]]}", fontsize=8)
        for kk in range(K):
            ax = axs[r, kk + 1]
            if kk > first[i] and not a.all_attempts:
                ax.axis("off")
                continue
            ax.imshow(frames[i, kk])
            if pick[i, kk] < 0:  # end-to-end policy: label by what it lifted
                col = GREEN if succ[i, kk] else RED
                lab = f"{kk + 1}: lifted {NAMES[hit[i, kk]]}" if hit[i, kk] >= 0 else f"{kk + 1}: no lift"
                lab += " ✓" if succ[i, kk] else " ✗"
            elif succ[i, kk]:
                lab, col = f"{kk + 1}: {NAMES[pick[i, kk]]} ✓", GREEN
            elif hit[i, kk] >= 0 and hit[i, kk] != pick[i, kk]:
                lab, col = f"{kk + 1}: {NAMES[pick[i, kk]]} ✗ (lifted {NAMES[hit[i, kk]]})", RED
            elif hit[i, kk] >= 0:
                lab, col = f"{kk + 1}: {NAMES[pick[i, kk]]} ✗", RED
            else:
                lab, col = f"{kk + 1}: {NAMES[pick[i, kk]]} ✗ (no lift)", RED
            ax.set_title(lab, fontsize=8, color=col)
            for sp in ax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2)
        for ax in axs[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    cn = f"noisy cue α={a.alpha:g}" if a.alpha > 0 else "clean cue"
    fig.suptitle(f"{a.label} rollouts ({a.split}, {cn}): cue, then end of each attempt in order", fontsize=10,
                 y=0.995)
    fig.subplots_adjust(top=0.95)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    print("wrote", a.out)
    if a.video:
        write_videos(a, seq, rows, cu, tg, pick, hit, succ, first, K)


def put(img, s, y, col=(255, 255, 255), scale=0.5):
    import cv2
    cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def write_videos(a, seq, rows, cu, tg, pick, hit, succ, first, K):
    """Per episode: [cue | robot view] with a caption bar; each attempt's end frame is held ~1 s with its result."""
    import cv2
    import imageio
    R, hold = a.res, int(1.0 * a.fps)
    rgb = lambda h: tuple(int(h[j:j + 2], 16) for j in (1, 3, 5))
    clips = []
    for i in rows:
        cue = cv2.resize(cu[i], (R, R), interpolation=cv2.INTER_NEAREST)
        last_k = K - 1 if a.all_attempts else min(first[i], K - 1)
        out = []
        for t, (img, kk) in enumerate(seq):
            k = int(kk[i])
            if k > last_k:
                break
            ended = t + 1 == len(seq) or int(seq[t + 1][1][i]) != k
            fr = np.zeros((R + 56, 2 * R, 3), np.uint8)
            fr[56:, :R], fr[56:, R:] = cue, img[i]  # img: {env: frame}
            put(fr, f"cue: {NAMES[tg[i]]}", 22)
            cv2.putText(fr, f"attempt {k + 1}/{K}" + (f": picks {NAMES[pick[i, k]]}" if pick[i, k] >= 0 else ""), (R + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            fr2 = fr.copy()
            out.append(fr)
            if ended:
                if succ[i, k]:
                    msg, col = "success!", (60, 200, 120)
                elif hit[i, k] >= 0 and hit[i, k] != pick[i, k]:  # (pick -1: end-to-end policy)
                    msg, col = f"fail: lifted {NAMES[hit[i, k]]}", rgb(RED)
                elif hit[i, k] >= 0:
                    msg, col = "fail: wrong object", rgb(RED)
                else:
                    msg, col = "fail: no lift", rgb(RED)
                cv2.rectangle(fr2, (R, 56), (2 * R - 1, R + 55), col, 6)
                cv2.putText(fr2, msg, (R + 8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
                out += [fr2] * hold
                if k == last_k:
                    break
        clips.append(out)
        nm = "".join(ch for ch in NAMES[tg[i]] if ch.isalnum() or ch == " ").replace(" ", "_")
        f = Path(a.out).with_name(f"{Path(a.out).stem}_ep{len(clips)}_{nm}.mp4")
        imageio.mimsave(f, out, fps=a.fps, macro_block_size=8)
        print("wrote", f)
    L = max(len(c) for c in clips)
    stack = [np.concatenate([c[min(t, len(c) - 1)] for c in clips], 0) for t in range(L)]
    f = Path(a.out).with_suffix(".mp4")
    imageio.mimsave(f, stack, fps=a.fps, macro_block_size=8)
    print("wrote", f)


if __name__ == "__main__":
    main()
