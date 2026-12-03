"""Pretrain obj_cue.CueVAE on the TRAIN cue images only (clean), for ppo_clutter --cue_input vae.

Unsupervised (no labels). Reports train/val loss curves, and a linear probe on the posterior mean z (fit on train, scored
on val/test/test_shift) as a check of how much target identity z carries.
Output: data/objimg/cue_vae.pt (state_dict, z_dim, z mean/std over train for normalisation, probe accuracies) and
data/objimg/cue_vae_{loss,recon}.png.
Usage: python train_cue_vae.py [--z_dim 32 --epochs 200 --beta 1.0]
"""
import argparse
import json

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from obj_cue import DATA, CueVAE, load_cues  # noqa: E402


def loss_fn(m, x, beta):
    xr, mu, lv = m(x)
    rec = F.mse_loss(xr, x, reduction="none").flatten(1).sum(1).mean()
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
    return rec + beta * kl, rec, kl


@torch.no_grad()
def embed(m, x8, bs=1000):
    return torch.cat([m.encode(x8[i:i + bs].float() / 255)[0] for i in range(0, len(x8), bs)])


def linear_probe(ztr, ytr, sets, N, steps=2000):
    W = torch.zeros(ztr.shape[1], N, device=ztr.device, requires_grad=True)
    b = torch.zeros(N, device=ztr.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(ztr @ W + b, ytr).backward()
        opt.step()
    return {k: float(((z @ W + b).argmax(1) == y).float().mean()) for k, (z, y) in sets.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--z_dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    data = load_cues(dev)
    xtr8, ytr = data["train"]
    xva8, yva = data["val"]
    m = CueVAE(a.z_dim).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    hist = {"train": [], "val": []}
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(ytr), device=dev)
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            x = xtr8[perm[i:i + a.bs]].float() / 255
            x = torch.where(torch.rand(len(x), 1, 1, 1, device=dev) < 0.5, x, x.flip(-1))  # h-flip augmentation
            loss, _, _ = loss_fn(m, x, a.beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        m.eval()
        with torch.no_grad():
            vl = sum(loss_fn(m, xva8[i:i + 500].float() / 255, a.beta)[0].item() * len(xva8[i:i + 500])
                     for i in range(0, len(yva), 500)) / len(yva)
        hist["train"].append(tot / len(ytr))
        hist["val"].append(vl)
        if ep % 20 == 0 or ep == a.epochs - 1:
            print(f"ep {ep} train {hist['train'][-1]:.1f} val {vl:.1f}", flush=True)
    m.eval()
    ztr = embed(m, xtr8)
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-6
    sets = {s: ((embed(m, data[s][0]) - mu) / sd, data[s][1]) for s in ("train", "val", "test", "test_shift")}
    acc = linear_probe(sets["train"][0], ytr, sets, int(ytr.max()) + 1)
    print("linear probe acc on z:", json.dumps(acc))
    torch.save(dict(state_dict=m.state_dict(), z_dim=a.z_dim, z_mean=mu.cpu(), z_std=sd.cpu(), probe_acc=acc,
                    args=vars(a), loss=hist), DATA / "cue_vae.pt")
    plt.figure(figsize=(5, 3.5))
    plt.plot(hist["train"], color="#124690", label="train")
    plt.plot(hist["val"], color="#B84A0A", label="val")
    plt.yscale("log"), plt.xlabel("epoch"), plt.ylabel("neg. ELBO"), plt.legend(), plt.tight_layout()
    plt.savefig(DATA / "cue_vae_loss.png", dpi=100)
    with torch.no_grad():
        x = torch.cat([data[s][0][::len(data[s][1]) // 8][:8] for s in ("train", "val", "test_shift")]).float() / 255
        xr = m.decode(m.encode(x)[0])
    fig, ax = plt.subplots(2, len(x), figsize=(len(x) * 0.8, 1.8))
    for i in range(len(x)):
        for r, im in enumerate((x, xr)):
            ax[r, i].imshow(im[i].permute(1, 2, 0).cpu().numpy())
            ax[r, i].axis("off")
    plt.tight_layout()
    plt.savefig(DATA / "cue_vae_recon.png", dpi=100)
    print("wrote", DATA / "cue_vae.pt")


if __name__ == "__main__":
    main()
