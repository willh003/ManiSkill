"""Randomised arm dynamics + object-pose perception noise for the clutter multi-attempt env: xi = (d, g, L, sigma),
drawn once per meta-episode.

  d: arm joint damping scale (PD damping = d * default 100; stiffness unchanged) -> changes the damping ratio
  g: arm action gain (the executed arm delta-qpos command = g * commanded; gripper untouched)
  L: actuation latency in control steps (the command executed now was issued L steps ago)
  sigma: object-pose noise std (m); each object's observed xy gets a fixed offset ~ N(0, sigma^2) for the whole
     meta-episode (what the deployed policy sees; oracle / critic get the true state). train: U[0, .02]; extrap_obj: .04
Sets (DYN_SETS): `train` = d ~ logU[1/3, 3], g ~ U[.5, 1.5], L ~ U{0,1,2}, rejecting the held-out box
B = d in [1.4, 2.0] x g in [.65, .80] (any L). `interp` = (d, g) ~ U(B), L as train. `extrap_*` = one factor outside the
training range, the others drawn as train. `nominal` = (1, 1, 0).
Oracle / critic features (dyn_feat): [log d, g, one-hot L (L_MAX + 1)].
"""
import math

import torch

L_MAX = 3
D_RANGE, G_RANGE, L_TRAIN = (1 / 3, 3.0), (0.5, 1.5), (0, 1, 2)
BOX_D, BOX_G = (1.4, 2.0), (0.65, 0.80)
SIG_TRAIN = (0.0, 0.02)
DYN_SETS = ["nominal", "train", "interp", "extrap_d_lo", "extrap_d_hi", "extrap_g_lo", "extrap_g_hi", "extrap_L3",
            "extrap_obj"]
FEAT_DIM = 2 + L_MAX + 1


def _u(n, lo, hi, g, dev):
    return lo + (hi - lo) * torch.rand(n, generator=g, device=dev)


def _train(n, g, dev):
    """Training draws with the held-out box rejected (resampled until outside B)."""
    d = torch.exp(_u(n, math.log(D_RANGE[0]), math.log(D_RANGE[1]), g, dev))
    gg = _u(n, *G_RANGE, g, dev)
    for _ in range(100):
        bad = (d >= BOX_D[0]) & (d <= BOX_D[1]) & (gg >= BOX_G[0]) & (gg <= BOX_G[1])
        if not bad.any():
            break
        m = int(bad.sum())
        d[bad] = torch.exp(_u(m, math.log(D_RANGE[0]), math.log(D_RANGE[1]), g, dev))
        gg[bad] = _u(m, *G_RANGE, g, dev)
    L = torch.tensor(L_TRAIN, device=dev)[torch.randint(0, len(L_TRAIN), (n,), generator=g, device=dev)]
    return d, gg, L


def sample(name, n, g=None, dev="cuda"):
    """(d, g, L, sigma) for n meta-episodes from set `name` (module doc). g: torch.Generator on dev (None = global RNG)."""
    if name == "nominal":
        return (torch.ones(n, device=dev), torch.ones(n, device=dev), torch.zeros(n, dtype=torch.long, device=dev),
                torch.zeros(n, device=dev))
    d, gg, L = _train(n, g, dev)
    sig = _u(n, *SIG_TRAIN, g, dev)
    if name == "train":
        pass
    elif name == "interp":
        d = torch.exp(_u(n, math.log(BOX_D[0]), math.log(BOX_D[1]), g, dev))
        gg = _u(n, *BOX_G, g, dev)
    elif name == "extrap_d_lo":
        d = torch.full((n,), 0.2, device=dev)
    elif name == "extrap_d_hi":
        d = torch.full((n,), 5.0, device=dev)
    elif name == "extrap_g_lo":
        gg = torch.full((n,), 0.35, device=dev)
    elif name == "extrap_g_hi":
        gg = torch.full((n,), 1.8, device=dev)
    elif name == "extrap_L3":
        L = torch.full((n,), 3, dtype=torch.long, device=dev)
    elif name == "extrap_obj":
        sig = torch.full((n,), 0.04, device=dev)
    else:
        raise ValueError(name)
    return d, gg, L, sig


def feat(d, g, L):
    return torch.cat([torch.log(d)[:, None], g[:, None], torch.nn.functional.one_hot(L, L_MAX + 1).float()], 1)


if __name__ == "__main__":
    gen = torch.Generator(device="cuda").manual_seed(0)
    for s in DYN_SETS:
        d, g, L, sig = sample(s, 100000, gen)
        inb = ((d >= BOX_D[0]) & (d <= BOX_D[1]) & (g >= BOX_G[0]) & (g <= BOX_G[1])).float().mean()
        print(f"{s:12s} d [{d.min():.2f}, {d.max():.2f}]  g [{g.min():.2f}, {g.max():.2f}]  L {L.bincount(minlength=4).tolist()}"
              f"  in-box {inb:.3f}  sigma [{sig.min():.3f}, {sig.max():.3f}]")
