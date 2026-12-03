"""Object-image cues for image-conditioned PickClutterYCBSearch-v1 (ppo_icl --cue objimg).

A cue is a 64x64 RGB render of the target object alone (render_obj_cues.py): the label IS the target index (search env
MODEL_IDS order), no class permutation. Splits (disjoint renders):
  train      1000 / object (the only images used for training)
  val        200 / object, same distribution (periodic eval, model selection)
  test       500 / object, same distribution, held-out images (main test)
  test_shift 500 / object, held-out viewpoints (near top-down) and held-out surface colours (final eval only)
Noise as fmnist_cue.add_noise (per-pixel uniform blend, alpha per episode); fmnist_cue.eval_sets works on this data.
Data: data/objimg/objimg64.npz (gitignored; copy by hand to clusters).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "objimg"
SPLITS = ("train", "val", "test", "test_shift")


def load_cues(device, res=64):
    d = np.load(DATA / f"objimg{res}.npz")
    return {s: (torch.from_numpy(d[f"x_{s}"]).to(device), torch.from_numpy(d[f"y_{s}"]).long().to(device)) for s in SPLITS}


class RGBCueEncoder(nn.Module):
    """DrQ-style conv encoder for 3x64x64 -> feat (64 -> 31 -> 15 -> 13 -> 11)."""

    def __init__(self, feat=50):
        super().__init__()
        self.out = feat
        self.conv = nn.Sequential(nn.Conv2d(3, 32, 3, 2), nn.ReLU(), nn.Conv2d(32, 32, 3, 2), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(32 * 11 * 11, feat), nn.LayerNorm(feat), nn.Tanh())

    def forward(self, x):
        return self.fc(self.conv(x - 0.5).flatten(1))


class ResNetCueEncoder(nn.Module):
    """ImageNet-pretrained ResNet-50 / ResNet-18 backbone (fine-tuned, not frozen) + the same head as RGBCueEncoder
    (Linear(2048 or 512, feat) + LayerNorm + Tanh). Input x in [0,1] at 64x64, optionally resized to `res`, ImageNet-normalised.
    BatchNorm layers always use the pretrained running statistics (eval mode; their affine weights still train), since
    PPO minibatches are highly correlated. The backbone runs under bf16 autocast to fit fine-tuning memory.
    Weights: data/objimg/resnet50-11ad3fa6.pth (IMAGENET1K_V2) / resnet18-f37072fd.pth (IMAGENET1K_V1) (torchvision; copied by hand to clusters)."""

    WEIGHTS = {"resnet50": ("resnet50-11ad3fa6.pth", 2048), "resnet18": ("resnet18-f37072fd.pth", 512)}

    def __init__(self, feat=50, res=64, arch="resnet50"):
        super().__init__()
        import torchvision.models as tvm
        self.out, self.res = feat, res
        fn, dim = self.WEIGHTS[arch]
        self.backbone = getattr(tvm, arch)(weights=None)
        self.backbone.load_state_dict(torch.load(DATA / fn, map_location="cpu"))
        self.backbone.fc = nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.fc = nn.Sequential(nn.Linear(dim, feat), nn.LayerNorm(feat), nn.Tanh())

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        if self.res != x.shape[-1]:
            x = nn.functional.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.backbone((x - self.mean) / self.std)
        return self.fc(h.float())


class CueVAE(nn.Module):
    """Conv VAE on 3x64x64 cue images (train_cue_vae.py). encode() -> posterior mean (z_dim); used frozen as cue features."""

    def __init__(self, z_dim=32):
        super().__init__()
        self.z_dim = z_dim
        c = lambda i, o: [nn.Conv2d(i, o, 4, 2, 1), nn.ReLU()]  # noqa: E731
        self.enc = nn.Sequential(*c(3, 32), *c(32, 64), *c(64, 128), *c(128, 256), nn.Flatten())  # 64->32->16->8->4
        self.mu, self.logvar = nn.Linear(256 * 16, z_dim), nn.Linear(256 * 16, z_dim)
        d = lambda i, o: [nn.ConvTranspose2d(i, o, 4, 2, 1), nn.ReLU()]  # noqa: E731
        self.fc = nn.Linear(z_dim, 256 * 16)
        self.dec = nn.Sequential(*d(256, 128), *d(128, 64), *d(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1))

    def encode(self, x):
        h = self.enc(x - 0.5)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return torch.sigmoid(self.dec(self.fc(z).view(-1, 256, 4, 4)))

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.decode(z), mu, lv


if __name__ == "__main__":
    for s, (x, y) in load_cues("cpu").items():
        print(s, tuple(x.shape), torch.bincount(y).tolist())
