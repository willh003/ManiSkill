"""Harder held-out cue-image test splits for image-conditioned PickClutterYCBSearch (stress tests of a trained policy).

Each split changes ONE factor relative to the train distribution of render_obj_cues.py (elevation U(15,60), distance
size*U(1.6,2.6), palette-A surfaces, mild light tint), except `combo`. N_PER images per object, fresh render seeds.
Rendered splits:
  view_low     elevation U(0, 8) deg (grazing side view)
  view_top     elevation U(86, 90) deg (straight down)
  far          distance size*U(4.5, 7) (object small)
  near         distance size*U(0.75, 1.1) (object fills / overflows the frame)
  dark         ambient U(.02,.06), directional U(.1,.3)
  bright       ambient U(.8,1.2), directional U(3,5) (overexposed)
  tint         strong coloured light: tint 1 + U(-1,1)*0.9 per channel
  bg_noise     object composited (segmentation mask) on per-pixel uniform RGB noise
  bg_stripes   object composited on random high-contrast stripes
  distractor   a second, non-target clutter object in view (behind / beside, farther from the camera than the target)
  combo        view_top + far + palette-B surface + dark
Image-space splits (applied to the in-distribution `test` renders, so only this factor changes):
  roll90 / roll180   image rotated in plane
  gray         grayscale
  hue          hue rotated by U(60, 300) deg (colour identity broken)
  blur         gaussian blur sigma 2
  occlude      a random 32x32 grey square over the object's bounding box centre (+-8 px)
  lowres       downsampled to 16x16 and back up
Output: data/objimg/objimg64_shift.npz (x_<split> uint8 (n,3,64,64), y_<split>) + objimg64_shift_sheet.png.
Usage: python make_cue_shifts.py [--n_per 400]
"""
import argparse
import colorsys

import numpy as np
import sapien
import torch
import torch.nn.functional as F

from mani_skill import ASSET_DIR
from mani_skill.envs.tasks.tabletop.pick_clutter_ycb_search import MODEL_IDS
from mani_skill.utils.io_utils import load_json
from render_obj_cues import OUT, _dir_quat, look_at, palette

RES = 64
RENDERED = ("view_low", "view_top", "far", "near", "dark", "bright", "tint", "bg_noise", "bg_stripes", "distractor", "combo")
IMAGE = ("roll90", "roll180", "gray", "hue", "blur", "occlude", "lowres")


def render_all(n_per):
    info = load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json")
    scene = sapien.Scene()
    light = scene.add_directional_light([0, 0, -1], [1, 1, 1])
    mat = sapien.render.RenderMaterial(base_color=[0.5, 0.5, 0.5, 1])
    sb = scene.create_actor_builder()
    sb.add_box_visual(half_size=[1.0, 1.0, 0.01], material=mat)
    surface = sb.build_static(name="surface")
    surface.set_pose(sapien.Pose([0, 0, -0.01]))
    surf_mat = surface.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes[0].material
    objs, rest_z, size = [], [], []
    for i, m in enumerate(MODEL_IDS):
        b = scene.create_actor_builder()
        md = info[m]
        sc = md.get("scales", [1.0])[0]
        b.add_visual_from_file(str(ASSET_DIR / "assets/mani_skill2_ycb/models" / m / "textured.obj"), scale=[sc] * 3)
        o = b.build_kinematic(name=m)
        o.set_pose(sapien.Pose([10 + i, 10, 0]))
        objs.append(o)
        rest_z.append(-md["bbox"]["min"][2] * sc)
        size.append(float(np.linalg.norm(np.array(md["bbox"]["max"]) - np.array(md["bbox"]["min"]))) * sc)
    seg_ids = [o.per_scene_id for o in objs]
    cam = scene.add_camera("cam", RES, RES, np.deg2rad(40), 0.01, 10)
    away = lambda j: objs[j].set_pose(sapien.Pose([10 + j, 10, 0]))  # noqa: E731
    yawq = lambda y: [np.cos(y / 2), 0, 0, np.sin(y / 2)]  # noqa: E731

    out = {}
    for si, split in enumerate(RENDERED):
        rng = np.random.default_rng(5000 + si)
        xs, ys = [], []
        for i, o in enumerate(objs):
            for _ in range(n_per):
                o.set_pose(sapien.Pose([0, 0, rest_z[i]], yawq(rng.uniform(0, 2 * np.pi))))
                el = {"view_low": (0, 8), "view_top": (86, 90), "combo": (86, 90)}.get(split, (15, 60))
                el = np.deg2rad(rng.uniform(*el))
                az = rng.uniform(0, 2 * np.pi)
                dr = {"far": (4.5, 7), "combo": (4.5, 7), "near": (0.75, 1.1)}.get(split, (1.6, 2.6))
                dist = size[i] * rng.uniform(*dr) + 0.05
                tgt = np.array([0, 0, rest_z[i]]) + rng.normal(0, 0.15 * size[i], 3)
                d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                eye = tgt + dist * d
                cam.entity.set_pose(look_at(eye, tgt))
                surf_mat.base_color = [*palette(rng, "B" if split == "combo" else "A"), 1.0]
                tint = 1 + rng.uniform(-1, 1, 3) * (0.9 if split == "tint" else 0.15)
                amb, li = rng.uniform(0.15, 0.5), rng.uniform(0.6, 1.6)
                if split in ("dark", "combo"):
                    amb, li = rng.uniform(0.02, 0.06), rng.uniform(0.1, 0.3)
                elif split == "bright":
                    amb, li = rng.uniform(0.8, 1.2), rng.uniform(3, 5)
                scene.set_ambient_light(list(np.full(3, amb) * tint))
                ld = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(0.5, 1.5)])
                light.entity.set_pose(sapien.Pose(q=_dir_quat(ld / np.linalg.norm(ld))))
                light.color = list(np.full(3, li) * tint)
                dj = None
                if split == "distractor":  # another object, farther from the camera, offset sideways, partly in view
                    dj = int(rng.choice([j for j in range(len(objs)) if j != i]))
                    side = np.cross([0, 0, 1.0], d)
                    side /= max(np.linalg.norm(side), 1e-6)
                    p = -d[:2] * rng.uniform(0.6, 1.2) * (size[i] + size[dj]) / 2 + side[:2] * rng.uniform(-1, 1) * size[i]
                    objs[dj].set_pose(sapien.Pose([p[0], p[1], rest_z[dj]], yawq(rng.uniform(0, 2 * np.pi))))
                scene.update_render()
                cam.take_picture()
                rgb = np.clip(cam.get_picture("Color")[..., :3], 0, 1)
                if split in ("bg_noise", "bg_stripes"):
                    mask = (cam.get_picture("Segmentation")[..., 1] == seg_ids[i])[..., None]
                    if split == "bg_noise":
                        bg = rng.uniform(0, 1, rgb.shape)
                    else:
                        th, f = rng.uniform(0, np.pi), rng.uniform(2, 6) * 2 * np.pi / RES
                        yy, xx = np.mgrid[:RES, :RES]
                        s = (np.sin(f * (np.cos(th) * xx + np.sin(th) * yy)) > 0)[..., None]
                        bg = np.where(s, rng.uniform(0, 1, 3), rng.uniform(0, 1, 3))
                    rgb = np.where(mask, rgb, bg)
                if dj is not None:
                    away(dj)
                xs.append((rgb * 255).astype(np.uint8).transpose(2, 0, 1))
                ys.append(i)
            away(i)
        out[f"x_{split}"], out[f"y_{split}"] = np.stack(xs), np.array(ys, dtype=np.int64)
        print(split, out[f"x_{split}"].shape, flush=True)
    return out


def image_shifts(x8, y, n_per):
    """x8 uint8 (n,3,H,W) in-distribution test renders -> image-space shifted splits (first n_per per object)."""
    idx = np.concatenate([np.nonzero(y == t)[0][:n_per] for t in range(len(MODEL_IDS))])
    x = torch.from_numpy(x8[idx]).float() / 255
    yy = y[idx]
    g = torch.Generator().manual_seed(7)
    out = {}
    out["roll90"] = torch.rot90(x, 1, (2, 3))
    out["roll180"] = torch.rot90(x, 2, (2, 3))
    out["gray"] = (x * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True).expand_as(x)
    hsv = np.stack([np.array([colorsys.rgb_to_hsv(*px) for px in im.reshape(3, -1).T]) for im in x.numpy()])
    rot = np.random.default_rng(7).uniform(60, 300, len(x))[:, None] / 360
    hsv[..., 0] = (hsv[..., 0] + rot) % 1
    out["hue"] = torch.from_numpy(np.stack([np.array([colorsys.hsv_to_rgb(*px) for px in im]).T.reshape(3, RES, RES)
                                            for im in hsv])).float()
    k = torch.exp(-torch.arange(-6, 7).float() ** 2 / (2 * 2.0 ** 2))
    k = k / k.sum()
    b = F.conv2d(F.pad(x, (6, 6, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    out["blur"] = F.conv2d(F.pad(b, (0, 0, 6, 6), mode="reflect"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    occ = x.clone()
    c = torch.randint(24, 41, (len(x), 2), generator=g)  # renders are object-centred (look-at jitter 0.15*size)
    for j in range(len(x)):
        occ[j, :, c[j, 0] - 16: c[j, 0] + 16, c[j, 1] - 16: c[j, 1] + 16] = 0.5
    out["occlude"] = occ
    out["lowres"] = F.interpolate(F.interpolate(x, size=16, mode="area"), size=RES, mode="bilinear", align_corners=False)
    return {f"x_{k}": (v.clamp(0, 1) * 255).round().byte().numpy() for k, v in out.items()} | {f"y_{k}": yy for k in out}


def contact_sheet(out, splits, fn, per=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(splits), per, figsize=(per * 0.9, len(splits) * 0.95))
    for r, s in enumerate(splits):
        x, y = out[f"x_{s}"], out[f"y_{s}"]
        idx = [np.nonzero(y == t)[0][j] for j in range(per // len(MODEL_IDS)) for t in range(len(MODEL_IDS))]
        for j, ii in enumerate(idx):
            ax = axes[r, j]
            ax.imshow(x[ii].transpose(1, 2, 0))
            ax.set_xticks([]), ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(s, fontsize=7)
    plt.tight_layout()
    plt.savefig(fn, dpi=80)
    print("wrote", fn)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_per", type=int, default=400)
    a = p.parse_args()
    out = render_all(a.n_per)
    base = np.load(OUT / f"objimg{RES}.npz")
    out |= image_shifts(base["x_test"], base["y_test"], a.n_per)
    out["x_test"], out["y_test"] = base["x_test"], base["y_test"]  # reference
    fn = OUT / f"objimg{RES}_shift.npz"
    np.savez_compressed(fn, **out)
    print("wrote", fn)
    contact_sheet(out, ("test",) + RENDERED + IMAGE, OUT / f"objimg{RES}_shift_sheet.png")


if __name__ == "__main__":
    main()
