"""Render the object-image cue dataset for image-conditioned PickClutterYCBSearch-v1 (obj_cue.py).

Each image shows ONE of the 5 clutter objects (search env MODEL_IDS, same order = target index) alone, resting on a
surface, seen from a random camera. Per image (all independent): object yaw U(0, 2pi); camera azimuth U(0, 2pi),
elevation, distance (relative to the object size) and look-at jitter; surface RGB; ambient + one directional light
(intensity, colour tint, direction).

Splits (disjoint render seeds; one generator per split):
  train      N_PER['train'] per object; elevation U(15, 60) deg, surface colours from palette A
  val        same distribution as train (model selection)
  test       same distribution as train, held-out images (the main test)
  test_shift held-out viewpoints AND surfaces: elevation U(60, 85) deg (near top-down), surface colours from palette B
             (no overlap with A), stronger tints; only for the final eval
Output: data/objimg/objimg{RES}.npz (x_<split> uint8 (n,3,RES,RES), y_<split> int64 (n,)) and a contact sheet png.
data/ is gitignored; copy to clusters by hand (like data/fmnist).

Usage: python render_obj_cues.py [--res 64]
"""
import argparse
from pathlib import Path

import numpy as np
import sapien

from mani_skill import ASSET_DIR
from mani_skill.envs.tasks.tabletop.pick_clutter_ycb_search import MODEL_IDS
from mani_skill.utils.io_utils import load_json

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "objimg"
N_PER = {"train": 1000, "val": 200, "test": 500, "test_shift": 500}
SEED = {"train": 0, "val": 1, "test": 2, "test_shift": 3}


def palette(rng, which):
    """Surface RGB: palette A = greys / wood / desaturated colours; B = saturated colours (held out)."""
    if which == "A":
        kind = rng.integers(3)
        if kind == 0:
            return np.full(3, rng.uniform(0.15, 0.85))
        if kind == 1:  # wood-ish
            return np.array([0.55, 0.40, 0.25]) * rng.uniform(0.6, 1.3)
        hsv = (rng.uniform(0, 1), rng.uniform(0.05, 0.3), rng.uniform(0.3, 0.9))
    else:
        hsv = (rng.uniform(0, 1), rng.uniform(0.55, 0.9), rng.uniform(0.35, 0.9))
    import colorsys
    return np.array(colorsys.hsv_to_rgb(*hsv))


def look_at(eye, target):
    f = target - eye
    f = f / np.linalg.norm(f)
    left = np.cross([0, 0, 1.0], f)
    left = left / max(np.linalg.norm(left), 1e-6)
    up = np.cross(f, left)
    m = np.stack([f, left, up], 1)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = m, eye
    return sapien.Pose(T)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", type=int, default=64)
    a = p.parse_args()
    info = load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json")
    scene = sapien.Scene()
    amb = [0.3, 0.3, 0.3]
    scene.set_ambient_light(amb)
    light = scene.add_directional_light([0, 0, -1], [1, 1, 1])
    # surface: a thin visual-only box
    mat = sapien.render.RenderMaterial(base_color=[0.5, 0.5, 0.5, 1])
    sb = scene.create_actor_builder()
    sb.add_box_visual(half_size=[1.0, 1.0, 0.01], material=mat)
    surface = sb.build_static(name="surface")
    surface.set_pose(sapien.Pose([0, 0, -0.01]))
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
    cam = scene.add_camera("cam", a.res, a.res, np.deg2rad(40), 0.01, 10)
    rs = surface.find_component_by_type(sapien.render.RenderBodyComponent)
    surf_mat = rs.render_shapes[0].material

    out = {}
    for split, nper in N_PER.items():
        rng = np.random.default_rng(1000 + SEED[split])
        shift = split == "test_shift"
        xs, ys = [], []
        for i, o in enumerate(objs):
            for _ in range(nper):
                yaw = rng.uniform(0, 2 * np.pi)
                o.set_pose(sapien.Pose([0, 0, rest_z[i]], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
                el = np.deg2rad(rng.uniform(60, 85) if shift else rng.uniform(15, 60))
                az = rng.uniform(0, 2 * np.pi)
                dist = size[i] * rng.uniform(1.6, 2.6) + 0.05
                tgt = np.array([0, 0, rest_z[i]]) + rng.normal(0, 0.15 * size[i], 3)
                eye = tgt + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
                cam.entity.set_pose(look_at(eye, tgt))
                surf_mat.base_color = [*palette(rng, "B" if shift else "A"), 1.0]
                tint = 1 + rng.uniform(-1, 1, 3) * (0.3 if shift else 0.15)
                scene.set_ambient_light(list(np.full(3, rng.uniform(0.15, 0.5)) * tint))
                ld = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(0.5, 1.5)])
                light.entity.set_pose(sapien.Pose(q=_dir_quat(ld / np.linalg.norm(ld))))
                light.color = list(np.full(3, rng.uniform(0.6, 1.6)) * tint)
                scene.update_render()
                cam.take_picture()
                rgb = cam.get_picture("Color")[..., :3]
                xs.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8).transpose(2, 0, 1))
                ys.append(i)
            o.set_pose(sapien.Pose([10 + i, 10, 0]))
        out[f"x_{split}"], out[f"y_{split}"] = np.stack(xs), np.array(ys, dtype=np.int64)
        print(split, out[f"x_{split}"].shape, np.bincount(out[f"y_{split}"]).tolist(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"objimg{a.res}.npz"
    np.savez_compressed(fn, **out)
    print("wrote", fn)
    contact_sheet(out, OUT / f"objimg{a.res}_sheet.png")


def _dir_quat(d):
    """Quaternion rotating +x onto unit direction d (sapien lights shine along their local +x)."""
    x = np.array([1.0, 0, 0])
    v = np.cross(x, d)
    w = 1 + float(np.dot(x, d))
    if w < 1e-6:
        return [0, 0, 0, 1.0]
    q = np.array([w, *v])
    return list(q / np.linalg.norm(q))


def contact_sheet(out, fn, per=8):
    import matplotlib.pyplot as plt
    splits = list(N_PER)
    fig, axes = plt.subplots(len(splits) * len(MODEL_IDS), per, figsize=(per * 1.1, len(splits) * len(MODEL_IDS) * 1.1))
    for si, s in enumerate(splits):
        x, y = out[f"x_{s}"], out[f"y_{s}"]
        for t in range(len(MODEL_IDS)):
            idx = np.nonzero(y == t)[0][:per]
            for j, ii in enumerate(idx):
                ax = axes[si * len(MODEL_IDS) + t, j]
                ax.imshow(x[ii].transpose(1, 2, 0))
                ax.set_xticks([]), ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"{s}\n{MODEL_IDS[t][4:]}", fontsize=6)
    plt.tight_layout()
    plt.savefig(fn, dpi=80)
    print("wrote", fn)


if __name__ == "__main__":
    main()
