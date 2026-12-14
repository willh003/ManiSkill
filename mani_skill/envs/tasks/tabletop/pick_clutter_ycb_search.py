"""PickClutterYCBSearch-v1: lift the hidden one of N_TARGETS YCB objects (fixed object set, random layout per episode).

Like PickClutterYCBCond-v1 (same objects plus a lemon), but the target identity is NOT in the policy obs; see
search_common.py for the interface. An attempt reaches object d when d is lifted (target: grasped and lifted >= LIFT_SUCCESS;
other objects: lifted >= LIFT_WRONG). Policy state obs: qpos, qvel, tcp_pose, obj_pose (N x 7), obj_lift (N), obj_grasped (N).
"""
import numpy as np
import sapien
import torch

from mani_skill import ASSET_DIR
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.tasks.tabletop.search_common import SearchMixin
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.io_utils import load_json
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

MODEL_IDS = ["077_rubiks_cube", "061_foam_brick", "011_banana", "056_tennis_ball", "014_lemon"]
N = len(MODEL_IDS)
LIFT_SUCCESS = 0.10
LIFT_WRONG = 0.05
XY_LOW, XY_HIGH = (-0.15, -0.22), (0.15, 0.22)
CLEARANCE = 0.015
QPOS0 = np.array([0.0, 0, 0, -np.pi * 2 / 3, 0, np.pi * 2 / 3, np.pi / 4, 0.04, 0.04])


@register_env("PickClutterYCBSearch-v1", max_episode_steps=75, asset_download_ids=["ycb"])
class PickClutterYCBSearchEnv(SearchMixin, BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ["normalized_dense", "dense", "sparse", "none"]
    agent: Panda
    N_TARGETS = N
    START_DIM = 3 * N + 7  # per-object (x, y, yaw), arm qpos noise

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, obj_mass_scale=1.0, obj_friction=None,
                 arm_stiffness_scale=1.0, arm_damping_scale=1.0, **kwargs):
        """Test-time dynamics shifts (defaults = training dynamics): obj_mass_scale multiplies every object's mass;
        obj_friction sets the objects' static+dynamic friction (default material 0.3); arm_{stiffness,damping}_scale
        multiply the arm PD gains (default 1000 / 100)."""
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.obj_mass_scale, self.obj_friction = obj_mass_scale, obj_friction
        self.arm_stiffness_scale, self.arm_damping_scale = arm_stiffness_scale, arm_damping_scale
        info = load_json(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json")
        bb = [info[m]["bbox"] for m in MODEL_IDS]
        self._rest_z = [-b["min"][2] for b in bb]
        self._radius = [float(np.hypot(b["max"][0], b["max"][1])) for b in bb]
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(gpu_memory_config=GPUMemoryConfig(max_rigid_contact_count=2**21, max_rigid_patch_count=2**19))

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [CameraConfig("base_camera", pose, 128, 128, np.pi / 2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.2])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))
        if self.arm_stiffness_scale != 1.0 or self.arm_damping_scale != 1.0:
            for c in self.agent.controllers.values():  # one CombinedController per control mode
                arm = c.controllers["arm"] if hasattr(c, "controllers") else c
                arm.config.stiffness = np.asarray(arm.config.stiffness) * self.arm_stiffness_scale
                arm.config.damping = np.asarray(arm.config.damping) * self.arm_damping_scale
                arm.set_drive_property()

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=0.0)
        self.table_scene.build()
        self.objs = []
        for i, m in enumerate(MODEL_IDS):
            b = actors.get_actor_builder(self.scene, id=f"ycb:{m}")
            b.initial_pose = sapien.Pose(p=[0.3 * i, 1.0, self._rest_z[i]])
            obj = b.build(name=f"obj{i}-{m}")
            if self.obj_mass_scale != 1.0:
                obj.mass = float(obj.mass[0]) * self.obj_mass_scale
            if self.obj_friction is not None:
                mat = sapien.physx.PhysxMaterial(self.obj_friction, self.obj_friction, 0.0)
                for e in obj._objs:
                    for sh in e.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).get_collision_shapes():
                        sh.physical_material = mat
            self.objs.append(obj)
        self.rest_z = torch.tensor(self._rest_z, device=self.device)

    def set_precision(self, f):
        pass

    # ---------------------------------------------------------------- episode init
    def sample_start(self, b):
        """(b, START_DIM): non-overlapping (x, y, yaw) per object by rejection sampling, then arm qpos noise."""
        dev = self.device
        M = 256
        lo, hi = torch.tensor(XY_LOW, device=dev), torch.tensor(XY_HIGH, device=dev)
        rad = torch.tensor(self._radius, device=dev)
        xy = torch.zeros(b, N, 2, device=dev)
        for k in range(N):
            cand = lo + torch.rand(b, M, 2, device=dev) * (hi - lo)
            if k == 0:
                xy[:, 0] = cand[:, 0]
                continue
            d = torch.linalg.norm(cand[:, :, None] - xy[:, None, :k], dim=-1)
            ok = (d >= rad[k] + rad[:k] + CLEARANCE).all(-1)
            idx = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(b, dtype=torch.long, device=dev))
            xy[:, k] = cand[torch.arange(b, device=dev), idx]
        yaw = (torch.rand(b, N, device=dev) * 2 - 1) * np.pi
        lay = torch.cat([xy, yaw[..., None]], -1).reshape(b, 3 * N)
        return torch.cat([lay, torch.randn(b, 7, device=dev) * self.robot_init_qpos_noise], 1)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        start, target = self._search_reset(env_idx, options)
        b = len(env_idx)
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            lay = start[:, : 3 * N].reshape(b, N, 3)
            for k, obj in enumerate(self.objs):
                p = torch.zeros(b, 3)
                p[:, :2] = lay[:, k, :2]
                p[:, 2] = self._rest_z[k]
                yaw = lay[:, k, 2]
                q = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], 1)
                obj.set_pose(Pose.create_from_pq(p, q))
                obj.set_linear_velocity(torch.zeros(b, 3))
                obj.set_angular_velocity(torch.zeros(b, 3))
            qpos = torch.tensor(QPOS0, dtype=torch.float32).repeat(b, 1)
            qpos[:, :7] += start[:, 3 * N:]
            self.agent.reset(qpos)
            self.agent.robot.set_root_pose(sapien.Pose([-0.615, 0, 0]))

    # ---------------------------------------------------------------- task state
    def _obj_p(self):
        return torch.stack([o.pose.p for o in self.objs], 1)

    def _obj_raw(self):
        return torch.stack([o.pose.raw_pose for o in self.objs], 1)

    def evaluate(self):
        p = self._obj_p()
        lift = p[..., 2] - self.rest_z
        grasped = torch.stack([self.agent.is_grasping(o) for o in self.objs], 1)
        target = self.target if hasattr(self, "target") else torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        ar = torch.arange(self.num_envs, device=self.device)
        tmask = torch.nn.functional.one_hot(target, N).bool()
        t_lift, t_grasp = lift[ar, target], grasped[ar, target]
        success = (t_lift >= LIFT_SUCCESS) & t_grasp
        other_lift = lift.masked_fill(tmask, -1.0)
        wrong = (other_lift >= LIFT_WRONG).any(1) & ~success
        hit = torch.where(success, target, torch.where(wrong, other_lift.argmax(1), torch.full_like(target, -1)))
        info = dict(success=success, fail=torch.zeros_like(success), hit=hit, miss=torch.zeros_like(success),
                    obj_lift=lift, obj_grasped=grasped, is_grasped=t_grasp, target_lift=t_lift)
        info["potential"] = self._potential(info, target)
        return info

    def attempt_outcome(self, info):
        return dict(hit=info["hit"], success=info["success"], miss=info["miss"])

    def target_xy(self):
        return self._obj_p()[..., :2]

    def _potential(self, info, target):
        """PickClutterYCBCond-v1's dense reward without the success override, scaled to [0, 1] (min clipped at 0)."""
        ar = torch.arange(self.num_envs, device=self.device)
        tp = self._obj_p()[ar, target]
        d = torch.linalg.norm(tp - self.agent.tcp.pose.p, dim=1)
        r = 1 - torch.tanh(5 * d)
        g = info["is_grasped"].float()
        r = r + g + 2 * g * (info["target_lift"] / LIFT_SUCCESS).clamp(0, 1)
        tmask = torch.nn.functional.one_hot(target, N).bool()
        wrong = (info["obj_lift"].masked_fill(tmask, 0) / LIFT_WRONG).clamp(0, 1).sum(1)
        wrong_grasp = info["obj_grasped"].masked_fill(tmask, False).any(1).float()
        return ((r - wrong - 0.5 * wrong_grasp) / 4.0).clamp(0, 1)

    def potential(self, info):
        return info["potential"]

    def privileged_obs(self):
        ar = torch.arange(self.num_envs, device=self.device)
        tp = self._obj_raw()[ar, self.target]
        return torch.cat([self.target_onehot(), tp, tp[:, :3] - self.agent.tcp.pose.p], 1)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(obj_pose=self._obj_raw().reshape(self.num_envs, -1), obj_lift=info["obj_lift"],
                       obj_grasped=info["obj_grasped"].float())
        return obs

    def compute_dense_reward(self, obs, action, info):
        r = info["potential"] * 4.0
        r[info["success"]] = 5.0
        return r

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 5.0
