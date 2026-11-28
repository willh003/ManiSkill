"""PushTSearch-v1: push the T onto the hidden one of N_TARGETS candidate goal T poses.

Candidates: N poses on a ring of radius RING_R around the centre of PushT-v1's T spawn box, with yaws spaced 2pi/N apart,
so a T that covers one candidate at the match threshold cannot cover another. An attempt reaches candidate d when the T
covers >= `self.match_thresh` of candidate d's area (PushT-v1's intersection measure, per candidate). Precision
curriculum: match_thresh goes from THR_EASY (f=0) to THR_FINAL (f=1).

The visible gray goal T is moved to the true target (for videos only; it is not in the state obs). Policy state obs:
qpos, qvel, tcp_pose, obj_pose (T pose). See search_common.py for the interface.
"""
import numpy as np
import torch

from mani_skill.envs.tasks.tabletop.push_t import PushTEnv
from mani_skill.envs.tasks.tabletop.search_common import SearchMixin
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

N = 5
RING_R = 0.09
THR_FINAL, THR_EASY = 0.90, 0.75
QPOS0 = np.array([0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4])


@register_env("PushTSearch-v1", max_episode_steps=120)
class PushTSearchEnv(SearchMixin, PushTEnv):
    N_TARGETS = N
    START_DIM = 3 + 7  # T (x, y, yaw), arm qpos noise

    def __init__(self, *args, **kwargs):
        self.match_thresh = THR_FINAL
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        dev = self.device
        c = self.goal_offset.to(dev) + torch.tensor(
            [self.tee_spawnbox_xoffset + self.tee_spawnbox_xlength / 2, self.tee_spawnbox_yoffset + self.tee_spawnbox_ylength / 2],
            device=dev)
        ang = torch.arange(N, device=dev) * 2 * np.pi / N + np.pi / 2
        self.cand_xy = c + RING_R * torch.stack([ang.cos(), ang.sin()], 1)  # (N, 2)
        self.cand_yaw = (self.goal_z_rot + torch.arange(N, device=dev) * 2 * np.pi / N) % (2 * np.pi)
        cs, sn = self.cand_yaw.cos(), self.cand_yaw.sin()
        g = torch.eye(3, device=dev).repeat(N, 1, 1)
        g[:, 0, 0], g[:, 0, 1], g[:, 1, 0], g[:, 1, 1] = cs, -sn, sn, cs
        g[:, :2, 2] = self.cand_xy
        self.cand_w2g = torch.linalg.inv(g)  # (N, 3, 3) world -> candidate frame
        self.spawn_lo = self.goal_offset.to(dev) + torch.tensor([self.tee_spawnbox_xoffset, self.tee_spawnbox_yoffset], device=dev)
        self.spawn_size = torch.tensor([self.tee_spawnbox_xlength, self.tee_spawnbox_ylength], device=dev)

    def set_precision(self, f):
        self.match_thresh = THR_EASY + float(np.clip(f, 0, 1)) * (THR_FINAL - THR_EASY)

    def sample_start(self, b):
        s = torch.zeros(b, self.START_DIM, device=self.device)
        s[:, :2] = self.spawn_lo + torch.rand(b, 2, device=self.device) * self.spawn_size
        s[:, 2] = torch.rand(b, device=self.device) * 2 * np.pi
        s[:, 3:] = torch.randn(b, 7, device=self.device) * self.robot_init_qpos_noise
        return s

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        start, target = self._search_reset(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            qpos = torch.tensor(QPOS0, dtype=torch.float32).repeat(b, 1) + start[:, 3:]
            self.agent.reset(qpos)
            gp = torch.zeros(b, 3)
            gp[:, :2] = self.cand_xy[target]
            gp[:, 2] = 1e-3
            gy = self.cand_yaw[target]
            gq = torch.zeros(b, 4)
            gq[:, 0], gq[:, 3] = (gy / 2).cos(), (gy / 2).sin()
            self.goal_tee.set_pose(Pose.create_from_pq(p=gp, q=gq))
            p = torch.zeros(b, 3)
            p[:, :2] = start[:, :2]
            p[:, 2] = 0.04 / 2 + 1e-3
            q = torch.zeros(b, 4)
            q[:, 0], q[:, 3] = (start[:, 2] / 2).cos(), (start[:, 2] / 2).sin()
            self.tee.set_pose(Pose.create_from_pq(p=p, q=q))
            self.tee.set_linear_velocity(torch.zeros(b, 3))
            self.tee.set_angular_velocity(torch.zeros(b, 3))
            xyz = torch.zeros((b, 3))
            xyz[:] = self.ee_starting_pos2D
            self.ee_goal_pos.set_pose(Pose.create_from_pq(p=xyz, q=torch.tensor([0.7071068, 0, 0.7071068, 0]).repeat(b, 1)))

    # ------------------------------------------------------------------ task state
    def candidate_overlap(self):
        """(n, N) fraction of each candidate's area covered by the T."""
        out = []
        n = self.num_envs
        for i in range(N):
            self.world_to_goal_trans = self.cand_w2g[i][None].expand(n, 3, 3)
            out.append(self.pseudo_render_intersection())
        return torch.stack(out, 1)

    def evaluate(self):
        ov = self.candidate_overlap()
        best, arg = ov.max(1)
        hit = torch.where(best >= self.match_thresh, arg, torch.full_like(arg, -1))
        target = self.target if hasattr(self, "target") else torch.zeros_like(arg)
        success = hit == target
        return dict(success=success, hit=hit, miss=torch.zeros_like(success), overlap_target=ov.gather(1, target[:, None])[:, 0],
                    potential=self._potential(target))

    def attempt_outcome(self, info):
        return dict(hit=info["hit"], success=info["success"], miss=info["miss"])

    def target_xy(self):
        return self.cand_xy[None].expand(self.num_envs, -1, -1)

    def _potential(self, target):
        """PushT-v1's pose-based dense reward towards the true candidate, without the success override, in [0, 1]."""
        yaw = self.quat_to_z_euler(self.tee.pose.q)
        r = ((((yaw - self.cand_yaw[target]).cos() + 1) / 2) ** 2) / 2
        d = torch.linalg.norm(self.tee.pose.p[:, :2] - self.cand_xy[target], dim=1)
        r = r + ((1 - torch.tanh(5 * d)) ** 2) / 2
        dt = torch.linalg.norm(self.tee.pose.p - self.agent.tcp.pose.p, dim=1)
        r = r + ((1 - torch.tanh(5 * dt)).sqrt()) / 20
        return r / 1.05

    def potential(self, info):
        return info["potential"]

    def privileged_obs(self):
        t = self.target
        return torch.cat([self.target_onehot(), self.cand_xy[t], self.cand_yaw[t].cos()[:, None], self.cand_yaw[t].sin()[:, None]], 1)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(obj_pose=self.tee.pose.raw_pose)
        return obs

    def compute_dense_reward(self, obs, action, info):
        r = info["potential"] * 3.0
        r[info["success"]] = 3.0
        return r

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 3.0
