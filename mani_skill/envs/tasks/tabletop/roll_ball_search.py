"""RollBallSearch-v1: roll the ball into the hidden one of N_TARGETS goal discs (a row at y = ROW_Y).

Interface: see search_common.py. Policy state obs: qpos, qvel, tcp_pose, ball_pose, ball_vel, tcp_to_ball_pos (no goal).
An attempt reaches disc d when the ball centre is within `self.hit_radius` of disc d's centre (nearest disc wins). It is
a miss (no disc) once the ball has started moving and then nearly stops, rolls past the row, or falls off the table.
Precision curriculum: hit_radius goes from R_EASY (f=0) to R_FINAL (f=1); the discs are drawn at R_FINAL.
"""
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.tabletop.roll_ball import RollBallEnv
from mani_skill.envs.tasks.tabletop.search_common import SearchMixin
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

N = 5
ROW_Y = -0.8
DISC_X = np.linspace(-0.45, 0.25, N)
R_FINAL, R_EASY = 0.08, 0.12
QPOS0 = np.array([0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4, 0.04, 0.04])


@register_env("RollBallSearch-v1", max_episode_steps=80)
class RollBallSearchEnv(SearchMixin, RollBallEnv):
    N_TARGETS = N
    START_DIM = 2 + 9  # ball xy, robot qpos noise

    def __init__(self, *args, **kwargs):
        self.hit_radius = R_FINAL
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        self.discs = [
            actors.build_red_white_target(self.scene, radius=R_FINAL, thickness=1e-5, name=f"disc{i}", add_collision=False,
                                          body_type="kinematic", initial_pose=sapien.Pose(p=[DISC_X[i], ROW_Y, 1e-3],
                                                                                          q=euler2quat(0, np.pi / 2, 0)))
            for i in range(N)
        ]
        self.disc_xy = torch.tensor(np.stack([DISC_X, np.full(N, ROW_Y)], 1), dtype=torch.float32, device=self.device)

    def set_precision(self, f):
        self.hit_radius = R_EASY + float(np.clip(f, 0, 1)) * (R_FINAL - R_EASY)

    def sample_start(self, b):
        s = torch.zeros(b, self.START_DIM, device=self.device)
        s[:, 0] = (torch.rand(b, device=self.device) * 2 - 1) * 0.3 - 0.1
        s[:, 1] = torch.rand(b, device=self.device) * 0.2 + 0.5
        s[:, 2:9] = torch.randn(b, 7, device=self.device) * self.robot_init_qpos_noise
        return s

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        start, target = self._search_reset(env_idx, options)
        if not hasattr(self, "_moved"):
            self._moved = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            qpos = torch.tensor(QPOS0, dtype=torch.float32).repeat(b, 1)
            qpos[:, :9] += start[:, 2:11]
            qpos[:, -2:] = 0.04
            self.agent.reset(qpos)
            self.agent.robot.set_pose(Pose.create_from_pq(p=[-0.1, 1.0, 0], q=[0.7071, 0, 0, -0.7072]))
            xyz = torch.zeros((b, 3))
            xyz[:, :2] = start[:, :2]
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            self.ball.set_linear_velocity(torch.zeros(b, 3))
            self.ball.set_angular_velocity(torch.zeros(b, 3))
            self.goal_region.set_pose(Pose.create_from_pq(p=torch.tensor([[0.0, 0.0, -10.0]]).repeat(b, 1)))  # unused
        self.reached_status[env_idx] = 0.0
        self._moved[env_idx] = False

    # ------------------------------------------------------------------ task state
    def _tgt_xy(self):
        return self.disc_xy[self.target]

    def evaluate(self):
        bxy = self.ball.pose.p[:, :2]
        d = torch.linalg.norm(bxy[:, None] - self.disc_xy[None], dim=-1)  # (n, N)
        dmin, near = d.min(1)
        hit = torch.where(dmin < self.hit_radius, near, torch.full_like(near, -1))
        speed = torch.linalg.norm(self.ball.linear_velocity[:, :2], dim=1)
        if hasattr(self, "_moved"):
            self._moved |= speed > 0.05
            moved = self._moved
        else:
            moved = torch.zeros_like(speed, dtype=torch.bool)
        miss = (hit < 0) & ((moved & (speed < 0.02)) | (bxy[:, 1] < ROW_Y - R_EASY - 0.05) | (self.ball.pose.p[:, 2] < 0))
        target = self.target if hasattr(self, "target") else torch.zeros_like(near)
        success = hit == target
        return dict(success=success, hit=hit, miss=miss, potential=self._potential(target))

    def attempt_outcome(self, info):
        return dict(hit=info["hit"], success=info["success"], miss=info["miss"])

    def target_xy(self):
        return self.disc_xy[None].expand(self.num_envs, -1, -1)

    def _potential(self, target):
        """RollBall-v1's dense reward towards the true disc, without the success override, scaled to [0, 1]."""
        g = self.disc_xy[target]
        bp = self.ball.pose.p
        u = bp[:, :2] - g
        u = u / torch.linalg.norm(u, dim=1, keepdim=True).clamp(min=1e-6)
        hit_p = bp.clone()
        hit_p[:, :2] += u * (self.ball_radius + 0.05)
        dh = torch.linalg.norm(hit_p - self.agent.tcp.pose.p, dim=1)
        if self.reached_status.device != dh.device:
            self.reached_status = self.reached_status.to(dh.device)
        self.reached_status[dh < 0.04] = 1.0
        r = self.reached_status
        dg = torch.linalg.norm(bp[:, :2] - g, dim=1)
        return (20 * (1 - torch.tanh(dg)) * r + (1 - torch.tanh(2 * dh)) * (1 - r) + r) / 21.0

    def potential(self, info):
        return info["potential"]

    def privileged_obs(self):
        return torch.cat([self.target_onehot(), self._tgt_xy()], 1)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(ball_pose=self.ball.pose.raw_pose, ball_vel=self.ball.linear_velocity,
                       tcp_to_ball_pos=self.ball.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs, action, info):
        r = info["potential"] * 21.0
        r[info["success"]] = 30.0
        return r

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 30.0
