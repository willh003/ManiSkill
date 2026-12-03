"""RollBallDyn-v1: roll the ball so that it comes to rest inside a goal disc, under a HIDDEN rolling resistance.

Hidden dynamics theta (one scalar per episode): the ball's rolling deceleration `decel` (m/s^2), applied by hand after
every physx step as a constant deceleration along the ball's planar velocity (Coulomb-like rolling resistance; PhysX
spheres otherwise roll forever on the table). Stopping distance from release speed v0 is v0^2 / (2 decel).
The deceleration only acts once the ball has been released (detected once per control step, from fresh poses: ball
moving and > CLEAR m between ball surface and tcp), so pushing the ball feels the same for every theta: nothing about theta is observable before the ball has been released.
It is parameterised by u in [-1, 1]: decel = DECEL_MID * DECEL_RATIO ** u (log-uniform range).
Optional second hidden factor u2 in [-1, 1] (default 0 = off): a curve. While the released ball rolls, its heading turns
at a constant rate CURVE * u2 rad/s (like a spinning ball). The sideways miss grows with roll time, so it interacts with
decel (a slow-decel roll lasts longer and curves more). Pass u as (b, 2) = [u, u2] in the reset options to set it.

The goal disc position is part of the observation (goal_pos); u is not (privileged_obs only).
Success: the ball is (nearly) at rest with its centre within `goal_radius` of the goal centre.
Miss (attempt over without success): the ball was released and has stopped outside the disc, it fell off the table, or
the gripper touched it again after the release (one strike per attempt: no dribbling, which would let the robot watch the
ball slow down and correct within an attempt).

Ball hidden after release (self.hide_ball = True; ppo_dyn --hide_ball): the observation = robot qpos/qvel, tcp pose,
goal position, ball position, ball velocity, tcp -> ball, ball -> goal, where every ball field is LIVE until the release
and FROZEN at its release-time value afterwards (the policy never sees the ball roll, so it cannot watch the damping act;
the damping only acts after the release, verified: the decel hook never changes an unreleased ball).
binary_feedback(): end-of-attempt feedback with no metric information about where the ball stopped:
[long (1 = stopped past the goal along the initial-ball -> goal line), left (1 = stopped left of that line),
 release speed, release angle relative to that line] (the last two describe the strike itself, not the dynamics).

physics_feedback(): [ball speed 0.25 s and 0.5 s after the release, release speed, release angle]: the damping acting
 on the roll, with no information about where the ball stopped or whether the attempt succeeded (RMA-style).

Reset options (used by examples/baselines/icl/dyn_env.py to restore an episode's start exactly between attempts):
  env_idx, start (b, START_DIM) = [ball xy, goal xy, robot qpos noise (9)], start_mask (b,) bool, u (b,) float.
After a reset, self.start_params[env_idx] holds the start that was used and self.u[env_idx] the dynamics.
"""
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.tabletop.roll_ball import RollBallEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

DECEL_MID, DECEL_RATIO = 0.5, 2.0  # decel in [0.25, 1.0] m/s^2 for u in [-1, 1]
V_STOP = 0.03  # ball counts as at rest below this planar speed (m/s)
CLEAR = 0.07  # released: ball moving and its surface this far from the tcp (fingers touch it at 0.03-0.05)
GLIMPSE_STEPS = (5, 10)  # physics_feedback: ball speed this many control steps (0.05 s each) after the release
RETOUCH = 0.05  # after the release, tcp this close to the ball surface again = a second touch (attempt fails)
CURVE = 0.4  # default heading turn rate (rad/s) at |u2| = 1 (self.curve; ppo_dyn --curve); a 1 m roll drifts sideways ~0.19 m (decel 1) to ~0.38 m (decel 0.25)
R_FINAL, R_EASY = 0.12, 0.25
GOAL_Y_LO, GOAL_Y_HI = -0.6, -0.3
QPOS0 = np.array([0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4, 0.04, 0.04])


@register_env("RollBallDyn-v1", max_episode_steps=100)
class RollBallDynEnv(RollBallEnv):
    START_DIM = 2 + 2 + 9

    def __init__(self, *args, **kwargs):
        self.goal_radius_cur = R_FINAL
        # goal y is sampled in [goal_y_lo, -0.3]; -0.6 (0.8-1.3 m from the ball) is the eval / default range.
        # ppo_dyn --train_goal_y_lo lowers it in training only (farther goals: harder strikes without new u)
        self.goal_y_lo = GOAL_Y_LO
        self.curve = CURVE
        self.hide_ball = False
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        self.goal_disc = actors.build_red_white_target(self.scene, radius=R_FINAL, thickness=1e-5, name="goal_disc",
                                                       add_collision=False, body_type="kinematic",
                                                       initial_pose=sapien.Pose(p=[0, -0.45, 1e-3], q=euler2quat(0, np.pi / 2, 0)))

    def set_precision(self, f):
        self.goal_radius_cur = R_EASY + float(np.clip(f, 0, 1)) * (R_FINAL - R_EASY)

    # ------------------------------------------------------------------ reset
    def sample_start(self, b, g=None):
        dev = self.device
        r = lambda: torch.rand(b, device=dev, generator=g)
        s = torch.zeros(b, self.START_DIM, device=dev)
        s[:, 0] = (r() * 2 - 1) * 0.3 - 0.1  # ball x (RollBall-v1 ranges)
        s[:, 1] = r() * 0.2 + 0.5  # ball y
        s[:, 2] = (r() * 2 - 1) * 0.3 - 0.1  # goal x
        s[:, 3] = r() * (GOAL_Y_HI - self.goal_y_lo) + self.goal_y_lo  # default [-0.6, -0.3]: 0.8-1.3 m from the ball
        s[:, 4:13] = torch.randn(b, 9, device=dev, generator=g) * self.robot_init_qpos_noise
        return s

    def _alloc(self):
        if not hasattr(self, "start_params"):
            n, dev = self.num_envs, self.device
            self.start_params = torch.zeros(n, self.START_DIM, device=dev)
            self.u = torch.zeros(n, device=dev)
            self.u2 = torch.zeros(n, device=dev)
            self._moved = torch.zeros(n, dtype=torch.bool, device=dev)
            self._released = torch.zeros(n, dtype=torch.bool, device=dev)
            self.v_release = torch.zeros(n, device=dev)
            self.a_release = torch.zeros(n, device=dev)
            self.ball_frozen = torch.zeros(n, 6, device=dev)  # ball pos, vel at the release (hide_ball obs)
            self.rel_step = torch.zeros(n, dtype=torch.long, device=dev)  # elapsed_steps at the release
            self.glimpse = torch.zeros(n, len(GLIMPSE_STEPS), device=dev)  # ball speed GLIMPSE_STEPS after the release
            self.reached_status = self.reached_status.to(dev)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self._alloc()
        options = options or {}
        b = len(env_idx)

        def pick(v):
            v = torch.as_tensor(v, device=self.device)
            return v[env_idx] if (len(v) == self.num_envs and b != self.num_envs) else v

        start = self.sample_start(b)
        if options.get("start") is not None:
            mask = options.get("start_mask")
            mask = torch.ones(b, dtype=torch.bool, device=self.device) if mask is None else pick(mask).bool()
            start = torch.where(mask[:, None], pick(options["start"]).float(), start)
        u = pick(options["u"]).float() if options.get("u") is not None else torch.rand(b, device=self.device) * 2 - 1
        u2 = torch.zeros(b, device=self.device)
        if u.dim() == 2:  # [u, u2]
            u, u2 = u[:, 0], u[:, 1]
        self.start_params[env_idx] = start
        self.u[env_idx] = u
        self.u2[env_idx] = u2
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            qpos = torch.tensor(QPOS0, dtype=torch.float32).repeat(b, 1)
            qpos[:, :9] += start[:, 4:13]
            qpos[:, -2:] = 0.04
            self.agent.reset(qpos)
            self.agent.robot.set_pose(Pose.create_from_pq(p=[-0.1, 1.0, 0], q=[0.7071, 0, 0, -0.7072]))
            xyz = torch.zeros((b, 3))
            xyz[:, :2] = start[:, :2]
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            self.ball.set_linear_velocity(torch.zeros(b, 3))
            self.ball.set_angular_velocity(torch.zeros(b, 3))
            g = torch.zeros((b, 3))
            g[:, :2] = start[:, 2:4]
            g[:, 2] = 1e-3
            self.goal_disc.set_pose(Pose.create_from_pq(p=g, q=euler2quat(0, np.pi / 2, 0)))
            self.goal_region.set_pose(Pose.create_from_pq(p=torch.tensor([[0.0, 0.0, -10.0]]).repeat(b, 1)))  # unused
        self.reached_status[env_idx] = 0.0
        self._moved[env_idx] = False
        self._released[env_idx] = False
        self.v_release[env_idx] = 0.0
        self.a_release[env_idx] = 0.0
        self.glimpse[env_idx] = 0.0

    # ------------------------------------------------------------------ hidden dynamics
    def decel(self):
        return DECEL_MID * DECEL_RATIO ** self.u

    def _after_simulation_step(self):
        if not hasattr(self, "_released") or not self._released.any():
            return
        gpu = self.gpu_sim_enabled
        if gpu:
            self.scene.px.gpu_fetch_rigid_dynamic_data()
        v = self.ball.linear_velocity.clone()
        w = self.ball.angular_velocity.clone()
        speed = torch.linalg.norm(v[:, :2], dim=1)
        act = self._released & (self.ball.pose.p[:, 2] > 0)
        new_speed = (speed - self.decel() / self.sim_freq).clamp(min=0)
        f = torch.where(act & (speed > 1e-6), new_speed / speed.clamp(min=1e-6), torch.ones_like(speed))
        # curve: rotate the planar linear and angular velocity by the same angle (keeps the rolling constraint)
        th = torch.where(act & (speed > 1e-3), self.curve * self.u2 / self.sim_freq, torch.zeros_like(speed))
        if (f < 1).any() or (th != 0).any():
            c, s_ = torch.cos(th), torch.sin(th)
            for x in (v, w):
                x0, x1 = x[:, 0].clone(), x[:, 1].clone()
                x[:, 0], x[:, 1] = c * x0 - s_ * x1, s_ * x0 + c * x1
            v[:, :2] *= f[:, None]
            w *= f[:, None]  # keep the rolling constraint, so table friction does not undo the change
            self.ball.set_linear_velocity(v)
            self.ball.set_angular_velocity(w)
            if gpu:
                self.scene.px.gpu_apply_rigid_dynamic_data()

    def _line(self):
        """Unit vector from the initial ball position to the goal (the straight shot)."""
        e = self.goal_xy() - self.start_params[:, :2]
        return e / torch.linalg.norm(e, dim=1, keepdim=True).clamp(min=1e-6)

    def _update_release(self, speed, gap):
        newly = ~self._released & (gap > CLEAR) & (speed > 0.05)
        self.v_release = torch.where(newly, speed, self.v_release)
        if newly.any():
            v, e = self.ball.linear_velocity[:, :2], self._line()
            ang = torch.atan2(e[:, 0] * v[:, 1] - e[:, 1] * v[:, 0], (e * v).sum(1))
            self.a_release = torch.where(newly, ang, self.a_release)
            self.ball_frozen = torch.where(newly[:, None], self.ball_state(), self.ball_frozen)
        self._released |= newly
        return newly

    # ------------------------------------------------------------------ task state
    def goal_xy(self):
        return self.goal_disc.pose.p[:, :2]

    def evaluate(self):
        bxy = self.ball.pose.p[:, :2]
        d = torch.linalg.norm(bxy - self.goal_xy(), dim=1)
        speed = torch.linalg.norm(self.ball.linear_velocity[:, :2], dim=1)
        gap = torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, dim=1) - self.ball_radius
        if hasattr(self, "_released"):
            newly = self._update_release(speed, gap)
            released = self._released
            es = self.elapsed_steps.to(self.rel_step.device).long()
            self.rel_step = torch.where(newly, es, self.rel_step)
            for i, g in enumerate(GLIMPSE_STEPS):  # idempotent if evaluate() runs twice in one step
                m = released & (es - self.rel_step == g)
                self.glimpse[:, i] = torch.where(m, speed, self.glimpse[:, i])
        else:
            newly = released = torch.zeros_like(speed, dtype=torch.bool)
        at_rest = released & (speed < V_STOP)
        off = self.ball.pose.p[:, 2] < 0
        retouch = released & ~newly & (gap < RETOUCH)
        success = at_rest & (d < self.goal_radius_cur) & ~off & ~retouch
        miss = (at_rest & ~success) | off | retouch
        return dict(success=success, miss=miss, off_table=off, retouch=retouch, dist=d, potential=self._potential())

    def feedback(self):
        """What the robot observes at the end of an attempt: final ball xy - goal xy, release speed."""
        return torch.cat([self.ball.pose.p[:, :2] - self.goal_xy(), self.v_release[:, None]], 1)

    def binary_feedback(self):
        """[long, left, release speed, release angle]: which side of the goal the ball stopped on, and the strike."""
        e = self._line()
        d = self.ball.pose.p[:, :2] - self.goal_xy()
        long_ = ((d * e).sum(1) > 0).float()
        left = ((e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) > 0).float()
        return torch.stack([long_, left, self.v_release, self.a_release], 1)

    def physics_feedback(self):
        """[ball speed GLIMPSE_STEPS after the release (2), release speed, release angle]: how the ball slowed down and
        the strike; nothing about where it stopped or whether it succeeded (0 for a glimpse the ball never reached)."""
        return torch.cat([self.glimpse, self.v_release[:, None], self.a_release[:, None]], 1)

    def ball_state(self):
        """Live ball position and velocity (critic / training signal; a --hide_ball policy sees it only until the release)."""
        return torch.cat([self.ball.pose.p, self.ball.linear_velocity], 1)

    def _potential(self):
        """RollBall-v1's dense reward towards the goal (reach the hit pose, then ball-goal distance), scaled to [0, 1]."""
        g = self.goal_xy()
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
        return torch.stack([self.u, self.u2], 1)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state and self.hide_ball:
            g = self.goal_disc.pose.p
            bs = torch.where(self._released[:, None], self.ball_frozen, self.ball_state())
            bp, bv = bs[:, :3], bs[:, 3:]
            obs.update(goal_pos=g, ball_pos=bp, ball_vel=bv, tcp_to_ball_pos=bp - self.agent.tcp.pose.p, ball_to_goal_pos=g - bp)
        elif self.obs_mode_struct.use_state:
            g = self.goal_disc.pose.p
            obs.update(goal_pos=g, ball_pose=self.ball.pose.raw_pose, ball_vel=self.ball.linear_velocity,
                       tcp_to_ball_pos=self.ball.pose.p - self.agent.tcp.pose.p, ball_to_goal_pos=g - self.ball.pose.p)
        return obs

    def compute_dense_reward(self, obs, action, info):
        r = info["potential"] * 21.0
        r[info["success"]] = 30.0
        return r

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 30.0
