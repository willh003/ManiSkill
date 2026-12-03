"""K-attempt episodes on RollBallDyn-v1 (hidden rolling deceleration, see mani_skill/envs/tasks/tabletop/roll_ball_dyn.py).

Episode: a hidden dynamics parameter u (decel = 0.5 * 2**u m/s^2), a ball start and a goal disc are drawn; up to K
attempts of at most T_att control steps each.
  - the ball comes to rest inside the goal disc  -> reward +1, episode ends (terminal)
  - it comes to rest outside, falls off the table, or the attempt times out -> the sim is restored to the episode's start
    state (same u, ball, goal, robot qpos), k += 1, and a token describing what was observed is written
  - after the K-th failed attempt the episode ends
Token of a failed attempt (what the robot saw, no privileged info):
  [final ball xy - goal xy (2) | ball speed at release (1) | fell off the table (1) | timed out (1)]
--feedback binary (with --hide_ball): token = [long, left, success, release speed, release angle, fell off, timed out]
  (dyn_env.TD_BINARY): which side of the goal the ball stopped on (0/1 each), whether it was a success, and the strike
  itself; no metric distance, so the damping can only be bracketed by searching (harder / softer).
--feedback success: [success, release speed, release angle, fell off, timed out] (semantic, no direction).
--feedback physics: [ball speed 0.25 s and 0.5 s after release, release speed, release angle] (RMA-style: the damping is
  observable from how the ball slows; no success, direction, off-table or timeout information).
--feedback binary_physics: the binary token + the two speeds.
Reward (training): as attempt_env.py: 1[success] (+ potential-based shaping); ppo_dyn --reward dense instead uses
success/(1-gamma) + shaping * Phi'.

Splits of u (held out by region, never mixed): see REGIONS. Training uses one region; evaluation uses fixed, seeded
draws of (u, start) per region.
"""
import gymnasium as gym
import torch

import mani_skill.envs  # noqa: F401  (registers RollBallDyn-v1)

TD = 5
TD_BINARY = 7
FEEDBACK_TD = {"full": TD, "binary": TD_BINARY, "success": 5, "physics": 4, "binary_physics": TD_BINARY + 2}
# |u| ranges; u = sign * U(lo, hi), or uniform over a union of |u| windows (list of (lo, hi)).
# Extrapolation split: train narrow/wide, val 0.7-0.8, test 0.8-1.0 (test needs stronger strikes than any train u).
# Interpolation split (win_*): train on windows spanning the whole range, val / test in the gaps between them, so every
# test u lies between train u's (the strike speeds it needs were all practised in training).
# all: every |u| (reference oracle for the one-factor splits: it has seen every test region)
REGIONS = {"all": (0.0, 1.0), "narrow": (0.0, 0.25), "wide": (0.0, 0.7), "val": (0.7, 0.8), "test": (0.8, 1.0),
           "win_train": [(0.0, 0.25), (0.4, 0.6), (0.75, 1.0)], "win_val": (0.25, 0.4), "win_test": (0.6, 0.75),
           # winA: two narrow windows at the ends, one wide test gap in the middle (gap 0.3 wide in |u|)
           "winA_train": [(0.0, 0.2), (0.8, 1.0)], "winA_val": [(0.2, 0.35), (0.65, 0.8)], "winA_test": (0.35, 0.65),
           # winB: train only |u| >= 0.5 (signed u in [-1,-.5] u [.5,1]); test around u = 0, between the two signs
           "winB_train": (0.5, 1.0), "winB_val": (0.3, 0.5), "winB_test": (0.0, 0.3)}
# Compositional split (comp_*): two hidden factors u = (u1 decel, u2 curve), both in [-1, 1]; d = u1 - u2.
# train |d| <= 0.5 (the two factors move together), val 0.5 < |d| <= 1, test |d| > 1 (the mismatched corners: e.g. slow
# decel with a strong right curve). Each factor alone covers [-1, 1] in training; the test corners lie outside the
# convex hull of the train band.
# comp_all (whole square) is the reference: an oracle trained on every combination, to separate how hard the test
# corners are from how well a train-band policy generalises to them.
# comp2_*: sharper version (narrower train band |d| <= .3; run with ppo_dyn --curve 0.6), same test corners.
COMP = {"comp_train": (0.0, 0.5), "comp_val": (0.5, 1.0), "comp_test": (1.0, 2.0), "comp_all": (0.0, 2.0),
        "comp2_train": (0.0, 0.3), "comp2_val": (0.3, 1.0)}
EVAL_SEED = {"all": 10, "comp2_train": 61, "comp2_val": 62, "comp_all": 50, "comp_train": 51, "comp_val": 52, "comp_test": 53,"narrow": 11, "wide": 12, "val": 13, "test": 14, "win_train": 21, "win_val": 22, "win_test": 23,
             "winA_train": 31, "winA_val": 32, "winA_test": 33, "winB_train": 41, "winB_val": 42, "winB_test": 43}


def hidden_dim(region):
    return 2 if region in COMP else 1


def sample_u(region, m, device, g=None):
    """(m,) u for 1-factor regions; (m, 2) [u1, u2] for comp_* (uniform on the square restricted to the |d| band)."""
    if region in COMP:
        lo, hi = COMP[region]
        out = torch.empty(0, 2, device=device)
        while len(out) < m:
            c = torch.rand(8 * m, 2, device=device, generator=g) * 2 - 1
            d = (c[:, 0] - c[:, 1]).abs()
            out = torch.cat([out, c[(d > lo) & (d <= hi) | ((lo == 0) & (d == 0))]])
        return out[:m]
    r = REGIONS[region]
    if isinstance(r, list):  # union of windows, uniform in |u|
        lo = torch.tensor([a for a, _ in r], device=device)
        w = torch.tensor([b - a for a, b in r], device=device)
        x = w.sum() * torch.rand(m, device=device, generator=g)
        cw = torch.cumsum(w, 0)
        i = torch.searchsorted(cw, x, right=True).clamp(max=len(r) - 1)
        mag = lo[i] + x - (cw[i] - w[i])
    else:
        lo, hi = r
        mag = lo + (hi - lo) * torch.rand(m, device=device, generator=g)
    sign = torch.where(torch.rand(m, device=device, generator=g) < 0.5, -1.0, 1.0)
    return sign * mag


class MultiAttemptDynEnv:
    def __init__(self, num_envs, K, T_att=100, gamma=0.98, shaping=1.0, seed=0, sim_kwargs=None, hidden_dim=1,
                 hide_ball=False, feedback="full"):
        self.K, self.gamma, self.shaping, self.T_att = K, gamma, shaping, T_att
        self.env = gym.make("RollBallDyn-v1", num_envs=num_envs, obs_mode="state", reward_mode="normalized_dense",
                            sim_backend="gpu", **(sim_kwargs or {})).unwrapped
        self.n, self.dev = num_envs, self.env.device
        assert feedback in FEEDBACK_TD
        self.hide_ball, self.feedback = hide_ball, feedback
        self.env.hide_ball = hide_ball  # before the first reset below, so obs_dim matches
        self.TD = FEEDBACK_TD[feedback]
        self.cs_dim = 6 if hide_ball else 0  # live ball state, given to the critic only
        self.act_dim = self.env.single_action_space.shape[0]
        self.act_low = torch.as_tensor(self.env.single_action_space.low, device=self.dev)
        self.act_high = torch.as_tensor(self.env.single_action_space.high, device=self.dev)
        obs, _ = self.env.reset(seed=seed)
        self.obs, self.obs_dim, self.priv_dim = obs, obs.shape[1], hidden_dim
        n, dev = self.n, self.dev
        us = (n,) if hidden_dim == 1 else (n, hidden_dim)  # u is (n,) for one factor, (n, 2) for [decel, curve]
        self.u = torch.zeros(us, device=dev)
        self.t = torch.zeros(n, dtype=torch.long, device=dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.tok = torch.zeros(n, K, self.TD, device=dev)
        self.phi = torch.zeros(n, device=dev)
        self.active = torch.ones(n, dtype=torch.bool, device=dev)
        # eval only (perf@k): a success also ends just the attempt (restore, k += 1, token written); the episode
        # always runs K attempts. Never used in training.
        self.continue_on_success = False
        # observed damping u_obs = u + sigma * N(0,1), sigma ~ U(0, u_obs_noise) drawn once per episode (0 = clean, eval)
        self.u_obs_noise = 0.0
        self.u_obs_noise_fixed = False
        self.u_obs_bias = 0.0  # eval only: constant offset added to the observed u  # True: sigma = u_obs_noise exactly (not U(0, u_obs_noise))
        self.u_obs = torch.zeros(us, device=dev)

    # ------------------------------------------------------------------ episodes
    def _reset_envs(self, idx, new, start=None):
        """Reset sub-envs idx; new (len(idx),) bool: fresh start (new episode) vs restore the stored start."""
        if len(idx) == 0:
            return
        e = self.env
        st = e.start_params[idx].clone()
        mask = ~new
        if start is not None:  # explicit starts for new episodes (eval)
            st = torch.where(new[:, None], start, st)
            mask = torch.ones_like(new)
        obs, _ = e.reset(options=dict(env_idx=idx, start=st, start_mask=mask, u=self.u[idx]))
        self.obs = obs
        self.phi[idx] = e.potential(e.evaluate())[idx]

    def _set_u_obs(self, idx):
        m = len(idx)
        sig = self.u_obs_noise * (torch.ones if self.u_obs_noise_fixed else torch.rand)(
            m, *([1] * (self.u.dim() - 1)), device=self.dev)
        self.u_obs[idx] = self.u[idx] + sig * torch.randn_like(self.u[idx]) + self.u_obs_bias

    def begin(self, idx, u, start=None):
        self.u[idx] = u
        self._set_u_obs(idx)
        self.t[idx] = 0
        self.k[idx] = 0
        self.tok[idx] = 0
        self.active[idx] = True
        self._reset_envs(idx, torch.ones(len(idx), dtype=torch.bool, device=self.dev), start)

    # ------------------------------------------------------------------ step
    def step(self, action, train_region=None):
        """action (n, act_dim) in [-1, 1]. Returns dict of (n,) tensors: reward, success, attempt_fail, timeout, off,
        dist (final ball-goal distance of attempts that ended this step), done, k_before.
        train_region: finished episodes restart with u from that region; otherwise they become inactive (eval)."""
        e = self.env
        a = self.act_low + (action.clamp(-1, 1) + 1) * 0.5 * (self.act_high - self.act_low)
        obs, _, _, _, info = e.step(a)
        self.obs = obs
        success = info["success"] & self.active
        self.t += 1
        timeout = ~info["success"] & ~info["miss"] & (self.t >= self.T_att)
        fail = self.active & ~success & (info["miss"] | timeout)
        ended = success | fail
        nxt = ended if self.continue_on_success else fail  # attempt ends without ending the episode
        fb = e.feedback()
        dist = info["dist"]
        flags = torch.stack([info["off_table"].float(), timeout.float()], 1)
        if self.feedback == "full":
            tok = torch.cat([fb, flags], 1)
        elif self.feedback == "success":  # semantic: success bit + the strike, no direction
            bf = e.binary_feedback()
            tok = torch.cat([success.float()[:, None], bf[:, 2:], flags], 1)
        elif self.feedback == "physics":  # how the ball slowed + the strike; no success / direction / off / timeout
            tok = e.physics_feedback()
        else:
            bf = e.binary_feedback()
            tok = torch.cat([bf[:, :2], success.float()[:, None], bf[:, 2:], flags], 1)
            if self.feedback == "binary_physics":
                tok = torch.cat([tok, e.physics_feedback()[:, :2]], 1)
        k_before = self.k.clone()
        fi = nxt.nonzero().squeeze(1)
        slot = self.k.clamp(max=self.K - 1)
        self.tok[fi, slot[fi]] = tok[fi]
        self.k += nxt.long()
        done = (nxt & (self.k >= self.K)) if self.continue_on_success else success | (fail & (self.k >= self.K))
        restore = nxt & ~done
        r_shape = -self.phi.clone()
        reward = success.float()
        self.phi = e.potential(info)
        phi_end = self.phi.clone()  # potential at the end of this step, before any restore / new episode
        ridx = restore.nonzero().squeeze(1)
        self.t[ridx] = 0
        if train_region is not None:
            didx = done.nonzero().squeeze(1)
            if len(didx):
                self.u[didx] = sample_u(train_region, len(didx), self.dev)
                self._set_u_obs(didx)
                self.t[didx] = 0
                self.k[didx] = 0
                self.tok[didx] = 0
            idx = torch.cat([ridx, didx])
            new = torch.cat([torch.zeros(len(ridx), dtype=torch.bool, device=self.dev),
                             torch.ones(len(didx), dtype=torch.bool, device=self.dev)])
        else:
            self.active &= ~done
            idx, new = ridx, torch.zeros(len(ridx), dtype=torch.bool, device=self.dev)
        if len(idx):
            order = torch.argsort(idx)
            self._reset_envs(idx[order], new[order])
        phi_next = torch.where(done, torch.zeros_like(self.phi), self.phi)
        r_shape += self.gamma * phi_next
        reward = reward + self.shaping * r_shape * (self.active | done).float()
        return dict(reward=reward, success=success, attempt_fail=fail, timeout=fail & timeout, off=fail & info["off_table"],
                    ended=ended, dist=dist, done=done, k_before=k_before, release=fb[:, 2], phi_end=phi_end)

    # ------------------------------------------------------------------ observations
    def priv(self):
        return self.u[:, None] if self.u.dim() == 1 else self.u

    def critic_state(self):
        return self.env.ball_state() if self.hide_ball else None

    def t_frac(self):
        return self.t.float() / self.T_att

    def k_frac(self):
        return self.k.float() / self.K

    def set_precision(self, f):
        self.env.set_precision(f)


@torch.no_grad()
def selftest():
    torch.manual_seed(0)
    E = MultiAttemptDynEnv(32, K=3, T_att=10)
    idx = torch.arange(E.n, device=E.dev)
    E.begin(idx, sample_u("wide", E.n, E.dev))
    st0 = E.env.get_state().clone()
    for _ in range(10):
        o = E.step(torch.rand(E.n, E.act_dim, device=E.dev) * 2 - 1)
    m = (E.k == 1) & o["timeout"]
    diff = (E.env.get_state() - st0).abs()[m].max().item()
    print(f"restored-after-timeout max state diff {diff:.2e}; timed out {m.sum().item()}/{E.n}; obs {E.obs_dim} act {E.act_dim}")
    assert diff < 1e-5 and m.sum() > 0
    assert torch.all(E.tok[m, 0, 4] == 1) and torch.all(E.t[m] == 0)
    print("token[0]", E.tok[0, 0].tolist())
    E.env.close()


if __name__ == "__main__":
    selftest()
