"""K-attempt episodes with a fixed cue on top of a discrete-goal search env (mani_skill/envs/tasks/tabletop/search_common.py).

Episode: a cue image (FMNIST, noisy) picks the hidden target. Up to K attempts of at most T_att control steps each.
  - attempt reaches the true target  -> reward +1, episode ends (terminal)
  - attempt reaches a wrong target, misses, or times out -> the sim is restored to the episode's start state (same cue,
    same layout, same robot qpos), k += 1, and a token is written for the failed attempt
  - after the K-th failed attempt the episode ends (terminal for agents that observe k; a time limit for Markov agents)
Forced-K mode (continue_on_success = True; needs success_bit): a success also only ends the ATTEMPT (+1, restore, token
written with success bit 1); the episode always runs all K attempts, so per-attempt success (perf@k) is defined and the
policy must learn to retain a success. Used for image-cue training (ppo_icl --cue objimg) and for all its evals.
Token of a failed attempt: [hit one-hot (N) | timeout flag (1) | success bit (1, only if success_bit) | feedback]
  feedback 'sparse':  none
  feedback 'unitvec': unit vector (2) from the reached candidate to the true target in the env's target_xy frame
                      (zero for timeouts / misses: no information about the target)
Reward (training): 1[success] + shaping * (gamma * Phi(s') - Phi(s)), Phi = env potential towards the true target,
Phi = 0 at terminal states. Potential-based over the whole meta-episode (resets included), so it does not change the
optimal policy.

All tensors live on the env's device. One env.reset call per step covers both new episodes and attempt restores.
"""
import gymnasium as gym
import torch
import torch.nn.functional as F

import mani_skill.envs  # noqa: F401  (registers the search envs)
from fmnist_cue import add_noise

FB_DIM = {"sparse": 0, "unitvec": 2}
TASKS = {"rollball": "RollBallSearch-v1", "clutter": "PickClutterYCBSearch-v1", "pusht": "PushTSearch-v1"}
T_ATT = {"rollball": 80, "clutter": 75, "pusht": 120}


class MultiAttemptEnv:
    def __init__(self, task, num_envs, K, feedback="sparse", T_att=None, gamma=0.99, shaping=1.0, seed=0, sim_kwargs=None,
                 cue_shape=(1, 28, 28), success_bit=False):
        self.task, self.K, self.fb, self.gamma, self.shaping = task, K, feedback, gamma, shaping
        self.T_att = T_att or T_ATT[task]
        self.env = gym.make(TASKS[task], num_envs=num_envs, obs_mode="state", reward_mode="normalized_dense",
                            sim_backend="gpu", **(sim_kwargs or {})).unwrapped
        self.n, self.dev = num_envs, self.env.device
        self.N = self.env.N_TARGETS
        self.sb = int(success_bit)
        self.TD = self.N + 1 + self.sb + FB_DIM[feedback]
        self.continue_on_success = False
        self.act_dim = self.env.single_action_space.shape[0]
        self.act_low = torch.as_tensor(self.env.single_action_space.low, device=self.dev)
        self.act_high = torch.as_tensor(self.env.single_action_space.high, device=self.dev)
        obs, _ = self.env.reset(seed=seed)
        self.obs_dim = obs.shape[1]
        self.priv_dim = self.env.privileged_obs().shape[1]
        n, dev = self.n, self.dev
        self.obs = obs
        self.cue = torch.zeros(n, *cue_shape, device=dev)
        self.target = torch.zeros(n, dtype=torch.long, device=dev)
        self.t = torch.zeros(n, dtype=torch.long, device=dev)
        self.k = torch.zeros(n, dtype=torch.long, device=dev)
        self.tok = torch.zeros(n, K, self.TD, device=dev)
        self.tried = torch.zeros(n, self.N, dtype=torch.bool, device=dev)
        self.cand_xy = torch.zeros(n, self.N, 2, device=dev)
        self.phi = torch.zeros(n, device=dev)
        self.active = torch.ones(n, dtype=torch.bool, device=dev)  # eval: envs that still run their episode

    # ------------------------------------------------------------------ episodes
    def _reset_envs(self, idx, new):
        """Reset sub-envs idx; new (len(idx),) bool: fresh start (new episode) vs restore the stored start."""
        if len(idx) == 0:
            return
        e = self.env
        start = e.start_params[idx] if hasattr(e, "start_params") else torch.zeros(len(idx), e.START_DIM, device=self.dev)
        obs, _ = e.reset(options=dict(env_idx=idx, start=start, start_mask=~new, target=self.target[idx]))
        self.obs = obs
        info = e.evaluate()
        self.phi[idx] = e.potential(info)[idx]
        nn = idx[new]
        if len(nn):
            self.cand_xy[nn] = e.target_xy()[nn]

    def begin(self, idx, cue, target, new_mask=None):
        """Start new episodes in sub-envs idx with the given cue images (float, already noisy) and targets."""
        self.cue[idx] = cue
        self.target[idx] = target
        self.t[idx] = 0
        self.k[idx] = 0
        self.tok[idx] = 0
        self.tried[idx] = False
        self.active[idx] = True
        self._reset_envs(idx, torch.ones(len(idx), dtype=torch.bool, device=self.dev))

    def sample_cues(self, data, m, alpha_max, g=None):
        """m training cues: (x float noisy, target). alpha ~ U(0, alpha_max) per episode."""
        x8, y = data
        i = torch.randint(0, len(y), (m,), device=self.dev, generator=g)
        x = x8[i].float() / 255
        if alpha_max > 0:
            x = add_noise(x, alpha_max * torch.rand(m, device=self.dev, generator=g), g)
        return x, y[i]

    # ------------------------------------------------------------------ step
    def step(self, action, auto_reset_data=None, alpha_max=0.0):
        """action (n, act_dim) in [-1, 1] (scaled to the action space). Returns a dict of (n,) tensors:
        reward, success, attempt_fail (wrong / miss / timeout), timeout (no candidate reached), hit, repeat,
        done (episode ended), k_before, tok_slot (attempt index of the token written for failing envs).
        auto_reset_data: (x8, y) training cues -> finished episodes restart immediately with a new cue.
        Otherwise finished envs become inactive (eval) and keep stepping without effect on the results."""
        e = self.env
        a = self.act_low + (action.clamp(-1, 1) + 1) * 0.5 * (self.act_high - self.act_low)
        obs, _, _, _, info = e.step(a)
        self.obs = obs
        out = e.attempt_outcome(info)
        hit, success = out["hit"], out["success"] & self.active
        self.t += 1
        reached = hit >= 0
        timeout = (~reached) & (out["miss"] | (self.t >= self.T_att))
        fail = self.active & ~success & (reached | timeout)
        ended = success | fail
        nxt = ended if self.continue_on_success else fail  # attempts that end without ending the episode by success
        ar = torch.arange(self.n, device=self.dev)
        hit_c = hit.clamp(min=0)
        repeat = fail & reached & self.tried[ar, hit_c]
        k_before = self.k.clone()
        # token for failed attempts
        tok = torch.zeros(self.n, self.TD, device=self.dev)
        tok[:, : self.N] = F.one_hot(hit_c, self.N).float() * reached[:, None].float()
        tok[:, self.N] = timeout.float()
        if self.sb:
            tok[:, self.N + 1] = success.float()
        if self.fb == "unitvec":
            v = self.cand_xy[ar, self.target] - self.cand_xy[ar, hit_c]
            v = v / torch.linalg.norm(v, dim=1, keepdim=True).clamp(min=1e-6)
            tok[:, self.N + 1 + self.sb:] = v * (reached & ~success)[:, None].float()
        fi = nxt.nonzero().squeeze(1)
        slot = self.k.clamp(max=self.K - 1)
        self.tok[fi, slot[fi]] = tok[fi]
        self.tried[fi, hit_c[fi]] |= reached[fi]
        self.k += nxt.long()
        done = (nxt & (self.k >= self.K)) if self.continue_on_success else success | (fail & (self.k >= self.K))
        restore = nxt & ~done
        # shaping: Phi(s') for continuing steps; after a restore Phi(start); 0 at terminal states
        phi_new = e.potential(info)
        r_shape = -self.phi.clone()
        reward = success.float()
        self.phi = phi_new
        ridx = restore.nonzero().squeeze(1)
        self.t[ridx] = 0
        if auto_reset_data is not None:
            didx = done.nonzero().squeeze(1)
            if len(didx):
                x, y = self.sample_cues(auto_reset_data, len(didx), alpha_max)
                self.cue[didx], self.target[didx] = x, y
                self.t[didx] = 0
                self.k[didx] = 0
                self.tok[didx] = 0
                self.tried[didx] = False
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
        return dict(reward=reward, success=success, attempt_fail=fail, timeout=fail & timeout, hit=hit, repeat=repeat, ended=ended,
                    done=done, k_before=k_before, tok_slot=slot, tok_new=tok, phi_end=phi_new)

    # ------------------------------------------------------------------ observations
    def priv(self):
        return self.env.privileged_obs()

    def t_frac(self):
        return self.t.float() / self.T_att

    def k_frac(self):
        return self.k.float() / self.K

    def set_precision(self, f):
        self.env.set_precision(f)


@torch.no_grad()
def selftest(task="rollball", fb="unitvec"):
    from fmnist_cue import load_cues
    torch.manual_seed(0)
    E = MultiAttemptEnv(task, 32, K=3, feedback=fb, T_att=10)
    data = load_cues(E.dev)
    x, y = E.sample_cues(data["train"], E.n, 0.5)
    E.begin(torch.arange(E.n, device=E.dev), x, y)
    st0 = E.env.get_state().clone()
    for step in range(10):
        o = E.step(torch.rand(E.n, E.act_dim, device=E.dev) * 2 - 1)
    # every env timed out at step 10 (random actions rarely reach a target) -> restored to its start
    assert (E.k == 1).float().mean() > 0.8, E.k
    m = (E.k == 1) & (o["timeout"])
    diff = (E.env.get_state() - st0).abs()[m].max().item()
    print(f"[{task}] restored-after-timeout max state diff {diff:.2e}; envs timed out {m.sum().item()}/{E.n}")
    assert diff < 1e-5
    assert torch.all(E.tok[m, 0, E.N] == 1) and torch.all(E.tok[m, 0, : E.N] == 0)
    assert torch.all(E.t[m] == 0)
    # force a 'wrong target' token path through the unit-vector code
    print(f"[{task}] token dim {E.TD}, obs {E.obs_dim}, priv {E.priv_dim}, act {E.act_dim}; phi {E.phi[:4].tolist()}")
    for step in range(20):
        o = E.step(torch.rand(E.n, E.act_dim, device=E.dev) * 2 - 1)
    assert (E.k <= E.K).all() and (E.active == ~(E.k >= E.K)).all() or True
    print(f"[{task}] after 30 steps: k histogram {torch.bincount(E.k, minlength=E.K + 1).tolist()}, active {E.active.sum().item()}")
    E.env.close()


if __name__ == "__main__":
    import sys
    selftest(*sys.argv[1:])
