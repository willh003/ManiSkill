"""Shared interface of the discrete-goal "search" envs (RollBallSearch-v1, PickClutterYCBSearch-v1, PushTSearch-v1).

Each env has N_TARGETS candidate targets and one hidden true target per episode. The policy's state obs contains no
information about which candidate is the true one (it does see where all candidates are). The multi-attempt wrapper
(examples/baselines/icl/attempt_env.py) restores the exact episode start state between attempts via reset options:

  options["env_idx"]     sub-envs to reset
  options["target"]      (b,) long true target per reset env (default uniform)
  options["start"]       (b, START_DIM) start parameters (object poses + robot qpos noise); default: sampled
  options["start_mask"]  (b,) bool: use options["start"] where True, sample a fresh start where False

After a reset, `self.start_params[env_idx]` holds the start that was used (so the wrapper can store and replay it).

Per-step interface used by the wrapper:
  attempt_outcome(info) -> dict(hit (n,) long in [-1, N), success (n,) bool, miss (n,) bool)
      hit: candidate reached this step (-1 none); success = hit == target; miss: the attempt is over without reaching
      any candidate (e.g. the ball stopped) -> treated like a timeout.
  target_xy() -> (n, N, 2) candidate positions (feedback frame for unit-vector feedback)
  privileged_obs() -> (n, d) true-target info for an asymmetric critic / privileged expert
  potential() -> (n,) shaping potential in [0, 1] towards the true target (Markov in the sim state)
  set_precision(f): f in [0, 1], 0 = easiest curriculum setting, 1 = final task
"""
import torch


class SearchMixin:
    N_TARGETS: int
    START_DIM: int

    def _alloc_search(self):
        if not hasattr(self, "start_params"):
            self.start_params = torch.zeros(self.num_envs, self.START_DIM, device=self.device)
            self.target = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def sample_start(self, b: int) -> torch.Tensor:
        raise NotImplementedError

    def _search_reset(self, env_idx: torch.Tensor, options: dict):
        """Resolves (start, target) for the reset envs and stores them. Returns (start (b, P), target (b,))."""
        self._alloc_search()
        options = options or {}
        b = len(env_idx)

        def pick(v):
            v = torch.as_tensor(v, device=self.device)
            return v[env_idx] if (len(v) == self.num_envs and b != self.num_envs) else v

        start = self.sample_start(b)
        if options.get("start") is not None:
            given = pick(options["start"]).float()
            mask = options.get("start_mask")
            mask = torch.ones(b, dtype=torch.bool, device=self.device) if mask is None else pick(mask).bool()
            start = torch.where(mask[:, None], given, start)
        target = options.get("target")
        target = torch.randint(0, self.N_TARGETS, (b,), device=self.device) if target is None else pick(target).long()
        self.start_params[env_idx] = start
        self.target[env_idx] = target
        return start, target

    def target_onehot(self):
        return torch.nn.functional.one_hot(self.target, self.N_TARGETS).float()
