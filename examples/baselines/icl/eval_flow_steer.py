"""Flow steerability diagnostic: groups of 16 envs share start state AND dynamics; reports random-w lift rate,
any-of-16 lift, and target coverage (fraction of objects some w lifts). Prints per flow x dyn set."""
import sys, torch
sys.path.insert(0, __import__("os").path.dirname(__file__))
from attempt_env import MultiAttemptEnv
from flow_policy import load_flow
from train_flow_clutter import ChunkRunner
from ppo_clutter import LOG_ROOT
G = 16
E = MultiAttemptEnv("clutter", 2048, 1, "sparse", 75, 0.97, seed=7, cue_shape=(1, 1, 1), success_bit=True, dyn="nominal")
E.continue_on_success = True
n, dev, N = E.n, E.dev, E.N
def run(flow):
    tgt = torch.randint(0, N, (n,), device=dev)
    E.begin(torch.arange(n, device=dev), torch.zeros(n, *E.cue.shape[1:], device=dev), tgt)
    lead = (torch.arange(n, device=dev) // G) * G
    E.env.start_params[:] = E.env.start_params[lead].clone()
    E._reset_envs(torch.arange(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev))
    a = torch.arange(n, device=dev)
    E.set_dyn(a, E.dyn_d[lead].clone(), E.dyn_g[lead].clone(), E.dyn_L[lead].clone())
    E.obj_off[:] = E.obj_off[lead].clone(); E.dyn_sig[:] = E.dyn_sig[lead].clone()
    E.obs = E._perceive(E.obs_true)
    R = ChunkRunner(n, flow.H, flow.act_dim, dev)
    hit = torch.full((n,), -2, dtype=torch.long, device=dev)
    for _ in range(E.T_att + 1):
        live = E.active.clone()
        ni = R.need(E.t).nonzero().squeeze(1)
        ch = flow.sample(E.obs[ni], E.t_frac()[ni]) if len(ni) else None
        o = E.step(R.act(ni, ch))
        hit = torch.where(live & o["ended"], o["hit"], hit)
        if not E.active.any(): break
    h = hit.view(-1, G)
    lift = (h >= 0).float()
    cov = torch.stack([(h == k).any(1) for k in range(N)], 1).float().mean()
    return lift.mean().item(), lift.max(1).values.mean().item(), cov.item()
for fl in ["dsrl-flow-nolip-clutter-s0", "dsrl-flow-dyn-s0", "dsrl-flow-nolip-clutter-s1", "dsrl-flow-dyn-s1"]:
    f = load_flow(str(LOG_ROOT / "runs" / fl / "checkpoints" / "final.pt"), dev)
    for ds in ["nominal", "train", "interp", "extrap_d_hi", "extrap_L3", "extrap_obj"]:
        E.set_dyn_set(ds, seed=0); torch.manual_seed(0)
        l, any_, cov = run(f)
        print(f"{fl:28s} {ds:12s} lift {l:.3f}  any-of-16 {any_:.3f}  target-coverage {cov:.3f}", flush=True)
