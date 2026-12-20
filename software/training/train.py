"""PPO for the Cyberus trot residual policy (PyTorch, CPU).

  python train.py                          default run, about 3 M control steps
  python train.py --steps 6e6 --threads 8  longer run on more cores
  python train.py --resume                 continue from runs/<name>/ckpt.pt
  python train.py --feedback               policy that also observes joint angles (direct-bus option)

Writes runs/<name>/: ckpt.pt, log.csv, policy.npz (the file the Jetson loads).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import rlcfg as C
from env import CyberusEnv

HERE = os.path.dirname(os.path.abspath(__file__))


class RunningNorm:
    def __init__(self, n):
        self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5, 5).astype(np.float32)


def mlp(sizes, out_gain=1.0):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        nn.init.orthogonal_(lin.weight, np.sqrt(2) if i < len(sizes) - 2 else out_gain)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


SWAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])     # FL<->FR, RL<->RR (ab/ad + = outward on both sides)


def mirror_obs(o):
    """The same situation seen in a left-right mirror. The trot pairs swap, so the phase moves half a cycle."""
    s = np.array([1, -1, 1, -1, 1, -1, 1, -1, -1, -1, -1], np.float32)   # gravity, gyro, vx vy wz, sin cos
    out = [o[:, :11] * s, o[:, 11:23][:, SWAP]]
    if o.shape[1] > 23:
        out.append(o[:, 23:35][:, SWAP])
    return np.concatenate(out, 1)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, priv_dim, act_dim):
        super().__init__()
        P = C.PPO
        self.actor = mlp([obs_dim, *P["actor"], act_dim], out_gain=0.01)
        self.critic = mlp([priv_dim, *P["critic"], 1], out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(P["init_std"]))))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())


def export(ac, on, path, feedback):
    exp = {"obs_mean": on.mean.astype(np.float32), "obs_var": on.var.astype(np.float32),
           "action_scale": np.asarray(C.ACTION_SCALE, np.float32)}
    lin = [m for m in ac.actor if isinstance(m, nn.Linear)]
    for i, l in enumerate(lin):
        exp[f"W{i}"] = l.weight.detach().numpy().T.astype(np.float32)
        exp[f"b{i}"] = l.bias.detach().numpy().astype(np.float32)
    meta = dict(n_layers=len(lin), activation="elu", feedback=bool(feedback), control_hz=C.CONTROL_HZ,
                move_ms=C.MOVE_MS, freq=C.FREQ, duty=C.DUTY, lift=C.LIFT, stride_max=C.STRIDE_MAX,
                x0=C.X0, stand_h=C.STAND_H, vx_range=list(C.VX_RANGE), vy_max=C.VY_MAX, wz_max=C.WZ_MAX,
                obs=["gravity_b(3)", "gyro*0.25(3)", "vx*5", "vy*5", "wz*2", "sin(2pi phase)", "cos(2pi phase)",
                     "last_action(12)"] + (["q - q_home(12)"] if feedback else []),
                joint_order="FL FR RL RR x (abad, th1, th2)", created=time.strftime("%Y-%m-%d %H:%M"))
    exp["meta"] = np.array(json.dumps(meta))
    np.savez(path, **exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=float, default=3e6, help="control steps (all envs)")
    ap.add_argument("--envs", type=int, default=C.PPO["n_envs"])
    ap.add_argument("--threads", type=int, default=0, help="MuJoCo threads (0 = all cores)")
    ap.add_argument("--name", default="trot")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--feedback", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = os.path.join(HERE, "runs", args.name)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    P = C.PPO
    env = CyberusEnv(n_envs=args.envs, seed=args.seed, nthread=args.threads or None,
                     feedback=args.feedback or C.FEEDBACK)
    ac = ActorCritic(env.obs_dim, env.priv_dim, env.act_dim)
    opt = torch.optim.Adam(ac.parameters(), lr=P["lr"])
    on, pn = RunningNorm(env.obs_dim), RunningNorm(env.priv_dim)
    lr, it, steps = P["lr"], 0, 0
    ck = os.path.join(out, "ckpt.pt")
    if args.resume and os.path.exists(ck):
        s = torch.load(ck, weights_only=False)
        ac.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        on.__dict__.update(s["on"]); pn.__dict__.update(s["pn"])
        lr, it, steps = s["lr"], s["it"], s["steps"]
        print(f"resumed at iteration {it}, {steps / 1e6:.2f} M steps")

    N, T = args.envs, P["n_steps"]
    obs, priv = env.observe()
    log_f = open(os.path.join(out, "log.csv"), "a", newline="")
    log = csv.writer(log_f)
    if it == 0:
        log.writerow(["iter", "steps", "wall_s", "reward", "ep_len", "falls_per_1k", "vx_track", "wz_track",
                      "tau_peak", "qd_peak", "kl", "lr", "std"])
    ep_ret, ep_len, done_ret, done_len = np.zeros(N), np.zeros(N), [], []
    t0 = time.time()
    while steps < args.steps:
        B = dict(o=np.zeros((T, N, env.obs_dim), np.float32), om=np.zeros((T, N, env.obs_dim), np.float32), p=np.zeros((T, N, env.priv_dim), np.float32),
                 a=np.zeros((T, N, 12), np.float32), lp=np.zeros((T, N), np.float32),
                 r=np.zeros((T, N), np.float32), d=np.zeros((T, N), np.float32), v=np.zeros((T + 1, N), np.float32))
        st = dict(falls=0, rvx=[], rwz=[], tau=[], qd=[])
        on.update(obs); pn.update(priv)
        for k in range(T):
            o, p = on(obs), pn(priv)
            with torch.no_grad():
                dist = ac.dist(torch.from_numpy(o))
                a = dist.sample()
                lp = dist.log_prob(a).sum(-1)
                v = ac.critic(torch.from_numpy(p)).squeeze(-1)
            B["om"][k] = on(mirror_obs(obs))
            r, fell, trunc, info = env.step(a.numpy())
            B["o"][k], B["p"][k], B["a"][k], B["lp"][k], B["v"][k] = o, p, a.numpy(), lp.numpy(), v.numpy()
            B["r"][k], B["d"][k] = r, fell.astype(np.float32)
            ep_ret += r; ep_len += 1
            for i in np.where(fell | trunc)[0]:
                done_ret.append(ep_ret[i]); done_len.append(ep_len[i])
                ep_ret[i] = ep_len[i] = 0
            st["falls"] += int(fell.sum())
            st["rvx"].append(info["r_vx"].mean()); st["rwz"].append(info["r_wz"].mean())
            st["tau"].append(np.percentile(info["tau_peak"], 95)); st["qd"].append(np.percentile(info["qd_peak"], 95))
            obs, priv = env.observe()
        with torch.no_grad():
            B["v"][T] = ac.critic(torch.from_numpy(pn(priv))).squeeze(-1).numpy()
        # GAE. Truncation is treated as non-terminal (bootstraps from the reset state, a small bias).
        adv = np.zeros((T, N), np.float32)
        g = np.zeros(N, np.float32)
        for k in reversed(range(T)):
            nd = 1.0 - B["d"][k]
            delta = B["r"][k] + P["gamma"] * B["v"][k + 1] * nd - B["v"][k]
            g = delta + P["gamma"] * P["lam"] * nd * g
            adv[k] = g
        ret = adv + B["v"][:T]
        flat = lambda x: torch.from_numpy(x.reshape(T * N, *x.shape[2:]))
        o_, om_, p_, a_, lp_, adv_, ret_ = map(flat, (B["o"], B["om"], B["p"], B["a"], B["lp"], adv, ret))
        adv_ = (adv_ - adv_.mean()) / (adv_.std() + 1e-8)
        mb = T * N // P["minibatches"]
        kls = []
        for _ in range(P["epochs"]):
            perm = torch.randperm(T * N)
            for j in range(P["minibatches"]):
                ix = perm[j * mb:(j + 1) * mb]
                dist = ac.dist(o_[ix])
                lp_new = dist.log_prob(a_[ix]).sum(-1)
                ratio = (lp_new - lp_[ix]).exp()
                l_pi = -torch.min(ratio * adv_[ix], ratio.clamp(1 - P["clip"], 1 + P["clip"]) * adv_[ix]).mean()
                l_v = ((ac.critic(p_[ix]).squeeze(-1) - ret_[ix]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                l_mir = ((ac.actor(om_[ix]) - dist.mean[:, SWAP].detach()) ** 2).sum(-1).mean()
                loss = l_pi + P["value_coef"] * l_v - P["entropy"] * ent + P["mirror"] * l_mir
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), P["max_grad_norm"])
                opt.step()
                with torch.no_grad():
                    kls.append(float((lp_[ix] - lp_new).mean()))
            kl = float(np.mean(kls[-P["minibatches"]:]))
            if kl > 2 * P["kl_target"]:
                lr = max(1e-5, lr / 1.5)
            elif kl < P["kl_target"] / 2:
                lr = min(1e-3, lr * 1.5)
            for gp in opt.param_groups:
                gp["lr"] = lr
        it += 1
        steps += T * N
        if done_ret:
            rr, ll = float(np.mean(done_ret[-200:])), float(np.mean(done_len[-200:]))
        else:
            rr, ll = float("nan"), float("nan")
        row = [it, steps, round(time.time() - t0, 1), round(rr, 3), round(ll, 1),
               round(1000 * st["falls"] / (T * N), 2), round(float(np.mean(st["rvx"])), 3),
               round(float(np.mean(st["rwz"])), 3), round(float(np.mean(st["tau"])), 2),
               round(float(np.mean(st["qd"])), 2), round(kl, 4), f"{lr:.1e}", round(float(ac.log_std.detach().exp().mean()), 3)]
        log.writerow(row)
        log_f.flush()
        if it % 10 == 0 or steps >= args.steps:
            print(f"it {it:4d}  {steps / 1e6:5.2f} M  {time.time() - t0:6.0f} s  ret {rr:7.3f}  len {ll:5.0f}  "
                  f"falls/1k {row[5]:5.2f}  vx {row[6]:.3f}  wz {row[7]:.3f}  tau95 {row[8]:.2f}  "
                  f"qd95 {row[9]:.2f}  std {row[12]:.3f}", flush=True)
            torch.save(dict(model=ac.state_dict(), opt=opt.state_dict(), on=dict(on.__dict__),
                            pn=dict(pn.__dict__), lr=lr, it=it, steps=steps), ck)
            export(ac, on, os.path.join(out, "policy.npz"), env.feedback)
    print(f"done: {steps / 1e6:.2f} M steps in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
