"""Sim-to-sim check of a trained policy, using the exported policy.npz and the same numpy forward pass
the Jetson runs (policy_np.py).

- Physics at 1 ms (training used 5 ms), deterministic actions.
- 11 commands (vx, vy, wz) x 4 runs, 15 s each, nominal (foot friction 0.4) and randomized models, then nominal at fixed
  foot friction values (--friction). Also the generator alone (no policy).
- Reports forward, sideways and yaw tracking, falls, p95 servo torque, peak joint speed, closure fallbacks.

  python evaluate.py runs/trot/policy.npz
  python evaluate.py runs/trot/policy.npz --video walk.mp4     (needs MUJOCO_GL=egl or a display)
"""
import argparse

import numpy as np

import rlcfg as C
from env import CyberusEnv
from policy_np import Policy

CMDS = np.array([(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (0.10, 0.0, 0.0), (0.15, 0.0, 0.0), (-0.08, 0.0, 0.0),
                 (0.0, 0.08, 0.0), (0.0, -0.08, 0.0), (0.08, 0.04, 0.0), (0.10, 0.0, 0.3), (0.0, 0.0, 0.4),
                 (0.12, 0.0, -0.3)])


def run(pol, randomize, seconds=15.0, seed=7, threads=None, friction=None):
    env = CyberusEnv(n_envs=len(CMDS) * 4, sim_dt=C.EVAL_DT, randomize=randomize, seed=seed, nthread=threads,
                     feedback=pol.feedback if pol else C.FEEDBACK)
    env.cmd[:] = np.repeat(CMDS, 4, 0)
    if friction is not None:
        env.set_friction(friction)
    n = env.n
    vx, vy, wz, tau, qd, fb = [], [], [], [], [], []
    fell = np.zeros(n, bool)
    obs, _ = env.observe()
    for k in range(int(seconds * C.CONTROL_HZ)):
        a = pol.act(obs) if pol else np.zeros((n, 12))
        r, f, tr, info = env.step(a)
        env.cmd[:] = np.repeat(CMDS, 4, 0)
        fell |= f
        obs, _ = env.observe()
        if k * C.CONTROL_DT > 3.0:
            vx.append(info["vx"]); vy.append(info["vy"]); wz.append(info["wz"]); tau.append(info["tau_peak"])
            qd.append(info["qd_peak"]); fb.append(info["closure_fallback"].any(1))
    vx, vy, wz = np.mean(vx, 0), np.mean(vy, 0), np.mean(wz, 0)
    tau95, qdmax, fbr = np.percentile(tau, 95, 0), np.max(qd, 0), np.mean(fb, 0)
    rows = []
    for i, c in enumerate(CMDS):
        s = slice(4 * i, 4 * i + 4)
        rows.append((c, vx[s].mean(), vy[s].mean(), wz[s].mean(), fell[s].mean(), tau95[s].max(), qdmax[s].max(), fbr[s].mean()))
    return rows


def table(title, rows):
    print(title)
    print("  cmd vx  cmd vy  cmd wz |    vx      vy      wz   | falls | p95 tau | peak qd | closure fallback")
    for c, v, y, w, f, t, q, fb in rows:
        print(f"  {c[0]:+.2f}   {c[1]:+.2f}   {c[2]:+.2f}  | {v:+.3f}  {y:+.3f}  {w:+.3f}  | {f:4.2f}  |  {t:4.2f}   |  {q:4.2f}   | {fb:5.3f}")


def video(pol, path, cmd=(0.12, 0.0, 0.0), seconds=8.0):
    import mujoco
    import imageio.v2 as imageio
    env = CyberusEnv(n_envs=1, sim_dt=C.EVAL_DT, randomize=False, nthread=1, feedback=pol.feedback)
    env.cmd[:] = cmd
    m = env.models[0]
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 720)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 0.9, -20, 120
    frames = []
    obs, _ = env.observe()
    for k in range(int(seconds * C.CONTROL_HZ)):
        env.step(pol.act(obs))
        env.cmd[:] = cmd
        obs, _ = env.observe()
        for j in range(0, env.sub, max(1, env.sub // 2)):
            mujoco.mj_setState(m, d, env._st[0, j], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            mujoco.mj_forward(m, d)
            cam.lookat[:] = d.qpos[:3]
            r.update_scene(d, cam)
            frames.append(r.render())
    imageio.mimsave(path, frames, fps=2 * C.CONTROL_HZ)
    print("video", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--video")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--friction", type=float, nargs="*", default=[0.25, 0.4],
                    help="extra nominal runs at these foot friction values")
    a = ap.parse_args()
    pol = Policy(a.policy)
    print(f"physics {C.EVAL_DT * 1000:.0f} ms, {a.seconds:.0f} s per run, 4 runs per command, averages after 3 s")
    table("generator alone (no policy), nominal", run(None, False, a.seconds, threads=a.threads or None))
    table("policy, nominal", run(pol, False, a.seconds, threads=a.threads or None))
    table("policy, randomized", run(pol, True, a.seconds, threads=a.threads or None))
    for mu in a.friction:
        table(f"policy, nominal, friction {mu}", run(pol, False, a.seconds, threads=a.threads or None, friction=mu))
    if a.video:
        video(pol, a.video)
