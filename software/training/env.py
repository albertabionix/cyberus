"""Batched Cyberus trot environment on mujoco.rollout, matched to the hardware control path.

Per control step (20 Hz):
  q_gen = trot generator(phase, command); q_cmd = q_gen + scale * action, clipped and checked for closure.
  The command reaches the servo after a random delay (frame transmit + controller forwarding), then the
  servo ramps its setpoint to it over MOVE_MS, as the HiWonder move command does.
  Servo: position loop with a stall-torque clamp and a back-EMF speed limit (see rlcfg.py).

Observation (actor, 23 or 35): projected gravity (3), gyro x0.25 (3), command (vx x5, vy x5, wz x2), phase sin/cos (2),
  previous action (12), [joint angles relative to the stand pose (12) if FEEDBACK].
Privileged (critic): actor obs + body velocity x2 (3), torso height (1), foot contacts (4), friction, kp scale,
  delay, torso mass scale (4), cycle-average velocity error (3).
"""
import copy
import os

import mujoco
import numpy as np
from mujoco import rollout

import rlcfg as C
import trot
from model import Model

HERE = os.path.dirname(os.path.abspath(__file__))


def quat_rotate_inv(q, v):
    """Rotate world vectors v (N,3) into the body frame of quaternions q (N,4, wxyz)."""
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    qv = np.concatenate([x, y, z], 1)
    a = v * (2.0 * w ** 2 - 1.0)
    b = np.cross(qv, v) * w * 2.0
    c = qv * np.sum(qv * v, 1, keepdims=True) * 2.0
    return a - b + c


def rot_small(rng, n, deg):
    """Random small rotations (n,3,3), each axis-angle component up to deg."""
    r = np.radians(rng.uniform(-deg, deg, (n, 3)))
    out = np.zeros((n, 3, 3))
    for i in range(n):
        th = np.linalg.norm(r[i])
        if th < 1e-12:
            out[i] = np.eye(3)
            continue
        k = r[i] / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        out[i] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    return out


class CyberusEnv:
    def __init__(self, n_envs=128, sim_dt=C.SIM_DT, randomize=True, seed=0, nthread=None, feedback=C.FEEDBACK):
        self.n, self.randomize, self.feedback = n_envs, randomize, feedback
        self.rng = np.random.default_rng(seed)
        self.M = Model()
        self.M.m.opt.timestep = sim_dt
        self.sub = int(round(C.CONTROL_DT / sim_dt))
        assert abs(self.sub * sim_dt - C.CONTROL_DT) < 1e-9, "CONTROL_DT must be a multiple of sim_dt"
        self.h = sim_dt
        self.tg = trot.Trot()
        self.q_home = self.tg.home()
        self.models = [copy.deepcopy(self.M.m) for _ in range(n_envs)]
        self.base = dict(
            mass=self.M.m.body_mass.copy(), inertia=self.M.m.body_inertia.copy(), ipos=self.M.m.body_ipos.copy(),
            gain=self.M.m.actuator_gainprm.copy(), bias=self.M.m.actuator_biasprm.copy(),
            frange=self.M.m.actuator_forcerange.copy(), damping=self.M.m.dof_damping.copy())
        nthread = nthread or max(1, min(os.cpu_count() or 1, 16))
        self.datas = [mujoco.MjData(self.M.m) for _ in range(nthread)]
        self.ro = rollout.Rollout(nthread=nthread)
        self.nq, self.nv = self.M.m.nq, self.M.m.nv
        self.init_state = self.M.state(self.M.qpos(self.q_home))
        self.state = np.tile(self.init_state, (n_envs, 1))
        nsens = self.M.m.nsensordata
        self._st = np.empty((n_envs, self.sub, self.init_state.size))
        self._se = np.empty((n_envs, self.sub, nsens))
        self.max_steps = int(C.EPISODE_S * C.CONTROL_HZ)
        self.obs_dim = 23 + (12 if feedback else 0)
        self.priv_dim = self.obs_dim + 3 + 1 + 4 + 4 + 3
        self.act_dim = 12
        z = lambda *s: np.zeros((n_envs,) + s)
        self.phase, self.cmd, self.t = z(), z(3), np.zeros(n_envs, int)
        self.mean_v = z(3)                                                # vx, vy, wz over about one gait cycle
        self.last_act, self.hist = z(12), z(3, 12)
        self.delay, self.cal, self.imu_R = z(), z(12), np.tile(np.eye(3), (n_envs, 1, 1))
        self.gyro_bias, self.fric, self.kp_s, self.mass_s = z(3), z(), z(), z()
        self.sens = np.zeros((n_envs, nsens))
        self.reset(np.arange(n_envs))

    # ------------------------------------------------------------------ randomization and reset
    def _randomize(self, i):
        R, rng, m, b = C.RAND, self.rng, self.models[i], self.base
        tb = self.M.torso
        if not self.randomize:
            self.fric[i], self.kp_s[i], self.mass_s[i] = C.NOMINAL_FRICTION, 1.0, 1.0
            self.delay[i], self.cal[i], self.imu_R[i], self.gyro_bias[i] = 0.065, 0.0, np.eye(3), 0.0
            m.geom_friction[self.M.foot_geoms, 0] = C.NOMINAL_FRICTION
            return
        mu = rng.uniform(*R["friction"])
        m.geom_friction[self.M.foot_geoms, 0] = mu
        ms = rng.uniform(*R["torso_mass_scale"])
        m.body_mass[:] = b["mass"]
        m.body_inertia[:] = b["inertia"]
        m.body_ipos[:] = b["ipos"]
        m.body_mass[tb] = b["mass"][tb] * ms
        m.body_inertia[tb] = b["inertia"][tb] * ms
        m.body_ipos[tb, :2] += rng.uniform(-1, 1, 2) * R["torso_com_mm"] / 1000.0
        legs = np.arange(m.nbody) > tb
        ls = rng.uniform(*R["leg_mass_scale"])
        m.body_mass[legs] = b["mass"][legs] * ls
        m.body_inertia[legs] = b["inertia"][legs] * ls
        ks = rng.uniform(*R["kp_scale"])
        ts = rng.uniform(*R["tau_scale"])
        w0 = rng.uniform(*R["omega0"])
        m.actuator_gainprm[:, 0] = b["gain"][:, 0] * ks
        m.actuator_biasprm[:, 1] = b["bias"][:, 1] * ks
        m.actuator_forcerange[:] = b["frange"] * ts
        da = self.M.dadr
        m.dof_damping[da] = np.abs(m.actuator_forcerange[:, 1]) / w0
        m.dof_armature[da] = rng.uniform(*R["armature"])
        m.dof_frictionloss[da] = rng.uniform(*R["frictionloss"])
        self.fric[i], self.kp_s[i], self.mass_s[i] = mu, ks, ms
        self.delay[i] = rng.uniform(*R["delay_s"])
        self.cal[i] = np.radians(rng.uniform(-1, 1, 12) * R["cal_offset_deg"])
        self.imu_R[i] = rot_small(rng, 1, R["imu_tilt_deg"])[0]
        self.gyro_bias[i] = rng.uniform(-1, 1, 3) * R["gyro_bias"]

    def set_friction(self, mu):
        """Fix the foot friction of every env (evaluation)."""
        for i, m in enumerate(self.models):
            m.geom_friction[self.M.foot_geoms, 0] = mu
            self.fric[i] = mu

    def _new_cmd(self, idx):
        k = len(idx)
        c = np.stack([self.rng.uniform(*C.VX_RANGE, k), self.rng.uniform(-C.VY_MAX, C.VY_MAX, k),
                      self.rng.uniform(-C.WZ_MAX, C.WZ_MAX, k)], 1)
        # 10 % stepping in place, 45 % one direction only, 45 % any mix
        keep = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
        self.cmd[idx] = self.tg.limit(c * keep[self.rng.choice(5, k, p=[0.10, 0.15, 0.15, 0.15, 0.45])])

    def reset(self, idx):
        idx = np.atleast_1d(idx)
        for i in idx:
            self._randomize(i)
        self.state[idx] = self.init_state
        self.phase[idx] = 0.0
        self.t[idx] = 0
        self.last_act[idx] = 0.0
        self.mean_v[idx] = 0.0
        u0 = self.M.ctrl(self.q_home)
        self.hist[idx] = u0[None, None, :] + self.cal[idx][:, None, :]
        self._new_cmd(idx)
        self.sens[idx] = 0.0
        # one zero-length look at the sensors so the first observation is valid
        d = self.datas[0]
        for i in idx:
            mujoco.mj_setState(self.models[i], d, self.state[i], mujoco.mjtState.mjSTATE_FULLPHYSICS)
            d.ctrl[:] = self.hist[i, -1]
            mujoco.mj_forward(self.models[i], d)
            self.sens[i] = d.sensordata

    # ------------------------------------------------------------------ observations
    def _obs(self):
        s, n, rng = self.sens, self.n, self.rng
        quat = s[:, self.M.s["quat"]]
        g = quat_rotate_inv(quat, np.tile([0.0, 0.0, -1.0], (n, 1)))
        g = np.einsum("nij,nj->ni", self.imu_R, g)
        gyro = s[:, self.M.s["gyro"]] + self.gyro_bias
        ph = 2 * np.pi * self.phase
        parts = [g, gyro * 0.25, self.cmd * [5.0, 5.0, 2.0], np.stack([np.sin(ph), np.cos(ph)], 1), self.last_act]
        noise = [C.OBS_NOISE["gravity"]] * 3 + [C.OBS_NOISE["gyro"] * 0.25] * 3 + [0.0] * 17
        if self.feedback:
            q_read = s[:, self.M.s["q"]] - self.cal                      # what the servos report
            parts.append(q_read - self.M.ctrl(self.q_home))
            noise += [C.OBS_NOISE["qpos"]] * 12
        obs = np.concatenate(parts, 1)
        if self.randomize:
            obs = obs + rng.normal(0, 1, obs.shape) * np.asarray(noise)
        vel = s[:, self.M.s["vel"]]
        priv = np.concatenate([obs, vel * 2.0, s[:, self.M.s["pos"]][:, 2:3] * 5.0,
                               (s[:, self.M.s["touch"]] > 0.5).astype(float),
                               np.stack([self.fric, self.kp_s, self.delay * 10.0, self.mass_s], 1),
                               (self.mean_v - self.cmd) * [10.0, 10.0, 3.0]], 1)
        return obs.astype(np.float32), priv.astype(np.float32)

    def observe(self):
        return self._obs()

    # ------------------------------------------------------------------ step
    def setpoints(self, u_new):
        """Servo setpoints over the substeps (n, sub, 12) from the last four commands."""
        r = (np.arange(self.sub) + 1) * self.h                            # end of each substep
        T = C.MOVE_MS / 1000.0
        u3, u2, u1 = self.hist[:, 0], self.hist[:, 1], self.hist[:, 2]
        out = np.repeat(u3[:, None, :], self.sub, 1)
        for u_prev, u_i, t_rel in ((u3, u2, -2 * C.CONTROL_DT), (u2, u1, -C.CONTROL_DT), (u1, u_new, 0.0)):
            w = np.clip((r[None, :] - t_rel - self.delay[:, None]) / T, 0.0, 1.0)
            out = out + w[..., None] * (u_i - u_prev)[:, None, :]
        return out

    def step(self, action, q_override=None):
        """q_override (n, 12): absolute joint targets from outside (deployment check); action is then only
        used for the action-rate terms."""
        n, rng = self.n, self.rng
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        q_gen = self.tg.joints(self.phase, self.cmd)
        q_cmd, ok = self.tg.safe(q_gen + a * C.ACTION_SCALE, q_gen)
        if q_override is not None:
            q_cmd = np.asarray(q_override, float).reshape(n, 12)
        u_new = self.M.ctrl(q_cmd) + self.cal
        ctrl = self.setpoints(u_new)
        if self.randomize:
            kick = rng.random(n) < C.CONTROL_DT / C.RAND["push_interval_s"]
            if kick.any():
                k = np.where(kick)[0]
                self.state[k, 1 + self.nq:1 + self.nq + 2] += rng.uniform(-1, 1, (len(k), 2)) * C.RAND["push_mps"]
        self.ro.rollout(self.models, self.datas, self.state, ctrl, nstep=self.sub,
                        state=self._st, sensordata=self._se, skip_checks=True)
        self.state[:] = self._st[:, -1]
        self.sens[:] = self._se[:, -1]
        self.hist = np.concatenate([self.hist[:, 1:], u_new[:, None, :]], 1)
        self.phase = np.mod(self.phase + C.FREQ * C.CONTROL_DT, 1.0)
        self.t += 1

        S, se = self.M.s, self._se
        quat = self.sens[:, S["quat"]]
        g = quat_rotate_inv(quat, np.tile([0.0, 0.0, -1.0], (n, 1)))
        v = se[:, :, S["vel"]].mean(1)
        w = se[:, :, S["gyro"]].mean(1)
        tau2 = (se[:, :, S["tau"]] ** 2).sum(2).mean(1)
        over = np.clip(np.abs(se[:, :, S["qd"]]) - C.REWARD["overspeed_at"], 0, None).max(1)
        h = self.sens[:, S["pos"][2]]
        Rw = C.REWARD
        r_vx = np.exp(-((self.cmd[:, 0] - v[:, 0]) ** 2 + (self.cmd[:, 1] - v[:, 1]) ** 2) / Rw["vx_sigma2"])
        r_wz = np.exp(-(self.cmd[:, 2] - w[:, 2]) ** 2 / Rw["wz_sigma2"])
        self.mean_v += Rw["mean_alpha"] * (np.stack([v[:, 0], v[:, 1], w[:, 2]], 1) - self.mean_v)
        e = self.mean_v - self.cmd
        r_mean = (Rw["mean_v"] * np.exp(-(e[:, :2] ** 2).sum(1) / Rw["mean_v_sigma2"])
                  + Rw["mean_wz"] * np.exp(-e[:, 2] ** 2 / Rw["mean_wz_sigma2"]))
        da = a - self.last_act
        rew = (r_mean + Rw["vx"] * r_vx + Rw["wz"] * r_wz + Rw["vz"] * v[:, 2] ** 2 + Rw["rp_rate"] * (w[:, :2] ** 2).sum(1)
               + Rw["tilt"] * (g[:, :2] ** 2).sum(1) + Rw["action_rate"] * (da ** 2).sum(1)
               + Rw["action"] * (a ** 2).sum(1) + Rw["torque"] * tau2 + Rw["overspeed"] * (over ** 2).sum(1))
        fell = (np.linalg.norm(g[:, :2], axis=1) > C.FALL_TILT) | (h < C.FALL_HEIGHT) | ~np.isfinite(self.state).all(1)
        rew = np.where(fell, Rw["fall"], rew) * C.CONTROL_DT
        trunc = self.t >= self.max_steps
        self.last_act = a
        info = dict(vx=v[:, 0], vy=v[:, 1], wz=w[:, 2], tau_peak=np.abs(se[:, :, S["tau"]]).max((1, 2)),
                    qd_peak=np.abs(se[:, :, S["qd"]]).max((1, 2)), closure_fallback=~ok,
                    r_vx=r_vx, r_wz=r_wz)
        # command resampling
        res = (self.t % int(C.CMD_RESAMPLE_S * C.CONTROL_HZ) == 0) & ~trunc
        if res.any():
            self._new_cmd(np.where(res)[0])
        done = fell | trunc
        if done.any():
            self.reset(np.where(done)[0])
        return rew.astype(np.float32), fell, trunc, info
