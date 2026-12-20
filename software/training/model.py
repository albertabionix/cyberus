"""Load cyberus.xml and convert between the 12 servo-joint angles and MuJoCo qpos.

Servo-joint vector q (12): FL, FR, RL, RR, each (ab/ad, th1, th2), absolute angles in rad (th as in
the leg frame, ab/ad + = foot outward). MuJoCo pitch joints hold th - th_cad.
"""
import json
import os

import mujoco
import numpy as np

import rlcfg as C
import legkin

HERE = os.path.dirname(os.path.abspath(__file__))


class Model:
    def __init__(self, xml=os.path.join(HERE, "cyberus.xml"), geometry=os.path.join(HERE, "geometry.json")):
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.legs = legkin.load(geometry)
        m = self.m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qadr = np.array([m.jnt_qposadr[jid(f"{L.lower()}_{j}")] for L in C.LEGS for j in ("abad", "th1", "th2")])
        self.dadr = np.array([m.jnt_dofadr[jid(f"{L.lower()}_{j}")] for L in C.LEGS for j in ("abad", "th1", "th2")])
        self.padr = np.array([[m.jnt_qposadr[jid(f"{L.lower()}_{j}")] for j in ("cpl", "ft")] for L in C.LEGS])
        self.offset = np.array([[0.0, self.legs[L].th1_cad, self.legs[L].th2_cad] for L in C.LEGS]).reshape(12)
        sid = lambda n: m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)]
        names = [f"{L.lower()}_{j}" for L in C.LEGS for j in ("abad", "th1", "th2")]
        self.s = dict(gyro=sid("gyro") + np.arange(3), accel=sid("accel") + np.arange(3),
                      quat=sid("quat") + np.arange(4), vel=sid("vel") + np.arange(3), pos=sid("pos") + np.arange(3),
                      q=np.array([sid(f"{n}_q") for n in names]), qd=np.array([sid(f"{n}_qd") for n in names]),
                      tau=np.array([sid(f"{n}_tau") for n in names]),
                      touch=np.array([sid(f"{L.lower()}_touch") for L in C.LEGS]))
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.foot_geoms = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{L.lower()}_foot") for L in C.LEGS])

    def ctrl(self, q):
        """Servo-joint angles (..., 12) -> actuator controls (MuJoCo joint coordinates)."""
        return np.asarray(q) - self.offset

    def qpos(self, q, z=None, quat=(1, 0, 0, 0)):
        """Full qpos for servo-joint angles q (12,), with closed loops and the feet on the floor."""
        m = self.m
        qp = m.qpos0.copy()
        qp[self.qadr] = self.ctrl(q)
        for i, L in enumerate(C.LEGS):
            qc, qf, ok = self.legs[L].passive(q[3 * i + 1], q[3 * i + 2])
            if not ok:
                raise ValueError(f"{L}: linkage cannot close")
            qp[self.padr[i]] = [qc, qf]
        qp[3:7] = quat
        d = mujoco.MjData(m)
        d.qpos[:] = qp
        mujoco.mj_kinematics(m, d)
        if z is None:
            low = min(d.geom_xpos[g][2] - C.FOOT_RADIUS for g in self.foot_geoms)
            qp[2] -= low - 0.0005
        else:
            qp[2] = z
        return qp

    def state(self, qpos):
        """mjSTATE_FULLPHYSICS vector for a qpos at rest."""
        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        d.ctrl[:] = qpos[self.qadr]
        mujoco.mj_forward(self.m, d)
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        s = np.empty(mujoco.mj_stateSize(self.m, spec))
        mujoco.mj_getState(self.m, d, s, spec)
        return s

    def loop_gap(self, d):
        """Largest five-bar closure error, m."""
        return float(np.max(np.abs(d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]))) \
            if np.any(d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) else 0.0


if __name__ == "__main__":
    import trot
    M = Model()
    m = M.m
    tg = trot.Trot()
    q0 = tg.home()
    d = mujoco.MjData(m)
    d.qpos[:] = M.qpos(q0)
    d.ctrl[:] = M.ctrl(q0)
    mujoco.mj_forward(m, d)
    print(f"mass {sum(m.body_mass):.3f} kg  torso height {d.qpos[2] * 1000:.1f} mm  loop gap {M.loop_gap(d) * 1000:.4f} mm")
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    s = d.sensordata
    fz = []
    for g in M.foot_geoms:
        f = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if g in (c.geom1, c.geom2):
                fr = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, fr)
                f += fr[0]
        fz.append(f)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2), -1, 1)))
    print(f"after 3 s: height {d.qpos[2] * 1000:.1f} mm, tilt {tilt:.2f} deg, loop gap {M.loop_gap(d) * 1000:.4f} mm")
    print("foot normal forces N", np.round(fz, 2), "sum", round(sum(fz), 2), "weight", round(sum(m.body_mass) * 9.81, 2))
    print("servo torques N m", np.round(s[M.s['tau']], 3))
