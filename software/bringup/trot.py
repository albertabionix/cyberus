"""Diagonal trot generator -> joint targets. Shared by the simulator and the Jetson runner.

Same gait as the bring-up gait.py: pairs FL+RR (phase 0) and FR+RL (phase 0.5), duty 0.5. Stance: the
foot moves from +S/2 to -S/2 on the ground. Swing: cosine back, half-sine lift. Stride per leg
S = 1000 * v_leg * duty / f, where v_leg is the ground speed of that foot for a body moving at (vx, vy, wz):
  forward   vx - wz * y_foot        pitch motors
  sideways  vy + wz * x_foot        ab/ad motors, with the leg length adjusted to keep the foot height
A command that needs a longer stride than the leg allows is scaled down as a whole (limit), so its
direction is kept.

Joint vector order (12): FL, FR, RL, RR, each (ab/ad, th1, th2). Angles in rad; ab/ad + = foot outward.
"""
import json
import os

import numpy as np

import rlcfg as C
import legkin

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE_OFF = np.array([0.0, 0.5, 0.5, 0.0])        # FL, FR, RL, RR
OUT = np.array([1.0, -1.0, 1.0, -1.0])            # body y direction of "foot outward": left +, right -


class Trot:
    def __init__(self, geometry=os.path.join(HERE, "geometry.json")):
        self.legs = legkin.load(geometry)
        g = json.load(open(geometry))
        P = np.array([g["legs"][L]["T"] for L in C.LEGS]) * 1000.0
        self.px, self.py = P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()   # foot positions about the centre, mm
        self.track = float(np.abs(self.py).mean() * 2)
        fl = g["legs"]["FL"]
        self.off = 1000.0 * (fl["T"][1] - fl["abad_point"][1])                  # foot outboard of the ab/ad axis, mm
        self.drop = 1000.0 * (fl["abad_point"][2] - fl["O1"][2])                # ab/ad axis above the pitch axis, mm
        self.leg = self.legs["FL"]  # all four legs share one linkage geometry
        for L in C.LEGS:
            assert np.allclose(self.legs[L].cad["T"], self.leg.cad["T"], atol=0.05), L

    def strides(self, cmd):
        """cmd (N, 3) vx, vy, wz -> forward and sideways stride per leg, mm, each (N, 4)."""
        cmd = np.atleast_2d(np.asarray(cmd, float))
        k = C.DUTY / C.FREQ
        return (k * (1000.0 * cmd[:, :1] - cmd[:, 2:] * self.py), k * (1000.0 * cmd[:, 1:2] + cmd[:, 2:] * self.px))

    def limit(self, cmd):
        """Scale each command so that no foot needs more than its largest stride."""
        cmd = np.atleast_2d(np.asarray(cmd, float))
        sx, sy = self.strides(cmd)
        over = np.maximum(np.abs(sx).max(1) / C.STRIDE_MAX, np.abs(sy).max(1) / C.LAT_MAX)
        return cmd / np.maximum(over, 1.0)[:, None]

    def feet(self, phase, cmd):
        """phase (N,) in [0,1), cmd (N, 3) -> foot tips in the leg frame (N, 4, 2), mm, and ab/ad (N, 4), rad."""
        phase = np.atleast_1d(np.asarray(phase, float))
        S, Sy = self.strides(self.limit(cmd))
        p = np.mod(phase[:, None] + PHASE_OFF[None, :], 1.0)
        st = p < C.DUTY
        s = np.clip((p - C.DUTY) / (1 - C.DUTY), 0, 1)
        u = np.where(st, 0.5 - p / C.DUTY, -np.cos(np.pi * s) / 2)     # +0.5 at touchdown to -0.5 at lift-off
        dx = S * u
        dz = np.where(st, 0.0, C.LIFT * np.sin(np.pi * s))
        # sideways: swing the leg about the ab/ad axis, and change its length to keep the foot height
        y = self.off + OUT * Sy * u
        H = C.STAND_H + self.drop - dz
        D = np.sqrt(y ** 2 + H ** 2 - self.off ** 2)
        ab = np.arctan2(y, H) - np.arctan2(self.off, D)
        return np.stack([C.X0 - dx, -(D - self.drop)], -1), ab

    def joints(self, phase, cmd):
        """-> q (N, 12) joint targets (ab/ad, th1, th2 per leg), rad."""
        T, ab = self.feet(phase, cmd)
        th1, th2, ok = self.leg.ik(T)
        if not ok.all():
            raise ValueError("gait foot target outside the linkage workspace")
        q = np.zeros(T.shape[:1] + (4, 3))
        q[..., 0], q[..., 1], q[..., 2] = ab, th1, th2
        return q.reshape(-1, 12)

    def home(self):
        """Standing pose (feet at the neutral point), (12,)."""
        th1, th2, ok = self.leg.ik(np.array([[C.X0, -C.STAND_H]]))
        q = np.zeros((4, 3))
        q[:, 1], q[:, 2] = th1[0], th2[0]
        return q.reshape(12)

    def safe(self, q_cmd, q_gen):
        """Clip to the joint limits, and fall back to the generator for any leg whose linkage
        cannot close at the commanded angles. q (N, 12)."""
        q = np.array(q_cmd, float).reshape(-1, 4, 3)
        g = np.asarray(q_gen, float).reshape(-1, 4, 3)
        q[..., 0] = np.clip(q[..., 0], *C.ABAD_LIM)
        q[..., 1:] = np.clip(q[..., 1:], *C.PITCH_LIM)
        _, ok = self.leg.fk(q[..., 1], q[..., 2])
        q = np.where(ok[..., None], q, g)
        return q.reshape(-1, 12), ok


if __name__ == "__main__":
    tg = Trot()
    print(f"track {tg.track:.1f} mm")
    ph = np.linspace(0, 1, 200, endpoint=False)
    for cmd in ((0.15, 0, 0), (-0.08, 0, 0), (0, 0.08, 0), (0, 0, 0.4), (0.1, 0.05, 0.2), (0.15, 0.08, 0.4)):
        q = tg.joints(ph, np.tile(cmd, (len(ph), 1)))
        qd = np.abs(np.diff(np.concatenate([q, q[:1]]), axis=0)) * C.FREQ * len(ph)
        print(f"{cmd} -> {np.round(tg.limit(cmd)[0], 3)}: ab/ad {np.degrees(q[:, ::3].min()):.1f} to "
              f"{np.degrees(q[:, ::3].max()):.1f} deg, peak speed ab/ad {qd[:, ::3].max():.2f}, "
              f"pitch {np.delete(qd, np.s_[::3], 1).max():.2f} rad/s")
