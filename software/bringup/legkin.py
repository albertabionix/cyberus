"""Five-bar leg kinematics in the leg frame, vectorized with numpy. Used by the simulator and the Jetson.

Leg frame (same as the bring-up kinematics.py): origin O1 (front pitch axis), O2 50 mm behind it,
+x rearward, +y up, mm. th1 is the arm 1 angle at O1, th2 the arm 2 angle at O2, measured from +x
toward +y, so 180 deg points forward and 270 deg points down. Angles are kept in [90, 450) deg.

Links: arm 1 O1-P1, coupler P1-P0, arm 2 O2-P2, foot plate P2-P0-T (rigid). T is the foot tip
(centre of the r20 foot dome).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _wrap(th):
    """Map angles to [pi/2, 5pi/2)."""
    return np.mod(th - np.pi / 2, 2 * np.pi) + np.pi / 2


def _circles(c0, r0, c1, r1, side):
    """Intersection of circle (c0, r0) and (c1, r1) on the given side of c0->c1.
    side = sign of cross(c1 - c0, p - c0). Returns (p, ok)."""
    d = c1 - c0
    L = np.linalg.norm(d, axis=-1)
    ok = (L < r0 + r1) & (L > np.abs(r0 - r1)) & (L > 1e-9)
    Ls = np.where(ok, L, 1.0)
    a = (r0 ** 2 - r1 ** 2 + Ls ** 2) / (2 * Ls)
    h = np.sqrt(np.clip(r0 ** 2 - a ** 2, 0.0, None))
    e = d / Ls[..., None]
    n = np.stack([-e[..., 1], e[..., 0]], -1)
    p = c0 + a[..., None] * e + (side * h)[..., None] * n
    return p, ok


class Leg:
    def __init__(self, pts):
        """pts: dict O1, O2, P1, P2, P0, T as 2D leg-frame points (mm), at the CAD pose."""
        P = {k: np.asarray(v, float) for k, v in pts.items()}
        self.O1, self.O2 = P["O1"], P["O2"]
        self.a1 = np.linalg.norm(P["P1"] - P["O1"])
        self.a2 = np.linalg.norm(P["P2"] - P["O2"])
        self.c = np.linalg.norm(P["P0"] - P["P1"])
        self.f20 = np.linalg.norm(P["P0"] - P["P2"])
        self.f2T = np.linalg.norm(P["T"] - P["P2"])
        e = (P["P0"] - P["P2"]) / self.f20
        n = np.array([-e[1], e[0]])
        tT = P["T"] - P["P2"]
        self.Tu, self.Tv = tT @ e, tT @ n                     # T in the foot frame (P2, e toward P0)
        self.phiT = np.arctan2(self.Tv, self.Tu)
        # assembly branches at the CAD pose
        self.s_P0 = np.sign(_cross(P["P0"] - P["P1"], P["P2"] - P["P1"]))   # P0 side seen from P1 -> P2
        self.s_P2 = np.sign(_cross(P["T"] - P["O2"], P["P2"] - P["O2"]))
        self.s_P1 = np.sign(_cross(P["P0"] - P["O1"], P["P1"] - P["O1"]))
        self.th1_cad = float(_wrap(np.arctan2(*(P["P1"] - P["O1"])[::-1])))
        self.th2_cad = float(_wrap(np.arctan2(*(P["P2"] - P["O2"])[::-1])))
        self.cad = P

    # ---------------------------------------------------------------- forward
    def fk_points(self, th1, th2):
        th1, th2 = np.asarray(th1, float), np.asarray(th2, float)
        P1 = self.O1 + self.a1 * np.stack([np.cos(th1), np.sin(th1)], -1)
        P2 = self.O2 + self.a2 * np.stack([np.cos(th2), np.sin(th2)], -1)
        # P0: |P0 - P1| = c, |P0 - P2| = f20. side defined from P1 toward P2 with sign s_P0 on cross(P0-P1, P2-P1)
        P0, ok = _circles(P1, self.c, P2, self.f20, -self.s_P0)
        e = (P0 - P2) / self.f20
        n = np.stack([-e[..., 1], e[..., 0]], -1)
        T = P2 + self.Tu * e + self.Tv * n
        return dict(P1=P1, P2=P2, P0=P0, T=T), ok

    def fk(self, th1, th2):
        p, ok = self.fk_points(th1, th2)
        return p["T"], ok

    # ---------------------------------------------------------------- inverse
    def ik(self, T):
        """Foot tip T (..., 2) -> th1, th2, ok."""
        T = np.asarray(T, float)
        O2 = np.broadcast_to(self.O2, T.shape)
        O1 = np.broadcast_to(self.O1, T.shape)
        P2, ok2 = _circles(O2, self.a2, T, self.f2T, self.s_P2)
        d = T - P2
        ang_e = np.arctan2(d[..., 1], d[..., 0]) - self.phiT
        e = np.stack([np.cos(ang_e), np.sin(ang_e)], -1)
        P0 = P2 + self.f20 * e
        P1, ok1 = _circles(O1, self.a1, P0, self.c, self.s_P1)
        th1 = _wrap(np.arctan2(P1[..., 1] - O1[..., 1], P1[..., 0] - O1[..., 0]))
        th2 = _wrap(np.arctan2(P2[..., 1] - O2[..., 1], P2[..., 0] - O2[..., 0]))
        return th1, th2, ok1 & ok2

    # ---------------------------------------------------------------- passive joint angles (simulator)
    def passive(self, th1, th2):
        """Relative angles of the coupler (about P1, from arm 1) and foot plate (about P2, from arm 2),
        zero at the CAD pose. Positive = counter-clockwise in the leg frame."""
        p, ok = self.fk_points(th1, th2)
        cp = p["P0"] - p["P1"]
        fp = p["P0"] - p["P2"]
        cp0 = self.cad["P0"] - self.cad["P1"]
        fp0 = self.cad["P0"] - self.cad["P2"]
        g_c = np.arctan2(cp[..., 1], cp[..., 0]) - np.arctan2(cp0[1], cp0[0])
        g_f = np.arctan2(fp[..., 1], fp[..., 0]) - np.arctan2(fp0[1], fp0[0])
        qc = g_c - (np.asarray(th1) - self.th1_cad)
        qf = g_f - (np.asarray(th2) - self.th2_cad)
        wrap = lambda x: np.mod(x + np.pi, 2 * np.pi) - np.pi
        return wrap(qc), wrap(qf), ok


def load(path=os.path.join(HERE, "geometry.json")):
    """One Leg per corner. All four share one geometry in PETG Cyberus, but each is read separately."""
    g = json.load(open(path))
    return {L: Leg(v["leg_frame_mm"]) for L, v in g["legs"].items()}


if __name__ == "__main__":
    legs = load()
    L = legs["FL"]
    print(f"links a1 {L.a1:.2f}  a2 {L.a2:.2f}  coupler {L.c:.2f}  P2-P0 {L.f20:.2f}  P2-T {L.f2T:.2f} mm")
    print(f"CAD th1 {np.degrees(L.th1_cad):.2f}  th2 {np.degrees(L.th2_cad):.2f} deg")
    T, ok = L.fk(L.th1_cad, L.th2_cad)
    print("FK at CAD", np.round(T, 4), "CAD T", L.cad["T"], ok)
    th1, th2, ok = L.ik(L.cad["T"])
    print("IK of CAD T", np.degrees(th1), np.degrees(th2), ok)
    # bring-up calibration pose: th2 = 270 deg, coupler vertical -> th1 should be 129.38 deg
    def coupler_dx(t1):
        p, _ = L.fk_points(t1, np.radians(270.0))
        return float((p["P0"] - p["P1"])[0])
    lo, hi = np.radians(100), np.radians(160)
    for _ in range(60):                      # bisection on "coupler vertical"
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if coupler_dx(lo) * coupler_dx(mid) > 0 else (lo, mid)
    t1 = (lo + hi) / 2
    print(f"calibration pose: th1 {np.degrees(t1):.2f} deg (bring-up 129.38)")
    # round trip over the trot workspace
    xs, ys = np.meshgrid(np.linspace(-20, 40, 31), np.linspace(-110, -75, 36))
    Tg = np.stack([xs, ys], -1)
    a, b, ok = L.ik(Tg)
    T2, ok2 = L.fk(a, b)
    print("round trip max err mm", float(np.abs(T2 - Tg)[ok & ok2].max()), "feasible", int((ok & ok2).sum()), "/", ok.size)
