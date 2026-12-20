"""Check every servo has room for the stand-up, trot and turns. Reads calibration.json only; nothing moves.
  python3 check_margins.py"""
import math
import config as C, kinematics as K
from gait import Trot
from joints import Joints, load_cal, NOMINAL
from robot import foot

J = Joints(load_cal())
samples = {leg: [] for leg in C.LEGS}            # (abad, th1, th2) in rad

def add_path(points):
    q = (K.TH1_CAD, K.TH2_CAD)
    for p in points:
        r = K.ik(p, q) or K.ik(p, (K.TH1_CAD, K.TH2_CAD))
        if r is None:
            raise SystemExit(f"IK failed at foot {p}")
        q = r
        yield r

# stand-up and sit: fold pose to stand pose
for t1, t2 in add_path([foot(h=C.LIE_H + (C.STAND_H - C.LIE_H) * i / 40) for i in range(41)]):
    for leg in C.LEGS:
        samples[leg].append((0.0, t1, t2))
# trot: forward, backward, in place, both turns
for vx, wz in ((C.VX_MAX, 0), (C.VX_MIN, 0), (0, 0), (C.VX_MAX, C.WZ_MAX), (C.VX_MAX, -C.WZ_MAX), (0, C.WZ_MAX)):
    g = Trot(); g.t = 1.0; g.vx, g.wz = vx, wz
    q = {leg: (K.TH1_CAD, K.TH2_CAD) for leg in C.LEGS}
    for _ in range(int(2 / C.FREQ / 0.005)):
        for leg, (dx, dz) in g.step(0.005, vx, wz).items():
            r = K.ik(foot(dx, dz), q[leg]) or K.ik(foot(dx, dz), (K.TH1_CAD, K.TH2_CAD))
            if r is None:
                raise SystemExit(f"IK failed: {leg} vx {vx} wz {wz}")
            q[leg] = r
            samples[leg].append((0.0, *r))
# ab/ad spec range
for leg in C.LEGS:
    samples[leg] += [(math.radians(a), *samples[leg][0][1:]) for a in (-20, 20)]

print(f"{'servo':>5}  {'joint':12} {'angles used (deg)':>18}  {'counts used':>12}  {'margin':>7}  status")
worst = []
for leg, ids in C.LEGS.items():
    for j, (sid, name) in enumerate(zip(ids, ("ab/ad", "arm 1", "arm 2"))):
        angs = [s[j] for s in samples[leg]]
        cnts = [J.count(sid, a) for a in angs]
        lo, hi = min(cnts), max(cnts)
        margin = min(lo, 1000 - hi) / NOMINAL                       # deg to the nearest end of 0..1000
        status = "FAIL" if margin < 0 else "LOW" if margin < 5 else "OK"
        worst.append((margin, sid))
        print(f"{sid:>5}  {leg + ' ' + name:12} {math.degrees(min(angs)):7.1f} to {math.degrees(max(angs)):6.1f}  "
              f"{lo:5.0f} to {hi:4.0f}  {margin:6.1f}°  {status}")
m, sid = min(worst)
print(f"\nsmallest margin: servo {sid}, {m:.1f} deg. "
      + ("All servos OK (5 deg or more)." if m >= 5 else "Re-seat the LOW/FAIL servos: python3 reseat.py ID"))
