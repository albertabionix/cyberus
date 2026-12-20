"""Can this robot's calibration reach every angle that walking in any direction and the poses can ask for?

  python3 check_reach.py      no motors are used. Run it after every calibration.
"""
import math
import sys

import numpy as np

import config as BC
import poses as P
import rlcfg as C
import trot
from joints import Joints, load_cal

tg, J = trot.Trot(), Joints(load_cal())
ph = np.linspace(0, 1, 40, endpoint=False)
q = [tg.joints(ph, np.tile(c, (40, 1))) for c in
     [(x, y, w) for x in (C.VX_RANGE[0], 0, C.VX_RANGE[1]) for y in (-C.VY_MAX, 0, C.VY_MAX) for w in (-C.WZ_MAX, 0, C.WZ_MAX)]]
q = np.concatenate(q)
lo, hi = q.min(0) - C.ACTION_SCALE, q.max(0) + C.ACTION_SCALE          # the policy can add this much to any joint
home = {L: tuple(tg.home().reshape(4, 3)[i]) for i, L in enumerate(C.LEGS)}
for goal in P.POSES.values():
    for pose in P.plan(tg, P.STAND, goal, home, 24):
        a = np.array([v for L in C.LEGS for v in pose[L]])
        lo, hi = np.minimum(lo, a), np.maximum(hi, a)
lims = np.array([[*map(math.radians, BC.ABAD_LIM)], [*map(math.radians, BC.PITCH_LIM)], [*map(math.radians, BC.PITCH_LIM)]] * 4)
lims[::3] = C.ABAD_LIM
lims[1::3] = lims[2::3] = C.PITCH_LIM
lo, hi = np.maximum(lo, lims[:, 0]), np.minimum(hi, lims[:, 1])
bad = 0
for i, L in enumerate(C.LEGS):
    for j, name in enumerate(("ab/ad", "arm 1", "arm 2")):
        k = 3 * i + j
        c = [J.count(BC.LEGS[L][j], a) for a in np.linspace(lo[k], hi[k], 60)]
        spare = min(min(c), 1000 - max(c)) * 0.24
        bad += spare < 0
        print(f"{L} {name}: needs {math.degrees(lo[k]):6.1f} to {math.degrees(hi[k]):6.1f} deg, "
              f"spare {spare:5.1f} deg{'   NOT REACHABLE' if spare < 0 else ''}")
print("ALL REACHABLE" if not bad else f"{bad} joints cannot reach everything: recalibrate or move those horns")
sys.exit(bool(bad))
