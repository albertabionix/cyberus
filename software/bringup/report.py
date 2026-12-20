"""Calibration analysis per servo: window, needed range, margins, centring, fix.
Used by calibrate.py, reseat.py and the web page."""
import functools
import math

import config as C
import kinematics as K
from gait import Trot
from joints import NOMINAL

NAMES = ("ab/ad", "arm 1", "arm 2")
TOOTH_DEG = 14.4      # 25-tooth spline
MARGIN_DEG = 5.0


@functools.lru_cache(maxsize=1)
def needed():
    """Angle ranges (deg) the fold, stand and trot use: (arm 1, arm 2, ab/ad)."""
    pts = [(C.X0, -C.LIE_H), (C.X0, -C.STAND_H)]
    for v in (C.VX_MAX, C.VX_MIN):
        g = Trot()
        g.t = 1.0
        for _ in range(int(2 / C.FREQ / 0.005)):
            pts += [(C.X0 - dx, -C.STAND_H + dz) for dx, dz in g.step(0.005, v, 0).values()]
    q, a1, a2 = (K.TH1_CAD, K.TH2_CAD), [], []
    for p in pts:
        r = K.ik(p, q) or K.ik(p, (K.TH1_CAD, K.TH2_CAD))
        if r:
            a1.append(math.degrees(r[0]))
            a2.append(math.degrees(r[1]))
    return (min(a1), max(a1)), (min(a2), max(a2)), (-20.0, 20.0)


def window(c):
    """Joint angles (deg) that servo counts 0..1000 reach."""
    ends = [c["ref_deg"] + c["sign"] * (x - c["ref"]) / c["k"] for x in (0, 1000)]
    return min(ends), max(ends)


def joint_report(sid, cal):
    leg, ids = next((l, i) for l, i in C.LEGS.items() if sid in i)
    j = ids.index(sid)
    name = NAMES[j]
    need_lo, need_hi = (needed()[2], needed()[0], needed()[1])[j]
    r = {"id": sid, "leg": leg, "joint": name, "need": [round(need_lo, 1), round(need_hi, 1)],
         "calibrated": sid in cal}
    if sid not in cal:
        return r
    c = cal[sid]
    lo, hi = window(c)
    # angles repeat every 360 deg: use the turn that leaves the most room
    best = max(((need_lo + 360 * n - lo, hi - (need_hi + 360 * n)) for n in (-1, 0, 1)), key=lambda m: min(m))
    m_lo, m_hi = best
    ok = min(m_lo, m_hi) >= MARGIN_DEG
    mid = (need_lo + need_hi) / 2
    target = 500 + c["sign"] * (c["ref_deg"] - mid) * NOMINAL      # centred count at the reference pose
    period = C.COUNTS_PER_TURN
    off = ((c["ref"] - target + period / 2) % period - period / 2) / NOMINAL
    fix = None
    if not ok:
        shifts = []
        for n in (-1, 0, 1):
            a, b = need_lo - MARGIN_DEG + 360 * n, need_hi + MARGIN_DEG + 360 * n
            shifts.append((a - lo) if a < lo else (b - hi) if b > hi else 0.0)
        s = min(shifts, key=abs)
        teeth = math.ceil((abs(s) + 10) / TOOTH_DEG)
        way = ("OUTWARD" if s > 0 else "INWARD") if j == 0 else \
              ("toward pointing BACK" if s > 0 else "toward pointing FORWARD")
        fix = (f"turn the {'leg' if j == 0 else name} {teeth} spline teeth ({teeth * TOOTH_DEG:.0f} deg) {way} "
               f"on the servo shaft, or run: python3 reseat.py {sid}")
    r.update(ref=round(c["ref"]), ref_deg=round(c["ref_deg"], 2), sign=c["sign"], k=round(c["k"], 3),
             window=[round(lo, 1), round(hi, 1)], margin=[round(m_lo, 1), round(m_hi, 1)], ok=ok,
             centre_count=round(target), off_centre_deg=round(off, 1), fix=fix)
    return r


def print_leg(leg, cal):
    for sid in C.LEGS[leg]:
        r = joint_report(sid, cal)
        w, n, m = r["window"], r["need"], r["margin"]
        line = (f"    {r['joint']}: {'OK' if r['ok'] else 'NOT COVERED'} (servo covers {w[0]:.0f} to {w[1]:.0f} deg, "
                f"needs {n[0]:.0f} to {n[1]:.0f}, margins {m[0]:+.0f} / {m[1]:+.0f}, "
                f"{r['off_centre_deg']:+.0f} deg from centred)")
        print(line + (f". Fix: {r['fix']}" if r["fix"] else ""))
