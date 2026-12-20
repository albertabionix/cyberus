"""One-time joint calibration in the calibration pose (see docs/leg-calibration-pose.svg).

  python3 calibrate.py          all legs
  python3 calibrate.py FR RR    only these legs (the others are kept)

Robot resting on its belly on a flat table, feet clear of the table, torque OFF.
Calibration pose, every leg:
  arm 2 (rear pitch servo) straight DOWN
  coupler (the long link from the arm 1 tip down to the foot plate) VERTICAL
  leg plane VERTICAL (ab/ad)
That pose puts arm 1 at about 129.4 deg in the leg frame. One reading in the pose gives each
servo's offset. Three small pushes per leg give each servo's direction:
  foot UP      turns mostly arm 1
  foot FORWARD turns mostly arm 2
  foot OUTWARD turns the ab/ad
The scale is the datasheet value, 1000 counts per 240 deg.
"""
import math
import os
import sys

import config as C
import kinematics as K
from bus import Bus
from joints import NOMINAL, load_cal, save_cal, wrap
from report import needed, print_leg, window  # noqa: F401  (re-exported for reseat.py)

TH2_REF = math.radians(270.0)


def th1_ref():
    """Arm 1 angle that makes the coupler vertical with arm 2 straight down."""
    gap = lambda t: (lambda j: j[0][0] - j[2][0])(K.fk(t, TH2_REF))  # P1.x - P0.x
    lo, hi = math.radians(110), math.radians(160)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(lo) * gap(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


TH1_REF = th1_ref()


def expected(push):
    """Signs of (d th1, d th2) for a small foot push at the calibration pose."""
    h = 1e-6
    f = lambda a, b: K.foot(a, b)
    a = (f(TH1_REF + h, TH2_REF)[0] - f(TH1_REF - h, TH2_REF)[0]) / (2 * h)
    c = (f(TH1_REF + h, TH2_REF)[1] - f(TH1_REF - h, TH2_REF)[1]) / (2 * h)
    b = (f(TH1_REF, TH2_REF + h)[0] - f(TH1_REF, TH2_REF - h)[0]) / (2 * h)
    d = (f(TH1_REF, TH2_REF + h)[1] - f(TH1_REF, TH2_REF - h)[1]) / (2 * h)
    vx, vy = push                       # leg frame: +x rearward, +y up
    det = a * d - b * c
    return (d * vx - b * vy) / det, (-c * vx + a * vy) / det


def read_median(bus, ids, n=5):
    got = {i: [] for i in ids}
    for _ in range(n):
        for i, v in bus.read(ids).items():
            if i in got:
                got[i].append(v)
    missing = [i for i, v in got.items() if not v]
    if missing:
        raise SystemExit(f"no reply from servos {missing}")
    return {i: sorted(v)[len(v) // 2] for i, v in got.items()}


def push(bus, sid, text, min_counts):
    """Count change of one servo for a push. Returns the signed change."""
    while True:
        before = read_median(bus, [sid], 3)[sid]
        input(f"  {text}, hold it, press Enter.")
        after = read_median(bus, [sid], 3)[sid]
        d = wrap(after - before)
        if abs(d) >= min_counts:
            print(f"    servo {sid}: {before} -> {after} (change {d:+.0f})")
            return d
        print(f"    servo {sid} moved only {d:+.0f} counts. Push further and try again.")


def coverage(leg, cal):
    print_leg(leg, cal)


def main():
    legs = sys.argv[1:] or list(C.LEGS)
    cal = load_cal() if os.path.exists(C.CAL_FILE) else {}
    bus = Bus(C.PORT, C.BAUD)
    bus.unload(C.IDS)
    ids = [i for leg in legs for i in C.LEGS[leg]]
    print(f"Torque OFF. Put {', '.join(legs)} in the calibration pose:\n"
          "  arm 2 straight down, coupler vertical, leg plane vertical.")
    input("Press Enter when every leg is in the pose.")
    ref = read_median(bus, ids)

    d1_up = expected((0.0, 20.0))[0]        # foot up 20 mm: arm 1 turns
    d2_fwd = expected((-20.0, 0.0))[1]      # foot forward 20 mm: arm 2 turns
    for leg in legs:
        ia, i1, i2 = C.LEGS[leg]
        print(f"\n=== {leg}: ab/ad {ia}, arm 1 {i1}, arm 2 {i2} ===")
        s1 = push(bus, i1, f"{leg}: push the foot UP about 2 cm", 25)
        s2 = push(bus, i2, f"{leg}: push the foot FORWARD (toward the cameras) about 2 cm", 25)
        sa = push(bus, ia, f"{leg}: push the foot OUTWARD (away from the body) about 2 cm", 15)
        cal[i1] = {"ref": ref[i1], "ref_deg": round(math.degrees(TH1_REF), 3),
                   "sign": 1 if s1 * d1_up > 0 else -1, "k": NOMINAL}
        cal[i2] = {"ref": ref[i2], "ref_deg": 270.0, "sign": 1 if s2 * d2_fwd > 0 else -1, "k": NOMINAL}
        cal[ia] = {"ref": ref[ia], "ref_deg": 0.0, "sign": 1 if sa > 0 else -1, "k": NOMINAL}
        save_cal(cal)
        coverage(leg, cal)
    print(f"\nSaved {C.CAL_FILE}")


if __name__ == "__main__":
    main()
