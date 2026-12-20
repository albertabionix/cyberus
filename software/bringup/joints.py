"""Servo counts <-> joint angles through calibration.json.

A leg pose is (abad, th1, th2) in radians. abad 0 = leg plane vertical, + = foot outward.
th1, th2 are the arm angles in the kinematics.py leg frame."""
import json
import math

import config as C

NOMINAL = 1000.0 / 240.0  # counts per deg


def wrap(d):
    """Shortest signed count difference, across the 360 deg wrap."""
    t = C.COUNTS_PER_TURN
    return (d + t / 2) % t - t / 2


def load_cal():
    with open(C.CAL_FILE) as f:
        return {int(k): v for k, v in json.load(f).items()}


def save_cal(cal):
    with open(C.CAL_FILE, "w") as f:
        json.dump({str(k): v for k, v in sorted(cal.items())}, f, indent=1)


class Joints:
    def __init__(self, cal):
        missing = [i for i in C.IDS if i not in cal]
        if missing:
            raise RuntimeError(f"calibration.json has no entry for servos {missing}. Run calibrate.py")
        self.cal = cal

    def count(self, sid, rad):
        """Commandable count (0..1000) for this angle, using whichever turn lands there."""
        c = self.cal[sid]
        raw = c["ref"] + c["sign"] * (math.degrees(rad) - c["ref_deg"]) * c["k"]
        for n in (0, -1, 1, -2, 2):
            if 0 <= raw + n * C.COUNTS_PER_TURN <= 1000:
                return raw + n * C.COUNTS_PER_TURN
        return raw

    def angle(self, sid, count):
        """Joint angle within 180 deg of the calibration angle."""
        c = self.cal[sid]
        return math.radians(c["ref_deg"] + c["sign"] * wrap(count - c["ref"]) / c["k"])

    def to_counts(self, pose):
        """pose: leg -> (abad, th1, th2). Clamps to the joint limits. Returns id -> count."""
        out = {}
        a_lo, a_hi = map(math.radians, C.ABAD_LIM)
        p_lo, p_hi = map(math.radians, C.PITCH_LIM)
        for leg, (a, t1, t2) in pose.items():
            ia, i1, i2 = C.LEGS[leg]
            for sid, ang in ((ia, min(max(a, a_lo), a_hi)), (i1, min(max(t1, p_lo), p_hi)),
                             (i2, min(max(t2, p_lo), p_hi))):
                c = self.count(sid, ang)
                if not 0 <= c <= 1000:
                    raise RuntimeError(f"{leg} servo {sid}: {math.degrees(ang):.1f} deg is count {c:.0f}, "
                                       f"outside 0..1000. Move that horn or recalibrate")
                out[sid] = c
        return out

    def to_pose(self, counts):
        return {leg: tuple(self.angle(i, counts[i]) for i in ids) for leg, ids in C.LEGS.items()}
