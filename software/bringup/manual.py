"""Individual servo control and torque on/off. Moves are only allowed while the robot is IDLE.

Safety rules:
  - a servo reading outside 0..1000 is never commanded (any move would swing it back in);
    move that leg by hand
  - jogs are relative to a fresh read and capped at 60 deg/s
  - torque on holds each servo where it already is
  - once calibrated, a jog must keep the joint inside its limits and the five-bar closable
"""
import math

import config as C
import kinematics as K
from report import joint_report

MS_PER_COUNT = 4                       # 250 counts/s = 60 deg/s
NAMES = ("ab/ad", "arm 1", "arm 2")


class Manual:
    def __init__(self, bus, joints, robot):
        self.bus, self.joints, self.robot = bus, joints, robot

    def _idle(self):
        if self.robot.state != "IDLE":
            raise ValueError("only while idle: press Sit or E-STOP first")

    def read_all(self):
        r = {}
        for _ in range(2):
            r.update(self.bus.read([i for i in C.IDS if i not in r]))
        rows = []
        for leg, ids in C.LEGS.items():
            for name, sid in zip(NAMES, ids):
                c = r.get(sid)
                deg = None
                if c is not None and self.joints is not None:
                    deg = round(math.degrees(self.joints.angle(sid, c)), 1)
                row = {"id": sid, "leg": leg, "joint": name, "count": c, "deg": deg,
                       "torque": sid in self.bus.torque, "ok": c is not None and 0 <= c <= 1000}
                if self.joints is not None:
                    row["cal"] = joint_report(sid, self.joints.cal)
                rows.append(row)
        return rows

    def _check(self, sid, target):
        leg, ids = next((l, i) for l, i in C.LEGS.items() if sid in i)
        ang = math.degrees(self.joints.angle(sid, target))
        lo, hi = C.ABAD_LIM if sid == ids[0] else C.PITCH_LIM
        if not lo <= ang <= hi:
            raise ValueError(f"{leg} {NAMES[ids.index(sid)]} would be at {ang:.0f} deg, outside {lo:.0f} to {hi:.0f}")
        if sid == ids[0]:
            return
        other = ids[2] if sid == ids[1] else ids[1]
        oc = self.bus.read([other]).get(other)
        if oc is None:
            raise ValueError(f"servo {other} (same five-bar) does not answer")
        c = {sid: target, other: oc}
        if K.fk(self.joints.angle(ids[1], c[ids[1]]), self.joints.angle(ids[2], c[ids[2]])) is None:
            raise ValueError(f"{leg} five-bar cannot close there")

    def jog(self, sid, delta):
        self._idle()
        if sid not in C.IDS:
            raise ValueError(f"unknown servo {sid}")
        c = self.bus.read([sid]).get(sid)
        if c is None:
            raise ValueError(f"servo {sid} does not answer")
        if not 0 <= c <= 1000:
            raise ValueError(f"servo {sid} is at {c}, outside 0..1000: move that leg by hand")
        target = max(0, min(1000, c + int(delta)))
        if self.joints is not None:
            self._check(sid, target)
        self.bus.move({sid: target}, max(100, abs(target - c) * MS_PER_COUNT))
        return target

    def torque(self, on, sid=None):
        """Returns the IDs that could not be switched on (no reply or outside 0..1000)."""
        ids = [sid] if sid is not None else list(C.IDS)
        if not on:
            self.bus.unload(ids)
            return []
        self._idle()
        r = self.bus.read(ids)
        hold = {i: r[i] for i in ids if i in r and 0 <= r[i] <= 1000}
        if hold:
            self.bus.move(hold, 500)
        return [i for i in ids if i not in hold]
