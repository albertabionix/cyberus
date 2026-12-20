"""Robot state machine: IDLE -> stand up -> STAND <-> TROT -> sit -> IDLE. E-stop from anywhere.

Stand up (the startup homing; bus servos are absolute, so nothing searches for home):
  1. read the battery (display only)  2. read all 12 servos  3. refuse if any count is outside 0..1000
  or a five-bar cannot close  4. engage each servo where it already is
  5. fold the feet to the lie pose  6. raise all four feet together to the stand height.
"""
import math
import threading
import time

import config as C
import kinematics as K
from gait import Trot

LEGS = list(C.LEGS)


def foot(dx=0.0, dz=0.0, h=None):
    """Foot target in the leg frame. dx > 0 is toward the robot front (-x)."""
    return (C.X0 - dx, -(C.STAND_H if h is None else h) + dz)


class Robot:
    def __init__(self, bus, joints, log=print):
        self.bus, self.joints, self.log = bus, joints, log
        self.dt = 1.0 / C.HZ
        self.ms = int(1000 * self.dt)
        self.state = "IDLE"
        self.msg = "ready"
        self.seq, self.after = [], None
        self.pose = None
        self.trot = None
        self.batt = None
        self.misses = None           # battery reads in a row without an answer. None: not asked yet
        self.lock = threading.Lock()
        self.requests = []
        self.vx = self.wz = 0.0
        self.last_cmd = 0.0
        self.auto_trot = False
        self._still_since = None

    # ---- called from the web server thread
    def request(self, name):
        with self.lock:
            self.requests.append(name)

    def set_cmd(self, vx, wz):
        with self.lock:
            self.vx, self.wz, self.last_cmd = float(vx), float(wz), time.monotonic()

    def status(self):
        trot = None
        if self.trot is not None:
            s = self.trot.strides or {}
            trot = {"vx": round(self.trot.vx, 3), "wz": round(self.trot.wz, 2),
                    "stride_mm": round(max((abs(v) for v in s.values()), default=0.0), 1)}
        return {"state": self.state, "msg": self.msg, "calibrated": self.joints is not None, "trot": trot,
                "batt": None if self.batt is None else round(self.batt / 1000, 2),
                "simulated": self.bus.simulated, "servo_board": None if self.misses is None else self.misses < 2}

    # ---- helpers
    def _say(self, m):
        self.msg = m
        self.log(m)

    def _set(self, s):
        if s != self.state:
            self.log(f"[{self.state} -> {s}]")
            self.state = s

    def _send(self, pose, ms=None):
        self.pose = pose
        self.bus.move(self.joints.to_counts(pose), ms or self.ms)

    def _n(self, s):
        return max(1, round(s * C.HZ))

    def estop(self, why="button"):
        self.bus.unload(C.IDS)
        self.seq, self.after, self.trot = [], None, None
        self._say(f"E-STOP ({why}): torque off")
        self._set("IDLE")

    # ---- startup checks and motion plans
    def _check(self):
        self.batt = self.bus.battery_mv()          # shown on the page only
        counts = {}
        for _ in range(3):
            counts.update(self.bus.read([i for i in C.IDS if i not in counts]))
        missing = [i for i in C.IDS if i not in counts]
        if missing:
            raise RuntimeError(f"no reply from servos {missing}")
        bad = {i: c for i, c in counts.items() if not 0 <= c <= 1000}
        if bad:
            raise RuntimeError(f"servos outside 0..1000 {bad}: move those legs by hand, or re-seat the horn")
        pose = self.joints.to_pose(counts)
        for leg, (a, t1, t2) in pose.items():
            if K.fk(t1, t2) is None:
                raise RuntimeError(f"{leg} five-bar cannot close at these angles: recalibrate that leg")
            if abs(math.degrees(a)) > 30:
                raise RuntimeError(f"{leg} ab/ad at {math.degrees(a):.0f} deg: straighten that leg by hand")
        return pose

    def _fold_path(self, q2, goal, n):
        """Start pose to fold pose. Only the loop has to close (the hand-set start may sit outside the
        design margins). Straight foot line first, then a straight line in joint space."""
        path = K.ik_path(q2, goal, n, strict=False)
        if path is not None:
            return path
        qg = K.ik(goal, (K.TH1_CAD, K.TH2_CAD))
        if qg is None:
            return None
        path = [(q2[0] + (qg[0] - q2[0]) * i / n, q2[1] + (qg[1] - q2[1]) * i / n) for i in range(1, n + 1)]
        return path if all(K.fk(*p) is not None for p in path) else None

    def _plan_stand(self, start):
        nf, nr = self._n(C.FOLD_S), self._n(C.RISE_S)
        seq = [dict() for _ in range(nf + nr)]
        for leg, (a, t1, t2) in start.items():
            fold = self._fold_path((t1, t2), foot(h=C.LIE_H), nf)
            if fold is None:
                raise RuntimeError(f"{leg}: no clear path to the fold pose, move it closer to folded by hand")
            rise = K.ik_path(fold[-1], foot(), nr)
            if rise is None:
                raise RuntimeError(f"{leg}: stand pose unreachable")
            for i, (q1, q2) in enumerate(fold):
                seq[i][leg] = (a * (1 - (i + 1) / nf), q1, q2)
            for i in range(nr):  # cosine timing: no jerk at either end of the rise
                j = round((1 - math.cos(math.pi * (i + 1) / nr)) / 2 * (nr - 1))
                seq[nf + i][leg] = (0.0, *rise[j])
        return seq

    def _plan_to(self, h, n):
        seq = [dict() for _ in range(n)]
        for leg, (a, t1, t2) in self.pose.items():
            path = K.ik_path((t1, t2), foot(h=h), n) or [(t1, t2)] * n
            for i, (q1, q2) in enumerate(path):
                seq[i][leg] = (a * (1 - (i + 1) / n), q1, q2)
        return seq

    # ---- one control step
    def tick(self):
        with self.lock:
            reqs, self.requests = self.requests, []
            vx, wz = self.vx, self.wz
            alive = time.monotonic() - self.last_cmd < C.WATCHDOG_S
        if "estop" in reqs:
            return self.estop()
        now = time.monotonic()
        if self.state in ("IDLE", "STAND") and now - getattr(self, "_batt_t", 0.0) > 5.0:
            self._batt_t = now
            self.batt = self.bus.battery_mv()       # display only
            self.misses = 0 if self.batt is not None else (self.misses or 0) + 1
            if self.misses == 1:
                self._batt_t = now - 4.0            # one lost reply can happen: ask again in a second

        if self.state == "IDLE":
            if "stand" in reqs and self.joints is None:
                return self._say("not calibrated: run the calibration from the Calibration panel first")
            if "stand" in reqs:
                try:
                    start = self._check()
                    seq = self._plan_stand(start)
                except RuntimeError as e:
                    return self._say(f"refused: {e}")
                self._send(start, 500)          # engage where each servo already is
                self.seq = [start] * self._n(0.5) + seq
                self.after = "STAND"
                self._say("standing up")
                self._set("MOVING")

        elif self.state == "MOVING":
            if self.seq:
                self._send(self.seq.pop(0))
            elif self.after == "UNLOAD":
                self.bus.unload(C.IDS)
                self._say("sitting, torque off")
                self._set("IDLE")
            else:
                self._say("standing")
                self._set(self.after)

        elif self.state == "STAND":
            if "sit" in reqs:
                self.seq, self.after = self._plan_to(C.LIE_H, self._n(C.SIT_S)), "UNLOAD"
                self._set("MOVING")
            elif "trot" in reqs or (alive and (abs(vx) > 0.005 or abs(wz) > 0.02)):
                # Trot button: trot in place until pressed again. A walk command: trot, then stand
                # again about a second after the command returns to zero.
                self.trot = Trot()
                self.auto_trot = "trot" not in reqs
                self._still_since = None
                self._say("walking" if self.auto_trot else "trotting")
                self._set("TROT")

        elif self.state == "TROT":
            g = self.trot
            moving = alive and (abs(vx) > 0.005 or abs(wz) > 0.02)
            if getattr(self, "auto_trot", False) and not moving:
                self._still_since = self._still_since or time.monotonic()
                if time.monotonic() - self._still_since > 1.0 and not g.stopping:
                    g.stopping = True
                    self._say("stopping")
            else:
                self._still_since = None
            if ("trot" in reqs or "sit" in reqs or not alive) and not g.stopping:
                g.stopping = True
                self._say("stopping" + ("" if alive else ": lost the web page"))
            offs = g.step(self.dt, vx if alive else 0.0, wz if alive else 0.0)
            pose = {}
            for leg in LEGS:
                _, t1, t2 = self.pose[leg]
                q = K.ik(foot(*offs[leg]), (t1, t2))
                pose[leg] = (0.0, *(q or (t1, t2)))
                if q is None:
                    g.stopping = True
            self._send(pose)
            if g.done:
                self.seq, self.after, self.trot = self._plan_to(C.STAND_H, self._n(0.3)), "STAND", None
                self._set("MOVING")
