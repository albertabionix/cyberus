"""Joint calibration from the web page. Same procedure and same calibration.json as calibrate.py.

Robot on its belly on a flat table, feet clear. Start turns torque off and puts the robot in the
CALIBRATING state (Stand, Trot and the motor panel wait until it ends; E-STOP cancels it).
  1. Put the chosen legs in the calibration pose, press Capture pose: one reading gives the offsets.
  2. Per leg, three pushes give the directions: foot UP (arm 1), FORWARD (arm 2), OUTWARD (ab/ad).
     Each push is two presses: Ready with the leg resting in the pose, then Capture while holding the push.
Each leg is saved as soon as its three pushes are done, with its coverage report. When all 12 servos
have entries, the new calibration is loaded at once, no restart needed.
"""
import math
import os
import threading

import config as C
from calibrate import TH1_REF, expected, read_median
from joints import NOMINAL, Joints, load_cal, save_cal, wrap
from report import joint_report

PUSHES = (  # (index in the leg's (ab/ad, arm 1, arm 2), what to do, minimum counts)
    (1, "push the foot UP about 2 cm", 25),
    (2, "push the foot FORWARD (toward the cameras) about 2 cm", 25),
    (0, "push the foot OUTWARD (away from the body) about 2 cm", 15),
)


class CalWizard:
    def __init__(self, robot, manual):
        self.robot, self.manual = robot, manual
        self.lock = threading.Lock()
        self.results = []
        self._reset()

    def _reset(self, msg=""):
        self.active, self.legs, self.step, self.phase = False, [], 0, "pose"
        self.cal, self.ref, self.before, self.deltas = {}, {}, None, {}
        self.msg = msg

    # ---- reading the state
    def status(self):
        with self.lock:
            self._check_alive()
            return {"active": self.active, "legs": self.legs, "text": self._text(), "button": self._button(),
                    "progress": self._progress(), "msg": self.msg, "results": self.results}

    def _check_alive(self):
        if self.active and self.robot.state != "CALIBRATING":     # E-STOP or torque-off button
            self._reset("calibration cancelled (E-STOP). Legs already finished stay saved.")

    def _leg_push(self):
        return self.legs[self.step // 3], PUSHES[self.step % 3]

    def _text(self):
        if not self.active:
            return ""
        if self.phase == "pose":
            return (f"Torque is off. Robot on its belly, feet clear of the table. Put {', '.join(self.legs)} "
                    "in the calibration pose: arm 2 straight DOWN, coupler VERTICAL, leg plane VERTICAL.")
        leg, (_, what, _) = self._leg_push()
        if self.phase == "ready":
            return f"{leg}: let go so the leg rests in the calibration pose, then press Ready."
        return f"{leg}: {what}, hold it there, and press Capture."

    def _button(self):
        return {"pose": "Capture pose", "ready": "Ready", "push": "Capture"}.get(self.phase) if self.active else None

    def _progress(self):
        if not self.active:
            return ""
        n = 1 + 3 * len(self.legs)
        k = 1 if self.phase == "pose" else 2 + self.step
        return f"step {k} of {n}"

    # ---- actions from the page
    def start(self, legs):
        with self.lock:
            legs = [l for l in C.LEGS if l in (legs or list(C.LEGS))]
            if not legs:
                raise ValueError("choose at least one leg")
            if self.robot.state != "IDLE":
                raise ValueError("only while idle: press Sit or E-STOP first")
            self.robot.bus.unload(C.IDS)
            self.robot._say("calibrating: torque off")
            self.robot._set("CALIBRATING")
            self._reset()
            self.results = []
            self.active, self.legs = True, legs
            self.cal = load_cal() if os.path.exists(C.CAL_FILE) else {}

    def cancel(self):
        with self.lock:
            if self.active:
                self._reset("calibration cancelled. Legs already finished stay saved.")
                self.robot._say("calibration cancelled")
                self.robot._set("IDLE")

    def next(self):
        """The page's one button: Capture pose, Ready or Capture, depending on the step."""
        with self.lock:
            self._check_alive()
            if not self.active:
                raise ValueError("no calibration running")
            try:
                if self.phase == "pose":
                    ids = [i for leg in self.legs for i in C.LEGS[leg]]
                    self.ref = read_median(self.robot.bus, ids)
                    self.msg = "pose captured"
                    self.phase = "ready"
                    return
                leg, (j, _, min_counts) = self._leg_push()
                sid = C.LEGS[leg][j]
                if self.phase == "ready":
                    self.before = read_median(self.robot.bus, [sid], 3)[sid]
                    self.msg = ""
                    self.phase = "push"
                    return
                after = read_median(self.robot.bus, [sid], 3)[sid]
            except SystemExit as e:              # read_median: a servo did not answer
                raise ValueError(str(e))
            d = wrap(after - self.before)
            if abs(d) < min_counts:
                self.msg = f"servo {sid} moved only {d:+.0f} counts. Push further and press Capture again."
                return
            self.deltas[sid] = d
            self.msg = f"servo {sid}: {self.before} -> {after} (change {d:+.0f})"
            self.step += 1
            self.phase = "ready"
            if self.step % 3 == 0:
                self._save_leg(leg)
            if self.step == 3 * len(self.legs):
                self._finish()

    # ---- results
    def _save_leg(self, leg):
        ia, i1, i2 = C.LEGS[leg]
        s1, s2, sa = self.deltas[i1], self.deltas[i2], self.deltas[ia]
        d1_up = expected((0.0, 20.0))[0]        # foot up 20 mm: arm 1 turns
        d2_fwd = expected((-20.0, 0.0))[1]      # foot forward 20 mm: arm 2 turns
        ref = self.ref
        self.cal[i1] = {"ref": ref[i1], "ref_deg": round(math.degrees(TH1_REF), 3),
                        "sign": 1 if s1 * d1_up > 0 else -1, "k": NOMINAL}
        self.cal[i2] = {"ref": ref[i2], "ref_deg": 270.0, "sign": 1 if s2 * d2_fwd > 0 else -1, "k": NOMINAL}
        self.cal[ia] = {"ref": ref[ia], "ref_deg": 0.0, "sign": 1 if sa > 0 else -1, "k": NOMINAL}
        save_cal(self.cal)
        self.results += [joint_report(sid, self.cal) for sid in (ia, i1, i2)]
        self.robot.log(f"calibration: {leg} saved")

    def _finish(self):
        cal, legs = load_cal(), self.legs
        missing = [i for i in C.IDS if i not in cal]
        self._reset()
        if missing:
            self.msg = f"saved {', '.join(legs)}. Servos {missing} still have no entry: calibrate their legs too."
        else:
            joints = Joints(cal)
            self.robot.joints = joints
            self.manual.joints = joints
            bad = [r for r in self.results if not r.get("ok")]
            self.msg = (f"saved and loaded {', '.join(legs)}. " +
                        ("All joints covered." if not bad else
                         f"{len(bad)} joint(s) NOT COVERED: see the fixes below before standing."))
        self.robot._say("calibration done")
        self.robot._set("IDLE")
