"""Run the trained trot policy on Cyberus, from the bring-up web page.

Same page, same buttons as web.py, plus a Gait choice: the drag pad walks with the learned policy or with the
bring-up trot, and the robot stands again once the pad is let go. Switch while standing. Stand, Sit, E-STOP, the pad,
the heartbeat watchdog, the motor panel, calibration and torque-off on Ctrl-C all work as before.
If the IMU does not answer at startup, the runner starts with the open-loop gait only.

  sudo systemctl stop cyberus-web      # web.py holds the serial port
  python3 run_policy.py                # then open http://10.42.0.1:8080
  python3 run_policy.py --dry          # no motors, no IMU: mock bus and a level fake IMU (checks the loop)
  python3 run_policy.py --policy other.npz
  python3 run_policy.py --gait open      # start with the open-loop gait selected
  python3 run_policy.py --no-imu         # real servos, fake level IMU for the policy (hang test only)

Per tick (20 Hz): read the IMU attitude -> build the observation -> policy -> residuals on the trot
generator -> joint limits and five-bar closure check -> calibration.json counts -> one move frame (50 ms).
Every tick is logged to logs/policy_<time>.csv for comparison with the simulator.
"""
import argparse
import collections
import csv
import math
import os
import signal
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

import config as BC                     # bring-up settings
import kinematics as K
import robot as R
import web
from bus import Bus, MockBus
from joints import Joints, load_cal
from manual import Manual

import poses as P
import rlcfg as C
import trot
from policy_np import Policy

HERE = os.path.dirname(os.path.abspath(__file__))
TILT_STOP = math.radians(35.0)          # E-stop above this body tilt
AUTO_STOP_S = 1.0                  # stand this long after the pad is let go
IMU_MAX_AGE = 0.1                       # s


def check_match(tg):
    """The policy was trained on rlcfg + geometry.json. Refuse to run if the bring-up disagrees."""
    probs = []
    if BC.HZ != C.CONTROL_HZ:
        probs.append(f"bring-up HZ {BC.HZ}, policy trained at {C.CONTROL_HZ}")
    if dict(BC.LEGS) != dict(C.SERVO_IDS):
        probs.append(f"servo IDs differ: bring-up {BC.LEGS}, rlcfg {C.SERVO_IDS}")
    if abs(BC.X0 - C.X0) > 0.05 or abs(BC.STAND_H - C.STAND_H) > 0.05:
        probs.append(f"stand pose differs: bring-up X0 {BC.X0} STAND_H {BC.STAND_H}, rlcfg {C.X0} {C.STAND_H}")
    q = K.ik(R.foot(), (K.TH1_CAD, K.TH2_CAD))
    th1, th2, ok = tg.leg.ik(np.array([[C.X0, -C.STAND_H]]))
    if q is None or abs(q[0] - th1[0]) > math.radians(0.5) or abs(q[1] - th2[0]) > math.radians(0.5):
        probs.append(f"leg kinematics differ: bring-up {q}, geometry.json {th1[0]:.4f} {th2[0]:.4f}")
    if probs:
        raise SystemExit("refusing to run:\n  " + "\n  ".join(probs))


class FakeAttitude:
    def get(self):
        return np.array([0.0, 0.0, -1.0]), np.zeros(3), 0.0


class PolicyRobot(R.Robot):
    """Bring-up state machine with a POLICY state in place of TROT."""

    def __init__(self, bus, joints, att, policy, log=print, logdir=None, gait="rl"):
        self.history = collections.deque(maxlen=40)      # (number, clock time, message) for the page
        super().__init__(bus, joints, log)
        self.att, self.pol = att, policy
        self.gait = gait if att is not None else "open"
        self.tg = trot.Trot(os.path.join(HERE, "geometry.json"))
        check_match(self.tg)
        self.logdir = logdir
        self.pc = None
        self.vy = 0.0
        self.body, self.pose_name, self.then = P.STAND, None, None
        self.hold = False                  # after Stop: ignore the pad until it is let go
        if "vy_max" not in policy.meta:
            raise SystemExit("this policy has no sideways command: train one with the current rlcfg.py")

    def _say(self, m):
        super()._say(m)
        n = self.history[-1][0] + 1 if self.history else 1
        self.history.append((n, time.strftime("%H:%M:%S"), m))

    # ---------------------------------------------------------------- static poses
    def _pose_tick(self, reqs):
        """Handle pose requests and the POSE state. Returns True if this tick is done."""
        if self.state not in ("STAND", "POSE", "MOVING"):
            self.body, self.then = P.STAND, None          # torque off, or walking from the normal stand
        names = [r[5:] for r in reqs if r.startswith("pose:")]
        if names:
            with self.lock:
                self.requests = [r for r in self.requests if not r.startswith("pose:")]
        if "estop" in reqs:
            return False
        if self.state == "MOVING":
            if self.seq or self.after != "POSE":
                return False
            self._say(f"holding {self.pose_name}")
            self._set("POSE")
            return True
        if names:
            if self.state in ("STAND", "POSE"):
                self._move_body(names[-1], P.POSES[names[-1]])
                return True
            self._say("refused: press Stand before choosing a pose")
            return False
        if self.state == "POSE":
            leave = [r for r in reqs if r in ("stand", "sit", "trot")]
            if leave:
                with self.lock:
                    self.requests = []
                self.then = leave[-1] if leave[-1] != "stand" else None
                self._move_body(None, P.STAND)
            return True
        if self.state == "STAND" and self.then:           # back at the normal stand: now do what was asked
            self.request(self.then)
            self.then = None
        return False

    def _move_body(self, name, goal):
        try:
            self.seq = P.plan(self.tg, self.body, goal, self.pose, self._n(1.2))
        except ValueError as e:
            self.then = None
            return self._say(f"refused: {e}")
        self.body, self.pose_name = goal, name
        self.after = "POSE" if name else "STAND"
        self._set("MOVING")

    # ---------------------------------------------------------------- what the page draws
    def view(self):
        """Leg linkage as commanded (the servos cannot be read while they move) and the measured tilt."""
        v = {"legs": None, "tilt": None}
        if self.att is not None and not isinstance(self.att, FakeAttitude):
            g, _, age = self.att.get()
            if age < 0.5:
                v["tilt"] = [round(math.degrees(math.atan2(-g[1], -g[2])), 1),
                             round(math.degrees(math.asin(max(-1.0, min(1.0, float(g[0]))))), 1)]
        pose, pc = self.pose, self.pc
        if pose is None or self.state in ("IDLE", "CALIBRATING"):
            return v
        v["legs"] = {}
        for i, L in enumerate(C.LEGS):
            ab, t1, t2 = pose[L]
            p, ok = self.tg.leg.fk_points(t1, t2)
            down = pc is None or (pc["phase"] + trot.PHASE_OFF[i]) % 1.0 < C.DUTY
            if ok:
                v["legs"][L] = {"ab": round(math.degrees(ab), 1), "down": bool(down),
                                **{k: [round(float(x), 1) for x in p[k]] for k in ("P1", "P2", "P0", "T")}}
        return v

    def set_cmd(self, vx, wz, vy=0.0):
        if abs(vx) < 0.005 and abs(vy) < 0.005 and abs(wz) < 0.02:
            self.hold = False
        elif self.hold:
            vx = wz = vy = 0.0
        with self.lock:
            self.vx, self.wz, self.vy, self.last_cmd = float(vx), float(wz), float(vy), time.monotonic()

    # ---------------------------------------------------------------- gait choice
    def set_gait(self, gait):
        if gait not in ("rl", "open"):
            raise ValueError(f"unknown gait {gait!r}")
        if gait == "rl" and self.att is None:
            raise ValueError("RL policy needs the IMU, which did not answer at startup")
        with self.lock:
            if self.state in ("TROT", "POLICY"):
                raise ValueError("stop trotting before switching gait")
            self.gait = gait
        self._say("gait: " + ("RL policy" if gait == "rl" else "open loop"))

    def status(self):
        s = super().status()
        s["gait"], s["rl_ok"] = self.gait, self.att is not None
        pc = self.pc
        s["walk"] = None if pc is None else {"vx": round(pc["vx"], 3), "vy": round(pc["vy"], 3),
                                             "wz": round(pc["wz"], 2), "s": round(time.monotonic() - pc["t0"])}
        s["pose"] = self.pose_name if self.state == "POSE" else None
        s["view"], s["log"] = self.view(), list(self.history)[-8:]
        return s

    def tick(self):
        with self.lock:
            reqs = list(self.requests)
        if self.state in ("TROT", "POLICY") and ("trot" in reqs or "sit" in reqs):
            self.hold = True
            with self.lock:
                self.vx = self.vy = self.wz = 0.0
        if not self._pose_tick(reqs):
            self._gait_tick()

    def _gait_tick(self):
        if self.gait == "open":
            return super().tick()
        if self.state in ("STAND", "POLICY"):
            with self.lock:
                reqs = list(self.requests)
                sideways = abs(self.vy) > 0.005 and time.monotonic() - self.last_cmd < BC.WATCHDOG_S
            if self.state == "STAND" and ("trot" in reqs or (sideways and not reqs)):
                with self.lock:
                    self.requests = [r for r in self.requests if r != "trot"]
                self._start_policy(auto="trot" not in reqs)
                return
            if self.state == "POLICY":
                return self._policy_tick()
        super().tick()
        if self.state == "TROT":          # the bring-up started its own trot (e.g. auto-start on Forward)
            self.trot = None
            self._set("STAND")
            self._start_policy(auto=self.auto_trot)

    # ---------------------------------------------------------------- policy state
    def _start_policy(self, auto=False):
        """auto: started by a walk command, so stand again when it returns to zero. The trot command
        instead steps in place until it is sent again."""
        with self.lock:
            alive = time.monotonic() - self.last_cmd < BC.WATCHDOG_S
        if not alive:
            return self._say("refused: no heartbeat from the web page")
        if self.att is None:
            return self._say("refused: no IMU, choose Open loop")
        g, w, age = self.att.get()
        if age > IMU_MAX_AGE:
            return self._say(f"refused: IMU data {age:.2f} s old")
        if math.acos(max(-1.0, min(1.0, -g[2]))) > math.radians(10):
            return self._say("refused: robot not level (IMU), check imu_cal.json")
        self.pc = dict(phase=0.0, last=np.zeros(12), vx=0.0, vy=0.0, wz=0.0, stopping=False, k=0, log=None, t0=time.monotonic(),
                       auto=auto, let_go=False, still=None)
        if self.logdir:
            os.makedirs(self.logdir, exist_ok=True)
            f = open(os.path.join(self.logdir, time.strftime("policy_%Y%m%d_%H%M%S.csv")), "w", newline="")
            wr = csv.writer(f)
            wr.writerow(["t", "phase", "vx_cmd", "vy_cmd", "wz_cmd"] + [f"g{i}" for i in "xyz"] + [f"w{i}" for i in "xyz"]
                        + [f"a{i}" for i in range(12)] + [f"q{i}" for i in range(12)] + ["fallback"])
            self.pc["log"] = (f, wr)
        self._say("walking with the learned policy")
        self._set("POLICY")

    def _stop_policy(self, why):
        if self.pc and self.pc["log"]:
            self.pc["log"][0].close()
        self.pc = None
        self.trot = None
        return why

    def _policy_tick(self):
        pc = self.pc
        with self.lock:
            reqs, self.requests = self.requests, []
            vx_t, vy_t, wz_t = self.vx, self.vy, self.wz
            alive = time.monotonic() - self.last_cmd < BC.WATCHDOG_S
        if "estop" in reqs:
            self._stop_policy("estop")
            return self.estop()
        if ("trot" in reqs or "sit" in reqs or not alive) and (not pc["stopping"] or pc["let_go"]):
            pc["stopping"], pc["let_go"] = True, False
            self._say("stopping" + ("" if alive else ": lost the web page"))
        if pc["auto"] and (not pc["stopping"] or pc["let_go"]):
            if abs(vx_t) > 0.005 or abs(vy_t) > 0.005 or abs(wz_t) > 0.02:
                pc["still"], pc["stopping"], pc["let_go"] = None, False, False      # pushed again: walk on
            else:
                pc["still"] = pc["still"] or time.monotonic()
                if time.monotonic() - pc["still"] > AUTO_STOP_S and not pc["stopping"]:
                    pc["stopping"] = pc["let_go"] = True
                    self._say("stopping")
        if pc["stopping"]:
            vx_t = vy_t = wz_t = 0.0
        vx_t = min(max(vx_t, C.VX_RANGE[0]), C.VX_RANGE[1])
        vy_t = min(max(vy_t, -C.VY_MAX), C.VY_MAX)
        wz_t = min(max(wz_t, -C.WZ_MAX), C.WZ_MAX)
        vx_t, vy_t, wz_t = (float(v) for v in self.tg.limit([vx_t, vy_t, wz_t])[0])     # same scaling as in training
        step = lambda x, t, r: t if abs(t - x) <= r * self.dt else x + math.copysign(r * self.dt, t - x)
        pc["vx"], pc["vy"] = step(pc["vx"], vx_t, BC.ACC_V), step(pc["vy"], vy_t, BC.ACC_V)
        pc["wz"] = step(pc["wz"], wz_t, BC.ACC_W)

        g, w, age = self.att.get()
        if age > IMU_MAX_AGE:
            self._stop_policy("imu")
            return self.estop(f"IMU data {age:.2f} s old")
        if math.acos(max(-1.0, min(1.0, -g[2]))) > TILT_STOP:
            self._stop_policy("tilt")
            return self.estop("tilt over 35 deg")

        ph = 2 * math.pi * pc["phase"]
        obs = np.concatenate([g, w * 0.25, [pc["vx"] * 5.0, pc["vy"] * 5.0, pc["wz"] * 2.0, math.sin(ph), math.cos(ph)], pc["last"]])
        a = self.pol.act(obs[None])[0]
        q_gen = self.tg.joints(np.array([pc["phase"]]), np.array([[pc["vx"], pc["vy"], pc["wz"]]]))
        q, ok = self.tg.safe(q_gen + a * C.ACTION_SCALE, q_gen)
        q = q[0]
        pose = {L: (float(q[3 * i]), float(q[3 * i + 1]), float(q[3 * i + 2])) for i, L in enumerate(C.LEGS)}
        self._send(pose)                                   # Joints.to_counts clamps and refuses counts outside 0..1000
        if pc["log"]:
            pc["log"][1].writerow([round(time.monotonic() - pc["t0"], 4), round(pc["phase"], 4), pc["vx"], pc["vy"], pc["wz"],
                                   *np.round(g, 4), *np.round(w, 4), *np.round(a, 4), *np.round(q, 5),
                                   int((~ok).sum())])
        pc["last"] = a
        pc["k"] += 1
        old = pc["phase"]
        pc["phase"] = (pc["phase"] + C.FREQ * self.dt) % 1.0
        # finish on a pair touchdown with the command at zero, then settle into the stand pose
        crossed = (old < 0.5 <= pc["phase"]) or (pc["phase"] < old)
        if pc["stopping"] and crossed and abs(pc["vx"]) < 1e-3 and abs(pc["vy"]) < 1e-3 and abs(pc["wz"]) < 1e-3:
            self._stop_policy("done")
            self.seq, self.after = self._plan_to(BC.STAND_H, self._n(0.5)), "STAND"
            self._set("MOVING")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(HERE, "policy.npz"))
    ap.add_argument("--dry", action="store_true", help="mock bus and fake IMU, no hardware")
    ap.add_argument("--no-imu", action="store_true", help="real servos, fake level IMU (hang test only)")
    ap.add_argument("--gait", choices=("rl", "open"), default="rl", help="gait selected at startup")
    a = ap.parse_args()
    pol = Policy(a.policy)
    if pol.feedback:
        raise SystemExit("this policy observes joint angles; the 9600-baud controller board cannot read them at 20 Hz")
    if pol.meta["control_hz"] != BC.HZ:
        raise SystemExit(f"policy trained at {pol.meta['control_hz']} Hz, bring-up runs at {BC.HZ} Hz")
    joints = Joints(load_cal()) if os.path.exists(BC.CAL_FILE) else None
    if joints is None:
        if a.dry:
            raise SystemExit("--dry needs calibration.json")
        print("no calibration.json: motor panel and calibration only. Calibrate from the page before standing.")
    if a.dry:
        tg = trot.Trot(os.path.join(HERE, "geometry.json"))
        lie = {L: (0.0, *K.ik(R.foot(h=BC.LIE_H), (K.TH1_CAD, K.TH2_CAD))) for L in BC.LEGS}
        bus, att = MockBus({k: round(v) for k, v in joints.to_counts(lie).items()}), FakeAttitude()
    else:
        bus = Bus(BC.PORT, BC.BAUD)
        if a.no_imu:
            att = FakeAttitude()
            print("WARNING --no-imu: the policy sees a level, still body and the tilt E-stop is off. Hang test only.")
        else:
            try:
                from icm20948 import Attitude
                att = Attitude()
            except Exception as e:             # no IMU on the bus: open loop only
                att = None
                print(f"WARNING no IMU ({e}). Starting with the open-loop gait only.")
    rb = PolicyRobot(bus, joints, att, pol, logdir=os.path.join(HERE, "logs"), gait=a.gait)
    handler = web.make_handler(rb, Manual(bus, joints, rb))      # the page also serves the motor tools
    server = ThreadingHTTPServer((BC.WEB_HOST, BC.WEB_PORT), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"policy {a.policy} ({pol.meta.get('created', '?')}). Control page on port {BC.WEB_PORT}. "
          f"Gait: {'RL policy' if rb.gait == 'rl' else 'open loop'}. Ctrl-C: torque off.")

    def stop(*_):
        bus.unload(BC.IDS)
        print("\ntorque off")
        sys.exit(0)

    for s in ("SIGINT", "SIGTERM", "SIGHUP"):      # Windows (--dry) has no SIGHUP
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), stop)
    nxt, late = time.monotonic(), 0
    while True:
        try:
            rb.tick()
        except Exception as e:
            rb._stop_policy("error") if rb.pc else None
            rb.estop(f"error: {e}")
        nxt += rb.dt
        d = nxt - time.monotonic()
        if d > 0:
            time.sleep(d)
        else:
            late += 1
            if late % 20 == 1:
                print(f"tick overran by {-d * 1000:.0f} ms ({late} so far)")
            nxt = time.monotonic()


if __name__ == "__main__":
    main()
