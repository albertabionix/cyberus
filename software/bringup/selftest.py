"""Offline test, no hardware: protocol bytes against Hiwonder's published examples, then a
simulated session (stand, trot, turn, lost page, sit, stand, E-stop, refusals).
  python3 selftest.py      should end with ALL OK"""
import math
import time

import config as C
import kinematics as K
import robot as R
from bus import MockBus, frame, move_frame, parse
from joints import NOMINAL, Joints

H = bytes.fromhex
assert move_frame({1: 800}, 1000) == H("55 55 08 03 01 E8 03 01 20 03")
assert frame(20, bytes([3, 1, 2, 3])) == H("55 55 06 14 03 01 02 03")
p = parse(bytearray(H("55 55 06 15 01 01 3e ff")), 21)
assert p == H("01 01 3e ff")                       # servo 1 at -194, as read on the robot
print("protocol OK")

# synthetic calibration: mirrored signs left/right, gait angles mid-window
cal = {}
for leg, (ia, i1, i2) in C.LEGS.items():
    s = 1 if leg in ("FL", "RL") else -1
    cal[i1] = {"ref": 500 - s * 25 * NOMINAL, "ref_deg": 180.0, "sign": s, "k": NOMINAL}
    cal[i2] = {"ref": 500 - s * (-30) * NOMINAL, "ref_deg": 360.0, "sign": s, "k": NOMINAL}
    cal[ia] = {"ref": 500, "ref_deg": 0.0, "sign": -s, "k": NOMINAL}
J = Joints(cal)
lying = {leg: (math.radians(4), math.radians(a), math.radians(b))
         for leg, (a, b) in zip(C.LEGS, ((220, 345), (200, 330), (230, 355), (210, 340)))}
bus = MockBus({k: round(v) for k, v in J.to_counts(lying).items()})

clock = [0.0]
R.time.monotonic = lambda: clock[0]
logs = []
rb = R.Robot(bus, J, log=logs.append)
script = {0.5: "stand", 7.0: "trot", 16.0: "lost", 18.0: "back", 18.5: "trot", 22.0: "trot",
          24.0: "sit", 29.0: "stand", 35.0: "estop"}
cmds = {7.5: (0.12, 0.0), 11.0: (0.12, 0.4), 13.0: (-0.08, 0.0), 15.0: (0.12, 0.0), 15.9: (0.0, 0.0), 19.0: (0.12, 0.0),
        21.9: (0.0, 0.0)}
vx = wz = 0.0
lost = False
states, prev, peak = [], None, 0.0
for k in range(int(37 * C.HZ)):
    t = round(k / C.HZ, 3)
    clock[0] = t
    ev = script.get(t)
    if ev == "lost":
        lost = True
    elif ev == "back":
        lost = False
    elif ev:
        rb.request(ev)
    vx, wz = cmds.get(t, (vx, wz))
    if not lost:
        rb.set_cmd(vx, wz)
    rb.tick()
    if not states or states[-1] != rb.state:
        states.append(rb.state)
    last = bus.log[-1] if bus.log else None
    if isinstance(last, dict):
        if prev is not None and prev is not last:
            peak = max(peak, max(abs(last[i] - prev[i]) for i in last))
        prev = last
    else:
        prev = None
rad_s = peak / NOMINAL * math.pi / 180 * C.HZ
print(" -> ".join(states))
print("\n".join("  " + m for m in logs))
print(f"peak commanded joint speed {rad_s:.2f} rad/s (HX-35HM no-load 5.51)")
assert states == ["IDLE", "MOVING", "STAND", "TROT", "MOVING", "STAND", "TROT", "MOVING", "STAND",
                  "MOVING", "IDLE", "MOVING", "STAND", "IDLE"], states
assert any("lost the web page" in m for m in logs)
assert rad_s < 0.8 * 5.51

# refusals: a servo outside 0..1000, then a missing servo
bus2 = MockBus(dict(bus.pos))
bus2.pos[7] = 1286
rb2 = R.Robot(bus2, J, log=logs.append)
rb2.request("stand"); rb2.tick()
assert rb2.state == "IDLE" and "outside 0..1000" in rb2.msg, rb2.msg
del bus2.pos[7]
rb2.request("stand"); rb2.tick()
assert rb2.state == "IDLE" and "no reply" in rb2.msg, rb2.msg
assert not any(isinstance(x, dict) for x in bus2.log)
print("refusals OK:", rb2.msg)
print("ALL OK")
