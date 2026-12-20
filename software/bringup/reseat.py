"""Re-seat a horn so the joint's working range sits in the middle of the servo's 240 deg window.

  python3 reseat.py 1          one servo ID per run

1. Take the horn (with its arm or leg) off the servo spline. The servo shaft must turn freely.
2. This script turns the bare servo to the centring count and holds it there.
3. Put the joint in its reference pose and push the horn back on at the nearest tooth:
     ab/ad: leg plane vertical
     arm 1: leg in the calibration pose (arm 2 straight down, coupler vertical)
     arm 2: arm 2 straight down
4. Torque goes off and the joint is re-zeroed in the same pose.
Needs calibration.json for this servo's direction (any offset is fine).
"""
import math
import sys
import time

import config as C
from bus import Bus
from calibrate import TH1_REF, coverage, needed, read_median
from joints import NOMINAL, load_cal, save_cal

if len(sys.argv) != 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) not in C.IDS:
    sys.exit(f"usage: python3 reseat.py ID   (IDs {sorted(C.IDS)})")
sid = int(sys.argv[1])
leg, ids3 = next((l, i) for l, i in C.LEGS.items() if sid in i)
joint = ids3.index(sid)                       # 0 ab/ad, 1 arm 1, 2 arm 2
name = ("ab/ad", "arm 1", "arm 2")[joint]
ref_deg = (0.0, math.degrees(TH1_REF), 270.0)[joint]
pose = ("leg plane VERTICAL",
        "leg in the calibration pose: arm 2 straight down, coupler vertical",
        "arm 2 straight DOWN")[joint]
lo_n, hi_n = (needed()[2], needed()[0], needed()[1])[joint]
mid = (lo_n + hi_n) / 2

cal = load_cal()
sign = cal[sid]["sign"]
target = round(500 + sign * (ref_deg - mid) * NOMINAL)   # count at the reference pose
if not 0 <= target <= 1000:
    sys.exit(f"centring count {target} is outside 0..1000; the reference pose is too far from the range")
print(f"{leg} {name}, servo {sid}: needs {lo_n:.0f} to {hi_n:.0f} deg. "
      f"The servo will hold count {target} while you fit the horn in the pose: {pose}.")

bus = Bus(C.PORT, C.BAUD)
bus.unload(C.IDS)
ok = input(f"Is the {name} horn OFF the spline of servo {sid}, so the shaft turns freely? Type yes: ")
if ok.strip().lower() != "yes":
    sys.exit("stopped, nothing moved")
now = read_median(bus, [sid], 3)[sid]
print(f"turning servo {sid} from {now} to {target}")
bus.move({sid: target}, 3000)
time.sleep(3.5)
print(f"servo {sid} now reads {read_median(bus, [sid], 3)[sid]} and is holding.")
input(f"Put the {leg} {name} in the pose ({pose}), push the horn on at the nearest tooth, "
      f"fit its centre screw, then press Enter.")
bus.unload([sid])
input(f"Torque off. Hold the pose again ({pose}) and press Enter to re-zero.")
c = read_median(bus, [sid])[sid]
cal[sid].update(ref=c, ref_deg=round(ref_deg, 3))
save_cal(cal)
print(f"servo {sid}: offset now {c} (target {target}, {abs(c - target) / NOMINAL:.1f} deg from centre)")
coverage(leg, cal)
