"""Re-zero single joints after moving a horn. Keeps each servo's direction, replaces its offset.

  python3 rezero.py 1 7        servo IDs to re-zero

Torque goes off on those servos. Put each joint at its calibration-pose angle
(docs/leg-calibration-pose.svg) and press Enter:
  ab/ad: leg plane vertical
  arm 2: arm 2 straight down
  arm 1: that leg in the full calibration pose (arm 2 straight down and coupler vertical)
"""
import math
import sys

import config as C
from bus import Bus
from calibrate import TH1_REF, coverage, read_median
from joints import load_cal, save_cal

POSE = {0: (0.0, "leg plane VERTICAL"),
        1: (round(math.degrees(TH1_REF), 3), "leg in the calibration pose: arm 2 straight down, coupler vertical"),
        2: (270.0, "arm 2 straight DOWN")}

ids = [int(a) for a in sys.argv[1:]]
if not ids or any(i not in C.IDS for i in ids):
    sys.exit(f"usage: python3 rezero.py ID [ID ...]   (IDs {sorted(C.IDS)})")
cal = load_cal()
bus = Bus(C.PORT, C.BAUD)
bus.unload(ids)
for sid in ids:
    leg, ids3 = next((l, i) for l, i in C.LEGS.items() if sid in i)
    ref_deg, text = POSE[ids3.index(sid)]
    input(f"{leg} servo {sid}: {text}. Hold it, press Enter.")
    c = read_median(bus, [sid])[sid]
    print(f"  servo {sid}: offset {cal[sid]['ref']:.0f} -> {c}")
    cal[sid].update(ref=c, ref_deg=ref_deg)
    save_cal(cal)
    coverage(leg, cal)
